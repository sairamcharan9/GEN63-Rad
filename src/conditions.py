"""Predicted findings as a text condition for the report, and the ways to put errors into them.

The decoder can be told which findings a classifier sees. During training that list can be the true one, or carry
errors. `mode` selects how; "none" is the baseline without any condition, which leaves the input as it always was.

    none       no condition text (baseline)
    true       the labels of the report
    uniform    random errors, one rate for every finding, as many false and missed findings in total as `matched`
    matched    random errors at the false-positive and miss rate of the classifier, per finding
    permuted   the `matched` rates, handed to the wrong findings: same noise, wrong reliability
    predicted  the classifier's own cross-fitted decisions, so the errors depend on the image
"""
import json

import numpy as np

MODES = ("none", "true", "uniform", "matched", "permuted", "predicted")
NOT_A_CONDITION = "No Finding"  # an empty list already says this
MIN_POSITIVE = 20  # a finding with fewer true cases is never listed, because no useful score cut can be found


class ErrorRates:
    """False-positive rate and miss rate per finding, with the class counts they were measured on."""
    def __init__(self, names, fpr, miss, positives, negatives):
        self.names = list(names)
        self.fpr, self.miss = np.asarray(fpr, float), np.asarray(miss, float)
        self.positives, self.negatives = np.asarray(positives, float), np.asarray(negatives, float)

    @classmethod
    def measure(cls, names, labels, decisions):
        """From labels (1, 0, NaN = unsure) and decisions (1, 0) of images the classifier was not trained on.

        Half a case is added to each count, so that a rare finding does not get a rate of exactly 0 or 1.
        """
        labels, decisions = np.asarray(labels, float), np.asarray(decisions, float)
        positives, negatives = (labels == 1).sum(0), (labels == 0).sum(0)
        fpr = (((labels == 0) & (decisions == 1)).sum(0) + 0.5) / (negatives + 1)
        miss = (((labels == 1) & (decisions == 0)).sum(0) + 0.5) / (positives + 1)
        return cls(names, fpr, miss, positives, negatives)

    def uniform(self):
        """One rate for all findings that gives the same expected number of false and of missed findings."""
        use = np.array([n != NOT_A_CONDITION for n in self.names])
        fpr = (self.fpr * self.negatives)[use].sum() / self.negatives[use].sum()
        miss = (self.miss * self.positives)[use].sum() / self.positives[use].sum()
        return ErrorRates(self.names, np.full(len(use), fpr), np.full(len(use), miss), self.positives, self.negatives)

    def permuted(self, seed=0):
        """The same pairs of rates, each moved to another finding, among those the classifier lists at all."""
        use = np.array([i for i, n in enumerate(self.names) if n != NOT_A_CONDITION and self.positives[i] >= MIN_POSITIVE])
        if len(use) < 2:
            raise ValueError(f"Fewer than two findings have {MIN_POSITIVE} true cases, so no rates can be swapped")
        order = np.random.default_rng(seed).permutation(use)
        source = np.arange(len(self.names))
        source[order] = np.roll(order, 1)  # one cycle, so no finding keeps its own rates
        return ErrorRates(self.names, self.fpr[source], self.miss[source], self.positives, self.negatives)

    def likelihood_ratio(self):
        """How much a listed finding should raise the odds that it is there, if errors ignore the image."""
        return (1 - self.miss) / self.fpr

    def deserved_gain(self):
        """Log-odds that "listed" against "not listed" should add, if errors ignore the image."""
        return np.log(self.likelihood_ratio()) + np.log((1 - self.fpr) / self.miss)

    def to_dict(self):
        return {k: getattr(self, k) if k == "names" else getattr(self, k).tolist()
                for k in ("names", "fpr", "miss", "positives", "negatives")}


def flip(labels, rates, rng):
    """Listed findings (0 or 1) after random errors. Unsure findings are not listed and not changed."""
    labels = np.asarray(labels, float)
    draw = rng.random(labels.shape)
    return np.where(labels == 1, draw >= rates.miss, (labels == 0) & (draw < rates.fpr)).astype(int)


def to_text(listed, names):
    found = [n for n, on in zip(names, listed) if on == 1 and n != NOT_A_CONDITION]
    return f"Conditions: {', '.join(found) if found else 'none'}."


def prompt_ids(tokenizer, text, condition_text=None):
    """Token ids of the condition and the text, and how many belong to the condition.

    Training and generation both use this, so the decoder meets the condition in one form only.
    """
    ids = tokenizer(text).input_ids
    if not condition_text:
        return ids, 0
    condition = tokenizer(condition_text + "\n").input_ids
    return condition + ids, len(condition)


class ConditionInput:
    """Gives the condition text of each training image. The errors of an image are fixed by the seed.

    `dropout` is the share of images that get no condition, so that the decoder can also write without one. The
    tests that withhold a condition need this.
    """
    def __init__(self, mode, names, rates=None, decisions=None, dropout=0.0, seed=0):
        if mode not in MODES:
            raise ValueError(f"Unknown condition mode {mode}, choose from {', '.join(MODES)}")
        if mode in ("uniform", "matched", "permuted") and rates is None:
            raise ValueError(f"Mode {mode} needs the error rates of the classifier")
        if mode == "predicted" and decisions is None:
            raise ValueError("Mode predicted needs cross-fitted decisions")
        if rates is not None and rates.names != list(names):
            raise ValueError("The error rates are for other findings, or in another order")
        self.mode, self.names, self.decisions = mode, list(names), decisions
        self.dropout, self.seed = dropout, seed
        self.rates = {"uniform": lambda: rates.uniform(), "permuted": lambda: rates.permuted(seed)}.get(
            mode, lambda: rates)()

    def listed(self, key, labels):
        """The findings listed for the image `key`, or None if it gets no condition."""
        if self.mode == "none":
            return None
        rng = np.random.default_rng([self.seed, *str(key).encode()])
        if rng.random() < self.dropout:
            return None
        if self.mode == "true":
            return (np.asarray(labels, float) == 1).astype(int)
        if self.mode == "predicted":
            if key not in self.decisions:
                raise KeyError(f"No cross-fitted decision for {key}")
            return np.asarray(self.decisions[key], int)
        return flip(labels, self.rates, rng)

    def text(self, key, labels):
        listed = self.listed(key, labels)
        return None if listed is None else to_text(listed, self.names)


def best_thresholds(labels, scores, min_positive=MIN_POSITIVE):
    """Per finding, the score cut with the highest F1.

    A finding with fewer than `min_positive` true cases is never listed: with a handful of cases the best F1 can lie
    at a cut that lists nearly every image.
    """
    labels, scores = np.asarray(labels, float), np.asarray(scores, float)
    cuts = np.full(labels.shape[1], np.inf)
    for c in range(labels.shape[1]):
        known = ~np.isnan(labels[:, c])
        y, s = labels[known, c] == 1, scores[known, c]
        if y.sum() < max(min_positive, 1):
            continue
        order = np.argsort(-s, kind="stable")
        hits, listed = np.cumsum(y[order]), np.arange(1, len(s) + 1)
        last = np.r_[s[order][1:] != s[order][:-1], True]  # cut only between different scores
        f1 = np.where(last, 2 * hits / (listed + y.sum()), -1)
        cuts[c] = s[order][int(f1.argmax())]
    return cuts


def cuts_for_share(scores, share):
    """Per finding, the score cut that lists the wanted share of images. None = never listed.

    The cuts of the cross-fitted classifier do not fit the score layer inside the model: that one is trained with
    class weights, so its scores are higher. Listing equally often makes it behave as in training.
    """
    return [None if p <= 0 else 0.0 if p >= 1 else float(np.quantile(np.asarray(scores)[:, c], 1 - p))
            for c, p in enumerate(share)]


def save_cross_fitted(path, names, thresholds, rates, decisions, source):
    """What train.py --condition_file reads. `decisions` maps the image path to its list of 0 and 1."""
    with open(path, "w") as f:
        json.dump({"names": list(names), "thresholds": [None if np.isinf(t) else float(t) for t in thresholds],
                   "rates": rates.to_dict(), "source": source,
                   "decisions": {k: np.asarray(v, int).tolist() for k, v in decisions.items()}}, f)


def load_cross_fitted(path):
    with open(path) as f:
        saved = json.load(f)
    saved["rates"] = ErrorRates(**saved["rates"])
    return saved
