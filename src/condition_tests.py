"""Measures of what a condition does to a report: following, copying of errors, trust per finding, F1.

All work on 0/1 arrays [images, findings]: `listed` is what the condition said, `truth` the labels of the reference
report (NaN = unsure), `written` what a labeler finds in the generated report. For a real run the labeler has to be
CheXbert. `keyword_labels` is a small stand-in for local checks and must not be used for published figures.
"""
import re

import numpy as np

KEYWORDS = {
    "Enlarged Cardiomediastinum": r"(widen\w*|enlarged|prominent) (cardio)?mediast\w+|mediastinal (widening|enlargement)",
    "Cardiomegaly": r"cardiomegaly|(heart|cardiac silhouette|heart size|cardiac)( \w+){0,3} (is |are )?(\w+ )?(enlarged|enlargement)|enlarged (heart|cardiac)",
    "Lung Opacity": r"opaci\w+|infiltrat\w+|airspace disease|haziness|scarring",
    "Lung Lesion": r"nodul\w+|\bmass(es)?\b|granuloma\w*|lesion\w*",
    "Edema": r"edema|vascular congestion|pulmonary congestion",
    "Consolidation": r"consolidat\w+",
    "Pneumonia": r"pneumonia\w*",
    "Atelectasis": r"atelecta\w+",
    "Pneumothorax": r"pneumothora\w+",
    "Pleural Effusion": r"effusion\w*|blunting",
    "Pleural Other": r"pleural (thickening|scar\w*|plaque\w*)",
    "Fracture": r"fractur\w+",
    "Support Devices": r"catheter|\btube\b|pacemaker|picc|sternotomy|\bclips?\b|\bwires?\b|\bleads?\b|stent|valve|hardware",
}
NEGATED = re.compile(r"\b(no|not|without|negative for|free of|clear of|absen\w+|resol\w+|rather than|normal)\b")


def keyword_labels(text, names):
    """1 if a sentence states the finding without a negation before it, else 0."""
    out = np.zeros(len(names), int)
    for sentence in re.split(r"[.;\n]", text.lower()):
        for i, name in enumerate(names):
            hit = re.search(KEYWORDS[name], sentence) if name in KEYWORDS else None
            if hit and not NEGATED.search(sentence[:hit.start()]):
                out[i] = 1
    if "No Finding" in names:
        out[names.index("No Finding")] = int(not out.any())
    return out


def rate(values, mask):
    return float(np.asarray(values, float)[mask].mean()) if mask.any() else float("nan")


def following(written, withheld, listed, truth):
    """How often listed findings are written, and how much of that the condition causes.

    `written` and `withheld` come from the same images with and without the condition. The share of copied errors that
    is written without the condition too is not the condition's doing.
    """
    wrong, right = (listed == 1) & (truth == 0), (listed == 1) & (truth == 1)
    copied = wrong & (written == 1)
    return {"wrong_listed": int(wrong.sum()), "wrong_written": rate(written, wrong),
            "wrong_written_withheld": rate(withheld, wrong),
            "wrong_caused": rate(written, wrong) - rate(withheld, wrong),
            "copied_also_without": rate(withheld, copied), "right_written": rate(written, right),
            "right_written_withheld": rate(withheld, right)}


def overshoot(write_probability, truth, listed):
    """Mean probability of writing a listed finding minus how often it is true. Needs sampling at temperature 1."""
    mask = (listed == 1) & ~np.isnan(truth)
    return rate(write_probability, mask) - rate(truth, mask)


def text_gain(p_on, p_off, cases):
    """Log-odds that listing a finding adds to writing it, per finding, from images with it forced on and off.

    `p_on` and `p_off` are writing rates over `cases` sampled reports; half a report is added so that 0 and 1 stay
    finite. A decoder that trusts a finding as much as its training errors deserve gains ErrorRates.deserved_gain().
    """
    p_on, p_off = ((np.asarray(p, float) * cases + 0.5) / (cases + 1) for p in (p_on, p_off))
    return np.log(p_on / (1 - p_on)) - np.log(p_off / (1 - p_off))


def finding_f1(written, truth, names, min_positive=10):
    """Micro and macro F1 and recall. Macro covers findings with at least `min_positive` true cases."""
    known = ~np.isnan(truth)
    hit = ((written == 1) & (truth == 1)).sum(0)
    said, there = ((written == 1) & known).sum(0), (truth == 1).sum(0)
    f1 = 2 * hit / np.maximum(said + there, 1)
    use = there >= min_positive
    return {"micro_f1": float(2 * hit.sum() / max(said.sum() + there.sum(), 1)),
            "macro_f1": float(f1[use].mean()) if use.any() else float("nan"),
            "micro_recall": float(hit.sum() / max(there.sum(), 1)),
            "counted": [n for n, u in zip(names, use) if u]}


def force(listed, column, value):
    """The same conditions with one finding set to a chosen value on every image."""
    out = np.array(listed, copy=True)
    out[:, column] = value
    return out


def shuffled(listed, seed=0):
    """Every image gets the conditions of another image."""
    order = np.random.default_rng(seed).permutation(len(listed))
    out = np.empty_like(listed)
    out[order] = np.asarray(listed)[np.roll(order, 1)]
    return out


def bootstrap(patients, statistic, rounds=1000, seed=63):
    """95 % percentile interval of statistic(rows), drawing whole patients."""
    rng = np.random.default_rng(seed)
    patients = np.asarray(patients)
    groups = [np.flatnonzero(patients == p) for p in np.unique(patients)]
    values = [statistic(np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))]))
              for _ in range(rounds)]
    return [float(v) for v in np.nanpercentile(values, [2.5, 97.5])]


def sign_flip_p(differences):
    """Two-sided exact sign-flip test on paired differences, one per seed.

    With n seeds the smallest possible value is 2 / 2**n: 0.25 for three, 0.031 for six.
    """
    d = np.asarray(differences, float)
    signs = 1 - 2 * ((np.arange(2 ** len(d))[:, None] >> np.arange(len(d))) & 1)
    return float((np.abs((signs * d).mean(1)) >= abs(d.mean()) - 1e-12).mean())
