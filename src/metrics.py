"""Classification metrics that say what they were computed on."""
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score


def classification_report(y_true, y_score, label_names):
    """AUC, F1 (threshold 0.5) and counts per label, plus their averages.

    y_true and y_score have one row per image and one column per label, in the order of
    label_names. NaN in y_true means the label is unsure and is left out. AUC needs at least
    one positive and one negative image; without them it is None, the label is listed in
    undefined_auc, and the averages leave it out.
    """
    y_true, y_score = np.asarray(y_true, dtype=float), np.asarray(y_score, dtype=float)
    if y_true.shape != y_score.shape or y_true.shape[1] != len(label_names):
        raise ValueError(f"Shapes do not match: labels {y_true.shape}, scores {y_score.shape}, "
                         f"{len(label_names)} names")
    per_label = {}
    for i, name in enumerate(label_names):
        known = ~np.isnan(y_true[:, i])
        truth, score = y_true[known, i], y_score[known, i]
        positive, negative = int((truth == 1).sum()), int((truth == 0).sum())
        defined = positive > 0 and negative > 0
        per_label[name] = {
            "auc": float(roc_auc_score(truth, score)) if defined else None,
            "f1": float(f1_score(truth, score > 0.5, zero_division=0)) if defined else None,
            "positive": positive,
            "negative": negative,
            "unsure": int((~known).sum()),
        }
    scored = [v for v in per_label.values() if v["auc"] is not None]
    return {
        "num_images": len(y_true),
        "macro_auc": float(np.mean([v["auc"] for v in scored])) if scored else None,
        "macro_f1": float(np.mean([v["f1"] for v in scored])) if scored else None,
        "undefined_auc": [name for name, v in per_label.items() if v["auc"] is None],
        "per_label": per_label,
    }


def print_report(report):
    print(f"{'Label':<28}{'AUC':>8}{'Pos':>7}{'Neg':>7}{'Unsure':>8}")
    for name, v in report["per_label"].items():
        auc = "n/a" if v["auc"] is None else f"{v['auc']:.4f}"
        print(f"{name:<28}{auc:>8}{v['positive']:>7}{v['negative']:>7}{v['unsure']:>8}")
    defined = len(report["per_label"]) - len(report["undefined_auc"])
    macro = "n/a" if report["macro_auc"] is None else f"{report['macro_auc']:.4f}"
    print(f"Macro AUC {macro} over {defined} of {len(report['per_label'])} labels, "
          f"{report['num_images']} images")
    if report["undefined_auc"]:
        print(f"AUC undefined (only one class present): {', '.join(report['undefined_auc'])}")
