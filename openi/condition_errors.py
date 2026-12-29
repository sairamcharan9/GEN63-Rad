"""Cross-fitted errors of the condition classifiers on the Open-i X-rays, on a CPU.

    python openi/condition_errors.py

Writes openi_data/conditions_shared.json (classifier on SigLIP, the decoder's own encoder) and
conditions_separate.json (classifier on a second encoder) for `train.py --condition_file`. Each training image is
scored by a classifier that did not see its patient, so the error rates are those the decoder will meet later.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(os.path.dirname(HERE), 'openi_data')
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'src'))

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from conditions import ErrorRates, best_thresholds, save_cross_fitted

FILES = {'shared': 'embeddings_{}.pt', 'separate': 'embeddings2_{}.pt'}


def load(encoder, splits=('train', 'valid', 'test')):
    parts = [torch.load(os.path.join(ROOT, FILES[encoder].format(s)), weights_only=True) for s in splits]
    return np.concatenate([p['x'].numpy() for p in parts]), sum((p['paths'] for p in parts), [])


def fit_scores(x, y, x_new, strength=0.003):
    """Probability per finding from one penalised logistic layer each, as the project's score layer is linear."""
    mean, std = x.mean(0), x.std(0) + 1e-6
    x, x_new, out = (x - mean) / std, (x_new - mean) / std, np.zeros((len(x_new), y.shape[1]))
    for c in range(y.shape[1]):
        known = ~np.isnan(y[:, c])
        if 0 < y[known, c].sum() < known.sum():
            out[:, c] = LogisticRegression(C=strength, max_iter=300).fit(x[known], y[known, c]).predict_proba(x_new)[:, 1]
    return out


def cross_fit(x, y, patients, folds=5):
    out = np.zeros(y.shape)
    for rest, held in GroupKFold(folds).split(x, groups=patients):
        out[held] = fit_scores(x[rest], y[rest], x[held])
    return out


def same_rate_thresholds(labels, scores, fpr):
    """Per finding, the cut that gives the wanted false-positive rate, to compare classifiers at equal rates."""
    return np.array([np.quantile(scores[labels[:, c] == 0, c], 1 - fpr[c], method='higher')
                     if (labels[:, c] == 0).any() and 0 < fpr[c] < 1 else np.inf for c in range(labels.shape[1])])


def macro_auc(y, s, minimum=10):
    use = [c for c in range(y.shape[1]) if (y[:, c] == 1).sum() >= minimum and (y[:, c] == 0).any()]
    return float(np.mean([roc_auc_score(y[~np.isnan(y[:, c]), c], s[~np.isnan(y[:, c]), c]) for c in use]))


def main():
    from data import CheXpertPlusDataset
    from run_classifier import NoText
    data = CheXpertPlusDataset(os.path.join(ROOT, 'df_chexpert_plus_240401.csv'), ROOT, NoText(), max_length=8,
                               split='train', labels_path=os.path.join(ROOT, 'chexbert_labels', 'report_fixed.json'))
    names, y = data.label_cols, data.df[data.label_cols].values.astype(float)
    patients, fpr = data.df.deid_patient_id.values, None
    for encoder in FILES:
        x, paths = load(encoder, ('train',))
        assert paths == data.df.path_to_image.tolist()
        scores = cross_fit(x, y, patients)
        cuts = best_thresholds(y, scores) if fpr is None else same_rate_thresholds(y, scores, fpr)
        decisions = (scores >= cuts).astype(int)
        rates = ErrorRates.measure(names, y, decisions)
        if fpr is None:
            fpr = np.array([decisions[y[:, c] == 0, c].mean() for c in range(len(names))])
        target = os.path.join(ROOT, f'conditions_{encoder}.json')
        save_cross_fitted(target, names, cuts, rates, dict(zip(paths, decisions)),
                          f'Open-i training split, 5-fold by patient, {encoder} encoder')
        print(f'{encoder}: cross-fitted macro AUC {macro_auc(y, scores):.3f}, listed per image '
              f'{decisions[:, :-1].sum(1).mean():.2f} -> {target}')
        print(pd.DataFrame({'positive': rates.positives.astype(int), 'fpr': rates.fpr.round(3),
                            'miss': rates.miss.round(3)}, index=names).to_string())


if __name__ == '__main__':
    main()
