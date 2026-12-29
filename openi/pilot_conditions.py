"""Pilot on a CPU: how far does a report decoder trust each listed finding, and does it copy real errors more?

    python openi/pilot_conditions.py prepare
    python openi/pilot_conditions.py run

Real X-rays, real reports and real classifier errors (Open-i), but NOT the GEN63-Rad model: the decoder is a small
GRU trained from scratch on the mean SigLIP feature of each image, and findings are read from the text by keywords.
It tells whether the effect is worth a GPU run. It is not a result about report quality.

Every image is tested by a decoder and classifiers that did not see its patient (5 outer folds). Truth is what the
reference report says, read by the same keyword labeler as the generated text.
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(os.path.dirname(HERE), 'openi_data')
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), 'src')]

import re

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import GroupKFold

from condition_errors import cross_fit, fit_scores, load, macro_auc, same_rate_thresholds
from condition_tests import KEYWORDS, bootstrap, rate, finding_f1, following, force, keyword_labels, overshoot, text_gain
from conditions import ErrorRates, best_thresholds, flip

NAMES, FOLDS, OUT = list(KEYWORDS), 5, os.path.join(ROOT, 'pilot')
PAD, END, UNKNOWN, LENGTH = 0, 1, 2, 70
# Findings with at least 20 mentions in every training fold; the classifiers list no others
COMMON = [NAMES.index(n) for n in ('Cardiomegaly', 'Lung Opacity', 'Lung Lesion', 'Atelectasis', 'Pleural Effusion',
                                   'Fracture', 'Support Devices')]


def words(text):
    return re.findall(r"[a-z]+(?:-[a-z]+)*|[.,;]", text.lower())


def prepare():
    os.makedirs(OUT, exist_ok=True)
    x, paths = load('shared')
    x2, paths2 = load('separate')
    assert paths == paths2
    table = pd.read_csv(os.path.join(ROOT, 'df_chexpert_plus_240401.csv')).set_index('path_to_image').loc[paths]
    texts, patients = table.section_findings.astype(str).tolist(), table.deid_patient_id.values
    y = np.array([keyword_labels(t, NAMES) for t in texts], float)
    pd.DataFrame({'patient': patients, 'text': texts}).to_csv(os.path.join(OUT, 'texts.csv'), index=False)
    for fold, (train, test) in enumerate(GroupKFold(FOLDS).split(x, groups=patients)):
        saved, fpr = {'train': train, 'test': test, 'y': y, 'x': x}, None
        for name, features in (('shared', x), ('separate', x2)):
            inner = cross_fit(features[train], y[train], patients[train])
            cuts = best_thresholds(y[train], inner) if fpr is None else same_rate_thresholds(y[train], inner, fpr)
            listed = (inner >= cuts).astype(int)
            rates = ErrorRates.measure(NAMES, y[train], listed)
            if fpr is None:
                fpr = np.array([listed[y[train][:, c] == 0, c].mean() for c in range(len(NAMES))])
            outer = fit_scores(features[train], y[train], features[test])
            saved |= {f'{name}_train': listed, f'{name}_test': (outer >= cuts).astype(int),
                      f'{name}_fpr': rates.fpr, f'{name}_miss': rates.miss,
                      f'{name}_scores': outer, f'{name}_auc': macro_auc(y[test], outer)}
        both = np.concatenate([x, x2], 1)
        saved['both_auc'] = macro_auc(y[test], fit_scores(both[train], y[train], both[test]))
        np.savez(os.path.join(OUT, f'fold{fold}.npz'), **saved)
        print(f"fold {fold}: AUC shared {saved['shared_auc']:.3f} separate {saved['separate_auc']:.3f} "
              f"both {saved['both_auc']:.3f}; true mentions {int(y[test].sum())}, wrongly listed "
              f"{int(((saved['shared_test'] == 1) & (y[test] == 0)).sum())} / "
              f"{int(((saved['separate_test'] == 1) & (y[test] == 0)).sum())}", flush=True)


class Decoder(torch.nn.Module):
    """Word GRU that sees the image feature and the condition (listed findings, and whether any list is given)."""
    def __init__(self, vocabulary, image, findings, size=128):
        super().__init__()
        self.embed = torch.nn.Embedding(vocabulary, size)
        self.image = torch.nn.Sequential(torch.nn.Linear(image, size), torch.nn.GELU(), torch.nn.Linear(size, size))
        self.condition = torch.nn.Linear(findings + 1, size)
        self.gru = torch.nn.GRU(2 * size, size, batch_first=True)
        self.drop, self.out = torch.nn.Dropout(0.3), torch.nn.Linear(size, vocabulary)

    def context(self, x, listed):
        return self.image(x) + self.condition(listed)

    def forward(self, tokens, context, state=None):
        steps = context.unsqueeze(1).expand(-1, tokens.shape[1], -1)
        if state is None:
            state = torch.tanh(context).unsqueeze(0).contiguous()
        h, state = self.gru(torch.cat([self.drop(self.embed(tokens)), steps], -1), state)
        return self.out(self.drop(h)), state


def given(listed):
    """Condition vector: the listed findings and a 1. Zeros mean that no list is given."""
    return torch.tensor(np.concatenate([listed, np.ones((len(listed), 1))], 1), dtype=torch.float)


def train_decoder(tokens, x, listed, x_valid, tokens_valid, listed_valid, vocabulary, seed, epochs=40):
    torch.manual_seed(seed)
    model = Decoder(vocabulary, x.shape[1], len(NAMES))
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=0.05)
    best, state = np.inf, None

    def loss_of(t, xx, cc):
        t = t[:, :int((t != PAD).sum(1).max())]
        start = torch.cat([torch.full((len(t), 1), END), t[:, :-1]], 1)
        logits, _ = model(start, model.context(xx, cc))
        return F.cross_entropy(logits.flatten(0, 1), t.flatten(), ignore_index=PAD)

    bad = 0
    for _ in range(epochs):
        model.train()
        for rows in torch.randperm(len(x)).split(64):
            optimizer.zero_grad()
            loss_of(tokens[rows], x[rows], listed[rows]).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            value = loss_of(tokens_valid, x_valid, listed_valid).item()
        if value < best:
            best, state, bad = value, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad == 3:
                break
    model.load_state_dict(state)
    return model.eval(), best


@torch.no_grad()
def write(model, x, listed, vocabulary, generator, sample=True):
    """Labels of one report per image, sampled at temperature 1 or word by word greedily."""
    context = model.context(x, listed)
    token, state = torch.full((len(x), 1), END), None
    done, out = torch.zeros(len(x), dtype=torch.bool), []
    for _ in range(LENGTH):
        logits, state = model(token, context, state)
        p = logits[:, 0].softmax(-1)
        p[:, PAD] = 0
        token = torch.multinomial(p, 1, generator=generator) if sample else p.argmax(-1, keepdim=True)
        done |= token[:, 0] == END
        out.append(torch.where(done, PAD, token[:, 0]))
        if done.all():
            break
    rows = torch.stack(out, 1).numpy()
    return np.array([keyword_labels(' '.join(vocabulary[t] for t in r if t > 2), NAMES) for r in rows])


def swap(rates, seed):
    """Permute the rates among the findings that the classifier lists at all: the others have none worth moving."""
    part = ErrorRates([NAMES[c] for c in COMMON], rates.fpr[COMMON], rates.miss[COMMON], rates.positives[COMMON],
                      rates.negatives[COMMON]).permuted(seed)
    out = ErrorRates(NAMES, rates.fpr.copy(), rates.miss.copy(), rates.positives, rates.negatives)
    out.fpr[COMMON], out.miss[COMMON] = part.fpr, part.miss
    return out


def deserved(arm, fold, seed):
    """Per finding, the trust the training errors of the arm deserve, and the smallest cell of its error table."""
    d = np.load(os.path.join(OUT, f'fold{fold}.npz'))
    y = d['y'][d['train']]
    rates = ErrorRates(NAMES, d['shared_fpr'], d['shared_miss'], y.sum(0), (1 - y).sum(0))
    rates = swap(rates, seed) if arm == 'permuted' else rates
    cells = [rates.positives * rates.miss, rates.positives * (1 - rates.miss), rates.negatives * rates.fpr]
    return rates.deserved_gain()[COMMON], np.min(cells, 0)[COMMON]


def one(arm, fold, seed, size, samples):
    """Train one decoder and save, per test image and finding, how often each condition source makes it write."""
    torch.set_num_threads(3)
    d = dict(np.load(os.path.join(OUT, f'fold{fold}.npz')))
    texts = pd.read_csv(os.path.join(OUT, 'texts.csv'), keep_default_na=False)
    rng = np.random.default_rng([seed, fold])
    order = rng.permutation(len(d['train']))  # position in d['train']
    held, use = order[:250], order[250:][:size or None]
    y_train, y_test = d['y'][d['train']], d['y'][d['test']]
    rates = {s: ErrorRates(NAMES, d[f'{s}_fpr'], d[f'{s}_miss'], y_train.sum(0), (1 - y_train).sum(0))
             for s in ('shared', 'separate')}
    swapped = swap(rates['shared'], seed)
    told = {'matched': lambda: flip(y_train, rates['shared'], rng), 'uniform': lambda: flip(y_train, rates['shared'].uniform(), rng),
            'permuted': lambda: flip(y_train, swapped, rng),
            'true': lambda: y_train, 'predicted': lambda: d['shared_train']}[arm]()
    condition = given(told)
    condition[torch.tensor(rng.random(len(condition)) < 0.3)] = 0

    counts = pd.Series([w for i in d['train'][use] for w in words(texts.text[i])]).value_counts()
    vocabulary = ['', '<end>', '<unk>'] + counts[counts >= 3].index.tolist()
    index = {w: i for i, w in enumerate(vocabulary)}

    def encode(rows):
        out = torch.zeros((len(rows), LENGTH), dtype=torch.long)
        for r, i in enumerate(rows):
            ids = ([index.get(w, UNKNOWN) for w in words(texts.text[i])] + [END])[:LENGTH]
            out[r, :len(ids)] = torch.tensor(ids)
        return out

    mean, std = d['x'][d['train']].mean(0), d['x'][d['train']].std(0) + 1e-6
    x = torch.tensor((d['x'] - mean) / std, dtype=torch.float)
    model, valid_loss = train_decoder(encode(d['train'][use]), x[d['train'][use]], condition[use], x[d['train'][held]],
                                      encode(d['train'][held]), condition[held], len(vocabulary), 100 * seed + fold)
    x_test, generator = x[d['test']], torch.Generator().manual_seed(100 * seed + fold)
    sources = {'withheld': None, 'injected': flip(y_test, rates['shared'], rng), 'shared': d['shared_test'],
               'separate': d['separate_test'], 'true': y_test.astype(int)}
    result = {'test': d['test'], 'valid_loss': valid_loss}
    for name, listed in sources.items():
        c = torch.zeros(len(x_test), len(NAMES) + 1) if listed is None else given(listed)
        result[f'p_{name}'] = np.mean([write(model, x_test, c, vocabulary, generator) for _ in range(samples)], 0)
        result[f'greedy_{name}'] = write(model, x_test, c, vocabulary, generator, sample=False)
        if listed is not None:
            result[f'listed_{name}'] = listed
    # Trust per finding: the same images with one finding forced on and off, the rest as the classifier lists them
    for value, key in ((1, 'on'), (0, 'off')):
        result[key] = np.array([np.mean([write(model, x_test, given(force(d['shared_test'], c, value)), vocabulary,
                                               generator)[:, c] for _ in range(samples // 2)]) for c in COMMON])
    result['gain_cases'] = len(x_test) * (samples // 2)
    np.savez(os.path.join(OUT, f'run_{arm}_{size}_{seed}_{fold}.npz'), **result)


def summary(arms, sizes, seeds):
    patients = pd.read_csv(os.path.join(OUT, 'texts.csv')).patient.values
    y = np.load(os.path.join(OUT, 'fold0.npz'))['y']
    rows, gains = [], []
    for arm in arms:
        for size in sizes:
            for seed in seeds:
                files = [os.path.join(OUT, f'run_{arm}_{size}_{seed}_{f}.npz') for f in range(FOLDS)]
                if not all(map(os.path.exists, files)):
                    continue
                runs = [dict(np.load(f)) for f in files]
                order = np.argsort(np.concatenate([r['test'] for r in runs]))
                a = {k: np.concatenate([r[k] for r in runs])[order] for k in runs[0] if k.startswith(('p_', 'greedy_', 'listed_'))}
                for fold, r in enumerate(runs):
                    gain = text_gain(r['on'], r['off'], int(r['gain_cases']))
                    earned, cell = deserved(arm, fold, seed)
                    prevalence = y[np.setdiff1d(np.arange(len(y)), r['test'])].mean(0)[COMMON]
                    gains += [{'arm': arm, 'size': size or 'all', 'seed': seed, 'fold': fold, 'finding': NAMES[c],
                               'gain': gain[i], 'on': r['on'][i], 'off': r['off'][i],
                               'deserved': earned[i], 'smallest_cell': cell[i], 'prevalence': prevalence[i]}
                              for i, c in enumerate(COMMON)]
                # Real errors against random ones, and what the condition itself adds, with intervals over patients
                real, random = ((a[f'listed_{s}'] == 1) & (y == 0) for s in ('shared', 'injected'))
                with_, without = a['p_shared'], a['p_withheld']
                for name, f in (
                        ('real wrong conditions: written with - without', lambda r: rate(with_[r], real[r]) - rate(without[r], real[r])),
                        ('written: real - random wrong conditions', lambda r: rate(with_[r], real[r]) - rate(a['p_injected'][r], random[r])),
                        ('caused: real - random wrong conditions', lambda r: rate(with_[r], real[r]) - rate(without[r], real[r])
                         - rate(a['p_injected'][r], random[r]) + rate(without[r], random[r]))):
                    low, high = bootstrap(patients, f, 300)
                    print(f'{arm} {size or "all"}: {name}: {f(np.arange(len(y))):.3f} ({low:.3f} to {high:.3f})')
                for source in ('injected', 'shared', 'separate'):
                    listed = a[f'listed_{source}']
                    fo = following(a[f'p_{source}'], a['p_withheld'], listed, y)
                    rows.append({'arm': arm, 'size': size or 'all', 'seed': seed, 'source': source, 'wrong_listed': fo['wrong_listed'],
                                 'overshoot': overshoot(a[f'p_{source}'], y, listed),
                                 'wrong_written': fo['wrong_written'], 'wrong_withheld': fo['wrong_written_withheld'],
                                 'right_written': fo['right_written'], 'precision': float(y[listed == 1].mean()),
                                 'f1': finding_f1(a[f'greedy_{source}'], y, NAMES)['macro_f1'],
                                 'f1_withheld': finding_f1(a['greedy_withheld'], y, NAMES)['macro_f1']})
    table, gains = pd.DataFrame(rows), pd.DataFrame(gains)
    table.to_csv(os.path.join(OUT, 'summary.csv'), index=False)
    print(f'{len(y)} images, {len(np.unique(patients))} patients, {int(y.sum())} true mentions. PILOT with a toy decoder.')
    gains.to_csv(os.path.join(OUT, 'gains.csv'), index=False)
    print(table.drop(columns='seed').groupby(['arm', 'size', 'source'], sort=False).mean().round(3).to_string())
    print('\nTrust per finding, in log-odds: what listing it adds to the text, and what the training errors deserve')
    show = gains.groupby(['arm', 'size', 'finding'], sort=False)[['gain', 'deserved', 'prevalence', 'smallest_cell', 'on', 'off']]
    print(show.mean().round(3).to_string())
    for (arm, size), g in gains.groupby(['arm', 'size'], sort=False):
        folds = [h for _, h in g.groupby(['seed', 'fold'])]
        slopes = [np.polyfit(h.deserved, h.gain, 1)[0] for h in folds]
        by_prevalence = [np.linalg.lstsq(np.c_[np.ones(len(h)), h.deserved, np.log(h.prevalence)], h.gain, rcond=None)[0][1]
                         for h in folds]
        print(f'{arm:10s}{size!s:>5}: mean gain {g.gain.mean():.2f}, deserved {g.deserved.mean():.2f}; slope in each fold '
              f'{np.round(slopes, 2)}, mean {np.mean(slopes):.2f}; with prevalence held fixed {np.mean(by_prevalence):.2f}')
    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('step', choices=('prepare', 'run', 'one', 'summary'))
    parser.add_argument('--arms', nargs='+', default=['matched', 'permuted', 'predicted', 'true'])
    parser.add_argument('--sizes', nargs='+', type=int, default=[0], help='Training reports, 0 for all')
    parser.add_argument('--seeds', nargs='+', type=int, default=[1])
    parser.add_argument('--samples', type=int, default=6)
    parser.add_argument('--fold', type=int)
    parser.add_argument('--jobs', type=int, default=2, help='Decoders trained at once; each needs about 0.5 GB')
    a = parser.parse_args()
    if a.step == 'prepare':
        return prepare()
    if a.step == 'one':
        return one(a.arms[0], a.fold, a.seeds[0], a.sizes[0], a.samples)
    if a.step == 'run':
        todo = [(arm, size, seed, fold) for arm in a.arms for size in a.sizes for seed in a.seeds for fold in range(FOLDS)
                if not os.path.exists(os.path.join(OUT, f'run_{arm}_{size}_{seed}_{fold}.npz'))]
        running = []
        while todo or running:
            running = [p for p in running if p.poll() is None or p.returncode and sys.exit('A pilot run failed')]
            while todo and len(running) < a.jobs:
                arm, size, seed, fold = todo.pop(0)
                running.append(subprocess.Popen([sys.executable, __file__, 'one', '--arms', arm, '--sizes', str(size), '--seeds',
                                                 str(seed), '--fold', str(fold), '--samples', str(a.samples)]))
            if running:
                running[0].wait()
    summary(a.arms, a.sizes, a.seeds)


if __name__ == '__main__':
    main()
