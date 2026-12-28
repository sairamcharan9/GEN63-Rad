"""Train and measure the condition scores on the Open-i X-rays, on a CPU.

    python openi/run_classifier.py

RadiologyVLM.predict_class() is the frozen SigLIP encoder, the mean over its patches and one linear
layer. The language model takes no part, and the classification loss is the only loss that reaches
the layer. So the layer can be trained without BioGPT-Large, which does not fit on a laptop. This
does not measure the written reports.

The setting is chosen on the validation split. The test split is scored once, at the end.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(os.path.dirname(HERE), 'openi_data')
os.environ.setdefault('HF_HOME', os.path.join(ROOT, 'hf'))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'src'))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import SiglipVisionModel

from data import VISION_MODEL_ID, CheXpertPlusDataset, compute_pos_weight
from metrics import classification_report, print_report

MIN_POSITIVE = 10  # test AUC of rarer conditions is listed but left out of the headline average
SEED = 63


class NoText:
    """The scores need no text, so no tokenizer is loaded."""
    eos_token_id = pad_token_id = 0

    def __call__(self, text):
        return type('Encoding', (), {'input_ids': [0]})()


class Pixels(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        return self.data[i]['pixel_values']


def embed(split):
    """Mean SigLIP embedding of every image, as in predict_class(), and the labels."""
    data = CheXpertPlusDataset(os.path.join(ROOT, 'df_chexpert_plus_240401.csv'), ROOT, NoText(), max_length=8,
                               split=split, labels_path=os.path.join(ROOT, 'chexbert_labels', 'report_fixed.json'))
    cache = os.path.join(ROOT, f'embeddings_{split}.pt')
    paths = data.df.path_to_image.tolist()
    if os.path.exists(cache):
        saved = torch.load(cache, weights_only=True)
        if saved['paths'] == paths:
            return saved['x'], data
    encoder = SiglipVisionModel.from_pretrained(VISION_MODEL_ID).eval()
    out = []
    with torch.inference_mode():
        for i, pixels in enumerate(DataLoader(Pixels(data), batch_size=32)):
            out.append(encoder(pixel_values=pixels).last_hidden_state.mean(dim=1))
            if i % 10 == 0:
                print(split, i * 32, 'of', len(data), flush=True)
    x = torch.cat(out).clone()
    torch.save({'x': x, 'paths': paths}, cache)
    return x, data


def labels_of(data):
    return torch.tensor(data.df[data.label_cols].values.astype(float), dtype=torch.float)


def macro(report, names):
    return float(np.mean([report['per_label'][n]['auc'] for n in names]))


def train_layer(x, y, evaluate, lr, epochs, batch, weight_decay=0.0, seed=SEED):
    """The project's loss (masked, weighted, times 0.2), AdamW, linear decay and clipping at 1."""
    torch.manual_seed(seed)
    layer = torch.nn.Linear(x.shape[1], y.shape[1])
    pos_weight = compute_pos_weight(pd.DataFrame(y.numpy()))
    optimizer = torch.optim.AdamW(layer.parameters(), lr=lr, weight_decay=weight_decay)
    steps = epochs * -(-len(x) // batch)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: max(0.0, 1 - s / steps))
    history, best = [], None
    for epoch in range(1, epochs + 1):
        total = 0.0
        for rows in torch.randperm(len(x)).split(batch):
            known = ~torch.isnan(y[rows])
            loss = F.binary_cross_entropy_with_logits(layer(x[rows]), y[rows].nan_to_num(0), pos_weight=pos_weight,
                                                      reduction='none')
            loss = (loss * known).sum() / known.sum().clamp(min=1)
            optimizer.zero_grad()
            (0.2 * loss).backward()
            torch.nn.utils.clip_grad_norm_(layer.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            total += loss.item() * len(rows)
        auc = evaluate(layer)
        history.append({'epoch': epoch, 'train_loss': total / len(x), 'val_auc': auc})
        if best is None or auc > best[0]:
            best = (auc, epoch, {k: v.clone() for k, v in layer.state_dict().items()})
    layer.load_state_dict(best[2])
    return layer, {'val_auc': best[0], 'best_epoch': best[1], 'history': history}


def interval(y, s, patients, columns, rounds=1000):
    """95 % bootstrap interval of the average AUC, drawing whole patients."""
    from sklearn.metrics import roc_auc_score
    rng, values = np.random.default_rng(SEED), []
    groups = [np.flatnonzero(patients == p) for p in np.unique(patients)]
    for _ in range(rounds):
        rows = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        aucs = []
        for c in columns:
            ok = ~np.isnan(y[rows, c])
            if 0 < y[rows, c][ok].sum() < ok.sum():
                aucs.append(roc_auc_score(y[rows, c][ok], s[rows, c][ok]))
        values.append(np.mean(aucs))
    return [float(v) for v in np.percentile(values, [2.5, 97.5])]


def main():
    x, data = {}, {}
    for split in ('train', 'valid', 'test'):
        x[split], data[split] = embed(split)
    y = {split: labels_of(d) for split, d in data.items()}
    names = data['train'].label_cols

    def report(layer, split):
        with torch.no_grad():
            return classification_report(y[split].numpy(), torch.sigmoid(layer(x[split])).numpy(), names)

    # Conditions that count for the averages, fixed by their number of positive images alone
    counted = {s: [n for i, n in enumerate(names) if (y[s][:, i] == 1).sum() >= m]
               for s, m in (('valid', 5), ('test', MIN_POSITIVE))}

    def evaluate(layer):
        return macro(report(layer, 'valid'), counted['valid'])

    print('Project settings (learning rate 2e-4, 5 epochs, 64 images per update)')
    default, default_log = train_layer(x['train'], y['train'], evaluate, 2e-4, 5, 64)
    runs = []
    for lr in (1e-3, 3e-3, 1e-2):
        for weight_decay in (0.0, 0.1, 1.0):
            layer, log = train_layer(x['train'], y['train'], evaluate, lr, 40, 64, weight_decay)
            runs.append((log['val_auc'], {'lr': lr, 'weight_decay': weight_decay, 'epochs': 40}, layer, log))
            print(f"lr {lr:g} weight decay {weight_decay:g}: validation AUC {log['val_auc']:.4f} "
                  f"(epoch {log['best_epoch']})", flush=True)
    _, setting, tuned, tuned_log = max(runs, key=lambda r: r[0])

    # Controls: layers that were never trained (the old fault) and one trained on shuffled labels
    untrained = []
    for seed in range(20):
        torch.manual_seed(seed)
        untrained.append(macro(report(torch.nn.Linear(x['train'].shape[1], len(names)), 'test'), counted['test']))
    order = torch.randperm(len(y['train']), generator=torch.Generator().manual_seed(SEED))
    shuffled, _ = train_layer(x['train'], y['train'][order], evaluate, setting['lr'], 40, 64, setting['weight_decay'])

    result = {
        'data': 'Open-i Indiana University, frontal images with findings, labels from human MeSH coding',
        'images': {s: len(v) for s, v in x.items()},
        'positive': {s: dict(zip(names, (v == 1).sum(0).tolist())) for s, v in y.items()},
        'counted_for_average': counted,
        'untrained_layers_test_auc': {'mean': float(np.mean(untrained)), 'min': min(untrained), 'max': max(untrained)},
        'shuffled_labels_test_auc': macro(report(shuffled, 'test'), counted['test']),
        'tuning': [{**s, 'val_auc': v, 'best_epoch': g['best_epoch']} for v, s, _, g in runs],
    }
    columns = [names.index(n) for n in counted['test']]
    for key, layer, log in (('project_settings', default, default_log), ('tuned', tuned, tuned_log)):
        test = report(layer, 'test')
        with torch.no_grad():
            scores = torch.sigmoid(layer(x['test'])).numpy()
        result[key] = {**log, 'test_auc': macro(test, counted['test']),
                       'test_auc_95': interval(y['test'].numpy(), scores,
                                               data['test'].df.deid_patient_id.values, columns),
                       'test': test}
        print(f"\n== {key}: validation {log['val_auc']:.4f}, test {result[key]['test_auc']:.4f} "
              f"{result[key]['test_auc_95']} over {len(columns)} conditions")
        print_report(test)
    result['tuned']['setting'] = setting
    print('untrained', result['untrained_layers_test_auc'], 'shuffled', result['shuffled_labels_test_auc'])
    torch.save(tuned.state_dict(), os.path.join(ROOT, 'classifier.pt'))
    with open(os.path.join(ROOT, 'classifier_metrics.json'), 'w') as f:
        json.dump(result, f, indent=1)


if __name__ == '__main__':
    main()
