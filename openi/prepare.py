"""Prepare the open Indiana University chest X-rays (Open-i) for this project's training code.

    python openi/prepare.py            # tables and images
    python openi/prepare.py --tables   # tables only

Licence CC BY-NC-ND 4.0: not for commercial use, and the images may not be passed on changed.
Everything goes to openi_data/, which git ignores. NIH's own archive links no longer return
the files (checked 2026-12-28), so a copy on Hugging Face is used.
"""
import argparse
import io
import os
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image

SOURCE = "https://huggingface.co/datasets/sasi2004/chest-xrays-indiana-university/resolve/main/"
ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "openi_data")
SIZE = 512  # shorter side of the stored images; the model itself uses 224 x 224

# Tags of the human coders ("Problems" column) that make a CheXpert condition positive ...
POSITIVE = {
    'Enlarged Cardiomediastinum': [],  # from the MeSH column, see label_row()
    'Cardiomegaly': ['cardiomegaly'],
    'Lung Opacity': ['opacity', 'airspace disease', 'infiltrate', 'consolidation'],
    'Lung Lesion': ['nodule', 'mass', 'cavitation'],
    'Edema': ['pulmonary edema'],
    'Consolidation': ['consolidation'],
    'Pneumonia': ['pneumonia'],
    'Atelectasis': ['pulmonary atelectasis'],
    'Pneumothorax': ['pneumothorax', 'hydropneumothorax', 'hemopneumothorax'],
    'Pleural Effusion': ['pleural effusion', 'hydropneumothorax', 'hemopneumothorax', 'hemothorax'],
    'Pleural Other': [],  # from the MeSH column
    'Fracture': ['fractures, bone'],
    'Support Devices': ['catheters, indwelling', 'implanted medical device', 'medical device', 'tube, inserted'],
    'No Finding': ['normal'],
}
# ... and tags that leave it open, so the label becomes unsure (-1).
UNSURE = {'Lung Opacity': ['density'], 'Edema': ['pulmonary congestion'],
          'Consolidation': ['airspace disease', 'infiltrate'], 'Pneumonia': ['airspace disease', 'infiltrate']}
NOT_CODED = {'no indexing', 'technical quality of image unsatisfactory'}


def label_row(problems, mesh):
    """The 14 labels of one report, or None if the coders did not code it."""
    tags = {t.strip().lower() for t in problems.split(';')}
    if tags & NOT_CODED:
        return None
    terms = [t.strip().lower() for t in mesh.split(';')]
    labels = {}
    for name, positive in POSITIVE.items():
        labels[name] = 1 if tags & set(positive) else -1 if tags & set(UNSURE.get(name, [])) else 0
    if any(t.startswith('mediastinum') and 'enlarged' in t for t in terms):
        labels['Enlarged Cardiomediastinum'] = 1
    if any(t.startswith('cardiac shadow') and 'enlarged' in t for t in terms):
        labels['Cardiomegaly'] = 1
    if any(t.startswith('thickening') and 'pleura' in t for t in terms):
        labels['Pleural Other'] = 1
    return labels


def split_patients(uids, seed=63):
    """70 % train, 10 % valid, 20 % test. Each uid is one examination of one patient."""
    uids = np.random.default_rng(seed).permutation(sorted(set(uids)))
    a, b = int(0.7 * len(uids)), int(0.8 * len(uids))
    return {**dict.fromkeys(uids[:a], 'train'), **dict.fromkeys(uids[a:b], 'valid'),
            **dict.fromkeys(uids[b:], 'test')}


def build_tables(reports, projections):
    """The CSV and the label table in the layout CheXpertPlusDataset reads."""
    df = projections[projections.projection == 'Frontal'].merge(reports, on='uid').dropna(subset=['findings'])
    split = split_patients(df.uid)
    table = pd.DataFrame({
        'path_to_image': 'images/' + df.filename,
        'section_findings': df.findings,
        'frontal_lateral': 'Frontal',
        'deid_patient_id': df.uid,
        'split': df.uid.map(split),
    }).reset_index(drop=True)
    rows = [label_row(p, m) for p, m in zip(df.Problems, df.MeSH)]
    labels = pd.DataFrame([{'path_to_image': path, **row}
                           for path, row in zip(table.path_to_image, rows) if row])
    return table, labels


def download(url):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except OSError:
            if attempt == 3:
                raise


def fetch_image(path):
    target = os.path.join(ROOT, path)
    if os.path.exists(target):
        return
    img = Image.open(io.BytesIO(download(SOURCE + 'images/images_normalized/' + os.path.basename(path)))).convert('L')
    img.thumbnail((10 ** 6, SIZE) if img.width > img.height else (SIZE, 10 ** 6), Image.BICUBIC)
    img.save(target + '.part', format='PNG')
    os.replace(target + '.part', target)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tables', action='store_true', help='write the tables only')
    args = parser.parse_args()
    for folder in ('images', 'chexbert_labels'):
        os.makedirs(os.path.join(ROOT, folder), exist_ok=True)
    reports, projections = (pd.read_csv(io.BytesIO(download(SOURCE + f)))
                            for f in ('indiana_reports.csv', 'indiana_projections.csv'))
    table, labels = build_tables(reports, projections)
    # The names train.py looks for when it is started inside openi_data/
    table.to_csv(os.path.join(ROOT, 'df_chexpert_plus_240401.csv'), index=False)
    labels.to_json(os.path.join(ROOT, 'chexbert_labels', 'report_fixed.json'), orient='records', lines=True)
    print(table.groupby('split').agg(images=('path_to_image', 'size'), patients=('deid_patient_id', 'nunique')))
    merged = table.merge(labels, on='path_to_image')
    print(f"{len(merged)} of {len(table)} images are coded. Positive images:")
    print((merged[list(POSITIVE)] == 1).groupby(merged.split).sum().T)
    if args.tables:
        return
    with ThreadPoolExecutor(16) as pool:
        for i, _ in enumerate(pool.map(fetch_image, table.path_to_image), 1):
            if i % 250 == 0:
                print(i, 'images', flush=True)
    print('done', len(table), 'images')


if __name__ == '__main__':
    sys.exit(main())
