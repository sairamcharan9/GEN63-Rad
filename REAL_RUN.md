# Real training and evaluation

The two earlier runs never trained the score layer. The only real CheXpert AUC of a trained layer so far is
0.728 on 127 test images, from a layer trained on open X-rays (`openi/RESULTS.md`). **The full model has
not been trained on CheXpert with the corrected code.** These steps do that. The training and test commands
are the ones the automated tests run with a tiny model. The Colab and download steps have not been run.

## 0. Do not use the old checkpoints for condition scores

Both old runs are in the bucket `chexpert-data-tonal-griffin-475400-e9`: `results_20251201_010201` (GPT-2)
and `results_20251208_104705` (BioGPT-Large). Their score layer still holds its random start values:
it is identical in an early and the last checkpoint, and the optimizer never updated it.

| Old run | AUC on 127 CheXpert test images |
|---|---|
| December 1, 2025 | 0.503 |
| December 8, 2025 | 0.464 |

That is guessing, so train again. The label file was most likely missing: the old code then only printed
a warning and skipped the scores. `train.py` now stops instead. Details are in `openi/RESULTS.md`.

The web app cannot show scores from the December 1 run. `web_app/main.py` lines 28 and 32 combine that GPT-2 run
with BioGPT-Large, and `from_checkpoint()` loads strictly. A tiny GPT-2 checkpoint loaded this way was refused
(`/load-model` 500, then `/predict` 503). The real checkpoints were not tried. After training, the app loads `final_model`.

The bucket also has the report table `df_chexpert_plus_240401.csv` and a 33 GB zip of X-rays
(`chunk4_filtered.zip`, not opened). `report_fixed.json` was not found there; get it in step 1.

## 1. Get the data

Both datasets are free for research, need a personal application and may not be passed on.
Keep every copy private.

| Dataset | Used for | Where |
|---|---|---|
| CheXpert Plus | training and validation | <https://stanford.redivis.com/datasets/5yyj-1a9f6ap0x> |
| CheXlocalize (CheXpert test images and labels) | one final test | <https://stanford.redivis.com/datasets/efx9-5nspnbb4b> |

From CheXpert Plus you need `df_chexpert_plus_240401.csv`, `report_fixed.json` (84 MB) and only the
X-rays that are used. Do not download the PNG zip files: they are listed at 156 GB each.

## 2. Set up Google Colab

New notebook, then Runtime > Change runtime type > T4 GPU. A free session ends after 12 hours at
most, sooner when idle, and its files are then deleted.

```python
from google.colab import drive
drive.mount('/content/drive')
!git clone -b claude/why-the-radiology-model-failed-gu57 https://github.com/sairamcharan9/GEN63-Rad.git
%cd GEN63-Rad
# The versions the tests passed with
!pip install -q -r requirements.txt radgraph==0.1.18 redivis
!python -m pytest tests -q
```

Put the CSV in the project folder as `df_chexpert_plus_240401.csv` and the label file at
`chexbert_labels/report_fixed.json`. Then fetch the X-rays. This picks the same rows as `train.py --limit 7500`:

```python
import os
from concurrent.futures import ThreadPoolExecutor
import pandas as pd, redivis

df = pd.read_csv("df_chexpert_plus_240401.csv").dropna(subset=["section_findings"])
df = df[df.frontal_lateral == "Frontal"]
need = pd.concat([df[df.split == "train"].head(7500), df[df.split == "valid"]]).path_to_image

# Check this name against "API information" on the dataset page.
data = redivis.organization("AIMI").dataset("chexpert_plus:5yyj")
tables = {"train": data.table("PNG_train"), "valid": data.table("PNG_valid")}

def fetch(path):
    split, name = path.replace(".jpg", ".png").split("/", 1)
    target = f"PNG_filtered/{split}/{name}"
    if not os.path.exists(target):
        os.makedirs(os.path.dirname(target), exist_ok=True)
        tables[split].file(name).download(target)

fetch(need.iloc[0])  # signs you in, and fails early if a name is wrong
with ThreadPoolExecutor(16) as pool:
    list(pool.map(fetch, need))
print(len(need), "images")
```

## 3. Train

Try 50 images first. It prints `train_samples_per_second`; the real run needs about
7500 x epochs / that number / 3600 hours, plus validation. If that is close to 12, use fewer epochs or a paid
runtime, because an interrupted run cannot be resumed. The loop copies the best epoch to Drive every 5 minutes, so
a lost session does not lose everything.

```bash
!python src/train.py --image_root PNG_filtered --limit 50 --epochs 1 --batch_size 2 --output_dir results_smoke

%%bash
set -o pipefail
rm -rf final_model   # it holds the 50-image model
OUT=/content/drive/MyDrive/gen63/run1 && mkdir -p "$OUT"
( while sleep 300; do cp -r results/best_model results/val_metrics.jsonl "$OUT/"; done ) 2>/dev/null &
COPY=$!
python src/train.py --image_root PNG_filtered --limit 7500 --epochs 5 --batch_size 8 --output_dir results 2>&1 | tee train_log.txt \
  && cp -r final_model results/val_metrics.jsonl train_log.txt "$OUT/" || echo "TRAINING FAILED, see train_log.txt"
kill $COPY
```

`%%bash` has to be the first line of its own cell. If the GPU runs out of memory, use `--batch_size 4`.

`results/val_metrics.jsonl` has one line per epoch: macro AUC, and for each label the AUC and the
number of positive, negative and unsure images. Read the counts with the AUC: the validation split has
only 234 images before the filter for findings, so labels with few positives give an unreliable AUC,
and labels with one class give none.

## 4. Improve, one setting at a time

Keep a change only if the validation macro AUC rises over the same labels. Move `final_model` and
`results` away between runs, because each run overwrites them.

```bash
python src/train.py --image_root PNG_filtered --limit 7500 --epochs 5 --batch_size 8 --learning_rate 1e-4
python src/train.py --image_root PNG_filtered --limit 7500 --epochs 10 --batch_size 8
python src/train.py --image_root PNG_filtered --limit 20000 --epochs 5 --batch_size 8   # fetch more images first
```

## 5. Final measurement, once

Put the CheXlocalize files at `chexlocalize/chexlocalize/CheXpert/` (`test_labels.csv` and `test/`). Then,
only for the model you have chosen:

```bash
python inference_test.py
```

It writes `test_metrics.json`. That macro AUC, with its image count and the number of labels it covers,
is the figure for the README and the resume.

## Figures to correct in the documents

No log supports these. The poster itself calls them projected (line 215). Replace them with the real
figures, or mark them as projected.

| File | Lines | Figures |
|---|---|---|
| `documentation/AI_GEN_63_PHASE_3.tex` | 173, 174 | AUC 0.82, F1 0.71 |
| | 179 | "An AUC of 0.82 demonstrates..." |
| | 121, 137, 140, 152-155, 160 | BLEU, ROUGE-L and METEOR, and the claims built on them |
| `documentation/AI_GEN_63_PHASE_3_Poster.tex` | 209, 210 | AUC 0.82, F1 0.71 |
| | 236, 278 | AUC 0.82 and BLEU-4 0.23, here without the word "projected" |
| | 194-197 | BLEU, ROUGE-L and METEOR |
| `documentation/CONTRIBUTIONS.tex` | 63 | AUC 0.82, BLEU-4 0.23, ROUGE-L 0.35 |
| `documentation/POSTER_GUIDE.md` | 223-226, 232, 233, 263, 283 | the same figures |
