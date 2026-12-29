# First real result: condition scores on open X-rays

Run on 2026-12-28 on a laptop processor with `python openi/prepare.py` and `python openi/run_classifier.py`.
Data: Indiana University (Open-i), front views with findings. Labels come from the human MeSH coding,
mapped to the 14 conditions in `prepare.py`. Patients are in one split only.

**This is not a CheXpert result and must not be compared with the README's 0.82 as if it were.** It
measures the score layer on the frozen SigLIP encoder (`predict_class()`). The written reports were not measured.

| Images | train | valid | test |
|---|---|---|---|
| all | 2309 | 330 | 668 |

Average test AUC over the 8 conditions with at least 10 positive test images. The interval is a 95 % bootstrap over patients.

| Score layer | Validation AUC | Test AUC | 95 % interval |
|---|---|---|---|
| Never trained, as in the old web app (mean of 20) | - | 0.485 | range 0.428 to 0.561 |
| Trained on shuffled labels (control) | - | 0.517 | - |
| Project settings: rate 2e-4, 5 epochs, 64 images per update | 0.589 | 0.656 | 0.613 to 0.693 |
| Tuned: rate 0.003, weight decay 0.1, best of 40 epochs: 29 | 0.730 | 0.745 | 0.712 to 0.779 |

Over all 14 conditions the tuned layer has 0.703, but six of them have at most 6 positive test images.
The setting was chosen among 9 on the validation split, whose average uses the conditions with at least 5 positives there. The test split was scored once per layer.

| Condition | Test AUC, project settings | Test AUC, tuned | Positive test images | In the average |
|---|---|---|---|---|
| Enlarged Cardiomediastinum | 0.490 | 0.201 | 1 | no |
| Cardiomegaly | 0.727 | 0.824 | 46 | yes |
| Lung Opacity | 0.691 | 0.804 | 84 | yes |
| Lung Lesion | 0.446 | 0.507 | 16 | yes |
| Edema | 0.718 | 0.763 | 6 | no |
| Consolidation | 0.714 | 0.701 | 5 | no |
| Pneumonia | 0.255 | 0.664 | 4 | no |
| Atelectasis | 0.665 | 0.712 | 51 | yes |
| Pneumothorax | 0.636 | 0.679 | 4 | no |
| Pleural Effusion | 0.632 | 0.880 | 20 | yes |
| Pleural Other | 0.560 | 0.869 | 4 | no |
| Fracture | 0.659 | 0.690 | 17 | yes |
| Support Devices | 0.713 | 0.760 | 23 | yes |
| No Finding | 0.717 | 0.786 | 257 | yes |

| Epoch | Project settings: loss | validation AUC | Tuned: loss | validation AUC |
|---|---|---|---|---|
| 1 | 1.414 | 0.513 | 2.083 | 0.683 |
| 2 | 1.358 | 0.550 | 1.624 | 0.690 |
| 3 | 1.326 | 0.573 | 1.356 | 0.704 |
| 4 | 1.310 | 0.587 | 1.341 | 0.708 |
| 5 | 1.303 | 0.589 | 1.095 | 0.708 |
| 10 | | | 0.992 | 0.718 |
| 15 | | | 0.857 | 0.724 |
| 20 | | | 0.780 | 0.727 |
| 25 | | | 0.739 | 0.726 |
| 29 | | | 0.721 | 0.730 |
| 30 | | | 0.701 | 0.728 |
| 35 | | | 0.677 | 0.726 |
| 40 | | | 0.660 | 0.727 |

## What it says

- The fixed scoring path learns: it beats never-trained layers and the shuffled-label control.
- The old learning rate and epochs left the score layer undertrained on this data set. `train.py` now gives it
  its own rate, 0.003 with weight decay 0.1. With 5 epochs and 32 images per update, as in the notebook, the
  validation AUC over three seeds is 0.694 to 0.701, against 0.588 to 0.646 with the old rate of 2e-4. This
  was measured on the score layer alone, not in a run of the full model.
- Lung Lesion is close to chance. The encoder is a general one and was not adapted to X-rays.

The full model with BioGPT-Large needs a GPU: `openi/train_full_model_colab.ipynb`. Its short trial has
passed on Colab, the full training has not been run.

# The two old training runs, checked on 2026-12-28

Read from the project's own bucket. The score layer (`classifier`) of each run was compared between
checkpoints and scored on the frontal CheXpert images there, which have radiologist labels.

**The score layer was never trained in either run.** Its weights are bit-identical in an early and the last
checkpoint, still lie inside the range of the random start (at most 0.0361), and the saved optimizer
state has no entry for it. Its AUC is that of guessing.

| Run | Language model | Updates | Checkpoints compared | Largest change of the score layer |
|---|---|---|---|---|
| `results_20251201_010201` | GPT-2 | 3375 (9 epochs) | 100 and 3375 | 0 |
| `results_20251208_104705` | BioGPT-Large | 295 (5 epochs) | 236 and 295 | 0 |

| Score layer | CheXpert validation, 201 images | CheXpert test, 127 images |
|---|---|---|
| Old run of December 1 | 0.494 (0.464 to 0.525) | 0.503 (0.465 to 0.542) |
| Old run of December 8 | 0.448 (0.417 to 0.481) | 0.464 (0.420 to 0.509) |
| New layer, trained on Open-i only | 0.723 (0.693 to 0.751) | 0.728 (0.693 to 0.760) |

Average AUC over the conditions with at least 10 positive and 10 negative images (9 and 8 of 14), with a 95 %
bootstrap interval over patients. The old layers got the pixels as in their training (0 to 1), the new one the
SigLIP processor's. The test split here is the part found in the bucket, not the full official test set,
so these figures are not comparable with published CheXpert results.

Logged training loss (mostly the text loss): run 1 went from 4.25 (step 10) to 0.83 (step 3370), run 2 from 29.31 (step 50)
to 3.00 (step 250). Neither log holds an AUC, so nothing supports the 0.82.
