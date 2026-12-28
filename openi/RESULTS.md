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
- The project's learning rate and epochs leave the score layer undertrained on this data set. In
  `train.py` it shares its rate with the language model, so it needs its own, higher rate.
- Lung Lesion is close to chance. The encoder is a general one and was not adapted to X-rays.

The full model with BioGPT-Large needs a GPU: `openi/train_full_model_colab.ipynb`. It has not been run on Colab.
It uses the project settings, so expect its condition scores to be undertrained as well.
