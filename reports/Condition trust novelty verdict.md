# Does the literature report give GEN63-Rad a novel hypothesis?

29 December 2026. Loop log: `HYPOTHESIS_LOG.md`. Rubric and rules: `PLAN.md`. Notes on every paper: `research_notes/`.

## Verdict

**Not novel enough for a full-length paper on its own.** The best version after six rounds scores 30 of 50 with novelty 6 of 10.
The rule fixed before the first round asks for novelty 7. It is an incremental, testable idea that could carry a short or workshop
paper if a cheap first check succeeds.

- **The hypothesis you started with is largely taken.** [SelfCue](https://arxiv.org/abs/2609.31788) (25 September 2026) already trains
  a report decoder on errors at the classifier's own rate per condition, in chest CT. It scored 25, novelty 4.
- **The gap your report names is narrower than it says.** The report does not mention SelfCue, which measures how often reports
  follow wrong predicted conditions, with and without the condition.
- **One paper could lower the verdict further.** Barzegar et al. ([doi](https://doi.org/10.1016/j.bspc.2026.110173)) work on chest
  X-rays with pathology prompts. No legal open copy was found, so how they use label noise is unverified. Read it first.

"Not found" means about 50 web searches found nothing. It does not prove that nothing exists.

## The best surviving hypothesis

> A report decoder's trust in each listed finding is a mix of one trust level shared by all findings and the level that finding's own
> errors deserve: gain = c + w(n) (deserved - c), with w(n) = n / (n + n0). Rare findings therefore borrow trust from common ones, and
> matching the error rate per finding in training does not prevent it.

*Gain*: log-odds that listing the finding, on the same image, adds to writing it. *Deserved*: log[sens (1-FPR) / (FPR (1-sens))] of the
errors in the training conditions. *n*: how often the decoder saw the finding listed. Two critics showed that the smallest cell of the
finding's error table is the better count. The plan below uses it, with the plain count as a rival. This change was not scored again.

## Closest prior work

| Paper | What it already has | What is left |
|---|---|---|
| [SelfCue](https://arxiv.org/abs/2609.31788), chest CT, Sep 2026 | Matched errors per condition; writing with and without the condition | Uniform or permuted rates, trust per finding against a benchmark, chest X-ray, small data |
| [Transformers perform adaptive partial pooling](https://arxiv.org/abs/2602.03980), Feb 2026 | The same pooling estimate, in a fine-tuned GPT-2 | Noisy side conditions, image evidence, prediction of held-out findings |
| [How Much Do You Trust A Dog?](https://arxiv.org/abs/2610.32055), Oct 2026 | A log-odds benchmark for trust in hints | Reliability learned from training errors |
| [Evidence Integration in LLMs](https://arxiv.org/abs/2609.04290), Sep 2026 | Errors like the model's own are adopted more than random ones | A trained report decoder |
| [DCP-PD](https://arxiv.org/abs/2604.10437), chest CT, Apr 2026 | Names "cue neglect" in report generation | Why, and for which findings |
| [Implicit meta-learning](https://arxiv.org/abs/2310.15047), 2023 | Models learn in training which source is reliable | A law per finding |
| [Diagnose Before Reporting](https://arxiv.org/abs/2612.21761), chest CT, Dec 2026 | Says random label errors are not classifier errors | The test of it |
| [Head CT, MICCAI 2026 satellite](https://papers.miccai.org/miccai-2026-sat/paper/HEADLINE_001.pdf) | Trains with randomly changed labels | Copying and a noise ablation |

## What the pilot showed

**Real Open-I X-rays and real classifier errors, but a toy decoder: a small GRU trained from scratch, not GEN63-Rad.** 3,307 images of 3,199
patients, five patient folds, one decoder per fold, findings read by keywords. Intervals are over patients and leave out training
variation. This is a check of whether a GPU run is worth it, not a result.

| Training conditions | Wrong ones written | Same, list withheld | Caused by the list (95 %) | Real minus random errors, caused (95 %) | Mean gain (deserved 1.63) | Slope of gain on deserved, five folds |
|---|---|---|---|---|---|---|
| `matched` | 12.3 % | 10.1 % | 2.1 points (1.5 to 2.7) | 1.2 points (0.5 to 1.8) | 0.19 | 0.08, positive in 5 of 5 |
| `permuted` | 13.9 % | 10.5 % | 3.4 points (2.7 to 4.0) | 1.5 points (0.7 to 2.1) | 0.15 | 0.12, positive in 5 of 5 |
| `predicted` | 11.1 % | 9.7 % | 1.5 points (1.0 to 2.1) | 1.4 points (0.9 to 2.0) | 0.12 | 0.06, positive in 2 of 5 |

A slope of 1 means trust follows each finding's reliability fully; 0 means one trust for all. The slopes are near 0, but so is all
trust, so they cannot tell pooling from ignoring the list. F1 on the seven findings was 0.02 to 0.04 in every arm.
Which training conditions are better cannot be read from one seed.

- **The toy decoder hardly uses its conditions.** That limits every line above. A real language model may behave differently.
- **Most "copied" errors were not caused by the condition.** Trained on `matched` conditions, the decoder wrote real wrong conditions in 12.3 % of samples, and in
  10.1 % with the list withheld.
- **No rare finding was over-trusted.** This does not support the pooling hypothesis. Fracture, the rarest of the seven tested, gained 0.09 where 1.31 was deserved.

Also measured: classifiers on SigLIP and on DINOv2 are equally good on Open-I (cross-fitted AUC 0.739 and 0.740 on the training split).

## The experiment that would test it

**First, for free:** read Barzegar et al. If they test trust or copying per finding, stop.

| Stage | Runs | Rough A100 time | Go on only if |
|---|---|---|---|
| 1. Gate on Open-I: `true` and `matched` conditions, one seed | 2 | 2 h | Mean gain at least 0.5 log-odds, 95 % interval above 0; correct X-rays beat swapped and blank ones in F1 |
| 2. Core on Open-I: `matched` and `permuted`, six seeds | 12 | 12 h | The law beats its rivals |
| 3. CheXpert Plus, 3,000 pairs: the same | 12 | 16 h | - |
| 4. Baselines on Open-I: `none`, `true`, `uniform`, `predicted`, six seeds | 24 | 24 h | - |

Hours come from the earlier estimate in your brief (about 1 h for Indiana, 22 h for 49,600 pairs, BioGPT-Large). They are not
measured and leave out writing the test reports. The full 49,600 pairs would need about 264 h for stage 3 and are not planned.

- **Split:** by patient. Open-I 2,309 / 330 / 668 images, as prepared. For CheXpert Plus, hold out 2,000 patients of its training
  split for testing, because its validation split has only 234 images. Use all 500 official test studies for the classifier's AUC.
- **Models:** GPT-2 first, BioGPT-Large second. Frozen SigLIP, conditions as text, 30 % of training images without a list.
- **Inputs at test:** predicted, withheld, true, injected and shuffled lists; each finding forced on and off; blank and swapped image.
- **Main measure:** squared error of the predicted gain on held-out findings and seeds. Fit c and n0 on seeds 1 to 3 and half of the
  findings, then keep them fixed. Rivals: constant gain, count only, plain listed count, shrink to zero, 1 - exp(-n/n0).
- **Second:** wrong conditions caused (written with minus without the list), recall of right ones, F1 per finding, GREEN and RadGraph F1.
  Label the texts with CheXbert; the keyword reader here is not validated.
- **Test:** exact two-sided sign-flip over six seeds, 95 % bootstrap over patients. With three seeds the smallest possible p is 0.25,
  so your planned three could never be significant.
- **It is refuted if** the law's held-out error is not lower than the best rival's with an interval that excludes 0, **or** rare
  findings with an unreliable classifier are not copied more than they deserve.

```bash
cd openi_data            # one run of stage 1; repeat with --conditions true, then with other seeds
python ../src/train.py --csv_path df_chexpert_plus_240401.csv --image_root . --model_id gpt2 --limit 0 --epochs 5 \
  --batch_size 8 --conditions matched --condition_file conditions_shared.json --seed 1 --output_dir run_matched_1
python ../src/measure_conditions.py --model final_model --model_id gpt2 --condition_file conditions_shared.json \
  --csv_path df_chexpert_plus_240401.csv --image_root . --split test --output measured_matched_1
```

`final_model` is overwritten by the next run, so move it away first.

## What is in the code now

| Your report's analysis | Where |
|---|---|
| Predicted conditions as decoder input; baseline without them is still the default | `--conditions none` (default), `true`, `uniform`, `matched`, `permuted`, `predicted` in `src/train.py`; `src/conditions.py` |
| Conditions used at inference, and after saving and loading | `write_report()` in `src/model.py`, web app, `inference_test.py` |
| Forced, shuffled and withheld conditions, control finding, blank and swapped image | `src/measure_conditions.py` |
| Copying, what the condition causes, overshoot, trust, F1, six-seed test | `src/condition_tests.py` |
| Check that every part is trained, and that the image reaches the decoder | `trainable_counts()`; `tests/test_conditions.py` |
| Real, cross-fitted classifier errors on Open-I | `openi/condition_errors.py` |

Smoke run of both paths, `python tests/smoke_conditions.py`. **Synthetic: random tiny models and noise images.**

```text
SYNTHETIC smoke run: random tiny models, noise images. Not a result.

== --conditions none
trained weights per part: {'classifier': 238, 'projector': 1600, 'cross_modal_attn': 4288, 'llm': 4096}
loss per batch: [3.875, 3.973, 3.903, 3.884]
decoder input: 'Describethefindings:Lungsareclear.' | scored: 'Describethefindings:Lungsareclear.'
decoder input: 'Describethefindings:Heartislarge.' | scored: 'Describethefindings:Heartislarge.'
a report (random words): ': wwwc c c x x x}}'
saved condition settings: False 

== --conditions matched
trained weights per part: {'classifier': 238, 'projector': 1600, 'cross_modal_attn': 4288, 'llm': 4096}
loss per batch: [3.893, 3.98, 3.9, 3.896]
decoder input: 'Conditions:LungOpacity,Fracture.Describethefindings:Lungsareclear.' | scored: 'Describethefindings:Lungsareclear.'
decoder input: 'Conditions:LungOpacity,LungLesion,Pneumothorax,Fracture,SupportDevices.Describethefindings:Heartislarge.' | scored: 'Describethefindings:Heartislarge.'
a report (random words): ': wwwc c c x x x}}'
saved condition settings: True 

== measure_conditions.py on the matched model
inputs written: 33 for 24 images; measures: mode, seed, labeler, rates_in_training, rates_now, images, patients, following, f1, trust, wrong_caused_95, slope
```

## Where the code differs from the brief, README and papers

- **RadGraph has no role.** Its annotations are loaded and passed along, but no layer or loss uses them. The old "RadGraph" count in
  `train.py` adds 1.0 per annotation; it is not an F1.
- **The decoder got no conditions before today.** Prediction and writing shared only the frozen encoder.
- **BioGPT's missing cross-attention does not apply.** Your report warns that stock BioGPT can ignore images. This code puts the image
  into the input and has its own attention layer. In the tests a swapped image changes the output; BioGPT-Large itself was not checked.
- **0.728 AUC** is the average over the 8 conditions with at least 10 positive images, on 127 CheXpert test images. The layer was trained on Open-I.
- **0.82 AUC, BLEU-4 0.23 and the related figures are projections.** `AI_GEN_63_PHASE_3.tex` and `CONTRIBUTIONS.tex` still state them unmarked.
- The papers describe a linear projection; the code has two layers. They set unsure labels to negative; the code now masks them.

## Citations the hypothesis rests on

Checked against the source. Your full report (13 chapters, 150 sources) was read in full. Its other sources were not re-checked.

| Claim | Result |
|---|---|
| [ORGan](https://aclanthology.org/2023.acl-long.451/): F1 0.385, 0.252 without plan, 0.383 without graph | Confirmed |
| [ProtoRRG](https://aclanthology.org/2026.findings-emnlp.1708/): true states add 0.31 F1 | Confirmed (0.490 to 0.803) |
| [LEAD](https://arxiv.org/abs/2602.04617): gated injection beats a text prompt | Confirmed; now titled "Consultative Decoding" |
| [Ultrasound study](https://doi.org/10.3389/fmed.2026.1965802): follows concepts, not reliably correctable | Confirmed |
| [R2GenGPT](https://arxiv.org/abs/2309.09812): F1 0.325, 0.358, 0.389 | Confirmed |
| [SICAR](https://aclanthology.org/2024.bionlp-1.55/): best F1-RadGraph 22.86 | Partly: best in one table; 24.62 after post-processing |
| [Base paper](https://doi.org/10.18372/1990-5548.88.20960): BLEU-4 0.312 against 0.347 | Confirmed; brain MRI, 5 test subjects |
| [CheXpert](https://stanfordmlgroup.github.io/competitions/chexpert/): 500 test studies | Confirmed |
| [JMIR review](https://www.jmir.org/2026/1/e104774): leans on lexical similarity | Partly: only the abstract could be read, and it does not say this |

## What was and was not run

- **Run:** the literature loop, all 45 automated tests (all passed), the synthetic smoke run, classifier errors on Open-I, the toy pilot. All on this laptop.
- **Not run:** any training of GPT-2 or BioGPT-Large with conditions. The laptop has no GPU, and no paid one was started. There are
  still no valid report-quality scores for GEN63-Rad.
- **Not possible to check:** the Barzegar paper and the JMIR full text.
- **Model and effort:** Claude Opus 5.6 did the coding and coordination. Its session reported effort "high". The searches and critics
  were helpers set to Opus and effort high. One helper on a small, fast model compared the documents with the code.
