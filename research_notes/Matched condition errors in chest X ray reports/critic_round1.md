# Critic, round 1: A (biased following measures) and B (matched condition errors)

Date: 2026-12-29. Independent review. No other critic file and no git history was opened. Anchors are those in PLAN.md.

## Scores

| Criterion | A | B |
|---|---|---|
| Novelty | 5 | 3 |
| Testability | 7 | 6 |
| Feasibility | 8 | 7 |
| Value | 6 | 5 |
| Publishability | 5 | 4 |
| **Total** | **31** | **25** |

## Main finding: SelfCue already publishes the withheld-condition numbers

SelfCue Table 4 (https://arxiv.org/pdf/2609.31788), mention rates averaged over 18 abnormalities. The columns are decoded for the same validation split:

| Cell | Base model | Conditioned model, plain prompt | Conditioned model, with condition |
|---|---|---|---|
| In condition, present | 0.505 | 0.364 | 0.697 |
| **In condition, absent** | 0.386 | **0.259** | **0.610** |
| Outside condition, present | 0.148 | 0.095 | 0.039 |
| Outside condition, absent | 0.055 | **0.030** | 0.009 |

- The conditioned model was trained with 30% plain prompts (earlier notes), so it is a condition-dropout decoder, as A requires.
- My calculation: 0.259 / 0.610 = 42%. This is above A's threshold of a quarter.
- Limit: this is a ratio of average rates. A asks for the share of repeated wrong conditions that are *also* written without the condition. That joint share is not in the table, and could be lower.
- Real false positives have a withheld rate of 0.259, against 0.030 for absent findings the probe did not list. Random flips land mostly on the second kind of cell. The cause A gives for (b) is therefore already visible.
- The paper does not draw A's conclusion. It reads 0.61 as "the probe's errors pass into the teacher's reports".
- **Correction to round1_search.md:** it says no same-image comparison with the condition removed was found in SelfCue. Table 4 is that comparison, at the level of rates.

## A: other prior work opened

- **VeriMap**, https://arxiv.org/pdf/2605.10850, section C.3 and Table C.2: verifiers accept their own wrong answers more than other models' wrong answers. Adjusted odds ratios 2.32 to 8.53, all six models. Section C.4 separates this from general self-preference. It points against A's "the gap disappears": acceptance may differ beyond the baseline.
- **How LLMs Detect and Correct Their Own Errors**, https://arxiv.org/pdf/2604.22271, appendix A.2.1/E.1 and Figure A4: false alarm rate 59% for own wrong answers, 31% hard foils, 11% easy foils, 2% unrelated foils; d' 1.78, 2.57, 3.07, 5.08. This confirms the lead marked UNVERIFIED in round1_search.md. Text only.
- **Reader study with wrong AI on chest X-rays**, https://pmc.ncbi.nlm.nih.gov/articles/PMC10235827/: false positives on the chosen cases 51.4% without AI, 80.5% to 86.0% with wrong AI. The human version of A(a). The AI errors were constructed, on 8 false-positive cases. Read through a page summary.
- **Clinical Contrastive Decoding**, https://arxiv.org/html/2509.23379v1, appendix E.2: real against random expert signals in chest X-ray reports. CheXbert F1 (14 classes) 10.57 baseline, 10.29 random, 16.02 real. Whole-report scores only; not matched on rate and no following rate. Read through a page summary.
- No opened paper compares following of real errors with random flips at the same per-condition rate. That part of (b) is still open.

## A: attack on the logic

1. **Nearly true by construction.** Classifier and decoder read the same features, so the decoder's own tendency is higher where the classifier says yes. Any two competent readers of one image would show this.
2. **The shared encoder is named but not tested.** There is no arm where the classifier uses another encoder. Plain image difficulty explains the same result.
3. **"The gap disappears" is a null result.** With few false positives, a wide interval looks like success. An equivalence margin is needed.
4. **The adjustment is a free choice.** Additive and log-odds adjustment can disagree, because real errors start nearer the ceiling.
5. **Undefined zones.** A withheld share of 10 to 25%, or a gap of 0 to 10 points with an interval above 0, neither confirms nor refutes.
6. **"Wrong" is decided by the report.** A finding that is visible but not written counts as a false positive. Real classifier errors contain more of these than random flips do. This confound produces the predicted gap by itself.
7. **Floor risk on Open-I.** A decoder trained on about 3,000 mostly normal reports may write few positive findings without a condition. Then (a) fails for lack of skill, not because the idea is wrong.
8. **Power.** With 50% following, a true 10-point gap needs about 390 false conditions per arm for 80% power, before clustering by image. A 20% test split (660 images), 14 findings and a 5% false-positive rate give about 460. The split and rate are my assumptions. Per-condition results are out of reach. Cross-validation over all images would help.

## B: attack

**Paper most likely to kill it: SelfCue.** It has the method (noise at each abnormality's own error rates), a frozen encoder and a correlation between wrong-condition copying and predictive value (given in the brief; not recomputed here). What remains is a uniform-noise arm, chest X-ray and small data.

Released file, read directly: https://raw.githubusercontent.com/renjie-liang/SelfCue-CT/main/results/analysis/cue_stratified_encprobe_t75.json

| Training conditions (30% dropout) | Wrong condition followed | Right condition followed |
|---|---|---|
| `orc` | 0.880 | 0.918 |
| `mix` | 0.592 | 0.689 |
| `probe` | 0.435 | 0.550 |

Averages over 18 findings. I read `orc` as true labels, `mix` as true plus matched noise, and `probe` as the probe's own predictions. The names come from the file; the reading is my inference.

1. **The 3-point recall limit looks unsafe.** From `orc` to `mix`, following of right conditions falls 23 points on average (0.929 to 0.786 when pooled). If B's limit is measured against truth-only training, this suggests failure. If it is measured against uniform noise, B must say so. This is not the same measure as recall with fully correct conditions, so it is a warning, not a refutation.
2. **The first claim is expected.** A decoder trained with log loss should trust each condition by its predictive value. Reaching the expected result is a check, not a finding.
3. **Realistic noise did not help there.** Training on cross-fitted real errors lowered F1max by 0.021 against injected noise (Table 3).
4. **Outside radiology the comparison is old, with mixed results** (Namysl et al., Cui et al., Sperber et al., in other_fields_prior_work.md; not reopened).
5. **Measurement.** Tracking is judged on at most 14 points, fewer after rare findings are dropped, with 3 seeds. Prevalence, error rate and predictive value move together.
6. **Missing rival.** Passing the classifier's probability is the obvious simpler method.

Barzegar et al. (https://doi.org/10.1016/j.bspc.2026.110173) is **UNVERIFIED**: one more search did not find it. It may be chest X-ray with prompt noise in training, and could lower B further.

## One change that would most raise A

Add a second classifier on a **different** frozen encoder, matched to the first on each condition's false-positive rate. Make the claim about the causal effect (written with the condition minus written without it), not the raw rate:

- real errors from the shared encoder, real errors from the other encoder, and random flips, on the same images and the same decoder;
- a predicted direction and size for shared against separate, with an equivalence margin fixed in advance.

This tests the mechanism in A's first sentence, which neither SelfCue nor VeriMap isolates. It needs only one more linear classifier and one feature extraction pass.

## Limits

- 17 calls that used the network and 2 local text extractions. No forward citation search on SelfCue.
- PDFs were read around keywords, not cover to cover. SelfCue sections 5.3.1 to 5.3.4 were read in full.
- Whether SelfCue releases per-report predictions was not established. If it does, A(a) could be computed there without training.
