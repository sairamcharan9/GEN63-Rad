# Critic, round 6: A (pooled-trust law) against B (correction computed from the law)

Date: 2026-12-29. I wrote neither hypothesis. I read PLAN.md and the five named notes only. No other `critic_` file, git history or openi_data was opened.

Reading depth: pages were read through an automatic page reader, not cover to cover. "Known" means taken from the earlier notes and not reopened.

## Scores (PLAN.md anchors)

| Criterion | A | B | Reason |
|---|---|---|---|
| Novelty | 6 | 5 | A: the equation and the behaviour in GPT-2 are published; noisy side conditions and carry-over to new runs are not. B: every part has a precedent, including condition corruption set by class rarity. |
| Testability | 7 | 7 | A: fixed rivals and refuting results, but c and n0 depend on the training recipe. B: fixed thresholds, but its two targets are tied together. |
| Feasibility | 7 | 6 | A: one crossed design on available or requestable data. B: needs A's runs first, then four or more arms. |
| Value | 5 | 6 | A: explains, but changes little by itself. B: a usable recipe if it works. |
| Publishability | 5 | 5 | A: a null result is a short paper. B: a null result is a failed method. |
| **Total** | **30** | **29** | |

## Papers that hurt most

### A
1. **Kapatsinski, Transformers perform adaptive partial pooling**, https://arxiv.org/abs/2602.03980 (abstract, and text via https://www.alphaxiv.org/abs/2602.03980.md)
   - Gives the hierarchical-regression estimate that A uses, and shows the pattern in GPT-2, which is also A's decoder. Each context token has its own log-odds effect, and rare contexts pool more.
   - The interaction of frequency with pooling grows to about epoch 11 and is not significant by epoch 40.
   - Leaves open: no noisy condition, no competing image evidence, no held-out contexts, no constants carried to a new run.
2. **Krasheninnikov et al.**, https://arxiv.org/abs/2310.15047 (known; seen again in search). Source reliability is learned in the weights. No count law.
3. **Taken out of context**, https://arxiv.org/pdf/2309.00667 (search summary only, UNVERIFIED). Said to set source reliability at 50, 75, 90 and 100%.
4. **PEBS**, https://arxiv.org/abs/2606.27578 (abstract). Shrinks each rater's calibration to the population mean. Imposed after training, not found inside a model. Low threat.

### B
1. **Stochastic Conditional Diffusion Models (SCDM)**, https://arxiv.org/html/2402.16506v3 (first 100,000 of 153,626 characters). **Not in the earlier notes.**
   - Corrupts the condition of a conditional generator during training, with a separate schedule for each class, computed beforehand from class frequency and object size.
   - ADE20K mIoU, rare classes: 32.2 with the uniform schedule, 38.4 with the class-wise one. All classes: 43.0 and 49.4.
   - It takes "per-class condition corruption, set from label statistics before training, helps rare classes".
   - **It goes the other way:** rare classes are corrupted later and less, because the harm there is losing them.
   - Leaves open: masking instead of false listings, no classifier error table, no trust law, no copying measure. The class-wise part was tested on clean conditions only.
2. **Slice Tuner**, https://arxiv.org/abs/2003.04549 (known). Curves from small runs set the amount of data per group.
3. **DART**, https://arxiv.org/abs/1703.09327 (known). Injected training noise is solved for and rescaled, with a shrinkage motive.
4. **ICDA**, https://arxiv.org/abs/2304.13431 (known). Augmentation count from rarity and strength of the false link.
5. **SelfCue**, https://arxiv.org/pdf/2609.31788 (known). Matched per-finding rates; B's baseline.

### Background for both
- **Park et al., concept bottleneck models under noise**, https://arxiv.org/html/2505.16705v3 (first 100,000 of 168,322 characters). One uniform flip rate harms about 23% of concepts more than average, and the downstream weights move from informative to spurious concepts. No per-concept rates and no count law.

Nothing found states A's numerical law for noisy conditions, or B's full recipe. My searches were few, so this is weak evidence of absence.

## Attack on the logic (my reasoning, not cited results)

### A
- **The pilot points to a rival.** Under A, when deserved_k is above c, gain_k cannot be below c. Fracture has gain 0.09 and deserved 1.31, so c is at most about 0.09. That is close to the shrink-to-zero rival. (Point estimates from a toy decoder.)
- **The headline needs a condition that has not been seen.** Over-copying of a rare finding needs c above its deserved level. The pilot shows trust far below deserved everywhere. A decoder that hardly trusts anything cannot over-trust rare findings.
- **c and n0 are not constants.** They should move with steps, learning rate and data size. Carrying them from 300 to 49,600 pairs may fail for this reason alone, and that would not refute pooling. A must fix how steps scale before the test.
- **Wrong count.** A uses n_k, the listed count. The precision of a log odds ratio depends mainly on the smallest cell. B already uses the smallest cell, so A and B disagree on the law they share.
- **Shape.** n/(n+n0) and 1-exp(-n/n0) are close over most of the range. Beating the better of them on 14 findings is hard. The claim that matters is c above 0, not the curve.
- **Not trivial, but expected.** Shrinkage of poorly estimated effects is what a statistician would predict. The surprise would be a law that transfers.
- **What is sound:** the log diagnostic odds ratio is the right reference for on against off, if injected errors are independent of the image given the label.

### B
- **The two targets fight each other.** If trust is one log-odds shift, lowering it lowers copying of wrong and right listings together. Worked example with SelfCue's pooled rates (0.61 wrong, 0.70 right):
  - a 5-point fall in wrong copying needs a shift of about 0.05 / (0.61 x 0.39) = 0.21;
  - the same shift lowers right following by about 0.21 x (0.70 x 0.30) = 4.4 points, over the 2-point limit;
  - with wrong copying at 0.61, right following must be about 0.89 or higher for the limit to hold.
  - So B passes only where wrong and right cases already sit far apart, or if it improves use of the image, which its law does not describe.
- **It inherits A.** If A fails, B has no basis. If c is near zero, B's correction must raise trust in rare findings, which raises wrong copying: the opposite of its success measure.
- **Repeats are not new cases.** Re-drawing errors on the same few reports adds listings but few independent images. The effective count grows more slowly than the law assumes.
- **Little room to act.** True listings are capped by the number of reports with the finding. For the rarest findings the computed amount may be impossible.
- **Missing rival.** Moving the trust of each finding after training, or passing soft probabilities, is cheaper and needs no law.
- **Power.** On Open-I, wrong listings of rare findings in the test folds are probably few. I did not count them. A 5-point difference with a patient-level interval needs CheXpert Plus.
- **Clinical risk.** Omission of rare findings is the better documented failure (PARAC, known). Lower trust may make it worse.

## Verdict

- A: not novel enough to carry a full-length paper on its own. Incremental by the PLAN.md rule (novelty 6).
- B: not novel enough to carry a full-length paper on its own. Incremental (novelty 5).

## What would change my mind

- A: a real GPT-2 or BioGPT run in which c is clearly above zero, rare unreliable findings are copied more than deserved, and c and n0 carry over to a new data size with the step rule fixed beforehand.
- B: the same, plus a gain over the whole trade-off curve of wrong copying against right following, not at one point.

## Limits

- 18 search and page calls. Two PDFs could not be read by the page reader (PEBS full text and https://aclanthology.org/2026.bea-1.32.pdf); neither is relied on beyond the PEBS abstract.
- https://arxiv.org/html/2602.03980 returned 404. Equation 1 is garbled in the text copy, so check it in the PDF.
- https://arxiv.org/pdf/2609.15635 (ModaLens, report anchoring in chest X-ray models) was seen in search only: UNVERIFIED.
- Barzegar et al. (doi 10.1016/j.bspc.2026.110173) is still unread by anyone. It could lower the novelty of both.
- Feasibility scores are judgments from the number of runs. No GPU timing was checked.
- Table numbers came through an automatic reader. Check them against the papers before citing.
