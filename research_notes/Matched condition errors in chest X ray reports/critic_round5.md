# Critic, round 5: A (pooled trust) against B (trust predictable before training)

Date: 2026-12-29. Independent review. Read first: PLAN.md and the five named notes. No file starting with `critic_` was opened or searched, nor git history, nor openi_data.

Reading depth: **passages** = PDF text extracted and the matching passages read, not the whole paper. **From notes** = not reopened by me.

## Scores (PLAN.md anchors)

| Criterion | A | B | Reason |
|---|---|---|---|
| Novelty | 6 | 5 | A: the pooling law and its appearance in GPT-2 are published; noisy conditions, competing image evidence and held-out prediction are not. B: Bayes' rule in a new setting, and its under-following direction is already reported. |
| Testability | 7 | 6 | A: named rivals, held-out error, a clear refuting result; but the count is the wrong variable and n0 depends on the recipe. B: gives numbers in advance, but its refutation clause leaves them out. |
| Feasibility | 6 | 7 | Same data and sizes. A needs more runs (error rate crossed with count, separate fitting and test runs). No run time has been measured. |
| Value | 5 | 5 | A: matters only for rare findings or small data, and offers no remedy. B: the oracle-gap split would be useful, but the stated test does not measure it. |
| Publishability | 6 | 5 | A: the comparison with rivals is a result either way. B: a positive result looks expected; a negative one looks like undertraining. |
| **Total** | **30** | **28** | |

Neither reaches novelty 7. The margin is small: 2 points, from one reviewer.

## Papers most likely to kill each

### A: Kapatsinski, Transformers perform adaptive partial pooling
https://arxiv.org/abs/2602.03980 (passages, plus abstract page)
- Equation 1 (Gelman and Hill) weights a context's own estimate by its frequency and the shared estimate by how little contexts differ. A's law is this with n0 = within-context variance / between-context variance (rearrangement is mine).
- GPT-2 with new context tokens, each shifting the log-odds of the next word by a random amount, with Zipfian counts. More pooling in rare contexts. That is A's mechanism in A's decoder family.
- Pooling falls with training; the frequency interaction loses significance by epoch 40. The author says one cannot know "where this sweet spot is a priori for a given model and corpus". The paper also says a larger corpus from the same grammar equals more epochs. This threatens "c and n0 carried unchanged" across 300 to 49,600 pairs.
- Footnote 2: on the log-odds scale the interactions do not diminish, but only if observed probabilities of 0 and 1 are included. A is on that scale and will meet such cells at 300 pairs.
- Left open: conditions with error rates, competing image evidence, fitted n0 tested on held-out contexts.

### B: DCP-PD (chest CT reports)
https://arxiv.org/abs/2604.10437 (passages, section "Training-signal ablation: shortcut vs. cue neglect")
- Training on predicted cues gives F1 0.438 against 0.440 for the base model; training on true cues and testing with the same classifier's cues gives 0.538; the classifier alone 0.544. The authors say noisy predicted cues "lead to cue neglect" and the generator "tends to under-utilize them".
- So under-following, and a loss that belongs to the decoder and its training signal, are already reported in a report generator.
- It happens on the full CT-RATE set, not on a small one. SelfCue counts 3,000 + 21,128 training volumes there. That sits badly with "a small-data effect that reaches slope 0.8 to 1.2 with data". Caveat: CT, a large pretrained model, one pooled F1, no per-finding log-odds.

### B: Guo et al., How Much Do You Trust A Dog?
https://arxiv.org/pdf/2610.32055 (passages)
- Uses log(3r/(1-r)) as the Bayesian benchmark for a hint: the same likelihood-ratio idea as B.
- Section 3.2: a small transformer trained on a teacher that conditions on a source's noisy report "closely matches the teacher's distributions" at the end of Phase 1, for a strong source (shift 1) and an uninformative one (shift 0). So per-source trust learned from training at its proper value is already shown in a toy. The authors use it as set-up, not as a finding, and do not vary data size there.

### B: SelfCue
https://arxiv.org/pdf/2609.31788 (passages, Table 4)
- The conditioned model mentions listed-and-absent findings at 0.610 against listed-and-present at 0.697, averaged over 18 abnormalities. Wrong conditions are copied nearly as often as right ones, against B's "under-follow rather than over-follow". Observational and CT.

### Checked, lower threat
- Aoyama et al. (passages), https://arxiv.org/pdf/2511.16893: copying heads depend on frequency and reliability, more than twice as strongly on reliability. Near A's crossed design, but no pooling between sources inside one model.
- Whom to Trust About the Unseen (abstract and keywords), https://arxiv.org/abs/2611.08855: prompted trust in testimony. No threat.
- CID at RRG24 (abstract page only), https://aclanthology.org/2024.bionlp-1.49: decoding started from predicted labels. Setting only.
- Feder and Urbanke, https://arxiv.org/pdf/2610.18725: downloaded, passages not re-read; I rely on round4_search.md.

My searches (following of predicted labels, per-source reliability learned in weights, shrinkage of trust in rare sources, noisy control codes, concept frequency and interventions, reliance on tools) found no paper stating A's or B's full claim. One query each, so weak evidence of absence.

## Attack on the logic (my reasoning)

### A
1. **n_k is the wrong count.** The precision of a log odds ratio is set by its smallest cell, not by listed cases. Example, 300 pairs, sensitivity 0.7, false-positive rate 0.1:
   - 2% prevalence: cells about 4.2, 1.8, 29.4, 264.6. n_k is about 34, but 1/(sum of 1/cell) is about 1.2.
   - 30% prevalence: cells about 63, 27, 21, 189. n_k is about 84, effective count about 9.5.
   - n_k differs 2.5 times, the effective count about 8 times. One n0 on n_k should fail even if pooling is real, so a failure would not refute pooling.
2. **Count and error rate are tied.** n_k = N x (prevalence x sensitivity + (1 - prevalence) x false-positive rate). Raising the false-positive rate raises n_k. A clean crossing must change prevalence or hide the list in some reports, and each changes something else.
3. **n0 is a property of the recipe.** Steps, learning rate, weight decay and early stopping move it. If errors are redrawn each epoch, the number of distinct error draws grows too.
4. **The sign prediction is weak alone.** Any compression of gain towards its mean (weight decay, saturation, a noisy gain estimate) gives "unreliable over-copied, reliable under-copied". Only the interaction with count is evidence for A.
5. **Few points.** 14 findings per run, and findings within a run share c. Seeds do not add findings. The interval must resample findings and assignments, not only seeds.
6. **May not matter in practice.** With 49,600 pairs most findings may be far past n0, so w is near 1. At 300 pairs nobody deploys the model.
7. **"Matched noise does not prevent it" is not a separate finding.** Matched noise sets the deserved value; it was never expected to remove small-sample shrinkage.

### B
1. **Slope above 0 is close to guaranteed.** A decoder trained to log loss on informative conditions must learn some of their reliability. "Rises with data" is what learning means. Those are the only two refuting results, so B can hardly fail.
2. **The risky numbers are not in the refutation clause.** Slope 0.8 to 1.2 at 49,600 and below 0.5 at 3,000 or less could both miss and B would still stand.
3. **Slope below 1 does not mean under-following.** gain = a + b x deserved with b below 1 and a above 0 over-follows every finding with deserved below a/(1-b). B never predicts the intercept, so its headline consequence does not follow. A is the repaired version of this point.
4. **"Before training" fails where it matters.** At small data the gain is "a smaller share" of deserved, and B gives no rule for that share.
5. **The oracle-gap claim is not tested.** Forcing findings on and off measures gain. It does not split a report-quality loss between classifier and decoder.
6. **Permuting error rates also permutes listed counts** (see A2), so the control is not clean.

### Both
- At 300 pairs the image-only probability of a rare finding is near 0 and the log-odds are unstable. State the estimator and smoothing in advance.
- Injected errors are independent of the image given the truth; real classifier errors are not. The deserved value may not transfer to deployment.
- Barzegar et al. (DOI 10.1016/j.bspc.2026.110173), chest X-ray with prompt noise, is still unread according to the notes. No novelty claim is safe until it is read.

## The one change that would most raise A

Turn the law into a correction chosen before training. Using c and n0 from earlier runs, set how many listed cases (or which injected error rates) each rare finding needs to reach its deserved trust. Then test on held-out findings against (i) matched noise and (ii) plain oversampling of rare findings by the same amount, with copying of wrong listed findings as the main outcome. This moves A from "GPT-2 pools, again" to a training rule that matched noise and a count-only view do not give, and it is useful if it works. It needs the count fixed first (logic point A1): use the effective count, with n_k as a rival.

## Limits
- 18 tool calls after the local reading, counting this file and one correction to it. 9 were web searches.
- PDFs were read by keyword and passage from extracted text. Check numbers against the PDFs before citing.
- No forward citation search beyond one web query on Kapatsinski.
- Feasibility scores rest on judgement; no training time was available to me.
