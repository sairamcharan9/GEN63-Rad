# Critic, round 2: A (double counting) against B (biased following measures)

Date: 2026-12-29. Scored with the anchors in PLAN.md.

**Independence, one breach.** No `critic_` file was opened and git history was not read. A keyword search over the
repository did return single lines from `critic_round0.md` and `critic_round1.md`. No earlier scores were in them, but
some objections to B were (null result, power, "wrong is decided by the report") and an idea for a second encoder.
Points below that overlap with those lines are marked (seen).

## Scores

| Criterion | A | B |
|---|---|---|
| Novelty | 6 | 4 |
| Testability | 7 | 6 |
| Feasibility | 6 | 8 |
| Value | 6 | 5 |
| Publishability | 6 | 5 |
| **Total** | **31** | **28** |

## Papers that matter most

### Evidence Integration in Large Language Models (hits both, kills B(b) as a general finding)
- https://arxiv.org/pdf/2609.04290 (passages and Table 28 read)
- Abstract: "receiver-congruent errors depress performance more steeply than random errors of the same rate."
- Proposition 3.5, "correlated-error amplification": at equal error rate, wrong outputs that correlate with the
  receiver's own errors are adopted at least as often as random ones.
- Table 28, wrong candidate adopted, random matched control against the model's own most likely wrong answer:
  Llama-3.1-8B 0.467 / 0.943, Gemma-4-31B 0.066 / 0.654. Acceptance rises with the model's no-reference support.
- Section 3.6: for perfectly correlated sources a rational receiver discounts the second message entirely.
- Leaves open: text only, stock models not trained on injected errors, no image encoder, no per-condition rates.
  An own-answer premium remains after conditioning on support, which is a warning for B's "gap disappears".

### SelfCue (kills B(a) in chest CT, and gives data on A)
- https://arxiv.org/pdf/2609.31788 (Tables 3, 4, 7 and the implementation section read)
- Table 4, listed but absent: 0.610 with the condition, 0.259 with the plain prompt, same model and same cells.
  If the two were unrelated, about 26% of repeated errors would also be written when withheld; if fully nested, 42%.
  B's bar is 25%, so B(a) is close to answered. Averages over 18 findings, so this is a bound and not a count.
- Listed and present: 0.697. Table 7: precision of the condition 0.574.
- **My arithmetic, not a result of the paper:** writing rate given a listed finding is about
  0.574 x 0.697 + 0.426 x 0.610 = 0.66, so overshoot is about +9 points with a probe on the generator's own states.
  This agrees with the sign in A, but there is no separate-encoder arm. It is a ratio of macro averages.
- Table 3: training on 5-fold cross-fitted conditions lowers F1max by 0.021. A(iii) is therefore an existing arm with
  a new outcome measure. Its overshoot is not reported there.

### Double counting in LLM evidence fusion
- https://arxiv.org/pdf/2611.27138 (abstract, introduction, keyword lines)
- Exact Bayesian reference for reports sharing a source, at four dependence levels. States that double counting is
  "a long-standing failure mode of information fusion".
- Takes the mechanism and the Bayes reference from A's novelty. Leaves open: synthetic text worlds, no trained decoder,
  no image, no shared encoder.

### Clinical Contrastive Decoding (weak threat)
- https://arxiv.org/html/2509.23379v1 (read through page summaries)
- MAIRA-2 with a frozen Rad-DINO encoder and a separate DenseNet classifier, plus a random-signal arm (Table 10).
  Only report-level scores. CheXbert F1 over 14: baseline 10.57, random 10.29, real 16.02. No repeated-error count.

No paper was found that tests shared against separate encoder for a trained report decoder.

## Attack on A

1. **The built-in control fails under the stated recipe.** SelfCue trains on 30% plain, 35% true and 35% corrupted
   conditions. The plain cases are marked by the missing condition, but true and corrupted ones look the same. The decoder
   therefore learns the mixture's likelihood ratio, about TPR (1+t)/2 over FPR f/2, more than twice the classifier's.
   Example with SelfCue-like numbers (TPR 0.49, FPR 0.074, prevalence 0.19): the ratio is 6.6 for the classifier and
   about 20 for the mixture. For equal image-only probabilities, writing is about 82% against a true rate of 61%.
   Injected errors would then overshoot by about 20 points with no shared encoder at all. A must train only on fully
   corrupted conditions plus dropout, and test at the same rates.
2. **The shared-minus-separate gap is case mix by construction.** The decoder sees only features and a condition vector.
   For the same image and the same vector, its output cannot depend on which classifier sent it. The arms differ only in
   which images get a positive condition. Given a Bayesian decoder, (i) follows from (ii). The empirical question is
   whether the decoder is Bayesian and how large the gap is.
3. **"Separate" is not independent.** Both classifiers read the same image, so both double count. The gap measures the
   difference in overlap and may be a few points.
4. **Overfitting is a rival cause.** A decoder trained on 2,309 images can be miscalibrated without any condition.
   Overshoot must be reported beside the withheld-condition calibration.
5. **Autoregressive decoding.** The derivation concerns marginal probabilities. It holds for ancestral sampling at
   temperature 1 from a calibrated model. It fails for greedy or beam search, which push rates to 0 or 1, and these are
   what people deploy. A does say "sampled", so the prediction survives but its reach is smaller.
6. **One likelihood ratio per condition is an approximation.** The decoder sees 14 conditions whose true values go
   together. Independent flips let it use the other 13 as evidence, so the needed ratio depends on the whole vector.
7. **Slope test is loose.** "0.5 to 1.5" is the prediction, but only an interval including 0 refutes. A slope of 0.3
   is neither. Regression to the mean from noisy per-condition estimates also pulls the slope towards 0.
8. **Data size.** Open-I test split: 668 images (`openi/RESULTS.md`). Only seven abnormal conditions have at least 10
   positives, 257 positives in total. A slope over seven noisy points decides little, and a 5-point margin for the
   control needs roughly 400 or more independent positive conditions. CheXpert Plus is needed for (ii).
9. Matching a second encoder on each condition's TPR and FPR, not just AUC, is required and may be impossible for
   rare findings.

## Attack on B

1. (a) is nearly answered by SelfCue Table 4, see above.
2. (b) is the general result of 2609.04290 in a new setting.
3. **The adjustment is close to true by construction.** The decoder cannot tell a real false positive from a random one.
   Given the image features and the other conditions, the gap is exactly zero. If it remains after adjusting for the
   image-only rate, the adjustment was too coarse; the idea is not refuted.
4. "Disappears" is a null result. It needs an equivalence margin (seen).
5. Findings visible but unreported count as wrong, and real errors contain more of them (seen). This can produce the gap.
6. Shared encoder is in the claim but has no contrasting arm, so its role is not tested.
7. For it: cheap, one decoder, open data, and a clear correction that others could apply.

## Change that would raise A most

Make the test separate double counting from case mix, on the same decoder:

- Train on fully corrupted conditions plus dropout, with no true-label share, so that the injected arm must be calibrated.
- Add a fourth arm: random conditions drawn to match the shared classifier's image-only score distribution within each
  true-label class. It has the same case mix but no dependence on the image beyond that score.
- Make the main outcome calibration given the image-only probability: true rate against written rate within bins of that
  probability, for positive conditions. Double counting predicts that the true rate barely moves with a shared-encoder
  condition while the written rate moves by the full likelihood ratio. Case mix alone does not predict this.
- Refute if the slope interval excludes the band 0.5 to 1.5 or includes 0.

This would move A from "Bayes' rule implies it" to a measurement of how far trained decoders discount redundant evidence.

## Limits

- Papers were read by passage from extracted text. No forward citation search was done on SelfCue or 2609.04290.
- Hand calculations above use macro averages and equal image-only probabilities. They show direction, not size.
