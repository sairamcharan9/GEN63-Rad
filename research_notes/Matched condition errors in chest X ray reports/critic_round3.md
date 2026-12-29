# Critic, round 3: A and B scored side by side

Date: 2026-12-29. I wrote neither hypothesis. No other critic file, git history or hypothesis log was opened.
Sheet: the anchors in PLAN.md.

Reading depth: **passages** (relevant text read, not the whole paper), **summary** (page read through an automatic
summary), **notes** (taken from the earlier search notes, not reopened).

## Scores

| Criterion | A | B | Reason |
|---|---|---|---|
| Novelty | 6 | 6 | No paper found with a same- against different-encoder condition in a report decoder. The mechanism is known elsewhere, and both share it. |
| Testability | 5 | 7 | A's zero point fails under its own training mix, and its outcome mixes in "would have written it anyway". B fixes both but has overlap and matching problems. |
| Feasibility | 7 | 6 | A can start on Open-I but is probably underpowered there. B needs CheXpert Plus, two training arms, six seeds and heavy sampling. No timing was available to me. |
| Value | 5 | 6 | Useful to builders of these models. The proposed fix already cost quality in SelfCue. B's measure could be reused. |
| Publishability | 4 | 6 | A is open to a one-paragraph rebuttal. B is a short paper now, more if the main objection below is met. |
| **Total** | **27** | **31** | |

## Papers most likely to kill each

### SelfCue (passages, PDF text): main threat to A
https://arxiv.org/pdf/2609.31788
- Same-encoder probe feeds a decoder trained on 30% plain, 35% true and 35% corrupted conditions.
- Table 4, mention rates of the conditioned model: listed and present 0.697, listed and absent 0.610. The same model
  with a plain prompt: 0.364 and 0.259.
- Table 7: precision of the condition is 0.574. Abnormalities per volume: 2.54 listed, 3.43 present.
- **My calculation, not a result of the paper:** writing rate among listed is about 0.574 x 0.697 + 0.426 x 0.610 = 0.66,
  against a true rate of 0.574. That is an overshoot of about 9 points. It is rough: these are macro averages, and I did
  not find the decoding temperature. So A's raw measure can nearly be read off a published table.
- The withheld-condition control that B needs is also in that table (the plain-prompt column), but not grouped by
  the image-only probability.
- Table 3: training the conditioned model on 5-fold cross-fitted conditions, instead of injected noise, changes F1@0.5
  by -0.026, F1max by -0.021 and GREEN by -0.017. This is the fix that both A and B propose.
- The paper already says injected noise is "independent of the volume", while cross-fitted errors "fall on the volumes
  the probe finds hard".

### Kawada and Kellis (passages, PDF text): main threat to B's novelty
https://arxiv.org/pdf/2609.04290
- Rational receiver in log-odds (Theorem 3.2: slope 1 on the no-evidence logit).
- Proposition 3.5: at equal error rate, errors correlated with the receiver are adopted at least as often as random ones.
- Gemma-4-31B accepts its own usual wrong answer at 0.654 and matched controls at 0.064.
- Leaves open: prompted text models. No image encoder and no decoder trained with conditions in the passages read.

### Others
- **Shao et al.** (summary), https://arxiv.org/abs/2611.27138: "double counting" measured against exact posteriors in
  LLM evidence fusion. Owns the term. Text reports with disclosed dependence.
- **DCP-PD** (summary), https://arxiv.org/html/2604.10437: the same decoder with its own classifier (DCP-1) and an
  external one (DCP-2). F1 0.530 and 0.603 in Table 1. Training on predicted cues gives F1 0.438 against 0.440 with no
  cue ("cue neglect"). Accuracy is not matched. That DCP-1 shares the encoder comes from the notes.
- **BASIL** (summary, first 100,000 characters), https://arxiv.org/html/2508.16846v4: distance from the model's own
  Bayesian posterior, plus a log-odds shift measure. Double counting is not discussed. Not a killer.
- **CheXTR, grounded set prediction** (summary, first part only), https://arxiv.org/html/2611.40339v1: chest X-ray.
  Training the writer on predicted findings as well raises CheXbert F1 and lowers GREEN, and "ties the writer to one
  predictor". Bears on the fix, not on the mechanism.
- **Coherent but Wrong** (abstract and introduction), https://arxiv.org/pdf/2612.29826: vision-language models adopt a
  false count far more from their own earlier turn than from a user. Related. No encoder contrast, no Bayes benchmark.
- **Human-AI double counting** (notes): Agarwal et al. and Amin et al. (https://arxiv.org/pdf/2602.14331) already state
  the mechanism for people. It must be credited.

## Strongest logical attacks

### A
1. **The zero point is wrong by arithmetic.** A trains "as SelfCue does". There, half of the conditioned examples carry
   clean labels, so a listed finding is more reliable in training than at test, even for injected errors.
   Example with SelfCue's averages (prevalence about 0.19, sensitivity 0.491, false-positive rate about 0.07) and an
   uninformative image: the calibrated writing rate for a listed finding is about 0.82 under the mixed training and about
   0.61 under corrupted-only training. The true rate is about 0.57. An informative image shrinks the gap. "Within 5
   points of zero" should therefore fail without any double counting.
2. **The outcome is confounded.** When the shared-encoder classifier lists a finding, the decoder's image tokens lean the
   same way. Part of the writing rate would be there with no condition at all.
3. **The refutation rule is loose.** The prediction is a slope of 0.5 to 1.5, but only a slope interval including 0
   refutes it. A slope of 0.2 would neither confirm nor refute.

### B
1. **The main contrast may say nothing about the generator.** The decoder sees a text list and cannot tell which
   classifier wrote it. At a fixed image-only probability, the log-odds gain in the text should then be about equal for
   both classifiers. The same-minus-different difference comes almost only from the truth term: how informative each
   classifier is once the decoder's own belief is known. That can be computed with no conditioned decoder. A second
   encoder adding information is expected, not a finding.
2. **The sign is expected too.** A decoder trained on independent errors learns a gain near log(sensitivity /
   false-positive rate), about 1.9 with the SelfCue averages above. If the classifier were an exact function of the
   decoder's belief, the truth gain in a narrow group would be 0 and the index would equal that constant.
3. **Overlap.** The better B's premise holds, the fewer groups contain both listed and unlisted cases. High groups are
   almost all listed and low groups almost none. The index is then estimated where the premise is weakest.
4. **Matching can create the effect.** Two classifiers rarely share both the false-positive and the miss rate. If the
   better one is degraded with random flips, independent error is added, and that lowers its index by construction.
   Matching must come from model choice or training size, never from flips.
5. **Weak decoder.** If the image-only decoder reads its encoder badly, the same-encoder condition is truly informative
   and the index moves towards 0. SelfCue reports AUROC 0.848 in hidden states and 0.739 in reports (notes).
6. **Noisy grouping.** The image-only probability comes from a finite number of sampled reports. Using the same samples
   for grouping and for the no-condition rate brings regression to the mean. Split the samples.
7. **"Truth" is a label taken from the reference report.** The index measures calibration to reporting, not to disease.
8. **Gaps in the refutation rule.** Missing the 0.25 band for injected errors, or failure of the cross-fitted fix, is
   not listed as refuting. The band needs an equivalence test. Six seeds give a smallest two-sided sign-flip p of
   2/64 = 0.031, so every seed must agree in sign.
9. **Errors across the 14 findings** are flipped independently in training but are probably correlated in a real
   classifier. That is a second mismatch, separate from dependence on the image.

## The change that would most raise B

Predict the index per finding **before** training the conditioned decoder: log(sensitivity / false-positive rate) overall,
minus the truth gain within the group, both from held-out classifier output and the image-only decoder. Then make the
paper about the text term: does the trained decoder's gain match the constant it should have learned, and is it the same
for both classifiers at equal image-only probability?
- Agreement gives a tool that says, without training, when a classifier is unsafe to plug in.
- Disagreement means the decoder does something other than learned Bayes, which is a finding about generators.
- Add an arm of injected errors that depend on the image-only probability but not otherwise on the image. It separates
  "same belief" from "same encoder".
- Report quality with and without cross-fitting, since SelfCue lost quality with it.

## Limits

- 18 tool calls for searching and reading: 9 web searches, 6 page fetches, 3 shell calls on PDFs. No forward citation
  search. Absence of a direct hit is weak evidence.
- No simulation was run. The arithmetic above is by hand from published averages.
- Compute needs were judged without timing data.
