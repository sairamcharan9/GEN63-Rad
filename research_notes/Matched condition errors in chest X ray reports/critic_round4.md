# Critic, round 4: A (trust is predictable) against B (evidence counted twice)

Date: 2026-12-29. Scored on the sheet in PLAN.md. No other critic file, git history or openi_data was opened.
18 search and reading calls, plus the plan and the six named notes files. No forward citation search.

## Scores

| Criterion | A | B | Reason A | Reason B |
|---|---|---|---|---|
| Novelty | 6 | 6 | The formula is Bayes' rule and is already used as a benchmark for hints. Per-finding trust learned from training errors, and its growth with data, were not found | The mechanism, the term and the benchmark exist. Only the encoder contrast in a trained report decoder was not found |
| Testability | 8 | 6 | Numeric bands and permuted rates, but slope does not measure "under-follow" | Matching both error rates across two classifiers is confounded; the 0.25 bands need more precision than planned |
| Feasibility | 8 | 7 | Small decoders on frozen features; the 49,600 arm needs requested data | Also needs a second encoder, cross-fitting and matched classifiers, nearly all on requested data |
| Value | 6 | 6 | Says when to fix the decoder and when the classifier | Says when a same-encoder condition is unsafe, but the remedy is already known |
| Publishability | 6 | 6 | A positive slope is expected; the data-size curve carries the paper | The sign is expected; a null would be hard to interpret |
| **Total** | **34** | **31** | | |

## A: strongest refutation

### 1. The conclusion does not follow from the test
- Errors are injected independently of the image, so one gain applies to right and wrong listings alike. "Under-follows correct rather than over-follows wrong" is not something a single gain can show.
- A slope below 1 across findings is also what a decoder gives when it learns one shared trust level for all findings. It then under-follows reliable findings and **over-follows unreliable ones**. The intercept decides which, and A does not mention an intercept.
- The claim that part of the oracle-versus-predicted gap belongs to the decoder has no test in the design.

### 2. Rough check on public data
Source: SelfCue's released per-finding table (chest CT, 18 findings),
https://raw.githubusercontent.com/renjie-liang/SelfCue-CT/main/results/analysis/cue_stratified_encprobe_t75.json

Method: gain = logit P(mention | listed) - logit P(mention | not listed), within truly absent or truly present cases.
Probe error rates were recovered from the counts and fractions in the file. "Deserved" gain is the log diagnostic odds
ratio. For the mix model it was computed on half true, half corrupted tagged prompts (from the 30/35/35 mix in our notes).
Intervals: bootstrap over findings.

| Model (30% dropout) | Cases | Slope (95% interval) | Mean deserved | Mean observed |
|---|---|---|---|---|
| mix (injected matched errors) | absent | 0.59 (-0.14 to 1.63) | 4.65 | 5.90 |
| mix | present | -0.30 (-0.95 to 0.61) | 4.65 | 4.52 |
| probe (probe's own predictions) | absent | 1.60 (1.23 to 1.95) | 2.71 | 4.22 |
| probe | present | 0.50 (-0.01 to 0.99) | 2.71 | 3.08 |
| xfitE (cross-fitted) | absent | 0.40 (-0.12 to 0.86) | 2.71 | 4.76 |
| xfitE | present | -0.23 (-0.89 to 0.20) | 2.71 | 3.48 |

- Against A: for the mix model, the closest to A's setting, neither slope is clearly above 0. The present-case interval excludes 0.8 to 1.2. Mean gain is at or above the deserved value, not below it.
- For A: the probe model's absent-case slope is clearly positive.
- Limits: listed and unlisted cases are different images, so image evidence is mixed into the gain. A's forced on/off design avoids this. One run per model, CT rather than X-ray, 0.5 added to counts, and the file's operating point may differ from the one used to corrupt training labels. This is a warning, not a refutation.

### 3. Mostly true by construction
- With injected, image-independent errors, log loss and enough data, slope 1 is Bayes' rule. Only the finite-data part is empirical, and "a smaller share" is not a formula fixed in advance.
- Guo et al. use log(3r/(1-r)), the same quantity for a four-choice source, as the benchmark for hint-following: https://arxiv.org/pdf/2610.32055. I read section 3.2 and the start of section 4. Reliability there is declared in the prompt. In their controlled experiment the teacher's shifts are set directly (0 and 1) and the trained model "closely matches" them. So "a small transformer learns the shift its training data implies" is close to shown.
- Berglund et al. set source reliability in the fine-tuning data at 50, 75, 90 and 100% and find models favour the more reliable source: https://arxiv.org/pdf/2309.00667 (section 3.2). Graded reliability learned from training is therefore not new. They give no log-odds law.

### 4. Measurement
- Permuting error rates also changes how many cases list each finding, which is the variable behind the data-size effect.
- At 300 pairs many findings will have only a few listed cases, so gains will be noisy. At high trust the probability saturates near 1.
- "Slope above 0" is a weak refutation rule. A slope of 0.1 would pass it.

## B: strongest refutation

### 1. The main contrast is confounded
- Two classifiers have different ROC curves. One threshold per finding cannot match both the false-positive and the miss rate. Matching both means degrading one classifier, usually with random flips, and random flips are exactly the independent errors that B says lower the index. The matching step can create the predicted difference.
- "Different encoder" is not "independent errors". Error correlation given the truth must be measured.

### 2. The sign follows from the setup
- A decoder trained only on image-independent errors learns a weight that is right for those errors. Give it image-dependent errors and the weight is too large. Cross-fitted training repairs this because training then matches testing.

### 3. Prior work holds the pieces
- Kawada and Kellis, Proposition 3.5: at equal error rate, a source whose errors match the receiver's own is adopted at least as often as a random one. https://www.alphaxiv.org/abs/2609.04290.md (first 100,000 characters, read through a summary). Prompted text models; no trained decoder or shared encoder in the part read.
- From our notes, not reopened: Agarwal et al. (radiologists treat AI output as independent of their own reading), Shao et al. (double counting against an exact posterior), SelfCue (injected against cross-fitted errors in a report decoder).

### 4. Measurement
- Grouping by the decoder's withheld probability does not hold the image fixed. If the classifier reads the features better than the decoder does, a same-encoder listing is truly informative within a group.
- Showing an index within 0.25 of 0 is an equivalence claim. Listed-but-absent cases of rare findings will be few per group.
- With six seeds the smallest two-sided sign-flip p is 2/64 = 0.031, so all six must agree.

## Searches that found no direct hit
- Generators whose condition-following equals a likelihood ratio, or is predicted from per-class noise rates.
- Under-use of an informative condition as a function of training-set size.
- Predicted findings from a shared encoder being counted twice by a report decoder.
- Fusion models trained on independent corruption and tested on correlated predictions.
One or two searches each: weak evidence of absence.

## The one change that would most raise A
Replace "under-follow, not over-follow" with a pooling law fixed before training:
gain_k = c + w(n_k) x (deserved_k - c), where n_k is the number of listed cases and c the shared trust level.
Assign error rates and listed counts in a crossed design. Fix c and w on some findings or one data size, then predict the
rest. Compare with two rivals: one constant gain, and a gain that depends on counts only. This predicts over-following of
unreliable findings and under-following of reliable ones at small data, and it is not implied by Bayes' rule alone.
