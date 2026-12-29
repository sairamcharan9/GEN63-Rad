# Round 3: search for prior work that kills the double-counting measure and the data-size claim

Search date: 2026-12-29. Aim: find the paper that makes either claim old or false.

Reading depth:
- **Passages**: the paper's text was opened and the relevant passages were read, not the whole paper.
- **Abstract page**: only a conference page was opened, read through an automatic summary.
- **UNVERIFIED**: only a search summary was seen. Do not cite.

## The claims

1. **Measure.** At equal image-only probability of writing a finding, a listed finding from a same-encoder classifier raises the chance the report states it by much more than the chance it is true. The log-odds gap (the "double-counting index") is larger for a same-encoder classifier than for an equally accurate different-encoder one, and about 0 for random errors.
2. **Data size.** The same-encoder condition helps when report-training data is small. As data grows, that benefit goes to zero and double counting grows, while a different-encoder condition keeps its benefit.

## Verdict

| | Claim 1 | Claim 2 |
|---|---|---|
| (a) Report generators | Not found | Not found |
| (b) Any conditional generator | Parts shown in text LLMs: a log-odds benchmark against a rational receiver, and own-type errors adopted more than random ones. The encoder contrast was not found. | Not found for generators. In image classifiers, the shrinking benefit of same-feature or auxiliary signals is shown. |
| (c) Theory | Mostly there. The rational benchmark and the correlated-against-random ordering are both written down. The exact index is not. | First half is there for binary classification. "Double counting grows" and "different encoder keeps its benefit" were not found. |

Neither claim is dead. Claim 1 cannot be sold as a new idea or a new kind of benchmark. Claim 2's first half is expected from theory; its second half is the new part.

## Ranked threats

### 1. Kawada and Kellis, Evidence Integration in Large Language Models (passages): main threat to claim 1
- URL: https://arxiv.org/pdf/2609.04290 (Sept 2026)
- Defines a rational receiver by Bayes' rule and measures departures from it in log-odds. The rational shift "contains no q, since the candidate's prior support already sits in the pre-existing margin".
- Theorem 3.2: the slope of the final logit on the no-evidence logit is 1 for a rational receiver. Measured slopes are 0.20 to 0.65 in all nine models.
- Proposition 3.5 (correlated-error amplification): at equal error rate, a source whose errors match the receiver's own is adopted at least as often as a random one.
- Data: Gemma-4-31B accepts its own usual wrong answer at 0.654 and matched controls at 0.064.
- Section 8.4 says agents sharing a model family, corpus or upstream tool may give much less independent information than their number suggests.
- Leaves open: prompted text LLMs, not a decoder trained with conditions. No image encoder, no same-against-different encoder arm at matched accuracy, no training-size study seen. The benchmark assumes a known source reliability; it is not an observed truth rate at matched image-only probability.
- **Warning sign:** slopes below 1 mean these models underweight their own prior. That is a different fault from double counting. The index must separate "ignores the image" from "counts the image twice".

### 2. Shao, Rezaei, Kamali, Double counting in LLM evidence fusion (passages): owns the term and the exact-posterior benchmark
- URL: https://arxiv.org/pdf/2611.27138 (Nov 2026)
- Binary worlds, reports with reliability 0.65, four levels of source dependence, exact posterior for every world. 2,976 worlds, four LLM configurations.
- Measures the log-odds weight given to agreeing sources against the exact weight. Exact contrast across dependence: 0.428. Mean of the four: 0.259 (0.182 to 0.337). Two models are near exact (0.431, 0.431); the other two are at 0.219 and -0.043, with intervals that include zero.
- So some models do not adjust for dependence even when it is disclosed.
- Leaves open: synthetic text reports with disclosed dependence, native LLMs with no task training, no image input, no encoder, no data-size axis. The dependence is between listed reports, not between a report and the model's own input.
- Consequence: "double counting measured against the true posterior" is taken as a phrase and as an approach. Cite it. Do not claim the first such measure.

### 3. Turgeman and Tirer, Does the Data Processing Inequality Reflect Practice? (passages): main threat to claim 2
- URL: https://arxiv.org/abs/2512.21315 (v2, ICLR 2026)
- Binary classification. For any finite training set some processing of the input lowers the error (Theorem 5 for balanced data). For large samples the relative gain "monotonically decreases toward zero" (Theorem 7).
- The curve is not monotonic overall: the gain is zero with no data, peaks, then falls. Shown in four deep-learning settings with denoising or self-supervised encoding.
- Leaves open: processing replaces the input, whereas here the condition is added beside it. No generator, no frozen shared encoder, no second encoder, no over-reliance.
- Consequence: "same-encoder benefit shrinks to zero" is the expected result. The claim should predict a rise then a fall, not only a fall.

### 4. TransHP, hierarchical prompting (passages): closest experiment for claim 2
- URL: https://arxiv.org/pdf/2304.06385v3
- A vision transformer predicts the coarse class from its own features and injects it as a prompt token. This is a same-features condition with a training-size curve.
- ImageNet accuracy, baseline against TransHP: 76.21 / 78.65 (100% of data), 67.87 / 70.74 (50%), 44.60 / 53.71 (20%), 25.24 / 37.93 (10%).
- Gain (my subtraction, except the reported 10% figure): 2.44, 2.87, 9.11, 12.69 points.
- Leaves open: classifier, not generator. The prompt is learned jointly, not from a frozen encoder. No different-encoder arm. No measure of wrong prompts. The gain has not reached zero at 100%.

### 5. LaBo (passages)
- URL: https://arxiv.org/pdf/2211.11158
- Concept scores and linear probes on CLIP features. Concepts win by up to 11.7% at 1 shot and "marginally" underperform with more data.
- Leaves open: concepts replace the features, and there is no generator or second encoder.

### 6. AuxiLearn (passages)
- URL: https://arxiv.org/pdf/2007.02693
- Learned auxiliary task on CIFAR10, gain over single task (my subtraction): 4.12 points at 10% of data, 1.12 at 15%, 0.18 at 100%.
- Leaves open: the auxiliary signal is a training loss, not an input condition.

### 7. Gao et al., LLM Aggregators Count Copies Where They Should Count Sources (abstract page only)
- URL: https://neurips.cc/virtual/2026/168201 (paper: https://openreview.net/forum?id=afkUOJaOLy; my download attempt failed, so the full text is unread)
- Sensing task with an exact Bayesian answer. Restating one reading raises stated confidence. Two of three model families also underweight truly independent sensors.
- Leaves open: text aggregation of copies. Matters for the different-encoder arm: a model can underuse independent evidence too.

## Radiology papers checked

- **SelfCue** (passages, https://arxiv.org/pdf/2609.31788): already shows a same-encoder condition helping a report decoder. Its only smaller-data run uses 12% less data and keeps the gain. That is not a size curve. No calibration against truth seen by keyword.
- **CT Report Generators are Good at Gatekeeping** (abstract page only, https://neurips.cc/virtual/2026/164217): 78.6% of findings (8,176 of 10,402) go unreported in CT-CHAT, and most are linearly decodable at the first report token. Supports "knows more than it says". The page names no training-size result and no classifier prompt.
- **PerFact** (passages, https://arxiv.org/pdf/2608.17926): facts from separate upstream 3D models raise report entity F1 to 0.775, against 0.718 for retrieved cases and 0.879 with oracle facts. Upstream models see all slices, the VLM sees three, so this is a new-information arm only. No same-encoder arm and no size curve seen.
- **LaB-RAG** (keyword passages, https://arxiv.org/pdf/2411.16523): linear classifiers on image embeddings supply labels to an LLM. No size curve seen.
- **ToolGate** (abstract and introduction, https://arxiv.org/pdf/2606.03054): 11.8% of tool calls fix a VLM's answer, 9.9% break it, 78.3% change nothing. Value of a tool call, but not split by shared input.

## UNVERIFIED leads (search summaries only)

- BASIL, https://arxiv.org/html/2508.16846v4: said to score sycophancy by distance from the model's own Bayesian posterior. **Read this before writing claim 1.**
- R2, Recognizing and Reducing Redundant Visual Tool Use, https://arxiv.org/pdf/2611.27070: said to measure dependence on visual tool feedback.
- TextTeacher, https://arxiv.org/pdf/2605.22098: said to show auxiliary text gains growing in the low-data regime.
- Generating More Pertinent Captions, https://arxiv.org/pdf/2111.12727: said to show keywords helping with less data. Downloaded; a keyword search did not confirm it.

## Inferences (my reasoning, not cited results)

- **Claim 1 is close to a consequence of the training setup.** A decoder trained on random errors learns the weight that is right for random errors. Given a condition whose errors follow the image, that weight is too large. A reviewer can derive this. The paper's value is the size of the effect in a real decoder, not its sign.
- **"About 0 for random errors" is not guaranteed.** It holds only if the decoder is calibrated on its training mix. If some training conditions are clean true labels, the decoder should over-trust random errors too, and the index will be above 0.
- **Matching on the image-only probability is not matching on the image.** Two images with equal image-only probability can differ in what the encoder holds. With a weak decoder, the same-encoder condition is then truly informative, and the truth shift is not 0. This is what links the two claims, and it means the index depends on how good the image-only decoder is.
- **The truth label must not come from the same report text** that defines the reference, or the index mixes truth with reporting habits.
- **Claim 2 has a confounder.** The classifier's labels are extra supervision. If the classifier is trained on the full set while the decoder gets a fraction, the small-data benefit is partly extra labels. Run one arm with the classifier trained on the same fraction, and one with it fixed.
- **"Different encoder keeps its benefit" needs that encoder to hold information the first lacks.** Measure it: probe both encoders together against each alone.
- Report the raw condition shift, the truth shift and the slope on the image-only logit separately, so underweighting the image is not mislabelled as double counting.

## Limits of this search

- 28 tool calls including the three local notes, the tool loading and this file. 10 were web searches. Several papers were downloaded within one call.
- No forward citation search. OpenReview was not searched directly.
- Papers were read by passage or keyword. "Not seen" means not seen in those passages.
- One search each covered tags in captioning, complementary encoders with data fractions, and shared-encoder detector and generator. That is weak evidence of absence.
