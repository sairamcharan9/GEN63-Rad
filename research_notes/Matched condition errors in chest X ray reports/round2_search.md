# Round 2: search for prior work that kills the "shared encoder counts the evidence twice" claim

Search date: 2026-12-29. Aim: find the paper that makes the claim old or false.

Reading depth:
- **Passages**: the text was opened and the relevant passages were read, not the whole paper.
- **Abstract**: opened, but only the abstract and a few keyword lines were read.
- **UNVERIFIED**: only a search summary was seen. Do not cite.

## The claim

At equal accuracy and equal per-condition false-positive rate, a report decoder repeats a wrong text condition most often when the classifier shares its frozen image encoder, less often when the classifier uses a different frozen encoder, and least often when the wrong condition is a random flip. Proposed reason: the decoder learned to treat the condition as evidence independent of the image, so it counts shared evidence twice.

## Verdict

| Setting | Shared > separate > random shown? |
|---|---|
| (a) Report generators | No. Two papers have both a shared-encoder and another classifier, but neither measures repeated wrong conditions, and neither has a random arm. |
| (b) Any conditional generator | Not with encoders. Close analogues exist: same model > other model (VeriMap), and own answer > plausible foil > unrelated foil (Kumaran et al.). |
| (c) Theory | The mechanism is established for human-AI teams ("correlation neglect", "double-counting"). The three-way ordering of repeated errors was not found as a stated result. |

The experiment looks open. The idea "agreement is not corroboration" is not new and must be credited to the human-AI work.

## Ranked threats

### 1. Correlation neglect in human-AI teams: kills novelty of the mechanism

**Agarwal, Moehring, Rajpurkar, Salz** (passages)
- URL: https://economics.mit.edu/sites/default/files/2023-07/agarwal-et-al-diagnostic-ai.pdf (NBER w31422)
- Experiment with professional radiologists and AI predictions.
- Radiologists "act as if their own information and AI predictions are independent (conditional on the truth), even though this is not the case". The two signals are "highly correlated after conditioning on the ground truth".
- Proposition 2: signal dependence neglect alone can make decisions worse with AI help.
- Caution: they also find automation neglect (AI information is underweighted). They say that with general signals the mistake is hard to describe as over- or under-updating.

**Amin et al., A Bayesian Framework for Human-AI Collaboration** (passages)
- URL: https://arxiv.org/pdf/2602.14331
- Defines an overlap coefficient: the share of the AI signal that is redundant given the human's information.
- A human who treats overlapping signals as conditionally independent is "double-counting" shared evidence. At intermediate overlap a weak AI then harms the human.
- Replace "human" with "decoder" and "overlap" with "shared encoder" and this is the claim's mechanism.

Leaves open: both are about people. No generator, no encoder comparison, no rate of repeating a wrong AI finding by overlap was seen in the passages read.

### 2. Grgic-Hlaca, Castelluccia, Gummadi, Taking Advice from (Dis)Similar Machines (passages)
- URL: https://arxiv.org/pdf/2209.03821
- 901 participants. Decision aids with equal overall accuracy and errors that are human-like, random, or anti human-like. This is the closest match to the claim's design.
- Opposing advice taken: 43% from human-like aids, 26% from anti human-like aids. From Table 3, random is about 31% (my division: 0.137 / 0.443).
- For wrong advice, relative to random (Table 6): human-like +0.127 (SE 0.042), anti human-like -0.088 (SE 0.028). The table text was scrambled in extraction, so check these against the PDF.
- It conditions on people who disagreed before the advice, so it already separates influence from "would have said it anyway".
- Leaves open: people, not models. Similarity was built from human error patterns, not from a shared encoder. Its third arm is anti-similar errors, not a separate encoder.

### 3. VeriMap, adjusted analysis now read (passages)
- URL: https://arxiv.org/pdf/2605.10850 (v2)
- Every wrong answer from six VLMs is judged by all six, with the source hidden: 122,364 judgments, 20,394 candidates, five datasets.
- Mixed-effects logistic model with verifier, generator, dataset and verifier-by-self terms, plus random effects for question, input and question-by-verifier.
- Odds ratios for accepting one's own error: 2.32 (Lingshu) to 8.53 (MedGemma), all Holm-adjusted p < .001. The effect survives adjustment.
- Own-source preference is larger on wrong than on correct answers by 7.09 points on average (95% CI 2.21 to 11.97). Per model it is mixed: three of six intervals include zero.
- The authors say the result "does not identify the mechanism"; "Shared blind spots, answer style, or other model-specific properties may contribute."
- Leaves open: whole models, not encoders. No encoder analysis, no random errors at a matched rate, and accuracy of the sources is handled only through the generator term.

### 4. Kumaran et al., How LLMs Detect and Correct Their Own Errors (passages; was unverified in round 1)
- URL: https://arxiv.org/pdf/2604.22271 (v2)
- Text only, TriviaQA, 1,929 questions per foil type. Wrong answers accepted as correct: own 59%, plausible foil written by GPT-4o 31%, easy foil 11%, unrelated foil 2%.
- This is the claim's ordering in another setting: own > other source > arbitrary.
- The authors explain it by plausibility: evaluation is "graded by the plausibility of the presented answer, not merely by whether the answer was self-generated".
- Leaves open: no image, no encoder, no matched rate. Foils were given for questions the model mostly got right, so own errors and foils sit on different kinds of questions.
- Why it matters: it supplies the rival explanation. A random flip may be rejected because it is implausible, not because it is independent.

### 5. DCP-PD, 3D chest CT reports (passages): closest experiment in the field
- URL: https://arxiv.org/pdf/2604.10437
- Frozen Atlas encoder for the VLM. DCP-1 is a classifier on the same frozen Atlas features. DCP-2 is an external classifier (AnyMC3D, a different foundation model with LoRA). Both are given to the same decoder, which was trained on true labels.
- So the shared and separate arms already exist, in one table, with true-label training. No random arm.
- Report F1 with true-label training: 0.538 with DCP-1, 0.606 with DCP-2. The classifiers are not equally accurate: F1 0.544 against 0.623.
- The paper credits the difference to a stronger classifier. It does not discuss encoder sharing or measure how often wrong cues are repeated.
- Training on DCP-1's own predictions gives F1 0.438, the same as no cue (0.440). The authors call this "cue neglect".
- **Warning sign for the claim (my rough calculation, not a result of the paper).** Reported false positives divided by classifier false positives, from macro precision and recall:
  - True-label training: about 0.87 with DCP-1 (shared), 0.98 with DCP-2 (separate).
  - With 0.3 prompt dropout: about 0.80 and 0.94.
  - This points against shared > separate. It is weak: macro averages are not counts, accuracy differs, false positives need not come from the cue, and the paper gives two slightly different figures for DCP-1 (precision 0.439 and 0.444). The DCP-1 rows for dropout 0.3 and 0.5 are also identical, which may be a copying error.
- Leaves open: the actual test, with accuracy matched, repeated false conditions counted, a random arm, and the no-condition baseline removed.

### 6. RadFusion (passages): shared against separate in chest X-ray
- URL: https://arxiv.org/pdf/2608.10505
- Compares a fine-tuned MI2 classifier with a linear probe on the report model's own frozen encoder. Overall AUC is comparable.
- With both classifiers, the report ROC "closely tracks the classifier ROC".
- Leaves open: the condition goes to an LLM that rewrites text, not to an image-conditioned decoder, so there is no image evidence to count twice. Both encoders start from the same MI2 weights. No separation of repeated errors is reported.
- Why it matters: near-perfect conformance in both arms shows the ceiling risk. If the decoder copies almost everything, no ordering can appear.

## Weaker or no threat

- **Robust Human-AI Complementarity under Uncertainty** (abstract), https://arxiv.org/pdf/2607.06656: error correlation between human and AI decides whether help is guaranteed; negative correlation is the useful case. Supports the mechanism only.
- **RadoGen** (abstract and keyword lines), https://arxiv.org/pdf/2612.32074: checks a report generator against a separate detector and flags disagreements. Issued-call error falls from 19.1% (detector only) to 18.3%. No shared-encoder arm.
- **Mechanisms of Prompt-Induced Hallucination** (abstract), https://arxiv.org/pdf/2601.05201: VLMs copy false counts from the prompt. Constructed errors only.
- **GroundCount** (abstract and keyword lines), https://arxiv.org/pdf/2603.10978: detector output as text prompt for VLM counting. No shared-backbone comparison seen.
- **SelfCue** (known, not reopened): already gives the "injected noise is independent of the volume" reason. See round 1.

## UNVERIFIED leads (search summaries only)

- Correlated Errors in Large Language Models, https://arxiv.org/pdf/2506.07962: errors are said to correlate more within a provider or base architecture.
- The Visual Insensitivity Gap, https://arxiv.org/pdf/2609.00868: said to report VLMs with different vision towers converging on the same wrong answer. If right, "different encoder" does not mean "independent errors". The PDF was downloaded but not read.
- Encoded but Unused, https://arxiv.org/pdf/2610.29241: said to separate missing visual evidence from unused evidence. Downloaded, not read.
- Regressive Sycophancy, https://arxiv.org/pdf/2610.17989: fabricated evidence in medical VLMs.

## Areas searched with nothing direct found

- RAG with one embedding model shared by retriever and generator, text and multimodal: one search each.
- Concept bottlenecks with a shared backbone and double counting: one search. Results were about leakage.
- Detector output in VLM prompts, shared against independent detector: one search.

One search each is weak evidence of absence.

## Inferences (my reasoning, not cited results)

- **The ordering alone does not prove double counting.** When a shared-encoder classifier is wrong, the decoder's image tokens also lean the wrong way. Even a decoder that weighs evidence perfectly would then repeat the error more often. The raw ordering is what "would have written it anyway" predicts.
- The test needs the same-image report without the condition, and then the added effect of the condition in each arm.
- A direct test of double counting is calibration. Among cases where the image-only decoder and the condition agree, compare how often the finding is truly present in the shared and separate arms, against how strongly the decoder states it.
- The random arm mixes independence with implausibility (Kumaran et al.). A flip matched on the image-only decoder's own score, but otherwise random, would separate the two.
- Measure how correlated the two classifiers' errors are, instead of assuming that a different encoder makes them independent.
- With true-label training the decoder may copy nearly everything, which leaves no room for an ordering. The random-corruption arm is the one that can show it.

## Limits of this search

- 28 tool calls, 14 of them web searches. No forward citation search on DCP-PD, VeriMap, Agarwal et al. or Grgic-Hlaca et al.
- Papers were read by passage. "Not seen" means not seen in those passages.
- Several search summaries were loose, so none is relied on above unless marked UNVERIFIED.
