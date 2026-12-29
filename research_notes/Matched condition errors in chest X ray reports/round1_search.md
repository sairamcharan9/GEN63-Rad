# Round 1: search for prior work that kills the "real errors are not random flips" claim

Search date: 2026-12-29. Aim: find the paper that makes the claim old or false.

Reading depth is marked on every paper:
- **Passages**: the text was opened and the relevant passages were read, not the whole paper.
- **Abstract**: the PDF was opened, but only the abstract and a few keyword lines were read.
- **Earlier notes**: read in the previous round, not reopened now.
- **UNVERIFIED**: only a search summary was seen. Do not cite.

## The claim, split into testable parts

- (1) The raw rate at which real wrong conditions are repeated overstates the causal effect of the condition, because the decoder would often have written the finding anyway.
- (2a) Training: random flips at the same per-condition error rate are not a valid stand-in for real errors.
- (2b) Testing: random flips at the same per-condition error rate give a different following rate than real errors.

## Verdict

| Part | Radiology | In general |
|---|---|---|
| (1) | Not found for report generators. The control (compare with the image-only answer) is already used in chest X-ray question answering, with constructed wrong context. | The principle is known. The measurement for real upstream errors through a shared encoder was not found. |
| (2a) | Already reported, in chest CT (SelfCue). | Already known. |
| (2b) | Stated in words, not measured. The nearest measurement is VeriMap (medical VQA). | A close version exists for language models correcting their own errors. No version with matched per-condition rates was found. |

No opened paper kills the whole claim. Part (2a) should not be sold as new.

## Ranked threats

### 1. SelfCue (earlier notes): strongest threat to (2a)
- URL: https://arxiv.org/pdf/2609.31788
- 3D chest CT, frozen visual encoder, probe and decoder on the same features.
- Compares injected noise at the probe's own per-abnormality rates with real cross-fitted errors, in training.
- Real errors lower the conditioned model's F1max by 0.021. For the distilled student the result reverses: injected noise lowers it by 0.063.
- The authors already give the reason: injected noise is independent of the volume, while real errors "fall on the volumes the probe finds hard".
- It also reports that listed-but-absent abnormalities are mentioned at 0.61 (listed and present: 0.70). This is a raw rate, the kind that claim (1) criticises.
- Leaves open: no same-image comparison with the condition removed, and no test-time comparison of real errors with matched random flips was found in the passages read.

### 2. VeriMap, "Verification Mirage" (abstract plus section and table captions)
- URL: https://arxiv.org/pdf/2605.10850 (v2, 19 Nov 2026)
- Medical VQA, six VLMs, five datasets. The same model generates an answer and then verifies it.
- Verifiers accept 71.0% of incorrect candidates on average. "All six models are more likely to accept their own errors than errors from other models."
- Table C.2 gives odds ratios adjusted for verifier, generator and dataset. The values were not read.
- Why it threatens: this is the "same backbone accepts its own mistakes more easily" half of the claim, measured in medical images.
- Leaves open: a whole-model verifier, not a findings condition feeding a report decoder. The comparison is with other models' errors, not random flips at a matched rate. No "would have said it anyway" subtraction was seen.

### 3. Synthetic Error Injection Fails to Elicit Self-Correction (passages)
- URL: https://arxiv.org/pdf/2512.02389
- Language models trained to correct injected errors, then tested on injected errors and on errors the model really makes.
- Recognition falls from 94% to 8% (Qwen2.5, Sudoku) and from 83% to 20% (gemma-3, multiplication). For Qwen2.5 on multiplication, recognition goes from 100% to 78% and correction from 99% to 40%.
- The injected errors covered 95.3% to 99.0% of the real error steps, so coverage alone did not fix the gap.
- In 25% of the failed corrections for Qwen2.5 on multiplication, the model repeats the original error.
- Why it threatens: it is a clear general result that behaviour on injected errors does not predict behaviour on natural ones.
- Leaves open: the models were trained on the injected errors, so the gap mixes training familiarity with error type. No image, no per-condition rate matching, no causal baseline.

### 4. Diagnose Before Reporting (passages)
- URL: https://arxiv.org/html/2612.21761
- 3D chest CT reports from classifier prompts. Trained with true labels, deployed with predicted ones. Classifier and report model are trained separately, and the encoders described differ.
- States: "random label corruption is not equivalent to classifier errors."
- Also states that its experiments "do not quantify how often it corrects a mistaken prompt".
- Why it threatens: the sentence at the heart of claim (2) is already printed in this field, as a limitation.
- Leaves open: everything measurable. It is an assertion, not a test.

### 5. Papers that already separate influence from "would have answered so anyway"
- **MC-CXR** (abstract), https://arxiv.org/pdf/2608.24118: chest X-ray, 240 cases, ten VLMs. Fixes the image and presents matched reliable and misleading context. Uses a switch-to-wrong rate and a context-aligned error rate. Mean switch rates are 45.6% to 78.1% across misleading text sources.
- **Talked Out of What They See?** (abstract and keyword lines), https://arxiv.org/pdf/2612.33710: four VLMs, 2,873 medical image questions. A label-switching experiment on breast ultrasound "distinguishes the effect of peer endorsement from pre-existing diagnostic preferences". Persuasive explanations raise harmful flips by 7.0 to 37.9 points over conspicuous errors.
- **MisleadQA** (passages), https://arxiv.org/pdf/2610.24851: text only. Scores each model only on items it answers correctly without context, so that "choosing the lure reflects the influence of the context".
- Why they threaten: the idea behind (1) is a known control. A reviewer can say so.
- Leave open: all use constructed wrong context, not the errors of an upstream classifier. Keeping only items the model gets right alone also removes the cases claim (1) is about, so these designs do not measure how much a raw rate is inflated.

## Weaker or no threat

- **ConDiff** (passages, appendix included), https://arxiv.org/html/2611.38834v1: the "Controlled edits" appendix edits reference reports to test metrics. It does not flip plan states and regenerate. Its regression on generated reports is observational. It does not compare natural and edited errors.
- **Park et al., noisy concept bottlenecks** (passages), https://arxiv.org/pdf/2505.16705: says real concept and target noise may be correlated, and simulates concept noise only where the target label is flipped. This is dependence on the label, not on the image. No comparison with real mispredicted concepts was seen.
- **Uncertainty-Aware CBMs** (passages), https://arxiv.org/pdf/2510.00773: tests robustness by moving randomly selected concept scores across 0.5. It is an example of the practice the claim criticises.
- **Leakage Poisoning** (abstract), https://arxiv.org/pdf/2504.17921: image information that bypasses the concepts can spoil interventions out of distribution. Related mechanism, different question.
- **ModaLens** (abstract), https://arxiv.org/pdf/2609.15635: one corrupted finding in a supplied report lowers accuracy from 79.5% to 2.8% on a fixed scan. Constructed corruption only.
- **Medical Context Distorts Decisions** (abstract), https://arxiv.org/pdf/2605.17436: text dominates the image in chest X-ray VLMs. Manipulated context only.
- **Consensus is Not Verification** (abstract), https://arxiv.org/pdf/2603.06612: errors of different language models are strongly correlated.
- **Partially Correlated Verifier Cascades** (abstract), https://arxiv.org/pdf/2607.13918: theory for a verifier whose false accepts vary by case.
- **Multi-hop RAG and ASR errors** (abstract), https://arxiv.org/pdf/2608.22872, and **MEDSAGE** (abstract), https://arxiv.org/pdf/2408.14418: upstream speech errors. No comparison at equal error rate was seen in what was read.

## UNVERIFIED leads

- **Reader study with wrong AI on chest X-rays**, https://pmc.ncbi.nlm.nih.gov/articles/PMC10235827/. The fetch only returned a redirect. A search summary says radiologists called false positives on 51.4% of the chosen cases without AI and 80.5% to 86.0% with wrong AI. If right, it is the human version of claim (1): about half the errors happen without the AI. Read this next.
- **How LLMs Detect and Correct Their Own Errors**, https://arxiv.org/pdf/2604.22271. The PDF was opened and has a foil experiment. The figures come only from a search summary: detection d' of 1.78 for the model's own errors, 2.57 for hard foils, 5.08 for unrelated foils. If right, it is a strong general version of (2b).
- **On the Faithfulness of Post-Hoc Concept Bottleneck Models**, https://www.researchgate.net/publication/408236423_On_the_Faithfulness_of_Post-Hoc_Concept_Bottleneck_Models. A search summary says it contrasts randomly flipped concept labels with systematic errors from a vision-language model. This could threaten (2a).
- **Three Agents Are Not Three Verifiers**, https://neurips.cc/virtual/2026/171491, and **Neither Blinding Nor a Jury**, https://neurips.cc/virtual/2026/173082. Search results only.

## Inferences (my reasoning, not cited results)

- What appears open is one experiment: on the same images, compare the report with the real wrong condition, with that condition removed, and with random wrong conditions at the same per-condition rate.
- Part (2b) should name a direction. "Would have written it anyway" and "accepts it more easily" both raise the raw rate for real errors, but they push the causal effect in different ways. The first leaves less room for an effect; the second makes it larger.
- A difference in raw following rate alone could come entirely from the baseline. Comparing the causal effect for real and random errors is the stronger test.
- Random flips matched only on the rate also differ in case mix. A third arm, flips matched on the classifier's score for that image, would show whether image dependence is the cause.

## Limits of this search

- 15 web searches, no forward citation search on SelfCue, VeriMap or the error injection paper.
- Concept bottleneck coverage came from three searches. Absence there is weak evidence.
- Several web search summaries were wrong or loose when checked against the paper (ConDiff was one), so none is relied on above unless marked UNVERIFIED.
