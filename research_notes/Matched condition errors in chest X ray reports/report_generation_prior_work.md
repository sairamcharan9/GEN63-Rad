# Report generation conditioned on predicted findings: prior work on wrong conditions

Search date: 2026-12-29. "Opened" means the text of the paper (or its code) was read, at least the relevant passages. "Unverified" means only a search-result summary was seen, or the page refused access.

## 1. Which papers train a report generator with noisy, flipped, dropped or predicted conditions?

### Takeaway
SelfCue (arXiv, 25 Sep 2026) already trains a report decoder on true labels corrupted with the classifier's own per-abnormality false-positive and false-negative rates. It does this in chest CT, not chest X-ray, and reports no uniform-noise arm. ConDiff (Nov 2026) trains with one uniform 10% flip rate. The PromptMRG family trains on true labels and tests on predicted ones.

### Cited Findings
**SelfCue: Making a 3D CT Report Generator Say What It Already Knows (Liang et al., opened: paper and code)**
- The conditioned model's training prompts are "30% plain, 35% ground-truth and 35% ground-truth with the probe's own error rates applied". The third kind is described as "the same labels degraded to the probe's measured accuracy" — [SelfCue](https://arxiv.org/pdf/2609.31788)
- The code shows the rates are per abnormality. `probe_error_rates` returns "Per-abnormality (fp_rate, fn_rate) of the probe vs oracle, measured on VALID", and `corrupt` flips each label independently at its class's rate — [SelfCue code, conditional/prepare_cond_records.py](https://github.com/renjie-liang/SelfCue-CT)
- The paper compares injected matched-rate noise with 5-fold cross-fitted (out-of-fold) predictions. "Training Mcond on cross-fitted conditions lowers its F1max by 0.021" — [SelfCue](https://arxiv.org/pdf/2609.31788)
- For the distilled student the result reverses: writing the teacher corpus under injected noise lowers the student's F1max by 0.063. The authors' reason is that injected noise is independent of the volume, while cross-fitted errors "fall on the volumes the probe finds hard" — [SelfCue](https://arxiv.org/pdf/2609.31788)
- COLIPRI + Llama-3.1-8B on CT-RATE, F1@0.5: base 0.395, conditioned model 0.430, with contrastive decoding 0.481. F1max: 0.482, 0.514, 0.542 — [SelfCue](https://arxiv.org/pdf/2609.31788)

**ConDiff: Positive, Negative, or Unmentioned: Constrained 3D CT Report Generation via Masked Diffusion (opened)**
- Training states are reference states "with each state flipped between negative and positive with a small probability"; the appendix gives 0.1. One rate is given for all observations — [ConDiff](https://arxiv.org/html/2611.38834v1)
- Classifier probabilities used for planning on the training set are "out-of-fold estimates". Test-time states come from classifiers on a frozen encoder — [ConDiff](https://arxiv.org/html/2611.38834v1)
- No results for other flip rates, and no reference-plan (oracle) generation result, were found — [ConDiff](https://arxiv.org/html/2611.38834v1)

**PromptMRG and Position-Aware Gate (both opened; PromptMRG passages only)**
- PromptMRG converts the classification branch's results into token prompts that guide the decoder — [PromptMRG](https://arxiv.org/pdf/2308.12604)
- A follow-up that keeps PromptMRG's prompts states the mismatch: "During training, DDP maps the 18 ground-truth finding states to special tokens prepended to the BERT-base decoder... At inference, these tokens come from classifier predictions" — [Position-Aware Gate](https://arxiv.org/pdf/2610.04159)
- The same follow-up feeds its visual gate with predicted states in both training and inference to keep "the gating pathway consistent with inference". CE F1 on MIMIC-CXR goes from 0.484 to 0.502 for gate plus contrastive loss together, 0.491 for the gate alone — [Position-Aware Gate](https://arxiv.org/pdf/2610.04159)

**CliQ-RRG (opened: noise section)**
- Corrupts disease labels at 0, 10, 20 and 30% during Stage 1 on MIMIC-CXR. At 20% noise, B4 falls 10.95% and QA-pair RadGraph-F1 falls 10.46%. The corrupted labels build positive and negative alignment pairs; they are not the decoder's input condition — [CliQ-RRG](https://arxiv.org/pdf/2610.13059)

**Barzegar et al., Biomedical Signal Processing and Control 2026 (UNVERIFIED: publisher and university pages returned 403)**
- Only a search summary was seen. It says pathology labels are used as text prompts, controlled label noise is introduced during training by curriculum learning, robustness is tested under several types of prompt noise, and labels are also taken from a classifier — [ScienceDirect page, not opened](https://www.sciencedirect.com/science/article/abs/pii/S1746809426007275)
- Title, authors, venue and DOI 10.1016/j.bspc.2026.110173 were confirmed in the Semantic Scholar index, which held no abstract — [DOI](https://doi.org/10.1016/j.bspc.2026.110173)

### Inferences
- The matched-noise mechanism itself is not new after SelfCue. The code's default settings (30% untagged, "mixed" 50/50) match the paper's 30/35/35 mixture, so the per-class routine very probably produced the reported runs.
- SelfCue measures its error rates on the validation split it also evaluates on. A separate calibration split would be cleaner.
- SelfCue's cross-fitted result is a warning for the hypothesis: real out-of-fold errors, which are the most realistic errors, trained a slightly worse decoder than random placement at the same rates.

### Gaps
- Barzegar et al. must be read in full through library access. It is chest X-ray and appears to train with prompt noise; whether its noise is uniform or per class is unknown.
- SelfCue's appendix was searched by keyword, not read line by line. No uniform-noise or truth-only arm turned up in the main text, Table 3, or the keyword hits.
- Named in the brief but not opened: CoFE, ORGan, RGRG, LEAD, ProtoRRG, and the MICCAI 2026 HEADLINE head CT entries. No claim is made about them.
- PromptMRG's own sentence on true labels in training was not located; the statement comes from the follow-up paper.

## 2. Which papers change conditions at test time and measure whether the report follows?

### Takeaway
Following rates have been measured, including separately for right and wrong conditions. No opened paper was found that relates following rate per condition to classifier reliability per condition.

### Cited Findings
- SelfCue: the conditioned model mentions 0.70 of listed abnormalities that are present and 0.61 of listed abnormalities that are absent. Contrastive decoding raises these to 0.90 and 0.86, "so the probe's errors pass into the teacher's reports" — [SelfCue](https://arxiv.org/pdf/2609.31788)
- SelfCue oracle test: replacing the probe's condition with true labels lifts macro F1@0.5 from 0.480 to 0.869, while GREEN stays level (0.510 and 0.511) — [SelfCue](https://arxiv.org/pdf/2609.31788)
- SelfCue's code defines compliance(f) = P(report mentions f | tag lists f) and leakage(f) = P(report mentions f | tag does not list f) — [SelfCue code, distill/tag_compliance.py](https://github.com/renjie-liang/SelfCue-CT)
- ConDiff: the generator states the planned state in 91.8% of written positive segments and 99.9% of written negative ones. Of 1,856 deviations, 59.5% agree with the reference and 34.4% introduce an error — [ConDiff](https://arxiv.org/html/2611.38834v1)
- Dependency-Aware Propagation (chest X-ray, PadChest-GR): correct and deliberately incorrect corrections are given from the same template. "Corrections that the image contradicts are accepted and propagated almost as readily as correct ones." Selectivity was 0.00 for Qwen3-VL-8B, 0.00 for Qwen3-VL-32B and 0.04 for MedGemma-27B — [Dependency-Aware Propagation](https://arxiv.org/html/2612.17921)
- Concept-traceable breast ultrasound report generation uses a frozen image encoder and a decoder that writes from an opaque embedding or only from predicted concepts, and asks whether reports follow the model's predictions (abstract opened in part) — [Frontiers in Medicine](https://www.frontiersin.org/journals/medicine/articles/10.3389/fmed.2026.1965802/full)

### Inferences
- SelfCue's 0.70 against 0.61 shows that a decoder trained partly on matched noise still copies wrong conditions nearly as often as right ones. This weakens the expected effect, although these are pooled figures.
- Per-class false-positive and false-negative rates do not fix the best copying rate alone. How far to trust a positive condition also depends on prevalence, so positive and negative predictive value per condition is probably the better reliability axis to test against.

### Gaps
- EchoBench (https://arxiv.org/pdf/2509.20146) and "To Agree or To Be Right?" (https://arxiv.org/pdf/2603.22623) appeared in search on medical sycophancy but were not opened: UNVERIFIED.
- The breast ultrasound paper's results were not read; a search summary says concepts are forced at inference by a one-hot replacement (unverified).

## 3. Which papers pass confidence, calibration or uncertainty to the generator?

### Takeaway
Several systems use classifier confidence, as soft logits, feature weights or thresholds. None of those opened tests whether the decoder's trust follows per-condition reliability.

### Cited Findings
- Revisiting LLM Adaptation for 3D CT feeds classifier logits, "kept soft and frozen", with the image embedding. GREEN moves from 0.5428 to 0.5488 on CT-RATE (p=0.0554) and 0.2355 to 0.2400 on INSPECT — [Revisiting LLM Adaptation](https://arxiv.org/html/2606.17213)
- Consultative Decoding (chest X-ray) scales expert features by p_i = σ(s_i) at each decoder layer. It has no label-noise or oracle analysis and no ablation of the confidence weight — [Consultative Decoding](https://arxiv.org/html/2602.04617)
- RadFusion (MIMIC-CXR) calibrates a classifier by temperature scaling, thresholds it, and has an LLM rewrite the report to match the binary decisions. Reports "closely conform to the classifier's ROC curves" — [RadFusion](https://arxiv.org/html/2608.10505v1)
- Trust It or Not weights the training loss by visual and textual uncertainty; its abstract describes no findings condition — [Trust It or Not](https://arxiv.org/pdf/2106.10887)
- SelfCue's code includes a script asking whether the decoder drops the findings the probe was least sure about — [SelfCue code, distill/compliance_vs_confidence.py](https://github.com/renjie-liang/SelfCue-CT)

### Inferences
- Passing soft probabilities is the obvious competing method. A reviewer will likely ask for it as a baseline against matched noise.
- The SelfCue authors have already looked at compliance against per-case confidence, so they are close to the reliability question.

### Gaps
- No result of the compliance-against-confidence script was found in the passages read.
- ConRad (https://arxiv.org/pdf/2603.29492) covers verbalised confidence in generated reports; not opened.

## 4. Do conditions from the same frozen encoder add information, and does the benefit change with training-set size?

### Takeaway
Same-encoder conditions have been shown to help in chest CT. No opened paper varies training-set size.

### Cited Findings
- SelfCue keeps the visual encoder frozen. Its probe reads either the generator's hidden states or the visual embedding, and switching between them changes every measure by at most 0.008 — [SelfCue](https://arxiv.org/pdf/2609.31788)
- SelfCue finds macro AUROC of 0.848 in the hidden states but 0.739 in the generated report, so the information is present but not written — [SelfCue](https://arxiv.org/pdf/2609.31788)
- Revisiting LLM Adaptation uses "the same CT-CLIP encoder" for features and for the classifier, with the small GREEN gains given above. It has 47,149 (CT-RATE) and 17,730 (INSPECT) training scans and no size study — [Revisiting LLM Adaptation](https://arxiv.org/html/2606.17213)
- ConDiff's limitations say that "On small datasets, the learned assignment can lower positive F1", seen on CTRG-Chest — [ConDiff](https://arxiv.org/html/2611.38834v1)

### Inferences
- A same-encoder condition need not add information beyond the image tokens. SelfCue suggests it helps by making the decoder say what is already encoded.
- SelfCue's conditioned model was also fine-tuned further than its base model, so part of the 0.395 to 0.430 gain could be extra training. The passages read do not separate the two.

### Gaps
- No training-size curve for the benefit of conditions was found in any opened paper. This was not searched as its own query, so absence is weak evidence.
