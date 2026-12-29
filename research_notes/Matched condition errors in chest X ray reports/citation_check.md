# Citation check: ten items the hypothesis depends on

Checked 2026-12-29. Numbers were read from text extracted from each paper's PDF, unless a line says otherwise.

## Head CT paper that trains with randomly wrong labels (MICCAI 2026)

### Takeaway
CONFIRMED, opened page: yes (full PDF). It is a paper from the HEADLINE challenge in the MICCAI 2026 satellite events proceedings, not a main-conference paper. It trains on randomly perturbed true labels and uses predicted labels at inference. It has no ablation of the noise, so it gives no evidence that the noise helps.

### Cited Findings
- Title: "Entity-Aware Head CT Report Generation via Classification-Derived Label Priors". First author Shaoshuai Yang (Tsinghua University) — [HEADLINE_001](https://papers.miccai.org/miccai-2026-sat/paper/HEADLINE_001.pdf)
- Labels: the 50 most frequent finding labels and the 50 most frequent diagnosis labels, extracted from reports with DeepSeek-V3.2. Positive labels are written as text in the prompt — [HEADLINE_001](https://papers.miccai.org/miccai-2026-sat/paper/HEADLINE_001.pdf)
- Mechanism, quoted: "Noisy labels are generated once offline, separately for findings and diagnoses. For n = 0, one label is added with probability 0.15; for 1 ≤ n ≤ 2, one perturbation is applied with probability 0.30; larger label sets receive one to three perturbations according to their size. Each perturbation performs replacement, deletion, or addition with probabilities 0.50, 0.25, and 0.25, respectively; all-negative samples remain unchanged. During inference, predicted labels are used." — [HEADLINE_001](https://papers.miccai.org/miccai-2026-sat/paper/HEADLINE_001.pdf)
- S-auto (their score, 0.7 BERTScore plus 0.1 each BLEU-4, ROUGE-L, METEOR): no labels 0.1914; best single classifier 0.2100; ensemble of predicted labels 0.2122; true labels 0.2293. Internal validation, 500 cases; 13,632 training cases — [HEADLINE_001](https://papers.miccai.org/miccai-2026-sat/paper/HEADLINE_001.pdf)
- Ensemble classifier macro/micro F1: findings 0.2759/0.3884, diagnoses 0.1492/0.3157 — [HEADLINE_001](https://papers.miccai.org/miccai-2026-sat/paper/HEADLINE_001.pdf)
- Discussion, quoted: "label guidance can also amplify upstream errors. False trauma and hemorrhage labels convert a left hemispheric infarct into a coherent but spurious polytrauma narrative" — [HEADLINE_001](https://papers.miccai.org/miccai-2026-sat/paper/HEADLINE_001.pdf)

### Inferences
- The noise depends on how many labels a report has. No per-class rate is described, and the rates are not said to come from the classifier's own errors.
- Copying of wrong labels is shown only in two failure cases. No copy rate is measured.
- Predicted labels are compared with true labels at inference only. No model trained on clean labels, or on predicted labels, is reported.
- The classifier's low F1 suggests its real errors are much more frequent than the injected ones. The paper does not make this comparison.
- "n = 0: one label is added" and "all-negative samples remain unchanged" fit together only if n = 0 means one of the two label sets is empty. The paper does not explain this.

### Gaps
- Not stated: how the added or replacement label is chosen (uniform, by frequency or by similarity), and which set sizes get one, two or three perturbations.
- The search for this paper covered the web and HEADLINE papers 001 to 007. The MICCAI 2026 main proceedings were not searched paper by paper.

### Related paper found on the way
"Diagnose Before Reporting: Anatomy-Guided Diagnostic Priors for 3D Chest CT Report Generation", first author Jiawei Chen, arXiv 14 Dec 2026 — [arXiv 2612.21761](https://arxiv.org/abs/2612.21761). Lines matching "perturb", "corrupt" or "classifier error", as extracted from the PDF (two-column text may be interleaved):

```
384-Prompt conditions. We evaluate how diagnostic information affects report generation under the
385-conditions in Table 2. The no-prompt baseline receives the CT image and reporting instruction. The
386:label-assisted ablation uses GT classification labels with 10% perturbation, termed "90% GT CLS
387-Prompt" in the challenge materials. The complete pipeline constructs its prompts from classifier
388-predictions at threshold 0.5. Report SFT uses GT classification labels throughout.
389-
390-Table 2: Diagnostic prompt sources during report fine-tuning and evaluation.
--
394-Report SFT               GT classification labels y       GT-conditioned report learning.
395-No-prompt baseline       No abnormality lists             CT and reporting instruction only.
396:Label-assisted ablation  GT labels with 10% perturbation  Test diagnostic content guidance.
397-Pipeline inference       Classifier predictions y^        Evaluate the complete pipeline.
398-
399-Implementation. For classification, the anatomical crops and full CT are resized to 128256256
400-and Z-score normalized. The shared encoder has stage widths [32, 64, 128, 256, 320, 320] and a
--
435-Diagnostic prompts improve clinical category agreement. We first examine whether explicit
436-abnormality categories help the generator select report content. In the challenge's SigLIP/Qwen2.5-
437:7B ablation, adding prompts constructed from GT labels with 10% perturbation increases F1 from
438-0.3226 to 0.7888, precision from 0.4248 to 0.8745, recall from 0.2824 to 0.7457, and CRG from
439-0.4102 to 0.6855. BLEU-Mean increases from 0.2972 to 0.3325 (Figure 4b). This label-assisted
440-comparison shows that explicit diagnostic categories provide useful guidance for report content.
441-
--
472-         BLEU-Mean RadBERT F1 CRG
473-
474:                                                                                                             Score (10% Perturbed Prior)
475-
476-c              Cross-Attention vs. Avg. Pool                                              d                  Resolution & Model Scaling
477-
478-   CIDEr                           +3.5 pp (0.370)                                           0.6             F1
--
501-Challenge validation comparison against end-to-end LVLMs (distinct from the public-test evaluation
502-in Table 3). b, Effect of positive and negative category prompts constructed from GT labels with 10%
503:perturbation. c, Percentage-point improvement of learnable cross-attention over slice average pooling
504-across six metrics. d, Comparisons of axial slice resolution (2562  3842) and language-model
505-configuration (Qwen2.5-3B  Qwen3-8B).
506-
507-1Official leaderboards: Report Generation and Multi-Abnormality Classification.
--
679-a false negative can put a real finding in the negative list. The generator has image access, but
680-the available experiments do not quantify how often it corrects a mistaken prompt. The 10% GT
681:perturbation experiment is useful for studying label assistance; random label corruption is not
682:equivalent to classifier errors. The fixed 0.5 threshold also discards uncertainty, and classification
683-probabilities have not been demonstrated to be calibrated.
684-
685-Scope of anatomical and label coverage. The prompt vocabulary covers 18 CT-RATE abnormali-
686-ties. Findings outside that vocabulary receive no explicit category cue. The six local crops depend on
--
699-
700-Future evaluation should match training and test prompt conditions more closely, test recovery from
701:specific classifier errors, and compare uncertainty-aware prompts with binary lists. Evaluation on
702-external cohorts and blinded radiologist review would assess generalization beyond the challenge
703-data and the completeness and factual accuracy of generated reports.
704-
705-7 Conclusion
```

## ORGan ablation

### Takeaway
CONFIRMED, opened page: yes (full PDF).

### Cited Findings
- "ORGAN: Observation-Guided Radiology Report Generation via Tree Reasoning", first author Wenjun Hou, ACL 2023 long papers, July 2023, pages 8108-8122 — [ACL Anthology](https://aclanthology.org/2023.acl-long.451/)
- MIMIC-CXR clinical F1, Table 2: full 0.385; without plan 0.252; without graph 0.383; without TrR 0.386 — [arXiv 2306.06466](https://arxiv.org/pdf/2306.06466)

### Inferences
- "Without plan" is a standard Transformer model, so the fall from 0.385 to 0.252 is the effect of the whole observation-guided design against a plain model.
- Table 2's columns are shifted in the extracted text. Rows were matched by order, and the full-model F1 of 0.385 matches the paper's prose.

### Gaps
- None for this claim.

## ProtoRRG

### Takeaway
CONFIRMED, opened page: yes (full PDF).

### Cited Findings
- "I Wrote This Because of That: Interpretable Radiology Report Generation via Visual Prototypes", first author Marco Salmè, Findings of EMNLP 2026, October 2026, pages 36511-36527 — [ACL Anthology](https://aclanthology.org/2026.findings-emnlp.1708/)
- Table 10, MIMIC-CXR test: predicted states F1 0.490; true states F1 0.803. Quoted: "an absolute F1 improvement of 0.31". Both rows come from a single training run — [PDF](https://aclanthology.org/2026.findings-emnlp.1708.pdf)
- Quoted: "converting each predicted state into a special token that serves as a discrete clinical cue for the decoder". Tokens are [POS], [NEG], [UNC], [BLK], placed before the decoder input — [PDF](https://aclanthology.org/2026.findings-emnlp.1708.pdf)
- Training builds the prompt "from the ground-truth state labels via teacher forcing"; inference uses predicted states — [PDF](https://aclanthology.org/2026.findings-emnlp.1708.pdf)
- The report agrees with the predicted state in 96.7% of image-condition pairs — [PDF](https://aclanthology.org/2026.findings-emnlp.1708.pdf)

### Inferences
- This is a clear case of clean conditions in training and wrong ones at inference, with near-total copying.

### Gaps
- None for this claim.

## LEAD

### Takeaway
CONFIRMED, opened page: yes (full PDF, v3). The paper has been renamed: cite the current title or name the version.

### Cited Findings
- v1 title: "LEAD: Layer-wise Expert-aligned Decoding for Faithful Radiology Report Generation" (4 Feb 2026). Current v3 title: "Consultative Decoding: Progressive Visual Expert Injection for Accurate Radiology Report Generation" (ConDec), 19 Dec 2026. First author Ruixiao Yang — [arXiv 2602.04617](https://arxiv.org/abs/2602.04617)
- v3 Table II, Qwen3-VL 8B on CheXpert Plus, F1 / GREEN: baseline 0.274 / 0.210; expert text prompt 0.291 / 0.218; ConDec 0.346 / 0.235 — [arXiv 2602.04617v3](https://arxiv.org/pdf/2602.04617v3)
- Quoted: "Direct addition underperforms gated fusion" — [arXiv 2602.04617v3](https://arxiv.org/pdf/2602.04617v3)

Table VI (component ablation) as extracted from the v3 PDF; rows may be shifted against their labels:

```
as ConDec. Green text indicates correct pathological findings, red highlights factual errors, and yellow denotes missed findings.
                                        TABLE VI                                                      TABLE VII
COMPONENT ABLATION STUDY ON CHEXPERT PLUS. "EXP." INDICATES       PATHOLOGY EXPERT CLASSIFICATION PERFORMANCE ON CHEXPERT
THE PRESENCE OF THE VISUAL EXPERT MODULE. "PROJ." DENOTES THE
 PROJECTION STRATEGY, WHERE "SHARED" USES A SINGLE PROJECTION                                PLUS AND MIMIC-CXR.
SHARED ACROSS ALL LAYERS AND "LAYER" USES DISTINCT LAYER-WISE
                                                                  Dataset        AUC    ACC
  PROJECTIONS. "FUSE." COMPARES OUR CONTEXT-ADAPTIVE "GATE"
                                 WITH DIRECT "ADD".               CheXpert Plus  0.893  0.879
                                                                  MIMIC-CXR      0.860  0.865
      Configuration                 Metrics
Exp. Proj. Fuse.
                        R-L      M           C    F1
-  -  -                0.259     0.147  0.159   0.274             0.85 on CheXpert Plus and MIMIC-CXR. AUC measures how
                       0.265     0.141  0.160   0.275             well expert classifiers distinguish positive and negative find-
   -  -                0.265     0.147  0.168   0.281             ings across pathology categories, while ACC measures overall
                       0.270     0.146  0.174   0.279             prediction agreement. Multi-label chest X-ray classification
 Shared Gate           0.272     0.147  0.182   0.291             often involves imbalanced pathology categories and visually
                       0.275     0.154  0.199   0.346             subtle abnormalities. These favorable results indicate that the
 Layer Add                                                        expert branch can distinguish disease-related visual patterns
                                                                  and provide meaningful pathology cues for decoding.
 Prompt Input
 Layer Gate
and ConDec modules performed best, suggesting that jointly
adapting the visual encoder and language adaptation parame-
ters better supports ConDec. We use this as the default setting.
E. Reliability Analysis of Pathology Expert Signals                  These results further show that the intermediate expert
```

Lines in v1 that mention GREEN, prompting or addition:

```
288:Additionally, we employ the MIMIC-CXR dataset (Johnson
498:                          There is new widespread airspace disease in the right lung, particularly in the right upper lobe, with additional bilateral lower lobe opacities,
513:Green text indicates correct pathological findings, red highlights factual errors, and yellow denotes missed findings.
588:   graphics and additional image formats. arXiv preprint               injected u-transformer for radiology report generation. In
608:Johnson, A. E., Pollard, T. J., Berkowitz, S. J., Greenbaum,         Qin, H. and Song, Y. Reinforced cross-modal alignment
```

### Inferences
- The prompt comparison is on CheXpert Plus. The MIMIC-CXR comparison table has no text-prompt row and no GREEN column.

### Gaps
- The header of the v3 PDF names IEEE Transactions on Multimedia, but arXiv lists no journal reference, so acceptance is not confirmed.

## Ultrasound study with a concept-driven decoder

### Takeaway
CONFIRMED with a limit, opened page: yes (full PDF). Reports follow forced pathology and orientation concepts, but the other concepts only partly.

### Cited Findings
- "Concept-traceable breast ultrasound report generation: a leakage-controlled evaluation of accuracy and faithfulness", first author Dimash Rakishev, Frontiers in Medicine 13:1965802, published 2 Dec 2026 — [Frontiers](https://www.frontiersin.org/journals/medicine/articles/10.3389/fmed.2026.1965802/full)
- Design: "a frozen image encoder and a trainable predictor"; the decoder writes from an opaque embedding "or only from predicted clinical concepts" — [Frontiers](https://www.frontiersin.org/journals/medicine/articles/10.3389/fmed.2026.1965802/full)
- Share of reports stating the forced value: pathology 0.969 (CB-3) and 0.917 (CB-9); orientation 0.990; risk group 0.810 and 0.719; margins 0.553; echogenicity 0.490; shape 0.454; calcification 0.301. Sample of 80 test images, three seeds — [Frontiers](https://www.frontiersin.org/journals/medicine/articles/10.3389/fmed.2026.1965802/full)
- Quoted: "traceable to the predicted concepts, reliably so for pathology and orientation, but they are not reliably correctable by overriding a concept" — [Frontiers](https://www.frontiersin.org/journals/medicine/articles/10.3389/fmed.2026.1965802/full)

### Inferences
- "Not correctable" here means the rest of the report often stays inconsistent with the overridden concept, not that the override is ignored.

### Gaps
- None for this claim.

## R2GenGPT

### Takeaway
CONFIRMED, opened page: yes (full PDF, arXiv v2).

### Cited Findings
- "R2GenGPT: Radiology Report Generation with Frozen LLMs", first author Zhanyu Wang, arXiv v2 dated 5 Nov 2023 — [arXiv 2309.09812](https://arxiv.org/pdf/2309.09812)
- Table 2, MIMIC-CXR, F1 and trained parameters: Shallow (mapper) 0.325, 4.2M; Delta (mapper plus LoRA) 0.358, 5.0M; Deep (mapper plus encoder) 0.389, 90.9M — [arXiv 2309.09812](https://arxiv.org/pdf/2309.09812)

### Inferences
- The 5.0M figure belongs to mapper plus LoRA. Mapper only is 4.2M.
- Table 2's value rows are shifted in the extracted text. The paper's prose confirms Deep 0.389 and Delta 0.358.

### Gaps
- The journal page was not opened.

## SICAR

### Takeaway
PARTLY, opened page: yes (full PDF). All three numbers are real, but 22.86 is the best of Table 1 only, and the paper is dated August 2024, not July.

### Cited Findings
- "SICAR at RRG2024: GPU Poor's Guide to Radiology Report Generation", first author Kiartnarin Udomlapsakul, BioNLP Workshop, August 2024 — [ACL Anthology](https://aclanthology.org/2024.bionlp-1.55/)
- Table 1, F1-RadGraph: Phi-2 + SigLIP 22.86 (step 12000); Phi-2 + SigLIP (S2) 22.32 (step 8000); Llama3 (OpenBio) + SigLIP (S2) 18.11 (step 8000) — [PDF](https://aclanthology.org/2024.bionlp-1.55.pdf)
- With two-stage post-processing, F1-RadGraph goes from 22.61 to 23.11 to 24.62 — [PDF](https://aclanthology.org/2024.bionlp-1.55.pdf)
- The visual encoder is frozen in both training stages; the second stage trains the connector and the language model — [PDF](https://aclanthology.org/2024.bionlp-1.55.pdf)

### Inferences
- 22.32 against 18.11 is a like-for-like comparison: same S2 encoder set-up, same step.

### Gaps
- None for this claim.

## Sheruda, Electronics and Control Systems

### Takeaway
CONFIRMED, opened page: yes (journal page and full PDF).

### Cited Findings
- "Generating Structured Radiological Reports from Brain MRI Data Based on SigLIP2 Frozen Embeddings", Andrew Sheruda, Electronics and Control Systems 2(88), 38-44, published 2026-04-18 — [journal page](https://jrnl.kai.edu.ua/index.php/ESU/article/view/20960)
- 34 subjects with reports, split 24 / 5 / 5 for training, validation and test — [PDF](https://jrnl.kai.edu.ua/index.php/ESU/article/download/20960/27988)
- BLEU-4: frozen SigLIP2 0.312; full fine-tuning 0.347 — [PDF](https://jrnl.kai.edu.ua/index.php/ESU/article/download/20960/27988)
- With only 5, 10 or 15 training subjects the frozen model is ahead: 0.187 / 0.245 / 0.283 against 0.143 / 0.201 / 0.252 — [PDF](https://jrnl.kai.edu.ua/index.php/ESU/article/download/20960/27988)

### Inferences
- This is brain MRI, not chest X-ray, and five test subjects are too few to support a difference of 0.035.

### Gaps
- None for this claim.

## CheXpert test set

### Takeaway
CONFIRMED, opened page: yes (official page).

### Cited Findings
- Quoted: "The test set consists of 500 studies from 500 unseen patients." — [CheXpert](https://stanfordmlgroup.github.io/competitions/chexpert/)
- Eight board-certified radiologists annotated each test study; the validation set has 200 studies — [CheXpert](https://stanfordmlgroup.github.io/competitions/chexpert/)

### Inferences
- None.

### Gaps
- None for this claim.

## JMIR scoping review

### Takeaway
PARTLY, opened page: no. The JMIR pages returned no text, so only the abstract was read, through Crossref. The abstract supports the expert-assessment half and does not mention lexical similarity.

### Cited Findings
- "Synthesizing Evidence Regarding AI-Generated Radiological Reports Based on Medical Images: Scoping Review", first author Weibo Feng, J Med Internet Res 28:e104774, published online 11 Dec 2026 — [Crossref record](https://api.crossref.org/works/10.2196/104774); article at [JMIR](https://www.jmir.org/2026/1/e104774)
- Quoted from the abstract: "expert human evaluation was infrequently used as an assessment method". 58 of 321 records were included — [Crossref record](https://api.crossref.org/works/10.2196/104774)

### Inferences
- None.

### Gaps
- Whether the full text says evaluation leans on lexical similarity. It needs someone to open the article in a browser.
