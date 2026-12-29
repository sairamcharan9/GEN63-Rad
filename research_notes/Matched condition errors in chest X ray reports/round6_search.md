# Round 6: search for prior work that kills the "computed per-finding correction" claim

Search date: 2026-12-29. Aim: find the paper that makes the claim old or false.

Reading depth:
- **Passages**: the paper was downloaded and searched by keyword; only the matching passages were read.
- **Abstract**: only the abstract was read.
- **Known**: read in an earlier round, not reopened now.
- **UNVERIFIED**: only a search summary was seen. Do not cite.

## The claim

1. Rare findings are copied from wrong predicted conditions more than the classifier's reliability deserves, because the decoder pools trust across findings.
2. A correction computed before training repairs this. Inputs: the classifier's error table and a pooling law measured in earlier small runs. Output: how many true and false listings of each finding the training set must hold.
3. The listings are made by re-drawing injected errors, not by adding reports.
4. Against matched per-finding noise and against plain oversampling with equal steps, it lowers copying of wrong rare conditions at equal following of right ones.

## Verdict

| | Shown already? |
|---|---|
| (a) Report generators | Not found. Matched per-finding noise exists (SelfCue, known). Rare-label replication and re-sampling exist (PARAC). The computed correction does not appear in anything opened. |
| (b) Any trained conditional generator | The full recipe was not found. Its parts exist outside generation: per-group amounts from curves fitted in small runs (Slice Tuner), injected noise solved for and rescaled to an expected final error (DART), and augmentation counts set by rarity times spuriousness (ICDA). |
| (c) Theory | The parts are standard. Inverting a shrinkage formula to choose the data is one line of algebra. No paper stating it for trust in noisy conditions was found. |

The claim is not dead, but it is a new combination of known parts. Its novelty rests on the experiment.

## Ranked threats

### 1. Slice Tuner, Tae and Whang, SIGMOD 2021 (abstract and passages)
- URL: https://arxiv.org/abs/2003.04549
- Mechanism: trains models on subsets of the data, fits a power-law learning curve for each data slice, then solves a convex problem for how much data each slice should get. It also handles slices that affect each other.
- Result: better accuracy and fairness than equal amounts per slice and than equalising slice sizes, on the same budget. The authors say this holds even when the curves are unreliable.
- Takes: "a law measured in small runs sets a different amount of training data for each group".
- Leaves open: classifiers, new clean data, loss as the target. No injected errors, no conditions, no trust level.

### 2. DART, Laskey et al., 2017 (abstract and passages)
- URL: https://arxiv.org/abs/1703.09327
- Mechanism: injects noise into training demonstrations and optimises it to match the trained policy's error. It then rescales the noise to a prior guess of the final error, "inspired by shrinkage estimation". The authors say that guess may come from earlier training on similar domains.
- Result: 62% average gain over behaviour cloning in grasping; up to 3x faster computation than DAgger on tasks such as Humanoid.
- Takes: "injected training errors should be solved for, and corrected with a shrinkage-style step, not just copied from a measured rate".
- Leaves open: robot control. No classes, rarity, listed conditions or text.

### 3. PARAC, Findings of EMNLP 2026 (passages and appendix tables)
- URL: https://aclanthology.org/2026.findings-emnlp.688.pdf
- Mechanism: orders training reports from simple to complex long-tail cases and replays anchor reports.
- Results on MIMIC-CXR with LLM-RG4 (Table 8):

| Training | Rare-label recall | CE F1 |
|---|---|---|
| Baseline | 14.9 | 58.8 |
| Rare-label replication | 24.6 | 59.4 |
| Inverse-frequency re-sampling | 27.3 | 59.8 |
| PARAC | 43.1 | 61.9 |

- Table 9 perturbs the labels used to order the reports at 10, 20 and 30%. These are not decoder conditions.
- Takes: oversampling as a rare-finding baseline in chest X-ray reports, and a much stronger rival than oversampling.
- Leaves open: no predicted condition was seen in the passages read, so no copying measure. Equal steps were not confirmed.
- Warning: PARAC's failure is **omission** of rare findings (85.1%). The claim is about over-copying. A reviewer will ask whether lowering trust in rare conditions makes omission worse.

### 4. Implicit Counterfactual Data Augmentation, ICDA (abstract and passages)
- URL: https://arxiv.org/abs/2304.13431
- Mechanism: the number of augmented samples for a sample and a class is a constant times the degree of spurious association, divided by the class proportion. Tail and most spurious samples get most.
- Takes: "a formula sets more corrective examples where a class is rare and the false link is strong".
- Leaves open: classifiers and feature space. The amount is a heuristic, not solved from a measured law or a reliability target.

### 5. Kapatsinski, adaptive partial pooling in transformers (known, round 5)
- URL: https://arxiv.org/abs/2602.03980
- Takes the cause: rare contexts pool more.
- Danger to the method: pooling fades with training length, so a law from small runs may not carry over to a longer run.

### 6. SelfCue (known, earlier rounds)
- URL: https://arxiv.org/pdf/2609.31788
- Per-finding matched error rates in CT reports. This is the claim's own baseline.

### 7. Tagged corruption models for grammar correction, Stahlberg and Kumar, 2021 (passages)
- URL: https://arxiv.org/pdf/2105.13318
- Mechanism: corrupts clean text by error type so that the mix matches a chosen distribution. One variant solves the assignment as a minimum-cost flow.
- Result: at pre-training, a uniform mix and mixes matched to a development set differ little (BEA-dev F0.5 52.9 to 53.8 with beam search). Matching matters for adapting to native English.
- Takes: "re-draw synthetic errors on the same clean texts to hit a target count per type".
- Warning: the exact mix may barely matter. That would be a null result for the claim.

### 8. RAFT (passages)
- URL: https://arxiv.org/pdf/2403.10131
- Mixes training examples with and without the right document. The best share varies by dataset (40%, 60%, 100%).
- Takes: "the share of bad context in training is tunable and data-dependent". Leaves open: found by sweep, one global share.

## Lower threat

- **PromptMRG** (passages), https://arxiv.org/pdf/2308.12604: adaptive logit-adjusted loss on the classification branch. About 8% average absolute F1 gain over seven rare diseases. It repairs the classifier, not the decoder's trust. It is a needed baseline or a stated exclusion.
- **SURE-Med** (abstract and passages), https://arxiv.org/abs/2508.01693: weights sentences with low-frequency disease labels more in the decoder loss. No condition noise seen.
- **Contextual speech recognition with difficult negatives** (abstract and passages), https://arxiv.org/abs/1810.12170: puts rare proper nouns and similar-sounding false ones in the listed phrases. This is a rare-item version of "true and false listings", but with no reliability target and no per-item count. A no-list dropout repairs harm to normal speech.
- **Scrambled Text** (abstract), https://arxiv.org/pdf/2409.19735: under-corrupted training data beats over-corrupted; non-uniform character corruption beats uniform. Warns that adding errors beyond the real rate can hurt.
- **Contextual phrase prediction** (passages), https://arxiv.org/abs/2305.12493: trains with true phrases plus distractors. Low relevance.

## Opened or seen, but not usable

- Learning from Imperfect Text Guidance, https://arxiv.org/pdf/2604.23125: only the title page was read. Long-tail classification with noisy labels.
- To Trust or Not to Trust, https://arxiv.org/pdf/2410.14675: downloaded, not read. UNVERIFIED.
- Statistical Counterfactual Augmentation, https://arxiv.org/pdf/2610.22649: downloaded, not read. UNVERIFIED.
- MTAGEC, https://link.springer.com/article/10.1007/s44443-025-00354-2: said to raise the sampling of rare error types by inverse frequency. The page returned 404 to the script. UNVERIFIED, but worth opening by hand: it is the nearest lead on frequency-aware error injection in a generator.
- CXR-LT: named in the brief. No result about conditioned report generation came up, and it was not opened.

## Barzegar et al. (doi 10.1016/j.bspc.2026.110173)

**Outcome: no legal open copy found. How the noise is injected is still unknown.**

- OpenAlex lists it as closed, with no repository full text: https://api.openalex.org/works/doi:10.1016/j.bspc.2026.110173
- Semantic Scholar lists no open PDF and no abstract.
- The Aarhus University page returned 403: https://pure.au.dk/portal/en/publications/enhancing-chest-x-ray-report-generation-with-pathology-guided-pro/
- A web search found no arXiv, SSRN, thesis, slides or code version. Two GitHub searches and two arXiv index queries returned nothing.
- A ResearchGate page exists but was not opened. It may offer a "request full text" button: https://www.researchgate.net/publication/404040119
- From search summaries only (UNVERIFIED): fine-tunes BLIP, uses structured pathology labels as prompts, adds controlled label noise by curriculum learning.
- Full title: "Enhancing chest X-ray report generation with pathology-guided prompts and vision-language shortcut bias mitigation".
- Next step: library access, inter-library loan, or an email to the authors. Ask whether noise is uniform or per label, what the rates are, and whether they depend on classifier errors or label frequency.

## Inferences (my reasoning, not cited results)

- **The success measure may contradict the mechanism.** If trust is one added log-odds shift per finding, lowering it lowers copying of wrong listings and following of right ones together. "Less wrong copying at equal right following" then needs better use of the image, not better-set trust. Either score the trade-off as a whole (log loss, or the full curve of wrong copying against right following), or explain what separates the two.
- **The correction in one line.** With gain = c + w(n)(d_train - c), hitting the deserved value d needs d_train = c + (d - c) / w(n). Present this as algebra, not as the finding.
- **It may be infeasible for the rarest findings.** As w(n) falls, d_train runs to extremes. True listings are capped by the number of reports that have the finding. False listings are not capped, so n and d_train cannot be set freely.
- **Two levers are mixed.** More listings raise n and so w(n). A different true-to-false mix changes d_train. Test each alone.
- **Re-drawing repeats the same images.** Ten draws on five reports are not fifty independent cases. The effective count probably grows more slowly than the listing count.
- **The direction depends on c.** If a rare finding deserves more trust than c, the correction must raise trust. Predict both directions.
- **Baselines a reviewer will expect:** matched noise; oversampling with equal steps; oversampling with errors re-drawn at the matched rate; inverse-frequency noise with no computation; the correction with findings shuffled; a per-finding adjustment after training; PARAC-style ordering. The inverse-frequency one is the most dangerous, because it needs no law.
- **The law must transfer.** Fix c and n0 in the small runs, write down the counts, then train the full run once.

## Limits of this search

- 24 tool calls including the local notes, tool loading and this file. 11 were web searches; two of those also covered Barzegar or speech biasing only.
- Slice Tuner and DART came from my own recall of the field, then were opened and checked. There was no systematic search of data-allocation or imitation-learning work, so closer papers may exist there.
- Most arXiv index queries returned nothing. They were narrow, so that is weak evidence of absence.
- No forward citation search on SelfCue, Slice Tuner or DART.
- "Not seen" means not seen in the passages read.
- Numbers came from automatic text extraction. Check them against the PDFs before citing.
