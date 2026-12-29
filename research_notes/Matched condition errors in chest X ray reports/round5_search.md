# Round 5: search for prior work that kills the "trust is partially pooled" claim

Search date: 2026-12-29. Aim: find the paper that makes the claim old or false.

Reading depth:
- **Read**: the main text was read from start to discussion.
- **Passages**: the paper was downloaded and searched by keyword; only the matching passages were read.
- **Abstract**: only the abstract was read.
- **UNVERIFIED**: only a search summary was seen. Do not cite.

## The claim

gain_k = c + w(n_k) * (deserved_k - c), with w(n) = n / (n + n0).

- gain_k: log-odds that listing finding k adds to writing it.
- deserved_k: log diagnostic odds ratio of the training-condition errors for k.
- n_k: number of training reports that listed k.
- c: one trust level shared by all findings.
- c and n0 are fitted on some findings and must predict held-out ones, against a constant-gain rival and a count-only rival, with error rate crossed with count.

## Verdict

| | Shown already? |
|---|---|
| (a) Report generators | Not found. |
| (b) Any trained conditional generator | The behaviour: yes, in a fine-tuned GPT-2 on an artificial language (Kapatsinski 2026). The held-out numerical law for noisy side conditions: not found. |
| (c) Theory | Yes. The formula is the standard partial-pooling estimate from hierarchical regression. |

The general idea is taken. What is left is an application with a stricter test: noisy conditions, an image as competing evidence, error rate crossed with count, and prediction on held-out findings.

## Ranked threats

### 1. Kapatsinski, Transformers perform adaptive partial pooling (read): the main threat
- URL: https://arxiv.org/abs/2602.03980 (v2, 2026)
- Mechanism: a rare context borrows from similar contexts, a frequent one relies on its own data. Equation 1, credited to Gelman and Hill (2007), weights the context's own estimate by its frequency and the other contexts' estimate by how little contexts differ.
- **Equation 1 is the claim's law.** Rearranged, the weight is n / (n + n0), with n0 = variance within a context / variance across contexts. (My rearrangement; the equation was partly garbled in extraction, so check the PDF.)
- Setup: GPT-2 fine-tuned on 1,000 strings per run, 110 new context tokens in two groups, Zipfian counts, 50 datasets per setting. Each token shifts the log-odds of the next word by its own random amount. This is close to "listing token k shifts the log-odds of writing k".
- Results: more pooling in rare contexts (frequency 10 or less). More variety across contexts means less pooling. At epoch 11 the pattern is "qualitatively very similar" to hierarchical regression.
- **Pooling is not fixed; it shrinks with training.** The interaction with frequency peaks around epoch 11 and is no longer significant by epoch 40. The author says it is "not possible to know where this sweet spot is a priori for a given model and corpus". This argues directly against "fixed before training".
- A footnote says the sweet spot disappears on the log-odds scale, but only when observed probabilities of 0 and 1 are included.
- Leaves open: no noisy condition, no error rates, no image or other competing evidence, no free text. The comparison is of regression coefficients. No n0 is fitted on some contexts and tested on others.

### 2. Ali, Kolter and Tibshirani, A Continuous-Time View of Early Stopping for Least Squares (passages): theory
- URL: https://arxiv.org/abs/1810.10082
- Ridge shrinks each direction by s / (s + lambda). Gradient flow stopped at time t shrinks by 1 - exp(-ts). With lambda = 1/t the two behave similarly.
- For a one-hot feature seen n times, s grows in proportion to n, so ridge gives n / (n + n0) at once. (My derivation.)
- It also supplies a rival curve, 1 - exp(-n/n0), and says n0 should fall as training gets longer.
- Leaves open: linear regression only. It shrinks towards zero or the starting point, not towards a shared trust level c.

### 3. Krasheninnikov et al., Implicit meta-learning may lead language models to trust more reliable sources (passages)
- URL: https://arxiv.org/abs/2310.15047 (ICML 2024)
- Fine-tuned language models learn from training data alone how reliable a tag is, and then take up more from text with the reliable tag. The effect grows as the tag's reliability grows (Figure 4a).
- Takes: "source reliability is learned in the weights and followed in proportion".
- Leaves open: two tags, not many. No count per tag varied in the passages read, no pooling across tags, no log-odds law. The outcome is later learning, not copying.

### 4. Aoyama et al., Predicting the Emergence of Induction Heads (known from round 4, not reopened)
- URL: https://arxiv.org/pdf/2511.16893
- Varies frequency and reliability separately and fits a predictive curve for copying strength. This is the nearest design to "error rate crossed with count".
- Leaves open: one pair of values per model, so no pooling between sources inside one model.

### 5. Few-Shot Backdoors in Radiology Report Generation (abstract and passages): nearest in chest X-ray reports
- URL: https://arxiv.org/pdf/2612.43089 (Dec 2026)
- CheXagent-2-3b adapters trained on IU-Xray, a quarter of the studies poisoned. With 32 studies (8 poisoned), triggered reports state cardiomegaly 35.3% of the time against 6.7% on clean images. With 128 studies the triggered rate is 80.6%.
- Takes: in a report generator, trust in a signal grows with its training count.
- Leaves open: one image trigger, one main finding, always reliable, no listed findings. Total studies and poisoned studies grow together. No law.

### 6. Hermann et al., On the Foundations of Shortcut Learning (abstract and passages)
- URL: https://arxiv.org/abs/2310.16228 (ICLR 2024)
- Defines bias as the model's reliance on a feature minus the optimal classifier's reliance. This is the same kind of measure as gain minus deserved.
- Varies how predictive and how easily extracted a feature is. Linear models are nearly unbiased; one nonlinear hidden layer brings bias.
- Leaves open: classifiers with two features. No count per feature in the passages read, no pooling.
- Suggests a rival cause: trust may vary because some finding names are easier to use, not because of count.

### 7. Yang et al., Understanding Rare Spurious Correlations in Neural Networks (abstract and passages): counter-evidence
- URL: https://arxiv.org/abs/2202.05189
- A handful of examples is enough to learn a spurious pattern; scores rise sharply between zero and three examples. In their linear theory the change is a "phase transition", "spontaneous rather than gradual".
- If this carries over, n0 is only a few cases, and almost every finding is past it. The law would then look like "gain = deserved" and could not be tested.
- Leaves open: image classifiers, perfectly reliable patterns.

### 8. Wurgaft et al., In-Context Learning Strategies Emerge Rationally (passages)
- URL: https://arxiv.org/abs/2506.17859
- A Bayesian model with three free parameters predicts transformer behaviour across training and task diversity, with 20% of data held out for validation.
- Takes: "a hierarchical-Bayes account with a few fitted numbers predicts a trained transformer".
- Leaves open: in-context tasks, no source reliability.

## Lower threat

- **REALM** (passages), https://arxiv.org/pdf/2604.17289: learns one expertise value per annotator beside the language model; Spearman correlation with true values about 0.87 in some settings. Explicit parameters, no count law seen.
- **Mixed-effects transformer** (abstract), https://arxiv.org/pdf/2205.01749: builds partial pooling in by design with regularised prefixes. Pooling is imposed, not found. It is a possible remedy to compare with.
- **Class-Balancing Diffusion Models** (passages), https://arxiv.org/pdf/2305.00562: images get worse as class frequency falls; tail classes lose recognisable meaning. Clean labels, no trust measure.
- **Contrastive Conditional-Unconditional Alignment** (abstract and passages), https://arxiv.org/abs/2507.09052: adds sharing from head to tail classes because tail classes overfit. That is the opposite of too much pooling.
- **Overlap Optimization** (abstract and passages), https://arxiv.org/abs/2402.10821: tail-class images overlap with those of other classes. This looks like pooling, but is not modelled that way.
- **DELTA** (passages), https://arxiv.org/pdf/2510.03016: Theorem 4.1 writes the weak-label score as a posterior-weighted mix of clean scores. This confirms the round 4 lead. No finite-count result seen.
- **How Much Do You Trust A Dog?** (more passages than round 4), https://arxiv.org/pdf/2610.32055: rewarding hint-following equally for both sources gives the uninformative source a substantial positive shift. Trust leaks across sources, but because the reward is equal, not because a source is rare.
- **CheXTR** (passages), https://arxiv.org/pdf/2611.40339: reports recall for names with fewer than 1,000 training mentions. No predicted-label condition seen.

## UNVERIFIED leads

- PEBS, https://arxiv.org/pdf/2606.27578: said to apply empirical-Bayes shrinkage per rater to reward models. Downloaded, but the abstract was not read.
- Same Answer, Different Future, https://arxiv.org/html/2611.07913: said to compare trust weight with a Bayesian observer.
- Not All Evidence Is Equal, https://arxiv.org/pdf/2612.02065: title mentions source-sensitive calibration.
- Long-tailed diffusion with head-to-tail transfer (ICLR 2024), https://proceedings.iclr.cc/paper_files/paper/2024/file/7dff60c3db3c0d2f3acf92f13b1b2472-Paper-Conference.pdf
- Principled Long-Tailed Generative Modeling (NeurIPS 2025), https://proceedings.neurips.cc/paper_files/paper/2025/file/9ff5493d7d4a4b4002d67738237abd5b-Paper-Conference.pdf
- Severing Spurious Correlations (ICLR 2025), https://arxiv.org/pdf/2503.18258: said to relate a spurious feature's weak signal to its small share of samples.
- Implicit Meta-Learning in Small Transformer Models, https://openreview.net/pdf?id=rvGeznBEjw
- Barzegar et al. (see report_generation_prior_work.md) is still unread. It is chest X-ray with prompt noise.

## Inferences (my reasoning, not cited results)

- **"Fixed before training" is not what the test does.** If c and n0 are fitted on some findings from a trained decoder, they are known only after training. Either say "predicts held-out findings", or carry c and n0 from one run to a new run with new counts and error rates.
- **n0 depends on the recipe.** Epochs, learning rate and weight decay should all move it. Fix the recipe, and show n0 at two or more training lengths.
- **"Cannot repair" is too strong.** Longer training, oversampling, a higher learning rate for the condition tokens or a per-finding calibration step may all repair it. Say "matching error rates alone does not".
- **n_k may be the wrong count.** The sampling variance of a log odds ratio is about 1/TP + 1/FP + 1/FN + 1/TN. The smallest cell controls it, not the number of listed cases. When error rate is crossed with count, a constant n0 on n_k should fail even if pooling is real. Compare n_k with n_eff = 1 / (that sum).
- **The direction depends on c.** A rare unreliable finding is over-copied only if c is above its deserved value. A rare reliable finding is then under-copied. Predict both; the crossing is the most telling result.
- **c may be zero.** Plain ridge shrinks towards no trust. Pooling towards c needs the decoder to learn a general "copy what is listed" rule. Add a shrink-to-zero rival; the two named rivals do not cover it.
- **Add the exponential rival** 1 - exp(-n/n0). With few findings it may be impossible to tell apart from n / (n + n0). Do not claim the exact shape unless the data separate them.
- **A small n0 kills the test.** Estimate from the smallest planned counts whether w differs visibly from 1.
- **Clean conditions give an infinite deserved value**, as noted in round 4. The law needs a smoothed value.

## Limits of this search

- 23 tool calls including the local notes, tool loading and this file. 11 were web searches; two calls also ran 15 arXiv index queries.
- Several papers were downloaded within one call. No forward citation search on Kapatsinski beyond one web search.
- Most narrow arXiv index queries returned nothing useful. That is weak evidence of absence.
- "Not seen" means not seen in the passages read.
- Numbers came from automatic text extraction. Check them against the PDFs before citing.
