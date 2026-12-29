# Round 4: search for prior work that kills the "trust is predictable before training" claim

Search date: 2026-12-29. Aim: find the paper that makes the claim old or false.

Reading depth:
- **Passages**: the paper's text was opened and searched by keyword; the relevant passages were read, not the whole paper.
- **Abstract**: only the abstract was read.
- **Page summary**: the page was opened, but read through an automatic summary.
- **UNVERIFIED**: only a search summary was seen. Do not cite.

## The claim

1. **Law.** In log-odds, listing finding k raises the chance that the report states it by log(sensitivity_k / false-positive rate_k) of the errors in the training conditions, once there are enough listed cases.
2. **Shrinkage.** With little data the rise is a predictable fraction of that.
3. **Consequence.** Small-data chest X-ray decoders under-follow correct conditions rather than over-follow wrong ones, so part of the "classifier error" loss is the decoder's.
4. **Control.** Permuted error rates separate this from how common a finding is.

## Verdict

| | Shown already? |
|---|---|
| (a) Report generators | The law: not found. Direction only: SelfCue's wrong-condition copying rises with predictive value. |
| (b) Any trained conditional generator | The per-condition law with shrinkage: not found. Two strong parts exist: Bayes computed from the training distribution predicts a trained transformer's behaviour, and hints act as a near-constant log-odds shift. |
| (c) Theory | Part 1: yes, in substance. The formula is a direct use of Bayes' rule and is already written down for hints. Part 2: no formula found. |

The claim is not dead as an experiment. The formula itself cannot be sold as new. Parts 2 to 4 are where any novelty sits.

## Ranked threats

### 1. Guo et al., How Much Do You Trust A Dog? (passages)
- URL: https://arxiv.org/pdf/2610.32055 (v2, 26 Oct 2026)
- Mechanism: a hint is modelled as an "exponential tilt", an approximately constant shift in the hinted answer's log-odds. The Bayesian benchmark for a source that is right with probability r on four-choice questions is log(3r/(1-r)).
- **That benchmark is the claim's formula.** Sensitivity is r, the false-positive rate for one given wrong option is (1-r)/3, and the ratio is 3r/(1-r). (My derivation.)
- Results: slopes of hinted on unhinted log-odds lie between 0.916 and 1.094. Raising declared accuracy from 5% to 95% moves the shift by 1.46 (Qwen) and 0.40 (Gemma), against 5.89 for Bayes. Shifts stay positive at chance and below.
- A controlled transformer experiment rewards hint-following equally for an informative and an uninformative source. The uninformative source still gains a substantial positive shift; the informative one stays stronger.
- Leaves open: reliability is stated in the prompt, not learned from training errors, in the main tests. No per-condition error rates, no sample-size law, no image, no free-text generator. I read the summary of the controlled experiment, not its full section.
- Warning: the failure found here is over-following of unreliable sources, the opposite of part 3.

### 2. Feder and Urbanke, Learning Source Structure: Bayesian Prediction with Transformers (passages)
- URL: https://arxiv.org/pdf/2610.18725 (13 Oct 2026)
- Mechanism: the Bayesian predictor that knows the source family and prior is the unique minimiser of the training loss. It is computed from the family alone and used as a "quantitative, falsifiable reference".
- Results: loss outside the training family, predicted 2.237 bits, measured 2.309. Extra loss when two components change, predicted 0.345, measured 0.350. Copying appears where Bayes says it should: gain 0.262 predicted, 0.263 measured, at one setting.
- This takes the general idea "how a trained generator behaves can be predicted from its training distribution alone".
- Leaves open: synthetic Markov sequences, no side condition, no noisy hints or per-source error rates seen. Large-training regime; the authors say hidden structure needs more layers and training.

### 3. Na et al., Label-Noise Robust Diffusion Models, TDSM (passages)
- URL: https://arxiv.org/abs/2402.17517 (ICLR 2024)
- Theorem 1: the noisy-label conditional score is a convex combination of clean-label conditional scores. Proposition 2: under class-conditional noise the weights are p(Y = y | noisy label, x_t).
- So a generator trained on noisy conditions is already known to converge to a posterior-weighted mixture. Applying Bayes' rule to that weight gives the claim's log ratio. (My derivation; the paper does not write it that way in the passages read.)
- Leaves open: images, one label at a time. The aim is to undo the noise, not to predict following. No measure of following against noise rate per class seen, and no finite-data result seen.

### 4. SelfCue released file (first part of the file opened this round; trend known from earlier)
- URL: https://raw.githubusercontent.com/renjie-liang/SelfCue-CT/main/results/analysis/cue_stratified_encprobe_t75.json
- Already gives compliance and false-follow for each finding, so anyone can test the law on it.
- The first model in the file, `orc_do00_a0`, has macro compliance 0.934 and false-follow 0.900. The name suggests true-label training with no dropout; I did not confirm that.
- Leaves open: predictive value mixes the error rates with how common a finding is. No permuted rates, no log-odds law, no size curve.
- Warning: with near-clean training conditions, wrong conditions are copied almost always. "Under-follow, not over-follow" can only hold for some training mixes.

### 5. Aoyama et al., Predicting the Emergence of Induction Heads (passages)
- URL: https://arxiv.org/pdf/2511.16893 (v3, ICML 2026)
- Mechanism: whether a language model learns to copy depends on two training-data figures, the frequency and the reliability of repeated token pairs. A fitted model predicts copying strength with MSE 0.019. Copying is more than twice as sensitive to reliability as to frequency.
- This is the closest thing found to "enough cases, times reliability, decides trust", and it varies the two separately.
- Leaves open: a fitted curve, not a Bayes law. It scores an attention pattern, not log-odds of stating a finding. One pair of values per model, not many reliabilities inside one model.

### 6. BASIL (page summary, first 100,000 of 133,565 characters)
- URL: https://arxiv.org/html/2508.16846v4
- Compares a model's stated belief with the Bayes posterior built from its own stated prior and likelihoods. The main error is a change in RMSE, not log-odds; a separate descriptive measure uses log-odds.
- Finds both over-updating and under-updating.
- Leaves open: prompted text models. No training on sources of known reliability and no prediction before training.
- Low threat. Cite it for "distance from the Bayes posterior".

### 7. Emergent Bayesian Behaviour and Optimal Cue Combination in LLMs (passages)
- URL: https://arxiv.org/pdf/2512.02719
- Compares text and image cue weighting with a Bayes-optimal combiner. Some models fail to down-weight the weaker modality.
- Leaves open: no training on the cues, continuous estimates, no error rates per condition.

## Lower threat

- **In-Context Black-Box Optimization with Unreliable Feedback** (passages), https://arxiv.org/pdf/2605.06187: a transformer trained on sources of varying reliability infers reliability from context. Not stored per source in the weights.
- **Failing to See or Failing to Know?** (abstract), https://arxiv.org/abs/2607.04683: attributes VLM errors to stages. No upstream classifier.
- **To See or To Please** (abstract), https://arxiv.org/abs/2603.18373: splits VLM failures into stages. No upstream classifier.
- **DCP-PD** (known, see round 2; not reopened): training on the classifier's own predictions gave the same F1 as no cue, which the authors call "cue neglect". This already names under-following in a report generator, so part 3's direction is not new.

## UNVERIFIED leads

- DELTA, https://arxiv.org/pdf/2510.03016: said to write the imprecise-label score as a posterior-weighted mixture, like TDSM. Downloaded; passages not confirmed.
- Robust Learning of Diffusion Models with Extremely Noisy Conditions, https://arxiv.org/html/2510.10149v1: said to measure control per class.
- Unspoken Hints, https://arxiv.org/pdf/2509.26041: said to report accuracy drops with wrong hints.
- On the identifiability of the log-likelihood ratio in in-context learning, https://arxiv.org/pdf/2603.10573: said to show the ratio is the needed statistic. Title not confirmed.
- Partially Correlated Verifier Cascades, https://arxiv.org/pdf/2607.13918: title mentions log-odds and reliability.
- Unconditional Priors Matter, https://arxiv.org/html/2503.20240v3: said to discuss limited data and condition dropout.

## Searched with nothing direct found

- Oracle-versus-predicted gap split between classifier and report decoder: one web search, one arXiv index query.
- The same split in cascaded speech translation: one arXiv index query. In tool use: one web search. Table-to-text was not searched on its own.
- Guidance or condition-dropout theory linking following strength to cases per condition: one web search.
- Several narrow arXiv index queries returned nothing. They were probably too narrow, so they are weak evidence.

## Inferences (my reasoning, not cited results)

- **A reviewer can derive part 1 in two lines.** For a decoder trained to log loss, with flips independent of the image given the truth, Bayes' rule gives posterior log-odds = image log-odds + log(sensitivity / false-positive rate). Present it as the reference, not the finding.
- **State the baseline.** The formula is the shift against no condition given. Against "condition given but k not listed", the shift is the log diagnostic odds ratio, which adds log((1 - false-positive rate) / (1 - sensitivity)). Mixing the two will look like a failure of the law.
- **"Truth" is the training report's label.** If a listed finding is true but the report omits it, the relevant rates are against the report, not the image.
- **The training mix changes the rates.** Plain and true-label prompts mixed in raise the effective sensitivity and lower the effective false-positive rate. Compute both on the full mix.
- **Clean conditions make the formula infinite.** The claim needs a stated behaviour for a zero false-positive rate.
- **Greedy decoding breaks the law.** It turns probabilities into yes or no. Measure token probabilities or sampled reports.
- **Permuting does not hold everything fixed.** Listed cases number prevalence × sensitivity + (1 - prevalence) × false-positive rate, so moving a false-positive rate also changes how many listed cases there are. That is the shrinkage variable. Match or model that count.
- **Part 2 needs its fraction fixed in advance.** If the fraction is fitted after training, nothing was predicted before training. Fit it on some findings or one data size, then predict the others.
- **Part 3 needs both rates against the Bayes value.** Low following of correct conditions alone does not show under-following; the optimum may also be low.

## Limits of this search

- 26 tool calls, including tool loading, the local notes and this file. 10 were web searches. No forward citation search.
- OpenReview and speech venues were not searched directly.
- "Not seen" means not seen in the passages read.
- Numbers came from automatic text extraction. Check them against the PDFs before citing.
