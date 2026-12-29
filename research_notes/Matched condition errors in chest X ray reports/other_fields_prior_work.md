# Prior work outside radiology on training with matched upstream errors

Search date: 2026-12-29. "Read" below means the paper's text was opened. Most PDFs were read as extracted text around keyword matches, not cover to cover. Table rows were re-aligned by hand where the extraction scrambled them; those cases are marked. Check the marked numbers against the PDF before citing them in a paper.

## Cascaded systems: do they compare matched and uniform noise, and what do they find?

### Takeaway
The recipe (estimate the upstream error distribution, inject it when training the downstream model) is well known in OCR and speech. Direct matched-versus-random comparisons exist. Results are mixed: small to moderate gains in some papers, none or a loss in others.

### Cited Findings
- Namysl, Behnke, Köhler (2021), OCR then sequence labelling. Compares a "vanilla" error model (uniform replacement probability), an OCR confusion matrix, and a seq2seq error generator trained on real OCR output. On English CoNLL 2003 with the augmentation loss, F1 over the original text and four noisy sets: vanilla 92.39 / 85.59 / 88.01 / 88.65 / 91.93; confusion matrix 92.56 / 85.29 / 88.62 / 89.19 / 92.04; token-level seq2seq 92.76 / 85.38 / 89.39 / 89.99 / 92.37 (rows re-aligned by hand). — [Namysl et al.](https://arxiv.org/pdf/2105.11872)
- Same paper: on human-generated errors (transfer, not matched), vanilla 90.77 and confusion matrix 90.82 are the same within error with the augmentation loss (rows re-aligned by hand). — [Namysl et al.](https://arxiv.org/pdf/2105.11872)
- Cui et al. (AAAI 2021 copyright notice), ASR then translation or language understanding. Compares similar-sounding substitution (RS), substitution from counted real confusion pairs (SS), and GPT-2 fine-tuned on clean/ASR pairs. Translation BLEU on ASR output, En-Zh CoVoST-v2: clean 28.2, RS 28.2, SS 29.7, GPT-2 30.8. MSLT En-De: 13.9, 13.7, 14.3, 20.2. — [Cui et al.](https://ar5iv.labs.arxiv.org/html/2103.13610)
- Same paper: on DSTC2-live, the confusion-pair method (82.5 accuracy) is worse than clean training (84.2); the GPT-2 generator reaches 85.2. On FSC, training on real ASR output reaches 98.5 against 97.0 for the generator. — [Cui et al.](https://ar5iv.labs.arxiv.org/html/2103.13610)
- Same paper: it does not directly measure how closely the generated errors match real ones. — [Cui et al.](https://ar5iv.labs.arxiv.org/html/2103.13610)
- Simonnet et al., "Simulating ASR errors for training SLU systems". Confusability-based substitution against naive random word substitution, 20% of words corrupted in the simulations. Concept/value error rate on ASR test: manual only 36.2 (neural) / 31.6 (CRF); manual + confusable noise 28.1 / 27.7; manual + naive noise 28.8 / 30.3; real ASR 28.3 / 25.1; manual + real ASR 25.8 / 25.3 (rows re-aligned by hand, consistent with the paper's prose). I did not confirm that the naive set also uses 20%. — [Simonnet et al.](https://aclanthology.org/L18-1499.pdf)
- Sperber, Niehues, Waibel (2017), ASR then translation. Uniform and unigram substitution noise give similar gains. The best training noise is much smaller than the test noise; a noise parameter of 0.4, close to the test WER, gives "rather poor" results. Fine-tuning on actual ASR 1-best output gives 32.55 BLEU, also called rather poor. More realistic error-type proportions gave no noticeable improvement. — [Sperber et al.](https://aclanthology.org/2017.iwslt-1.13.pdf)
- Zhong and Chen (NAACL 2021), entities then relations. Training the relation model on 10-way jackknifed predicted entities is slightly worse than training on gold entities: relation F1 63.9 against 64.8 (ACE05) and 48.1 against 49.7 (SciERC), tested with predicted entities. — [Zhong and Chen](https://arxiv.org/abs/2010.12812)
- Ho et al., cascaded diffusion. Corrupting the conditioning input of the second-stage generator ("conditioning augmentation") is described as critical to sample quality. The corruption is generic Gaussian noise or blur, not fitted to the first stage's errors. — [Ho et al.](https://arxiv.org/pdf/2106.15282)
- Teng, Zhang, Saitoh (arXiv 2609.20839), visual speech phonemes then text. Curriculum from uniform synthetic insertions, deletions and substitutions to recognizer-generated phoneme sequences built with K-fold training. The abstract reports WER falling from 30.3% to 29.7% on LRS3. Only keyword passages were read. — [Teng et al.](https://arxiv.org/pdf/2609.20839)

### Inferences
- A paper whose main claim is "matched noise beats uniform noise" would be an application of Namysl et al. and Cui et al.
- Sperber et al. and Zhong and Chen are direct warnings that matching the error rate, or using real out-of-fold predictions, may not help. A null result here would not be surprising.
- None of these papers uses a multi-label condition vector with a separate error rate per label feeding a free-text generator.

### Gaps
- Table-to-text with matched attribute noise: one search, nothing direct found.
- Jackknifing in dependency parsing (Agić and Schluter 2017) was seen only as a citation inside Zhong and Chen; not opened.
- Namysl et al. 2020 (the original confusion-matrix training paper) was seen only through the 2021 paper; not opened.

## Theory: does reliance or copying track per-feature reliability?

### Takeaway
I found no paper that measures copy rate per condition against that condition's predictive value. Two language-model papers show coarser versions: reliance falls as the global noise rate rises, and models take up more from a source that was reliable in training.

### Cited Findings
- Krasheninnikov et al. (v1 2023, v4 July 2024): after fine-tuning in which one tagged source is always reliable and another never is, the model internalizes new statements more from the reliable-looking source, even when both are then right 50% of the time. Shown in pretrained and from-scratch models and a vision task. The main setup is binary. — [Krasheninnikov et al.](https://arxiv.org/abs/2310.15047)
- Koh et al., concept bottleneck models. The independent model trains the label predictor on true concepts; the sequential model trains it on predicted concepts. Knee X-ray (OAI) RMSE: independent 0.435±0.024, sequential 0.418±0.004, joint 0.418±0.004. CUB error: independent 0.240±0.012, sequential 0.243±0.006, joint 0.199±0.006. — [Koh et al.](https://arxiv.org/pdf/2007.04612)
- Same paper: it states that the independent model may be expected to do worse at test time because it receives predicted concepts, a different distribution from its training input. The reverse holds when all concepts are replaced by true values. — [Koh et al.](https://arxiv.org/pdf/2007.04612)

### Inferences
- Under log loss with errors independent of the image given the true label, the Bayes-optimal decoder weights each condition by its likelihood ratio, so reliance tracking predictive value is the expected outcome, not a surprise. This is my reasoning, not a cited result. A reviewer can make the same argument.
- The measurable open part is whether a real decoder reaches this per-class calibration, and how far it deviates for rare classes.
- Koh et al. is the closest structural match in imaging: sequential training is training on the real upstream errors, and it gains little over true-concept training on OAI (the intervals overlap).

### Gaps
- Wolpert's stacking paper, scheduled sampling, and learning with privileged information were not opened. Treat them as unverified background.
- No paper found with the exact statement "copy rate equals predictive value of the condition". The search was limited, so this is not proof of absence.
- Concept bottleneck papers on noisy or intervened concepts beyond Koh et al. appeared in search results but were not opened.

## LLM, RAG and VLM work

### Takeaway
Controlled pretraining work shows that noise in the context during training lowers reliance on context. It varies one global noise rate, not one rate per source or attribute.

### Cited Findings
- Kim et al. (arXiv 2510.02370, v3 April 2026): attribute values in the leading paragraph are randomized at 1%, 5% or 10%. In-context utilization at the end of training falls from 84.0% to 63.9% to 57.4% (Zipfian corpus) and from 31.5% to 16.8% to 14.1% (uniform corpus). — [Kim et al.](https://arxiv.org/html/2510.02370v3)
- Same paper: preference for stored knowledge follows the model's confidence only when noise is combined with a skewed distribution. No per-source or per-attribute reliability results. Main experiments use synthetic biographies and an 8-layer GPT-2-style model. — [Kim et al.](https://arxiv.org/html/2510.02370v3)

### Inferences
- "Reliance falls with noise in training" is known. "Reliance separates by class inside one model, following per-class error rates" is not shown by this paper.

### Gaps
- No paper found that trains a retrieval-augmented model with retrieval noise fitted to the real retriever and compares it with uniform noise. One search only.
- No paper found that trains a VLM with simulated classifier errors in the prompt and measures copying. One search only; radiology was out of scope here.
- "Whose Facts Win?" (arXiv 2601.03746) and "To Trust or Not to Trust?" (arXiv 2410.14675) appeared in search results but were not opened; unverified.

## Instance-dependent versus class-conditional error simulation

### Takeaway
It is already shown that class-conditional flipping is a less faithful simulation of real label errors than input-dependent simulation. The evidence is about label noise for classifiers, not conditions for a generator.

### Cited Findings
- Gu et al. (2021): mean total variation distance to real human labels on CIFAR10-H at low / medium / high noise: independent flipping 0.207 / 0.335 / 0.787; class-conditional 0.196 / 0.320 / 0.766; pseudo-label simulation 0.180 / 0.301 / 0.742. — [Gu et al.](https://arxiv.org/pdf/2107.11413)
- Same paper: random flipping lacks dependence on the example even when the transition matrix is class-conditional, whereas real errors concentrate on harder examples. — [Gu et al.](https://arxiv.org/pdf/2107.11413)
- In Cui et al., context-dependent generated noise beats confusion-pair substitution on every reported set. — [Cui et al.](https://ar5iv.labs.arxiv.org/html/2103.13610)

### Inferences
- Class-conditional matching closes only a small part of the gap to real labels in Gu et al. (0.207 to 0.196, against 0.180 for the input-dependent simulation).
- For a classifier and decoder that share an encoder, class-conditional simulation teaches the decoder that condition errors are independent of the image. Real errors are not, so the decoder may double count the same visual evidence. This is my reasoning; I found no paper that tests it.
- A strong baseline is therefore out-of-fold real predictions, or errors sampled from the classifier's own score for that image.

### Gaps
- No paper found that isolates errors correlated through shared encoder features in a conditional generator.

## Do features predicted from the same frozen encoder add nothing, so gains shrink with data?

### Takeaway
One theory paper proves the closest version: processing helps for finite samples, and the gain goes to zero as training data grows. It covers binary classification, not generation.

### Cited Findings
- Turgeman and Tirer (Dec 2025, v2 June 2026): the data processing inequality rules out gains for the optimal Bayes classifier. For any finite training set in their high-dimensional binary setup, some pre-classification processing lowers the error. — [Turgeman and Tirer](https://arxiv.org/abs/2512.21315v1)
- Same paper: the gain falls monotonically toward zero once the training set is large, but is not monotonic overall (it is also zero with no data and peaks in between). More imbalanced training data gives a larger gain in the regime studied. — [Turgeman and Tirer](https://arxiv.org/pdf/2512.21315)
- Koh et al. prove, for well-specified linear regression, that the independent bottleneck has lower asymptotic excess error than the standard model when concepts are few relative to the input dimension and have low noise. On OAI, the sequential bottleneck with about 25% of the data performs similarly to the standard model. — [Koh et al.](https://arxiv.org/pdf/2007.04612)

### Inferences
- If the condition is a function of the same frozen features the decoder sees, any gain is about ease of learning or extra label supervision, not new information about the image. The classifier's training labels do add information at training time.
- A learning curve over training set size is the natural test. The theory allows a rise before the fall, so a single small-data comparison cannot settle it.

### Gaps
- No result found for text generation or for a decoder with cross-attention to the same encoder.

## Method notes

- Opened: every paper with a link above.
- Failed: the HAL copy of Simonnet et al. refused access, so the ACL Anthology copy was used. Four final arXiv API searches returned nothing because of a local text-processing error, so they are not evidence of absence.
- Coverage is limited to about eleven web searches. OpenReview, Interspeech and ICASSP were not searched directly.
