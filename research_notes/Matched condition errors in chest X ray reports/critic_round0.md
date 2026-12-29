# Critic, round 0: matched condition errors in chest X-ray reports

Checked 2026-12-29. Scored with the anchors in PLAN.md. Items marked **[critic's calculation]** are computed here from files the SelfCue authors released; the authors do not state them in their paper.

## Scores

| Criterion | Score | Reason |
|---|---|---|
| Novelty | 4 | Per-condition matched errors are SelfCue's method. Its released files also hold per-condition copying for clean, matched and out-of-fold training. New: the uniform arm, chest X-ray, small data. |
| Testability | 5 | Refutable, but "track", the reliability measure, the uniform rate and the F1 margin are not fixed. Only the 3-point recall limit is. |
| Feasibility | 7 | Data and compute are within reach. The top of the range equals the 70-hour anchor, and rare conditions give few wrong-condition cases at this size. |
| Value | 5 | Useful to people building condition-guided report models. |
| Publishability | 4 | The nearest evidence goes against the F1 and recall parts. The copying part alone is close to what theory predicts. |
| **Total** | **25** | |

## SelfCue

Opened: [PDF](https://arxiv.org/pdf/2609.31788) (method, experiments, ablations, whole appendix; the introduction and reference list were only searched by keyword) and [code](https://github.com/renjie-liang/SelfCue-CT), commit 57ae2293. The arXiv HTML page was not opened separately.

### Uniform-noise arm
None in the paper, and none among the training sources in the code: `oracle`, `probe`, `mixed`, `xfit`, `mixed_xfit` (`conditional/prepare_cond_records.py`). `probe` flips each true label at that abnormality's own false-positive and false-negative rate.

### Out-of-fold comparison
- Setting: COLIPRI encoder, Llama-3.1-8B, CT-RATE, 18 abnormalities, 1,564 validation volumes. Section 5.3.3 and Table 3. Change when injected per-abnormality noise is replaced by 5-fold cross-fitted predictions, or the reverse for the teacher corpus.
- Training the conditioned model on cross-fitted conditions: F1@0.5 -0.026, F1max -0.021, GREEN -0.017.
- Writing the teacher corpus under injected noise instead of cross-fitted conditions: student F1@0.5 -0.151, F1max -0.063, GREEN -0.013. Abnormalities mentioned per volume: 1.53 instead of 2.25.
- Authors' explanation: "Injected noise is independent of the volume, so nothing in the image tells the student where the condition errs, whereas cross-fitted errors fall on the volumes the probe finds hard." This explains the student result. They give no explanation for the conditioned model's loss.

### Copying against reliability
- Paper: pooled rates only (Table 4). The conditioned model mentions 0.697 of listed, present abnormalities and 0.610 of listed, absent ones. No analysis per condition against reliability.
- Code: `distill/tag_compliance.py` prints copying per finding. `distill/compliance_vs_confidence.py` bins copying by the probe's per-case confidence. `distill/cue_stratified.py` reports copying of wrong conditions per finding, and its docstring asks whether training on noisy conditions makes the model check the cue against the image.
- Released result: `results/analysis/cue_stratified_encprobe_t75.json`. It covers ten training variants, each decoded two ways. This includes **a clean-label arm that the paper does not report**. The earlier note saying no truth-only arm exists is right for the paper and wrong for the repository.

### What the released file shows [critic's calculation]
Predictive value per finding = listed and present / listed. Present counts come from the prevalence in the paper's Table 9 times 1,564, minus the file's `n_silent_pos`; listed-but-absent counts are `n_named_neg`. Spearman correlation over 18 findings, permutation p. Rows are the 30% untagged, no-contrast runs (`*_do30_a0`). Arm meanings are inferred from names in the code.

| Training conditions | Wrong conditions copied | Right conditions copied | Correlation of wrong-copying with predictive value |
|---|---|---|---|
| Clean (`orc`) | 0.880 | 0.918 | -0.08 (p=0.745) |
| Half clean, half matched (`mix`) | 0.592 | 0.689 | 0.72 (p=0.001) |
| Matched only (`probe`) | 0.435 | 0.550 | 0.73 (p=0.001) |
| Out-of-fold, embedding probe (`xfitE`) | 0.503 | 0.600 | 0.65 (p=0.004) |
| Out-of-fold, hidden-state probe (`xfitH`) | 0.503 | 0.585 | 0.61 (p=0.007) |

So the first half of the hypothesis is already visible in chest CT, with a clean-label control.

**Confound: prevalence.** Prevalence and predictive value correlate at 0.79. Partial correlation of wrong-copying with predictive value, prevalence held fixed: matched only 0.52, mixed 0.28, out-of-fold 0.02 and -0.06. With 18 points these are rough. The pattern could be a prior for common findings, not learned trust.

### F1 with real predictions, same released runs
From `metrics_unified.json`, step 4524, embedding-probe conditions at threshold 0.75, no contrast, 1,564 volumes:

| Training conditions | F1@0.5 | F1max |
|---|---|---|
| Clean (`cond_oracle_s2`) | 0.487 | 0.540 |
| Mixed (`cond_mixed_s2`) | 0.433 | 0.511 |
| Matched only (`cond_probe_s2`) | 0.399 | 0.491 |
| Out-of-fold mixed (`cond_mixed_xfit_s2`) | 0.400 | 0.492 |

Clean-label training is best. Copying of right conditions falls from 0.918 to 0.550 with matched-only training. That is not the planned recall measure (it uses the probe's correct listings, not all-true conditions), but it is far beyond 3 points.

### Limits of this evidence
- Chest CT, 8B model, about 24,000 training volumes, one training run per arm in this comparison.
- No uniform arm, so "matched beats uniform" is untested here.
- The noise rates are read from `probing.json`, which the README puts at threshold 0.5, while these tests use 0.75. The authors' own script says the probe lists about 5.9 findings per volume at 0.5 and 2.5 at 0.75. The matched arm was therefore trained on denser errors than it met at test, which may explain part of its F1 loss.

## Chest CT paper, arXiv 2612.21761

Opened: PDF of [2612.21761](https://arxiv.org/abs/2612.21761) (setup, prompt ablation, discussion).
- The report model is trained on true labels throughout. The 10% perturbation is applied to the true labels in the prompt for a "label-assisted ablation", not as a training method.
- Against no prompt, those prompts raise F1 from 0.3226 to 0.7888 and recall from 0.2824 to 0.7457.
- Random corruption is **not** compared with classifier errors by experiment. The authors only state: "random label corruption is not equivalent to classifier errors."
- They say the experiments "do not quantify how often it corrects a mistaken prompt". Future work should "match training and test prompt conditions more closely, test recovery from specific classifier errors". This supports the motivation and also makes the idea an obvious next step.

## Barzegar et al., BSPC 2026

**Noise mechanism UNVERIFIED.** [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S1746809426007275) and [Aarhus University](https://pure.au.dk/portal/en/publications/enhancing-chest-x-ray-report-generation-with-pathology-guided-pro/) returned 403. [Crossref](https://api.crossref.org/works/10.1016/j.bspc.2026.110173) and [OpenAlex](https://api.openalex.org/works/doi:10.1016/j.bspc.2026.110173) confirm title and authors; OpenAlex lists it as closed access; Semantic Scholar holds no abstract. No code turned up. Search summaries say only that BLIP is fine-tuned with class-label prompts, curriculum learning and shortcut-bias mitigation. It is chest X-ray, so if it has a uniform-noise prompt arm, novelty falls further. Library access is needed.

## Extra searches

Three searches (one for Barzegar's title, one on simulated classifier errors in report generation, one on trust per condition) found no closer paper. [Tell Me How Sure You Are](https://arxiv.org/pdf/2611.24351) (abstract read, rest searched by keyword) tells foundation models how uncertain each piece of evidence is, zero-shot, for image classification, with macro-F1 gains up to 26.18 points. It does not train with noise, but it supports a baseline that passes the classifier's confidence. Absence of closer work after three searches is weak evidence.

## Strongest refutation

SelfCue already trains with errors matched per condition. In its released runs, copying of wrong conditions follows predictive value after matched training and not after clean training, while clean training gives the best F1 with real predictions. The copying result is therefore largely known, and the F1 and recall results are likely to fail.

## The one change that would raise the score most

Replace uniform errors as the main comparison with **permuted errors**: the classifier's same per-condition error rates, assigned to the wrong conditions. Then predict in advance that copying follows the assigned rates, not prevalence. This keeps the overall noise the same, breaks the 0.79 tie with prevalence, and tests what SelfCue's data cannot settle. F1 should become a secondary outcome judged against clean-label training, which the current plan includes as the "correct" arm.
