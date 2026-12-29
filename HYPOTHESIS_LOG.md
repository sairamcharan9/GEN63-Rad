# Loop log: hypothesis, score, nearest papers, reason

Rubric, rules and stop conditions are in `PLAN.md`, committed before round 0 and unchanged since. N = novelty, T = testability,
F = feasibility, V = value, P = publishability, 1 to 10 each, total of 50. Every round had its own search and a fresh critic
(Claude Opus 5.6, effort high) that saw two unlabelled versions, "A" and "B". Full notes are in
`research_notes/Matched condition errors in chest X ray reports/`.

**Totals of different critics cannot be compared.** The round 4 version got 34 from one critic and 28 from the next. Only the
two scores within a round decide.

| Round | One change | Best so far (N T F V P = total) | New version (N T F V P = total) | Kept |
|---|---|---|---|---|
| 0 | The user's hypothesis as it stood | - | 4 5 7 5 4 = **25** | start |
| 1 | From "matched errors train better" to "the usual tests of following wrong conditions are biased" | 3 6 7 5 4 = 25 | 5 7 8 6 5 = **31** | yes |
| 2 | Adds a cause: evidence of a same-encoder classifier is counted twice | 4 6 8 5 5 = 28 | 6 7 6 6 6 = **31** | yes |
| 3 | Same cause, but compared at equal image evidence, with a true zero point | 6 5 7 5 4 = 27 | 6 7 6 6 6 = **31** | yes |
| 4 | Outcome becomes trust per finding, predicted from the training errors before training | 6 6 7 6 6 = 31 | 6 8 8 6 6 = **34** | yes |
| 5 | "Trust grows with data" becomes a pooling law with named rivals | 5 6 7 5 5 = 28 | 6 7 6 5 6 = **30** | yes |
| 6 | The law becomes a correction computed before training | 6 7 7 5 5 = 30 | 5 7 6 6 5 = **29** | **no** |

**Why it stopped:** round 6 brought no gain and was the last round the plan allows. Novelty never passed 6; the plan asks for 7.
**Verdict by the plan's own rule: incremental, not novel enough for a full paper on its own.**

## The rounds

**0. Matched against uniform errors.** Training on errors at the classifier's own rate per condition makes copying of wrong
conditions follow its reliability and raises F1.
Nearest: [SelfCue](https://arxiv.org/abs/2609.31788) (September 2026, chest CT) already trains a report decoder this way. The
critic worked out from its [released files](https://github.com/renjie-liang/SelfCue-CT) that copying already follows predictive value after
matched training (correlation 0.73) and not after clean training (-0.08), while clean training had the best F1. Those are the
critic's calculations, one run per arm.

**1. Biased tests.** Real wrong conditions are often written without the condition too, and random flips are repeated less.
Nearest: SelfCue Table 4 compares writing with and without the condition (0.610 against 0.259 for listed but absent findings).
That corrects `round1_search.md`, which says it has no such comparison. [VeriMap](https://arxiv.org/abs/2605.10850) shows
that medical models accept their own errors more readily.

**2. Double counting.** Nearest: [correlation neglect in human-AI teams](https://arxiv.org/abs/2602.14331) and
[double counting in language models](https://arxiv.org/abs/2611.27138) have the mechanism. The critic found the planned zero
point false, because clean labels in the training mix raise trust.
*Independence:* this critic's keyword search returned single lines of two earlier critic files, without scores. Later critics
were told to search named files only.

**3. Double counting at equal image evidence.** Nearest: [Evidence Integration in LLMs](https://arxiv.org/abs/2609.04290) has a
log-odds benchmark and shows that errors matching a model's own are adopted more.
*After the round* the agent found a defect while building it: a same-encoder classifier lists a finding by a fixed cut on what
the decoder already sees, so there are no comparable unlisted cases, and few samples inflate the index. It was removed from the code.

**4. Trust predicted before training.** Listing a finding should add log[sens(1-FPR) / (FPR(1-sens))] to the log-odds of
writing it, less with little data. Nearest: [How Much Do You Trust A Dog?](https://arxiv.org/abs/2610.32055) uses the same kind of
benchmark for hints given to language models. [DCP-PD](https://arxiv.org/abs/2604.10437) reports "cue neglect" in chest CT reports.

**5. Pooling law.** gain = c + w(n)(deserved - c), w(n) = n/(n+n0): rare findings borrow trust from common ones.
Nearest: [Transformers perform adaptive partial pooling](https://arxiv.org/abs/2602.03980) shows this in a fine-tuned GPT-2 and
says the best point cannot be known beforehand. The formula is standard hierarchical regression.

**6. Correction from the law.** Nearest: [Stochastic Conditional Diffusion Models](https://arxiv.org/abs/2402.16506) already corrupts
conditions on a schedule set by class rarity; [Slice Tuner](https://arxiv.org/abs/2003.04549) and
[DART](https://arxiv.org/abs/1703.09327) have the budget idea. The critic also showed that its two targets work against each other.

## Changes outside the score

- The full literature report arrived after round 2 and replaced the excerpt from round 3 on. It does not mention SelfCue or ConDiff.
- The critic of round 6, unlike the others, was given the pilot figures, for both versions.
- One paper that could lower every score is unread: Barzegar et al., [doi 10.1016/j.bspc.2026.110173](https://doi.org/10.1016/j.bspc.2026.110173),
  chest X-ray reports with pathology prompts and, by a search summary, label noise. No legal open copy was found.
