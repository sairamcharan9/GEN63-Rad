# Plan: does the literature report give GEN63-Rad a novel hypothesis?

The brief arrived cut off in the middle of its step 2 ("novelty, test"). **Everything below the line
"Chosen by the agent" is therefore the agent's choice, not the user's.** It was written and committed before
the first round and is not changed afterwards.

## Done means

1. The brief is read in full and each thing it asks for is answered in the report.
2. Condition input, error injection, copy and finding measures are in the code. The baseline is still the default.
3. A smoke run of both paths was executed and its output is shown.
4. `HYPOTHESIS_LOG.md` has every round: hypothesis, score, nearest papers, reason, and why the loop stopped.
5. The report opens with a clear verdict, has checked and linked citations, and an experiment that can fail.
6. No projected or synthetic number is given as a measured result.
7. The model and effort that ran are stated.

---
Chosen by the agent

## Scoring sheet (fixed before round 0)

Five criteria, 1 to 10 each, 50 in total. Scores between the anchors are allowed.

| Criterion | 2 | 5 | 8 | 10 |
|---|---|---|---|---|
| Novelty | A paper already tests this claim | Known method, new setting; a reviewer would call it an application | No paper found that states or tests the claim; nearest work differs in the mechanism, not only the data | New question or result that changes how a neighbouring field sees it |
| Testability | No result would refute it | Refutable, but the outcome depends on free choices | Fixed prediction, comparison, test and refuting result | Also a number predicted in advance, and rival explanations separated by controls |
| Feasibility | Needs data or compute the user cannot get | Possible with new access or over 200 A100 hours | Open or requested data, at most about 70 A100 hours | Core test runs on open data in under 10 A100 hours |
| Value | Nobody would act on it | Useful to people building this kind of model | Changes how condition-guided report models are trained, tested or trusted | Changes clinical practice or evaluation standards |
| Publishability | Not publishable | Workshop or short paper | Full paper at a good venue if the result holds, and still a paper if it does not | Top venue whichever way it comes out |

## Rules of the loop

- **Round 0** scores the user's current hypothesis as it stands.
- **Each later round** changes one thing. First a search for the prior work most likely to kill the new version,
  then a **fresh critic** that did not write it, tries to refute it, and scores it.
- The critic scores the best version so far and the new one side by side, as "A" and "B", without being told which is
  which or what earlier critics gave. This keeps a mild critic from passing for progress.
- **Keep** the change only if its total is higher than the other version's from the same critic and novelty is not lower.
- **Stop** when (a) the best version survives a serious attempt to refute it, with novelty at least 7 and a total of
  at least 35; or (b) two rounds in a row bring no gain; or (c) novelty is 3 or lower and no revision left to try
  would raise it; at the latest after round 6.
- **Verdict:** "novel" needs novelty of at least 7 from the last critic. 5 or 6 is "incremental, not novel enough for a
  full paper on its own". 4 or lower is "not novel".
- A paper counts only if its page was opened. Unopened ones are listed as unverified.

## Limits kept

No paid or cloud GPU, no accounts, nothing sent or published, no push by the agent.
The 0.82 AUC in older documents is projected and is never used as a result.
