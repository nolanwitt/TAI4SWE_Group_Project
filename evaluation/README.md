# Evaluation

An independent evaluation of the MCI detector. It reads the committed predictions in `../detector/runs/` and
recomputes every metric with its own code. It doesn't import anything from `detector/` and makes no model
calls, so it runs on any machine without a GPU.

```
pip install pandas numpy scipy statsmodels scikit-learn pyarrow huggingface_hub
python eval_detection.py     # Q1/Q2 -> results/detection.md, results/detection_metrics.csv
python eval_drift.py         # Q3    -> results/drift.md
python eval_validity.py      # Q4    -> results/validity.md (downloads AIDev v4 pull_request.parquet, ~360 MB, once)
python -m unittest discover tests
```

Each report ends with a **check against the slides**: every number on slides 7–9 and in `detector/FROZEN.md`
is recomputed and compared. **73 of 73 match.** Three numbers matched only after finding which definition the
slides used. All three are noted in the reports:

- Few-shot F1 counts its 2 truncated replies as `aligned`. Dropping them instead changes F1 by at most 0.003.
- "49 of 115 partial PRs caught" means labeled exactly `partial`. The frozen v2 flags 64 of the 115 in some way.
- The empty-diff p = 0.06 on slide 8 tests the whole diff-status mix. Testing the empty-diff share directly
  gives p = 0.009, which still doesn't survive the multiple-comparison correction.

## What this adds beyond the slides

| | |
|---|---|
| Uncertainty | 95% bootstrap CIs on every F1, type accuracy and AUC; Wilson CIs on rates; CIs on medians |
| Paired tests | frozen v2 vs every other system on the same PRs: paired-bootstrap ΔF1 and exact McNemar |
| Types | macro-F1 (promised on slide 6, never reported), per-type P/R/F1, type confusion matrix, accuracy on flagged PRs only |
| Agreement | 3-class confusion, Cohen's kappa and weighted kappa |
| Ranking | ROC-AUC and average precision of the LLM's `mci_score` vs the embedding distance |
| Drift | per-type follow-up tests, Cramér's V, agent-adjusted ORs with CIs, the type shift without empty-diff PRs, Holm/Bonferroni over all 14 tests |
| Validity | partial and misaligned analysed separately, logistic regression with agent fixed effects, agent-adjusted merge-time regression, readable-only and non-empty-only versions |

## Findings worth putting on the slides

**Detection (Q1/Q2)**
- On readable diffs, the frozen v2 beats the embedding baseline by **ΔF1 +0.16 [+0.08, +0.24]** (McNemar
  p ≈ 1e-18) and v1 by +0.12 [+0.05, +0.19]. Against few-shot it's a tie: +0.01 [−0.05, +0.06].
- On all PRs with the paper's definition, **no system beats the empty-diff rule**. v2 vs the rule is ΔF1
  −0.005 [−0.04, +0.03].
- The weak spot is readable diffs with the paper's definition (misaligned only, 32 PRs). v2 scores F1
  **0.353 [0.21, 0.49]**, no better than the embedding (0.341). Slide 7 leaves this column out.
- **8-type macro-F1 is 0.289** against an accuracy of 0.582. Accuracy is high because phantom_changes, the
  largest type, is easy (F1 0.90). Most other types are near 0: placeholder 0.17, and overstated, vague and
  other_mixed all 0.00. When the detector does flag a PR, it names the right type 73% of the time. The 123 type
  errors split about evenly: 59 PRs it missed entirely and 64 it flagged with the wrong type. Most of the wrong
  types are placeholder PRs called phantom (22) or understated (14).
- 3-class agreement with the humans: kappa 0.65 on all PRs (substantial), 0.40 on readable diffs (moderate).

**Drift (Q3):** the slide's conclusion holds. The flag rate is unchanged (−0.3 points [−3.4, +2.9]), and only
the type shift survives the Holm correction. The shift is small (Cramér's V 0.16). It comes from phantom_changes
rising (16% → 28% of flagged) and understated_scope falling (62% → 51%). Without empty-diff PRs it weakens to
p = 0.03, so roughly half of it is the rise in empty-diff PRs.

**Validity (Q4): the slide 9 headline needs one correction.** "Adjusted for agent, a flag no longer predicts
rejection" (OR 0.94) is true only for partial and misaligned combined. Analysed separately, the two groups go
in opposite directions and cancel out:
- A **misaligned** verdict does predict rejection: OR **0.46 [0.35, 0.61]**, p ≈ 1e-7, adjusted for agent.
  Most of that is empty-diff PRs. On readable diffs it's OR 0.87, not significant.
- A **partial** verdict is accepted slightly *more* often than aligned: OR 1.34 [1.08, 1.66].
- The merge-time effect comes mostly from **partial**: +157% merge time, adjusted for agent (median 7.8 h vs
  0.2 h). Misaligned PRs merge only +40% slower (median 0.8 h).

Suggested wording for slide 9: *"Misaligned verdicts predict rejection, mostly through empty-diff PRs; partial
verdicts predict slower merges but not rejection."*

## Files

| file | what |
|---|---|
| `common.py` | run loader (latest row per PR), the dev/test split, label and type definitions |
| `stats_utils.py` | P/R/F1, bootstrap, McNemar, Wilson, chi-square + Cramér's V, Mantel-Haenszel (statsmodels), Holm |
| `eval_detection.py` | Q1/Q2 on the 649 test PRs; the embedding threshold is refit on dev only |
| `eval_drift.py` | Q3, before vs after samples |
| `eval_validity.py` | Q4, on the random samples and on the 974 |
| `tests/` | metrics checked against scikit-learn; split sizes; run files load |
| `results/` | the generated reports (committed) |
| `cache/` | AIDev outcome subset (gitignored) |
