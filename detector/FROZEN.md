# Frozen detector (2026-11-19)

The detector used for the new AIDev sample (Q3 drift, validity check) is **prompt v2, zero-shot**. Do not
edit `prompt_v2.md` or `prompts.py` (a test checks the prompt hash); a change is a new prompt version and
needs re-scoring on the test split.

| setting | value |
|---|---|
| prompt | `prompt_v2.md`, hash `c4e29f4087ed` (the `run.py` default) |
| input | description + diff summary + changed-file list + diff, built by `prompts.py` |
| model | `gpt-oss-20b-MXFP4.gguf`, llama.cpp `b12242-3b4d6ab3f`, details in `RUN_ENV.md` |
| context / reply cap | 65536 / 4096 tokens; diffs cut by whole lines to fit |
| reasoning | `medium` |
| sampling | server default temperature 1.0, top-p 1.0, no seed |
| output | JSON schema enforced: `alignment`, `mci_type`, `mci_score`, `evidence` |

Run it on new data (same JSONL format as `data/prmci_pairs.jsonl`; `label` may be missing):

```
python run.py --name frozen_aidev --data <path/to/sample.jsonl>
```

Run long jobs in their own terminal (not from inside Claude Code, which can stop background jobs when RAM
is low). A rerun of the same command resumes.

## Why v2 zero-shot

Prompts were developed on a fixed dev split (`score.split_of`: 325 PRs) and compared on the 649 test PRs
none of them had seen. F1 on test:

| | v1 | **v2** | v2 few-shot | embedding |
|---|---|---|---|---|
| Full, high = partial + misaligned | 0.780 | **0.819** | 0.817 | 0.713 |
| Readable-diff, high = partial + misaligned | 0.525 | **0.640** | 0.633 | 0.479 |
| Full, high = misaligned (paper's definition) | 0.886 | 0.873 | 0.886 | 0.835 |
| Readable-diff, high = misaligned (32 PRs) | 0.444 | 0.353 | 0.291 | 0.341 |
| 8-type accuracy (human non-aligned PRs) | 0.517 | 0.582 | 0.590 | n/a |
| partial PRs caught / 115 | 30 | 49 | 58 | n/a |
| aligned PRs flagged / 355 | 33 | 45 | 48 | n/a |

Trivial rule "empty diff = misaligned", Full, high = misaligned: F1 0.878. Embedding threshold fit on dev.

- **Few-shot vs zero-shot:** no difference on test (each right on ~27 PRs the other gets wrong; McNemar
  p = 0.89). Its dev gain did not transfer. It also costs ~1.3K tokens per PR and twice hit the reply cap.
- **v2 vs v1:** catches more partial PRs and more types right, for 12 more false alarms; F1 +0.04 (Full)
  and +0.12 (Readable-diff) on partial + misaligned, but not significant at this size (McNemar p ≈ 0.13–0.19).
- **Paper's definition:** every prompt is level with the trivial empty-diff rule; that number mostly
  measures empty-diff PRs.

Result runs: `runs/v1_medium` (all 974), `runs/v2_dev`, `runs/v2_test`, `runs/v2fs_dev`, `runs/v2fs_test`,
`runs/embedding_Qwen3-Embedding-0.6B`. Rescore with `python score.py runs/<name> [--split test]`.

## Week 3: run on the AIDev drift samples

The 974 are not a random sample (PR-MCI picked them stratified by their own similarity score, plus extra
empty-diff and taxonomy cases), so "974 vs. a new sample" would mix up time and sampling. Instead
`data_pipeline/06_aidev_sample.py` draws two random samples the same way, 1500 PRs each, from AIDev v4
with PR-MCI's filters and the 974's agent mix:

- **before**: created May–Jul 2025 (the last 3 months PR-MCI could see)
- **after**: created Aug–Oct 2025 (after the cutoff)

```
cd ../data_pipeline && python 06_aidev_sample.py && cd ../detector         # writes data/aidev_{before,after}.jsonl
powershell -ExecutionPolicy Bypass -File run_aidev.ps1                     # own window; ~2 h per sample; resumable
python drift.py --ref runs/aidev_before --new runs/aidev_after             # Q3 drift + chi-square
python validity.py runs/aidev_before runs/aidev_after                      # outcomes from AIDev v4 (the default)
```

`drift.py` compares the detector with itself, so differences are not detector-vs-human differences. Sanity
check: dev vs. test halves of the 974 show no drift (all p > 0.5), as they should. It also reports the
diff-status mix and an agent-adjusted flag rate.

Caveats for the slides:
- Task type is an input to the prompt. AIDev's LLM task labels stop at July 2025, so both samples get
  task types from a title rule instead (73.8% agreement with AIDev's labels on the before sample).
- Closed PRs only, as in PR-MCI. AIDev v4 ends 2025-10-24, so the latest PRs had less time to close
  (82% of October PRs are closed vs. 95% in July); slow, possibly messier PRs are a bit under-represented
  in the after sample.

## Validity on the 974 (frozen v2)

Full output: `runs/validity_v2_974.txt`. All 974 PRs are closed. Acceptance = merged / closed.

| detector label | PRs | accepted | median hours to merge |
|---|---|---|---|
| aligned | 548 | 73.2% | 0.1 |
| partial | 146 | 65.8% | 18.1 |
| misaligned | 280 | 9.6% | 5.0 |

- The detector's verdict tracks outcomes about as strongly as the human labels do (humans: 73.6% / 61.1% /
  8.7% accepted). Flagged PRs (partial+misaligned) are accepted less (chi-square p ~ 1e-42) and merged
  more slowly (Mann-Whitney p ~ 2e-17).
- Most of the acceptance gap is empty-diff PRs, which are never really mergeable. On Readable-diff PRs only
  the gap is smaller but still there (73.6% / 66.2% / 47.2%; p = 0.001).
- Agent is a confounder (it affects both description style and merge practice). Adjusted for agent
  (Mantel-Haenszel), flagged PRs still have lower odds of acceptance: OR 0.32 on all PRs (p ~ 7e-15),
  0.66 on Readable-diff PRs (p = 0.02). Not uniform: on readable diffs Devin and Copilot go the other way.
- This is association, not causation: the description does not necessarily cause the rejection.

## Week 3 results: drift (before vs. after the cutoff)

Full output: `runs/drift_aidev.txt`, `runs/validity_aidev.txt`. 1500 PRs per period, 1498 scored in each
(2 per period hit the reply cap, `output_truncated`). Agent mix identical by design.

| | before (May–Jul 2025) | after (Aug–Oct 2025) | p |
|---|---|---|---|
| flagged (partial + misaligned) | 26.2% | 25.9% | 0.90 |
| misaligned | 7.5% | 10.0% | 0.017 |
| phantom_changes, share of flagged | 16.1% | 28.4% | types: 0.0007 |
| understated_scope, share of flagged | 62.2% | 50.5% | |
| empty-diff PRs | 1.9% | 3.5% | 0.06 |
| Readable-diff: flagged / misaligned | 25.0% / 5.9% | 23.5% / 7.1% | 0.38 / 0.24 |

- **How much MCI: no change.** The flag rate is the same, also adjusted for agent (OR 0.99, p 0.90).
- **What kind: shifted.** More flagged PRs describe changes that are not there (phantom), fewer understate.
  Part of this is the near doubling of empty-diff PRs; on readable diffs the type shift is weaker (p 0.025)
  and the misaligned rate change is not significant.
- **Per agent it moves in opposite directions:** Copilot 41.7% -> 34.1% flagged, Codex 10.8% -> 17.2%.
- About ten tests are reported; with a Bonferroni correction only the type shift (p 0.0007) clearly survives.

## Week 3 results: validity on the random samples (2996 PRs)

| detector label | PRs | accepted | median hours to merge |
|---|---|---|---|
| aligned | 2216 | 72.0% | 0.2 |
| partial | 518 | 71.8% | 7.8 |
| misaligned | 262 | 47.3% | 0.8 |

- **Merge time holds up:** flagged PRs take much longer to merge (Mann-Whitney p ~ 1e-45, also on readable
  diffs); mci_score vs. merge time Spearman 0.25.
- **Acceptance mostly does not, on a random sample:** misaligned PRs are accepted less (47% vs 72%), but that
  is mostly empty-diff PRs; on readable diffs it is 65% vs 72% (p 0.04), and adjusted for agent the flag has
  no effect on acceptance (OR 0.94, p 0.50; readable diffs 1.18, p 0.09). On the hand-picked 974 it was
  OR 0.32, so the strong acceptance link there partly reflects how those PRs were chosen.
