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

## Week 3: run on the new AIDev sample

```
python run.py --name frozen_aidev --data <path/to/sample.jsonl>            # own terminal; resumable
python drift.py --ref runs/v2_dev runs/v2_test --new runs/frozen_aidev     # Q3 drift + chi-square
python validity.py runs/frozen_aidev --outcomes-file <AIDev table> --revision <release>
```

`drift.py` compares the detector with itself (its verdicts on the 974 vs. on the new sample), so differences
are not detector-vs-human differences. Sanity check: dev vs. test halves of the 974 show no drift
(all p > 0.5), as they should. It also reports the diff-status and agent mix and an agent-adjusted flag
rate, because a shift in which agents appear can look like drift.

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
