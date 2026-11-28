# MCI detector

**Frozen detector: prompt v2, zero-shot. See [`FROZEN.md`](FROZEN.md) for settings, results and how to run it on new data.**

LLM-based message-code inconsistency detector: reads a PR's description and diff, outputs an alignment
label (`aligned` / `partial` / `misaligned`), one of the paper's 8 MCI types, and a 0–1 score.
Runs locally on gpt-oss-20b through llama.cpp's `llama-server`.

Input: `../data/prmci_pairs.jsonl` from `data_pipeline/` (run that first).

## Files

| file | what |
|---|---|
| `prompt_v1.md` | first prompt (system + user template), with notes on the ground truth |
| `prompt_v2.md` | **frozen**, v2: two-way check, title-only rule, per-file list input, score bands; tuned on the dev split |
| `prompt_v2_fewshot.md` | v2 + 6 worked examples from dev PRs (zero-shot vs few-shot comparison) |
| `validity.py` | does the verdict track acceptance / merge time? (AIDev PR table, agent-adjusted) |
| `drift.py` | Q3: frozen-detector rates and types on a new sample vs. the 974 (chi-square, agent-adjusted) |
| `embedding_baseline.py` | description-vs-diff embedding distance, CV threshold (binary only) |
| `prompts.py` | record → prompt; diff summary line; truncation to fit the context |
| `backend.py` | llama-server client: retries, context-overflow detection, model/build metadata |
| `run.py` | the run loop: resumable, crash-safe results, per-PR exchanges |
| `score.py` | metrics on the Full and Readable-diff sets, vs. the trivial empty-diff rule |
| `tests/` | no-GPU tests: `python -m unittest discover tests` |
| `FROZEN.md` | the frozen detector: settings, test-split results, how to run on new data |
| `run_comparison.ps1` | runs v2 + v2-fewshot on a split in its own window |
| `run_aidev.ps1` | week 3: frozen detector on the two AIDev drift samples (`data_pipeline/06_aidev_sample.py`) |
| `RUN_ENV.md` | machine / model / server setup for the recorded runs |

## Run

1. Start the server in its own terminal and leave it running (see `RUN_ENV.md` for the exact command):

   ```
   llama-server -m gpt-oss-20b-MXFP4.gguf -c 65536 -np 1 -ngl 99 --jinja --temp 1.0 --top-p 1.0 --port 8080
   ```

2. From this folder:

   ```
   python run.py --name v2_full --dry-run           # prompt sizes + how many diffs get truncated; no model calls
   python run.py --name smoke --limit 10            # quick end-to-end check
   python run.py --name v2_full                     # all 974 (~1–1.5 h on an RTX 4080)
   python score.py runs/v2_full
   ```

   Prompt tuning uses a fixed **dev/test split** (`score.split_of`: 325 dev / 649 test PRs). Look at errors on
   dev only, and compare prompts on test:

   ```
   python run.py --name v2_dev --prompt prompt_v2.md --split dev    # --prompt defaults to the frozen v2;
                                                                  # v1 runs need --prompt prompt_v1.md
   python score.py runs/v2_dev
   python score.py runs/v1_medium --split dev                 # v1 on the same PRs
   ```

Ctrl+C, a crash, or the server going away are all fine: rerun the **same command** and it resumes.
Finished PRs are skipped; `backend_error` rows are retried. After 3 backend errors in a row it stops.

Each run name pins its settings (`runs/<name>/config.json`: prompt hash, reasoning level, temperature,
seed, model file, build, context). Resuming with different settings is refused, so use a new `--name`
per configuration.

## Outputs (`runs/<name>/`)

- `results.jsonl`: one row per attempt (latest row per PR wins): gold and predicted label/type, score,
  evidence, `status`, diff status, truncation, tokens, seconds, and the run settings. **Committed.**
- `config.json`: run settings. **Committed.**
- `exchanges/<pr_id>.json`: full prompt, reply and the model's reasoning per PR, for error analysis.
  Large; **gitignored**.

`status` values: `ok`, `parse_failed`, `invalid_answer` (reply breaks the label/type rule),
`output_truncated` (hit `--reply-tokens`), `context_overflow`, `backend_error` (retried on resume).
Only `ok` rows are scored.

## Design notes

- **Order:** the data file is sorted by `pr_id` (~date/agent), so PRs are processed in a fixed-seed
  shuffled order (`--order-seed`); a run that stops early is still a representative sample.
- **Missing diffs** are described by the pipeline's `diff_status`: `empty` / `no_file_rows` are shown as
  an empty diff; `patch_unavailable` is explicitly *not* (lines changed, AIDev lacks the patch text);
  `partial` adds a note to the diff summary.
- **Truncation:** exact token counts from the server's `/tokenize`; the diff is cut by whole lines until
  prompt + `--reply-tokens` (default 4096) fit the server context, and the prompt says so.
- **Evaluation** follows `data_pipeline/README.md`: report Full and Readable-diff, and compare with the
  trivial empty-diff rule (F1 0.889 on Full), not only the paper's 0.630.
- The run harness is adapted from the SEAI shrinking-code harness (statuses, append + fsync, resume,
  retry policy, server context check, metadata on every row).
