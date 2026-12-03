# Detecting Message-Code Inconsistency in AI Agent Pull Requests

CSC 591, Trustworthy AI for Software Engineering, Fall 2026, NC State University.
Aadhir Sandeep, Jack Benoit, Nolan Witt. Instructor: Dr. Bowen Xu.

AI coding agents open pull requests and write their own descriptions. Sometimes the description does not
match the code: it claims work that is not there, or leaves out a large part of the change. Gong et al.
call this message-code inconsistency (MCI) and labeled 974 agent PRs by hand
([arXiv:2601.04886](https://arxiv.org/abs/2601.04886), data at
[gjz78910/PR-MCI](https://github.com/gjz78910/PR-MCI)).

This repository holds our replication package. We built a detector that runs a local LLM (gpt-oss-20b) on a
PR's description and diff and checks both directions: is each claim in the code, and is each substantive
change in the description? It outputs an alignment label (aligned / partial / misaligned), one of the
paper's 8 MCI types, a 0-1 score, and short evidence. We use it to answer four questions:

| | Question | Short answer |
|---|---|---|
| Q1 | Can a local LLM detect MCI and its type? | Yes, where it has to read code: F1 0.640 on PRs with a readable diff, vs. 0.479 for an embedding baseline. On all PRs, a one-line empty-diff rule does as well as any method. |
| Q2 | Does more context or few-shot help? | The changed-file list and a two-way check raised F1 from 0.525 to 0.640 (not yet significant). Few-shot examples did not help. |
| Q3 | Have MCI rates and types changed in newer PRs? | Same rate (26.2% vs. 25.9% flagged), different kind: more phantom changes (16% to 28% of flags). |
| Q4 | Do flags match real PR outcomes? | Partial verdicts go with much slower merges. Misaligned verdicts go with rejection, mostly through empty-diff PRs. |

The full results and the frozen settings are in [`detector/FROZEN.md`](detector/FROZEN.md). The report is
in [`paper/`](paper/).

## Repository layout

| Path | What |
|---|---|
| [`data_pipeline/`](data_pipeline/README.md) | Builds the dataset: joins the PR-MCI labels to AIDev v4 PRs and diffs (steps 01-05), and draws the two random drift samples (step 06). |
| [`detector/`](detector/README.md) | The detector: prompts, run harness, scoring, embedding baseline, drift and validity analysis, tests. |
| `detector/runs/<name>/` | One folder per run. `results.jsonl` (one row per PR) and `config.json` (settings) are committed. |
| `detector/runs/*.txt` | Full output of the drift and validity analyses. |
| `detector/FROZEN.md` | The frozen detector: settings, test-split results, drift and validity results. |
| `detector/RUN_ENV.md` | Machine, model file (with SHA256), llama.cpp build and server command used for every run. |
| [`evaluation/`](evaluation/README.md) | An independent check of every reported number: its own metric code (no imports from `detector/`), bootstrap CIs, paired tests, per-type results, Holm correction over the drift tests, and partial vs. misaligned outcomes. Reports in `evaluation/results/`. |
| `paper/` | The report (LaTeX, ACM `sigconf`). |
| `data/` | Built by the pipeline, not committed (`.gitignore`). |

## Setup

Python 3.13. The detector harness uses only the standard library. The pipeline and the analysis scripts need:

```
pip install pandas pyarrow huggingface_hub numpy scipy
```

The embedding baseline also needs `torch` (with CUDA) and `transformers`. Running the detector needs a
llama.cpp `llama-server` with `gpt-oss-20b-MXFP4.gguf`. See [`detector/RUN_ENV.md`](detector/RUN_ENV.md)
for the exact build, model hash and server command. We used one RTX 4080 (16 GB).

## Reproducing the results

There are three levels. Each one starts from what the previous one produces, so you can stop at the
level you need.

### 1. Recompute the numbers from our committed runs (no GPU, a few minutes)

Every model verdict we report is committed in `detector/runs/*/results.jsonl`. From `detector/`:

```
python score.py runs/v2_test                                     # Q1/Q2: frozen v2 on the 649 test PRs
python score.py runs/v1_medium --split test                      # Q2: prompt v1 on the same PRs
python score.py runs/v2fs_test                                   # Q2: v2 with few-shot examples
python drift.py --ref runs/aidev_before --new runs/aidev_after   # Q3: drift before vs. after the cutoff
python validity.py runs/v2_dev runs/v2_test                      # Q4: outcomes on the 974 labeled PRs
python validity.py runs/aidev_before runs/aidev_after            # Q4: outcomes on the 2,996 random PRs
```

`validity.py` downloads the PR outcome table from AIDev on Hugging Face once and caches it in
`detector/cache/`. No GitHub API calls are made.

The independent evaluation recomputes the same numbers with separate code and adds the confidence
intervals and robustness checks. From `evaluation/` (it also needs `statsmodels` and `scikit-learn`):

```
python eval_detection.py   # Q1/Q2 -> results/detection.md
python eval_drift.py       # Q3    -> results/drift.md
python eval_validity.py    # Q4    -> results/validity.md
```

### 2. Rebuild the dataset (no GPU, about an hour, mostly downloads)

From `data_pipeline/`, run the steps in order. Details and caveats are in
[`data_pipeline/README.md`](data_pipeline/README.md).

```
python 01_labels.py        # PR-MCI labels (alignment + 8-type taxonomy)
python 02_pr_meta.py       # title, body and URL from AIDev
python 03_diffs.py         # per-file patches and commit messages (streams about 1.3 GB)
python 04_build_jsonl.py   # writes data/prmci_pairs.jsonl (974 PRs)
python 05_validate.py      # checks counts and prints a data-quality report
python 06_aidev_sample.py  # writes data/aidev_before.jsonl and data/aidev_after.jsonl (1,500 PRs each)
```

AIDev is pinned to revision `v4` in `data_pipeline/common.py`, so the same PRs come back every time.
The drift samples use a fixed random seed.

### 3. Rerun the detector (GPU, about 1 hour for the test split, about 2 hours per drift sample)

Start `llama-server` in its own terminal with the command in `detector/RUN_ENV.md`, then from `detector/`:

```
python run.py --name v2_test --split test                                  # frozen v2 on the 649 test PRs
python run.py --name aidev_before --data ../data/aidev_before.jsonl        # drift sample, May-Jul 2025
python run.py --name aidev_after  --data ../data/aidev_after.jsonl         # drift sample, Aug-Oct 2025
python embedding_baseline.py                                               # embedding baseline (needs torch)
```

Use a new `--name` to keep our committed runs. A run that stops can be resumed by running the same
command again. Each run records its prompt hash, model file, build and settings, and refuses to resume with
different settings. The model samples at temperature 1.0 with no seed, so a rerun will not match ours verdict
for verdict, but the scores should be close.

Tests that need no GPU: `python -m unittest discover tests` from `detector/` and from `evaluation/`.

## Design choices worth knowing

- **Dev/test split.** The 974 PRs are split by a hash of the PR id into 325 development and 649 test PRs
  (`score.split_of`). Prompts were only tuned on development errors. Every Q1/Q2 number is on the test split.
- **Two evaluation sets.** *Full* is all PRs. *Readable-diff* drops the 241 PRs with no patch text (230 whose
  commits change nothing, 9 with no file records, 2 whose patch AIDev lacks). Almost all empty PRs are
  labeled misaligned, so a rule that flags empty diffs scores F1 0.878 on Full. We lead with Readable-diff.
- **Frozen detector.** Prompt v2, no examples, frozen on 2026-11-19 before the drift runs. A test checks the
  prompt hash, so a change needs a new prompt version.
- **Drift design.** The 974 were not sampled at random, so we compare two random AIDev samples drawn the same
  way (same filters, same agent mix) instead of comparing new PRs with the 974.

## Data and licenses

PR-MCI labels: [gjz78910/PR-MCI](https://github.com/gjz78910/PR-MCI). PR text, diffs and outcomes:
[AIDev](https://huggingface.co/datasets/hao-li/AIDev) (revision `v4`). Both are for research use. The
pipeline downloads them and we do not redistribute the raw PR data. The committed run files keep the PR id,
labels, verdicts and the model's short evidence.
