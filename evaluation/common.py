"""Shared definitions and loaders for the evaluation scripts.

The evaluation reads the detector's committed predictions in ../detector/runs/<run>/results.jsonl.
It deliberately does not import any detector code, so every number here is an independent recomputation.
"""
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

# Reports contain non-ASCII characters (Δ, →); Windows consoles default to cp1252.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "detector" / "runs"
OUT = Path(__file__).resolve().parent / "results"
CACHE = Path(__file__).resolve().parent / "cache"

LABELS = ["aligned", "partial", "misaligned"]
TYPES = ["phantom_changes", "understated_scope", "placeholder_or_incomplete_description",
         "misleading_specifics", "overstated_scope", "vague_or_generic_claim",
         "intent_or_change_type_mismatch", "other_mixed"]

# Two definitions of "high MCI": the paper's (misaligned only) and the variant (partial or misaligned).
HIGH = {"misaligned": {"misaligned"}, "partial+misaligned": {"partial", "misaligned"}}
SETS = ["Full", "Readable-diff"]
EMPTY_STATUSES = {"empty", "no_file_rows"}


def split_of(pr_id) -> str:
    """The team's fixed dev/test split: SHA-256 of the PR id, 3 in 10 PRs go to dev (325 dev / 649 test)."""
    return "dev" if int(hashlib.sha256(str(pr_id).encode()).hexdigest(), 16) % 10 < 3 else "test"


def load_run(*names, ok_only=True) -> pd.DataFrame:
    """Latest row per PR from one or more runs (later runs win), as a DataFrame with a `split` column."""
    latest = {}
    for name in names:
        with open(RUNS / name / "results.jsonl", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue  # a half-written last line from an interrupted run
                    latest[r["pr_id"]] = r
    df = pd.DataFrame(latest.values())
    df["split"] = df["pr_id"].map(split_of)
    if ok_only and "status" in df:
        df = df[df["status"] == "ok"]
    return df.reset_index(drop=True)


def subset(df: pd.DataFrame, set_name: str) -> pd.DataFrame:
    return df if set_name == "Full" else df[df["has_readable_diff"].astype(bool)]


def empty_diff_rule(df: pd.DataFrame) -> pd.Series:
    """The trivial baseline: no code change at all => misaligned, otherwise aligned."""
    return df["diff_status"].isin(EMPTY_STATUSES).map({True: "misaligned", False: "aligned"})


def write_report(name: str, text: str) -> Path:
    OUT.mkdir(exist_ok=True)
    path = OUT / name
    path.write_text(text, encoding="utf-8")
    return path


def md_table(rows, headers) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)
