"""Score a detector run against the human labels, on the two evaluation sets from data_pipeline/README.md.

    python score.py runs/v1_medium

Sets:      Full (all PRs) and Readable-diff (diff_status ok/partial).
Baseline:  trivial rule "empty diff or no file rows => misaligned", which any detector must beat.
Binary:    high = misaligned (paper convention) and high = partial+misaligned (variant).
Types:     accuracy + macro-F1 over the 8 types on PRs the humans labeled non-aligned;
           a model "aligned" counts as a wrong type.
Only rows with status "ok" are scored; other statuses are counted and listed.

    python score.py runs/v2_medium --split test    # only the held-out test split (prompt v2 was tuned on dev)

Split: split_of(pr_id) hashes the PR id; 3 in 10 PRs are "dev" (325), the rest "test" (649).
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

LABELS = ["aligned", "partial", "misaligned"]
PAPER_F1 = 0.630
HIGH = {"misaligned": {"misaligned"}, "partial+misaligned": {"partial", "misaligned"}}


def split_of(pr_id):
    """Fixed dev/test split: prompts are tuned on dev, reported on test."""
    return "dev" if int(hashlib.sha256(str(pr_id).encode()).hexdigest(), 16) % 10 < 3 else "test"


def load_results(paths):
    """Latest row per PR from one or more run dirs / results.jsonl files (later paths win).

    E.g. the frozen v2 results on all 974 PRs = load_results(["runs/v2_dev", "runs/v2_test"]).
    """
    latest = {}
    for p in paths:
        path = Path(p) / "results.jsonl" if Path(p).is_dir() else Path(p)
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue  # half-written last line
                latest[r["pr_id"]] = r
    return latest


def prf(gold, pred):
    tp = sum(g and p for g, p in zip(gold, pred))
    fp = sum(p and not g for g, p in zip(gold, pred))
    fn = sum(g and not p for g, p in zip(gold, pred))
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def macro_f1(gold, pred, classes):
    return sum(prf([g == c for g in gold], [p == c for p in pred])[2] for c in classes) / len(classes)


def trivial(row):
    return "misaligned" if row["diff_status"] in ("empty", "no_file_rows") else "aligned"


def metrics(rows):
    """All numbers for one set, as a dict (also used by tests and for the slides)."""
    out = {"n": len(rows), "gold": Counter(r["gold_label"] for r in rows),
           "confusion": {g: {p: sum(r["gold_label"] == g and r["pred_label"] == p for r in rows)
                             for p in LABELS} for g in LABELS},
           "accuracy": sum(r["gold_label"] == r["pred_label"] for r in rows) / len(rows) if rows else 0.0}
    for name, high in HIGH.items():
        gold = [r["gold_label"] in high for r in rows]
        out[f"binary[{name}]"] = prf(gold, [r["pred_label"] in high for r in rows])
        out[f"trivial[{name}]"] = prf(gold, [trivial(r) in high for r in rows])
    typed = [r for r in rows if r["gold_type"]]
    if typed:
        gold = [r["gold_type"] for r in typed]
        pred = [r["pred_type"] or "(aligned)" for r in typed]
        out["types"] = {"n": len(typed), "accuracy": sum(g == p for g, p in zip(gold, pred)) / len(typed),
                        "macro_f1": macro_f1(gold, pred, sorted(set(gold))),
                        "confusions": Counter((g, p) for g, p in zip(gold, pred) if g != p)}
    return out


def report(name, rows):
    m = metrics(rows)
    print(f"\n=== {name}: {m['n']} PRs ({', '.join(f'{l} {m['gold'][l]}' for l in LABELS)})")
    print("3-class confusion (rows = human, cols = model)")
    print(" " * 12 + "".join(f"{l:>12}" for l in LABELS))
    for g in LABELS:
        print(f"{g:>12}" + "".join(f"{m['confusion'][g][p]:>12}" for p in LABELS))
    print(f"3-class accuracy {m['accuracy']:.3f}")
    print(f"\n{'binary (high = ...)':<44}{'P':>7}{'R':>7}{'F1':>7}")
    for h in HIGH:
        for who, key in (("detector", f"binary[{h}]"), ("trivial empty-diff rule", f"trivial[{h}]")):
            p, r, f = m[key]
            print(f"{h + ', ' + who:<44}{p:7.3f}{r:7.3f}{f:7.3f}")
    print(f"(paper heuristic on all 974, high = misaligned: F1 {PAPER_F1})")
    if "types" in m:
        t = m["types"]
        print(f"\ntypes on {t['n']} human non-aligned PRs: accuracy {t['accuracy']:.3f}, macro-F1 {t['macro_f1']:.3f}")
        for (g, p), n in t["confusions"].most_common(8):
            print(f"  {n:>3}x human {g} -> model {p}")


def main(run_dir, split=None):
    path = Path(run_dir) / "results.jsonl" if Path(run_dir).is_dir() else Path(run_dir)
    latest = {}
    for line in open(path, encoding="utf-8"):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        latest[r["pr_id"]] = r
    rows = [r for r in latest.values() if split is None or split_of(r["pr_id"]) == split]
    if split:
        print(f"split: {split} only")
    ok = [r for r in rows if r["status"] == "ok"]
    statuses = Counter(r["status"] for r in rows)
    secs = sorted(r["seconds"] for r in ok) or [0]
    print(f"{path}: {len(rows)} PRs; " + ", ".join(f"{s} {n}" for s, n in statuses.most_common())
          + f"; {sum(bool(r['truncated']) for r in ok)} truncated; "
          f"median {secs[len(secs) // 2]}s/PR, total {sum(secs) / 3600:.2f} h")
    not_ok = [r["pr_id"] for r in rows if r["status"] != "ok"]
    if not_ok:
        print(f"not scored: {not_ok[:20]}{' ...' if len(not_ok) > 20 else ''}")
    report("Full", ok)
    report("Readable-diff", [r for r in ok if r["has_readable_diff"]])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--split", choices=["dev", "test"])
    a = ap.parse_args()
    main(a.run_dir, a.split)
