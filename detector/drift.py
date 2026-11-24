"""Q3 drift: are MCI rates and types different in newer AIDev PRs than in the 974 labeled ones?

    python drift.py --ref runs/v2_dev runs/v2_test --new runs/frozen_aidev

Compares the frozen detector's verdicts on the new sample against the same detector's verdicts on the 974
(same instrument on both sides; human labels exist only for the 974, so detector-vs-detector is the fair
comparison). Human-label rates for the 974 are printed for reference.

Tests (chi-square of independence, sample = ref vs new):
  1. alignment distribution (aligned / partial / misaligned)
  2. binary flag rate, both definitions of high MCI
  3. MCI type distribution among flagged PRs (types with expected counts < 5 merged into "rarer types")
  4. diff_status mix: empty-diff PRs are nearly all flagged, so a change in their share alone moves the rates
  5. agent mix, and the flag-rate change adjusted for agent (Mantel-Haenszel): agents differ a lot in MCI,
     so a shift in which agents appear can look like drift
Everything is repeated on Readable-diff PRs only. The new sample should be drawn the way PR-MCI drew the 974
(closed PRs, same agents), or differences may come from the sampling rather than from time.
"""
import argparse
from collections import Counter

import pandas as pd
from scipy import stats

from prompts import TYPES
from score import HIGH, load_results
from validity import mantel_haenszel

LABELS = ["aligned", "partial", "misaligned"]


def frame(rows, sample):
    return pd.DataFrame([{"sample": sample, "pr_id": r["pr_id"], "agent": r.get("agent"),
                          "pred": r["pred_label"], "type": r.get("pred_type"), "gold": r.get("gold_label"),
                          "diff_status": r.get("diff_status"), "readable": bool(r.get("has_readable_diff"))}
                         for r in rows.values() if r["status"] == "ok"])


def chi2_line(name, table):
    """table: DataFrame, rows = categories, cols = ref/new counts."""
    table = table.loc[table.sum(axis=1) > 0]
    if len(table) < 2 or (table.sum(axis=0) == 0).any():
        return f"  {name}: not enough data"
    chi2, p, dof, _ = stats.chi2_contingency(table.values)
    return f"  {name}: chi2 {chi2:.2f}, dof {dof}, p {p:.3g}"


def dist(df, col, cats):
    t = pd.crosstab(df[col], df["sample"]).reindex(index=cats, columns=["ref", "new"], fill_value=0)
    pct = t / t.sum(axis=0)
    lines = [f"  {'':<40}{'ref n':>7}{'ref %':>8}{'new n':>7}{'new %':>8}"]
    for c in cats:
        lines.append(f"  {str(c):<40}{t.at[c, 'ref']:>7}{pct.at[c, 'ref']:>8.1%}{t.at[c, 'new']:>7}{pct.at[c, 'new']:>8.1%}")
    return t, "\n".join(lines)


def merge_rare(t, min_expected=5):
    """Merge categories whose expected count is < min_expected into one row (chi-square validity)."""
    expected = t.sum(axis=1).values[:, None] * t.sum(axis=0).values[None, :] / t.values.sum()
    rare = (expected < min_expected).any(axis=1)
    if rare.sum() < 1:
        return t
    kept = t[~rare]
    return pd.concat([kept, t[rare].sum().to_frame("rarer types").T])


def report(title, df):
    n = Counter(df["sample"])
    print(f"\n=== {title}: ref {n['ref']} PRs, new {n['new']} PRs")

    t, txt = dist(df, "pred", LABELS)
    print("\n1. detector alignment\n" + txt)
    print(chi2_line("alignment ref vs new", t))
    ref = df[df["sample"] == "ref"]
    if ref.gold.notna().any():
        g = ref.gold.value_counts(normalize=True)
        print("  (human labels on ref: " + ", ".join(f"{l} {g.get(l, 0):.1%}" for l in LABELS) + ")")

    print("\n2. flag rate")
    for h, high in HIGH.items():
        flag = df.pred.isin(high)
        t = pd.crosstab(flag, df["sample"]).reindex(index=[True, False], columns=["ref", "new"], fill_value=0)
        rates = t.loc[True] / t.sum(axis=0)
        print(f"  high = {h}: ref {rates['ref']:.1%}, new {rates['new']:.1%}")
        print("  " + chi2_line(f"flag ({h})", t).strip())

    flagged = df[df.pred != "aligned"]
    t, txt = dist(flagged, "type", TYPES)
    print("\n3. MCI type among flagged PRs\n" + txt)
    print(chi2_line("type ref vs new (rare types merged)", merge_rare(t)))

    t, txt = dist(df, "diff_status", sorted(df.diff_status.dropna().unique()))
    print("\n4. diff status mix\n" + txt)
    print(chi2_line("diff status ref vs new", t))

    agents = sorted(df.agent.dropna().unique())
    t, txt = dist(df, "agent", agents)
    print("\n5. agent mix\n" + txt)
    print(chi2_line("agent mix ref vs new", t))
    strata = []
    print(f"  {'flag rate (partial+misaligned) by agent':<40}{'ref':>8}{'new':>8}")
    for a in agents:
        g = df[df.agent == a]
        f = g.pred.isin(HIGH["partial+misaligned"])
        new, ref_ = g["sample"] == "new", g["sample"] == "ref"
        strata.append((((f & new).sum(), (~f & new).sum()), ((f & ref_).sum(), (~f & ref_).sum())))
        r_ref = f[ref_].mean() if ref_.any() else float("nan")
        r_new = f[new].mean() if new.any() else float("nan")
        print(f"  {a:<40}{r_ref:>8.1%}{r_new:>8.1%}")
    or_, p = mantel_haenszel(strata)
    print(f"  agent-adjusted odds ratio of being flagged, new vs ref: {or_:.2f}, p {p:.3g}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", nargs="+", required=True, help="frozen-detector runs on the 974 labeled PRs")
    ap.add_argument("--new", nargs="+", required=True, help="frozen-detector run(s) on the new sample")
    a = ap.parse_args(argv)
    ref, new = load_results(a.ref), load_results(a.new)
    overlap = set(ref) & set(new)
    if overlap:
        print(f"warning: {len(overlap)} PRs are in both samples; dropping them from the new sample")
        new = {k: v for k, v in new.items() if k not in overlap}
    df = pd.concat([frame(ref, "ref"), frame(new, "new")], ignore_index=True)
    report("All PRs", df)
    report("Readable-diff PRs only", df[df.readable])


if __name__ == "__main__":
    main()
