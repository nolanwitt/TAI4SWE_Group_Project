"""Validity check: does the detector's verdict track real PR outcomes (acceptance, time to merge)?

    python validity.py runs/v2_dev runs/v2_test               # frozen v2 on the 974 labeled PRs
    python validity.py runs/frozen_aidev --outcomes-file all_pull_request.parquet --revision main

Outcomes come from the AIDev PR table (state, created_at, closed_at, merged_at), read from the local
Hugging Face cache (downloaded once if missing; no GitHub API calls) and cached in cache/outcomes_*.parquet.

Definitions (as in the PR-MCI paper's RQ):
  accepted     merged; acceptance rate is over *closed* PRs (still-open PRs have no outcome yet)
  merge time   merged_at - created_at, merged PRs only; medians, since it is heavily skewed
Groups: the detector's label (aligned / partial / misaligned) and its binary flag (high = partial+misaligned
and high = misaligned). When the rows carry human labels, the same table is shown for them for reference:
the paper found high-MCI PRs are accepted less and merged more slowly.

Empty-diff PRs (mostly Copilot "[WIP]" PRs with no code) are both flagged and rarely merged, so they can
drive the whole effect. Every table is repeated on Readable-diff PRs only.
Tests: chi-square on accepted vs. flag; Mann-Whitney U on merge time; Spearman of mci_score vs. merge time.
"""
import argparse
from pathlib import Path

import pandas as pd
from scipy import stats

from score import HIGH, load_results

HERE = Path(__file__).resolve().parent
LABELS = ["aligned", "partial", "misaligned"]


def fetch_outcomes(ids, filename, revision):
    cache = HERE / "cache" / f"outcomes_{Path(filename).stem}_{revision}.parquet"
    if cache.exists():
        have = pd.read_parquet(cache)
        if set(ids) <= set(have.pr_id):
            return have
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    path = hf_hub_download("hao-li/AIDev", filename, repo_type="dataset", revision=revision)
    cols = ["id", "state", "created_at", "closed_at", "merged_at"]
    wanted, parts = set(ids), []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=65_536, columns=cols):
        t = batch.to_pandas()
        t = t[t["id"].isin(wanted)]
        if len(t):
            parts.append(t)
    out = pd.concat(parts, ignore_index=True).drop_duplicates("id").rename(columns={"id": "pr_id"})
    cache.parent.mkdir(exist_ok=True)
    out.to_parquet(cache, index=False)
    return out


def build_frame(rows, outcomes):
    df = pd.DataFrame([{"pr_id": r["pr_id"], "pred": r["pred_label"], "gold": r.get("gold_label"),
                        "score": r.get("mci_score"), "readable": r.get("has_readable_diff"),
                        "diff_status": r.get("diff_status"), "agent": r.get("agent")}
                       for r in rows.values() if r["status"] == "ok"])
    df = df.merge(outcomes, on="pr_id", how="left")
    created = pd.to_datetime(df.created_at, utc=True)
    df["closed"] = df.state.eq("closed") | df.merged_at.notna()
    df["accepted"] = df.merged_at.notna()
    df["merge_hours"] = (pd.to_datetime(df.merged_at, utc=True) - created).dt.total_seconds() / 3600
    return df


def group_table(df, col, groups):
    lines = [f"  {'group':<22}{'PRs':>6}{'closed':>8}{'accepted':>10}{'median merge h':>16}"]
    for name, mask in groups:
        g = df[mask]
        c = g[g.closed]
        acc = c.accepted.mean() if len(c) else float("nan")
        med = g.merge_hours.median()
        lines.append(f"  {name:<22}{len(g):>6}{len(c):>8}{acc:>10.1%}{med:>16.1f}")
    return "\n".join(lines)


def tests(df, col, high):
    closed = df[df.closed]
    flag = closed[col].isin(high)
    out = []
    if flag.nunique() == 2 and closed.accepted.nunique() == 2:
        chi2, p, _, _ = stats.chi2_contingency(pd.crosstab(flag, closed.accepted))
        out.append(f"accepted vs flag: chi2 {chi2:.2f}, p {p:.3g}")
    m = df.dropna(subset=["merge_hours"])
    a, b = m[m[col].isin(high)].merge_hours, m[~m[col].isin(high)].merge_hours
    if len(a) and len(b):
        out.append(f"merge time flagged vs not: Mann-Whitney p {stats.mannwhitneyu(a, b).pvalue:.3g} "
                   f"(merged: {len(a)} flagged, {len(b)} not)")
    return "; ".join(out)


def mantel_haenszel(strata):
    """Pooled odds ratio and CMH chi-square (continuity-corrected) over 2x2 tables [[a, b], [c, d]]
    = [[flagged & accepted, flagged & not], [unflagged & accepted, unflagged & not]], one per stratum."""
    num = den = sum_a = sum_ea = sum_var = 0.0
    for (a, b), (c, d) in strata:
        n = a + b + c + d
        if n < 2:
            continue
        num += a * d / n
        den += b * c / n
        sum_a += a
        sum_ea += (a + b) * (a + c) / n
        sum_var += (a + b) * (c + d) * (a + c) * (b + d) / (n * n * (n - 1))
    if not sum_var:
        return float("nan"), float("nan")
    chi2 = (abs(sum_a - sum_ea) - 0.5) ** 2 / sum_var
    return (num / den if den else float("inf")), float(stats.chi2.sf(chi2, 1))


def by_agent(df, col, high):
    """Is the flag -> acceptance association still there within each agent? (agent affects both how PRs
    are described and how they are merged, so it can confound the pooled numbers)"""
    closed = df[df.closed]
    lines, strata = [f"  {'agent':<14}{'closed':>7}{'flagged':>9}{'acc. flagged':>14}{'acc. not':>10}"], []
    for agent, g in closed.groupby("agent"):
        f = g[col].isin(high)
        a, b = int((f & g.accepted).sum()), int((f & ~g.accepted).sum())
        c, d = int((~f & g.accepted).sum()), int((~f & ~g.accepted).sum())
        strata.append(((a, b), (c, d)))
        acc_f = f"{a / (a + b):.1%}" if a + b else "-"
        acc_n = f"{c / (c + d):.1%}" if c + d else "-"
        lines.append(f"  {agent:<14}{len(g):>7}{a + b:>9}{acc_f:>14}{acc_n:>10}")
    or_, p = mantel_haenszel(strata)
    lines.append(f"  agent-adjusted (Mantel-Haenszel) odds ratio of acceptance, flagged vs not: {or_:.2f}, p {p:.3g}")
    return "\n".join(lines)


def report(title, df):
    print(f"\n=== {title}: {len(df)} PRs, {df.closed.sum()} closed, "
          f"{(~df.closed).sum()} still open (excluded from acceptance)")
    for col, who in (("pred", "detector"), ("gold", "human labels")):
        if df[col].isna().all():
            continue
        print(f"\n by {who}:")
        print(group_table(df, col, [(l, df[col] == l) for l in LABELS]))
        for h, high in HIGH.items():
            print(f"  high = {h}: {tests(df, col, high)}")
        if col == "pred":
            print(f"\n by agent, detector high = partial+misaligned:")
            print(by_agent(df, col, HIGH["partial+misaligned"]))
    m = df.dropna(subset=["merge_hours", "score"])
    if len(m) > 2 and m.score.nunique() > 1:
        rho, p = stats.spearmanr(m.score, m.merge_hours)
        print(f"\n mci_score vs merge time (merged PRs): Spearman {rho:.3f}, p {p:.3g}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run dirs (later ones win per PR)")
    ap.add_argument("--outcomes-file", default="pull_request.parquet", help="AIDev table holding these PRs")
    ap.add_argument("--revision", default="v4", help="AIDev release (the labeled 974 are in v4)")
    a = ap.parse_args(argv)

    rows = load_results(a.runs)
    df = build_frame(rows, fetch_outcomes(list(rows), a.outcomes_file, a.revision))
    missing = df.state.isna().sum()
    print(f"{len(df)} scored PRs from {', '.join(a.runs)}; outcomes found for {len(df) - missing}")
    df = df[df.state.notna()]
    report("All PRs", df)
    report("Readable-diff PRs only", df[df.readable.fillna(False).astype(bool)])


if __name__ == "__main__":
    main()
