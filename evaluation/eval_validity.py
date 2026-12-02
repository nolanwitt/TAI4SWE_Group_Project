"""Q4 validity: do the detector's flags line up with real PR outcomes (acceptance, time to merge)?

    python eval_validity.py           # writes results/validity.md (downloads AIDev v4 pull_request.parquet once)

Outcomes come from AIDev v4 `pull_request.parquet` (state, created_at, merged_at), cached in cache/.
Definitions, as in PR-MCI: acceptance = merged / closed; merge time = merged_at − created_at for merged PRs,
summarised by medians because it is heavily skewed.

Two samples:
  PR-MCI 974       the hand-labeled PRs, frozen v2 verdicts (runs/v2_dev + runs/v2_test); human labels shown too
  AIDev random     the 2 x 1,500 random drift samples (runs/aidev_before + runs/aidev_after)

Adds to what slide 9 reports: CIs on acceptance and medians, a logistic regression with agent fixed effects
(alternative to Mantel-Haenszel), merge-time regression on log hours adjusted for agent, partial and misaligned
analysed separately, and the effect with empty-diff PRs removed.
"""
import argparse

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from common import CACHE, HIGH, LABELS, load_run, md_table, write_report
from stats_utils import cmh, fmt_p, median_ci, pct, wilson

CLAIMED = {  # slide 9 (random samples) and FROZEN.md (974)
    ("random", "aligned"): (2216, 0.720, 0.2), ("random", "partial"): (518, 0.718, 7.8),
    ("random", "misaligned"): (262, 0.473, 0.8), ("random", "misaligned, readable"): (189, 0.65, 0.9),
    ("974", "aligned"): (548, 0.732, 0.1), ("974", "partial"): (146, 0.658, 18.1),
    ("974", "misaligned"): (280, 0.096, 5.0),
    "random_or": (0.94, 0.50), "974_or": 0.32, "random_mw_log10p": -45,
}


def outcomes(ids):
    CACHE.mkdir(exist_ok=True)
    cache = CACHE / "outcomes_pull_request_v4.parquet"
    if cache.exists():
        have = pd.read_parquet(cache)
        if set(ids) <= set(have["pr_id"]):
            return have
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    path = hf_hub_download("hao-li/AIDev", "pull_request.parquet", repo_type="dataset", revision="v4")
    wanted, parts = set(ids), []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=65_536,
                                                   columns=["id", "state", "created_at", "merged_at"]):
        t = batch.to_pandas()
        t = t[t["id"].isin(wanted)]
        if len(t):
            parts.append(t)
    out = pd.concat(parts, ignore_index=True).drop_duplicates("id").rename(columns={"id": "pr_id"})
    out.to_parquet(cache, index=False)
    return out


def frame(runs):
    df = load_run(*runs)
    o = outcomes(df["pr_id"].tolist())
    df = df.merge(o, on="pr_id", how="left")
    missing = int(df["state"].isna().sum())
    df = df[df["state"].notna()].copy()
    df["closed"] = df["state"].eq("closed") | df["merged_at"].notna()
    df["accepted"] = df["merged_at"].notna()
    created = pd.to_datetime(df["created_at"], utc=True)
    df["merge_hours"] = (pd.to_datetime(df["merged_at"], utc=True) - created).dt.total_seconds() / 3600
    df["flag"] = df["pred_label"].isin(HIGH["partial+misaligned"])
    df["readable"] = df["has_readable_diff"].astype(bool)
    return df, missing


def group_rows(df, col, groups):
    rows = []
    for name, mask in groups:
        g = df[mask]
        c = g[g["closed"]]
        k, n = int(c["accepted"].sum()), len(c)
        lo, hi = wilson(k, n) if n else (np.nan, np.nan)
        med = g["merge_hours"].median()
        mlo, mhi = median_ci(g["merge_hours"])
        rows.append([name, len(g), f"{pct(k / n if n else np.nan)} [{pct(lo)}, {pct(hi)}]",
                     f"{med:.1f} [{mlo:.1f}, {mhi:.1f}]", int(g["merge_hours"].notna().sum())])
    return rows


def adjusted(df, col_flag):
    """Agent-adjusted association of a flag with acceptance (MH and logit) and with log merge time (OLS)."""
    c = df[df["closed"]].copy()
    c["f"] = c[col_flag].astype(int)
    c["acc"] = c["accepted"].astype(int)
    strata = [[[int((g.f & g.acc).sum()), int((g.f & (1 - g.acc)).sum())],
               [int(((1 - g.f) & g.acc).sum()), int(((1 - g.f) & (1 - g.acc)).sum())]]
              for _, g in c.groupby("agent")]
    mh = cmh(strata)
    try:
        m = smf.logit("acc ~ f + C(agent)", data=c).fit(disp=0)
        lo, hi = np.exp(m.conf_int().loc["f"])
        logit = (float(np.exp(m.params["f"])), float(lo), float(hi), float(m.pvalues["f"]))
    except Exception:  # perfect separation in a small subset
        logit = (np.nan,) * 4
    mg = df[df["merge_hours"].notna()].copy()
    mg["f"] = mg[col_flag].astype(int)
    mg["log_h"] = np.log1p(mg["merge_hours"].clip(lower=0))
    ols = smf.ols("log_h ~ f + C(agent)", data=mg).fit(cov_type="HC3")
    mw = stats.mannwhitneyu(mg.loc[mg.f == 1, "merge_hours"], mg.loc[mg.f == 0, "merge_hours"]).pvalue \
        if mg.f.nunique() == 2 else np.nan
    return mh, logit, (float(np.expm1(ols.params["f"])), float(ols.pvalues["f"])), float(mw)


def effects_table(df):
    rows = []
    subsets = [("all PRs", df), ("readable diffs", df[df["readable"]]),
               ("excluding empty-diff", df[~df["diff_status"].isin({"empty", "no_file_rows"})])]
    flags = [("partial or misaligned", "flag"), ("misaligned", "is_mis"), ("partial", "is_partial")]
    df = df.assign(is_mis=df["pred_label"] == "misaligned", is_partial=df["pred_label"] == "partial")
    for sname, s in subsets:
        s = s.assign(is_mis=s["pred_label"] == "misaligned", is_partial=s["pred_label"] == "partial")
        for fname, col in flags:
            ref = s if col == "flag" else s[(s["pred_label"] == "aligned") | s[col]]  # vs aligned only
            mh, lg, (mult, p_ols), mw = adjusted(ref, col)
            rows.append([sname, fname + ("" if col == "flag" else " vs aligned"), int(ref[col].sum()),
                         f"{mh[0]:.2f} [{mh[1]:.2f}, {mh[2]:.2f}], p {fmt_p(mh[3])}",
                         "n/a" if np.isnan(lg[0]) else f"{lg[0]:.2f} [{lg[1]:.2f}, {lg[2]:.2f}], p {fmt_p(lg[3])}",
                         fmt_p(mw), f"{100 * mult:+.0f}%, p {fmt_p(p_ols)}"])
    return md_table(rows, ["PRs", "flag", "flagged n", "acceptance OR, Mantel-Haenszel by agent",
                           "acceptance OR, logit + agent", "merge time Mann-Whitney p (unadjusted)",
                           "merge time, agent-adjusted (OLS on log hours)"])


def section(title, df, missing, human=False):
    lines = [f"## {title}\n", f"{len(df)} PRs with outcomes ({missing} missing from AIDev), "
                              f"{int(df['closed'].sum())} closed, {int(df['merge_hours'].notna().sum())} merged.\n"]
    hdr = ["group", "PRs", "accepted [95% CI]", "median hours to merge [95% CI]", "merged"]
    lines.append("### By detector verdict\n")
    lines.append(md_table(group_rows(df, "pred_label", [(l, df["pred_label"] == l) for l in LABELS]
                                     + [("misaligned, readable diffs", (df["pred_label"] == "misaligned") & df["readable"]),
                                        ("aligned, readable diffs", (df["pred_label"] == "aligned") & df["readable"])]), hdr))
    if human:
        lines.append("\n### By human label (reference)\n")
        lines.append(md_table(group_rows(df, "gold_label", [(l, df["gold_label"] == l) for l in LABELS]
                                         + [("misaligned, readable diffs",
                                             (df["gold_label"] == "misaligned") & df["readable"])]), hdr))
    lines.append("\n### Flag effects, adjusted for agent\n\n"
                 "Odds ratio < 1 = flagged PRs are less likely to be accepted. Merge-time column: how much longer "
                 "flagged PRs take, from a regression of log(1 + hours) on the flag plus agent (robust SEs). "
                 "'misaligned vs aligned' and 'partial vs aligned' leave the other flagged group out.\n")
    lines.append(effects_table(df))
    rho, p = stats.spearmanr(*df.dropna(subset=["merge_hours"])[["mci_score", "merge_hours"]].T.values)
    lines.append(f"\nmci_score vs merge time (merged PRs): Spearman {rho:.3f}, p {fmt_p(p)}.\n")
    return "\n".join(lines) + "\n"


def verify(rand, ref974):
    rows = []

    def chk(name, claimed, ours, tol, fmt=lambda x: f"{x}"):
        ok = abs(ours - claimed) <= tol
        rows.append([name, fmt(claimed), fmt(ours), "yes" if ok else "**NO**"])

    for (sample, label), (n, acc, med) in [(k, v) for k, v in CLAIMED.items() if isinstance(k, tuple)]:
        df = rand if sample == "random" else ref974
        g = df[df["pred_label"] == "misaligned"]
        if label == "misaligned, readable":
            g = g[g["readable"]]
        elif label != "misaligned":
            g = df[df["pred_label"] == label]
        c = g[g["closed"]]
        chk(f"{sample}: {label} PRs", n, len(g), 0)
        chk(f"{sample}: {label} accepted", acc, c["accepted"].mean(), 0.005 if sample == "random" else 0.0005, pct)
        chk(f"{sample}: {label} median hours", med, g["merge_hours"].median(), 0.05, lambda x: f"{x:.1f}")
    mh, _, _, mw = adjusted(rand, "flag")
    chk("random: agent-adjusted acceptance OR", CLAIMED["random_or"][0], mh[0], 0.005, lambda x: f"{x:.2f}")
    chk("random: its p", CLAIMED["random_or"][1], mh[3], 0.005, fmt_p)
    chk("974: agent-adjusted acceptance OR", CLAIMED["974_or"], adjusted(ref974, "flag")[0][0], 0.005,
        lambda x: f"{x:.2f}")
    chk("random: merge time Mann-Whitney p (order of magnitude)", CLAIMED["random_mw_log10p"],
        round(np.log10(mw)), 0, lambda x: f"1e{x}")
    bad = sum(r[-1] != "yes" for r in rows)
    return (f"## Check against slide 9 / FROZEN.md\n\n{len(rows) - bad} of {len(rows)} numbers reproduced "
            f"independently{'.' if not bad else f'; {bad} differ.'}\n\n"
            + md_table(rows, ["number", "claimed", "recomputed", "match"]) + "\n"), bad


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    ref974, m1 = frame(["v2_dev", "v2_test"])
    rand, m2 = frame(["aidev_before", "aidev_after"])
    header = ("# Validity evaluation (Q4): do flags match real outcomes?\n\n"
              "Acceptance = merged / closed; merge time = merged_at − created_at (merged PRs), medians with "
              "bootstrap 95% CIs; acceptance CIs are Wilson. Outcomes from AIDev v4 `pull_request.parquet`. "
              "Generated by `evaluation/eval_validity.py`. These are associations, not causes: a bad description "
              "does not necessarily cause the rejection.\n")
    check, bad = verify(rand, ref974)
    parts = [header, section("AIDev random samples (2 x 1,500, frozen v2)", rand, m2),
             section("PR-MCI 974 hand-labeled PRs (frozen v2)", ref974, m1, human=True), check]
    path = write_report("validity.md", "\n".join(parts))
    print("\n".join(parts))
    print(f"\nwrote {path}")
    return bad


if __name__ == "__main__":
    main()
