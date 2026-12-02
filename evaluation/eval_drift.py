"""Q3 drift: did MCI rates or types change between PRs created before and after the PR-MCI cutoff?

    python eval_drift.py              # writes results/drift.md

Both samples are random AIDev v4 PRs drawn the same way (data_pipeline/06_aidev_sample.py), 1,500 each:
before = May to Jul 2025, after = Aug to Oct 2025, judged by the same frozen detector (prompt v2). So any difference
is a change in the PRs, measured with one instrument, not a detector-vs-human difference.

Adds to what slide 8 reports: Wilson 95% CIs and risk differences, which types drive the type shift
(per-type tests), effect size (Cramér's V), agent-adjusted odds ratios with CIs (statsmodels Mantel-Haenszel),
the shift with empty-diff PRs removed, and Holm/Bonferroni correction over every test in the file.
"""
import argparse

import numpy as np
import pandas as pd
from scipy import stats

from common import HIGH, SETS, TYPES, load_run, md_table, subset, write_report
from stats_utils import adjust, chi2_2xk, cmh, fmt_p, pct, wilson

PERIODS = {"before": "May–Jul 2025", "after": "Aug–Oct 2025"}

CLAIMED = {  # slide 8
    "flag_before": 0.262, "flag_after": 0.259, "flag_p": 0.90,
    "mis_before": 0.075, "mis_after": 0.100, "mis_p": 0.017,
    "phantom_before": 0.16, "phantom_after": 0.28, "type_p": 0.0007,
    "under_before": 0.62, "under_after": 0.51,
    "empty_before": 0.019, "empty_after": 0.035, "empty_p": 0.06,
    "copilot_before": 0.42, "copilot_after": 0.34, "codex_before": 0.11, "codex_after": 0.17,
    "agent_or": 0.99, "agent_or_p": 0.90,
}


def load():
    b, a = load_run("aidev_before"), load_run("aidev_after")
    b["period"], a["period"] = "before", "after"
    df = pd.concat([b, a], ignore_index=True)
    df["flag"] = df["pred_label"].isin(HIGH["partial+misaligned"])
    df["mis"] = df["pred_label"] == "misaligned"
    df["empty"] = df["diff_status"].isin({"empty", "no_file_rows"})
    return df


def two_period(df, col):
    """Rates per period with Wilson CIs, risk difference with a Newcombe-style CI, and a chi-square p."""
    out = {}
    for p in PERIODS:
        x = df.loc[df["period"] == p, col]
        out[p] = (int(x.sum()), len(x), x.mean(), *wilson(int(x.sum()), len(x)))
    (kb, nb, rb, lb, hb), (ka, na, ra, la, ha) = out["before"], out["after"]
    d = ra - rb
    d_lo = d - np.sqrt((ra - la) ** 2 + (hb - rb) ** 2)
    d_hi = d + np.sqrt((ha - ra) ** 2 + (rb - lb) ** 2)
    _, p, _, _, _ = chi2_2xk([[kb, nb - kb], [ka, na - ka]])
    return out, (d, d_lo, d_hi), p


def agent_or(df, col):
    """Agent-adjusted odds ratio of `col`, after vs before (Mantel-Haenszel over agents)."""
    strata = []
    for _, g in df.groupby("agent"):
        a_, b_ = g[g["period"] == "after"], g[g["period"] == "before"]
        strata.append([[a_[col].sum(), (~a_[col]).sum()], [b_[col].sum(), (~b_[col]).sum()]])
    return cmh(strata)


def type_table(flagged):
    t = pd.crosstab(flagged["pred_type"], flagged["period"]).reindex(index=TYPES, columns=list(PERIODS),
                                                                      fill_value=0)
    return t


def merge_rare(t, min_expected=5):
    expected = np.outer(t.sum(axis=1), t.sum(axis=0)) / t.values.sum()
    rare = (expected < min_expected).any(axis=1)
    if not rare.any():
        return t
    return pd.concat([t[~rare], t[rare].sum().to_frame("rarer types").T])


def section(df, set_name, pvals):
    d = subset(df, set_name)
    lines = [f"## {set_name} PRs: {(d['period'] == 'before').sum()} before, {(d['period'] == 'after').sum()} after\n"]

    rows = []
    for col, label in (("flag", "Flagged (partial + misaligned)"), ("mis", "Misaligned"),
                       ("empty", "Empty-diff PRs")):
        if set_name != "Full" and col == "empty":
            continue
        out, (dd, lo, hi), p = two_period(d, col)
        o, olo, ohi, op = agent_or(d, col) if col != "empty" else (np.nan,) * 4
        pvals.append((f"{set_name}: {label} rate", p))
        if col != "empty":
            pvals.append((f"{set_name}: {label}, agent-adjusted", op))
        rows.append([label] + [f"{pct(out[k][2])} [{pct(out[k][3])}, {pct(out[k][4])}]" for k in PERIODS]
                    + [f"{100 * dd:+.1f} pts [{100 * lo:+.1f}, {100 * hi:+.1f}]", fmt_p(p),
                       "n/a" if np.isnan(o) else f"{o:.2f} [{olo:.2f}, {ohi:.2f}], p {fmt_p(op)}"])
    lines.append(md_table(rows, ["rate", f"before ({PERIODS['before']})", f"after ({PERIODS['after']})",
                                 "difference [95% CI]", "chi-square p", "agent-adjusted OR, after vs before"]))

    # alignment as 3 classes
    t3 = pd.crosstab(d["pred_label"], d["period"]).reindex(columns=list(PERIODS), fill_value=0)
    chi2, p3, dof, v, _ = chi2_2xk(t3.values)
    pvals.append((f"{set_name}: 3-class alignment distribution", p3))
    lines.append(f"\n3-class alignment distribution: chi-square {chi2:.2f}, dof {dof}, p {fmt_p(p3)}, "
                 f"Cramér's V {v:.3f}.\n")

    # types among flagged PRs
    flagged = d[d["pred_label"] != "aligned"]
    t = type_table(flagged)
    tm = merge_rare(t)
    chi2, pt, dof, v, _ = chi2_2xk(tm.values)
    pvals.append((f"{set_name}: MCI type distribution among flagged", pt))
    share = t / t.sum(axis=0)
    rows = []
    for ty in TYPES:
        kb, ka = int(t.at[ty, "before"]), int(t.at[ty, "after"])
        nb, na = int(t["before"].sum()), int(t["after"].sum())
        if kb + ka == 0:
            continue
        p_ty = stats.fisher_exact([[ka, na - ka], [kb, nb - kb]])[1]
        rows.append([ty, f"{kb} ({pct(share.at[ty, 'before'], 0)})", f"{ka} ({pct(share.at[ty, 'after'], 0)})",
                     fmt_p(p_ty)])
    lines.append(f"### MCI type among flagged PRs ({int(t['before'].sum())} before, {int(t['after'].sum())} after)\n\n"
                 f"Overall test (types with expected count < 5 merged): chi-square {chi2:.2f}, dof {dof}, "
                 f"p {fmt_p(pt)}, Cramér's V {v:.3f} (0.1 small, 0.3 medium). Per-type Fisher exact p-values are "
                 "follow-ups showing which types move; they are not corrected.\n\n"
                 + md_table(rows, ["type", "before n (share)", "after n (share)", "per-type Fisher p"]))

    # agents
    rows = []
    for agent, g in d.groupby("agent"):
        r = {p: g.loc[g["period"] == p, "flag"] for p in PERIODS}
        p_a = stats.fisher_exact([[r["after"].sum(), (~r["after"]).sum()],
                                  [r["before"].sum(), (~r["before"]).sum()]])[1]
        rows.append([agent, f"{len(r['before'])} / {len(r['after'])}", pct(r["before"].mean()),
                     pct(r["after"].mean()), fmt_p(p_a)])
    lines.append("\n### Flag rate by agent\n\n" + md_table(rows, ["agent", "PRs before / after", "before", "after",
                                                                   "Fisher p (uncorrected)"]))
    return "\n".join(lines) + "\n", t


def without_empty(df, pvals):
    """Is the type shift just more empty-diff PRs? Repeat the type test excluding them."""
    d = df[~df["empty"]]
    flagged = d[d["pred_label"] != "aligned"]
    t = merge_rare(type_table(flagged))
    chi2, p, dof, v, _ = chi2_2xk(t.values)
    pvals.append(("Non-empty PRs: MCI type distribution among flagged", p))
    ph = type_table(flagged).loc["phantom_changes"] / type_table(flagged).sum(axis=0)
    return ("## Is the type shift only empty-diff PRs?\n\n"
            f"Excluding empty-diff / no-file PRs ({int(df['empty'].sum())} PRs), phantom_changes is "
            f"{pct(ph['before'])} of flagged before and {pct(ph['after'])} after; type test chi-square {chi2:.2f}, "
            f"dof {dof}, p {fmt_p(p)}, Cramér's V {v:.3f}.\n")


def multiplicity(pvals):
    names, ps = zip(*pvals)
    holm, bonf = adjust(ps, "holm"), adjust(ps, "bonferroni")
    rows = [[n, fmt_p(p), fmt_p(h), fmt_p(b), "yes" if h < 0.05 else "no"]
            for n, p, h, b in sorted(zip(names, ps, holm, bonf), key=lambda x: x[1])]
    return (f"## Multiple comparisons\n\n{len(ps)} tests in this file. Holm controls the family-wise error rate "
            "like Bonferroni but is less conservative.\n\n"
            + md_table(rows, ["test", "p", "Holm p", "Bonferroni p", "significant after Holm"]) + "\n")


def verify(df, types_full):
    rows = []

    def chk(name, claimed, ours, tol, fmt=pct):
        ok = abs(ours - claimed) <= tol
        rows.append([name, fmt(claimed), fmt(ours), "yes" if ok else "**NO**"])
        return ok

    out, _, p = two_period(df, "flag")
    chk("flagged before", CLAIMED["flag_before"], out["before"][2], 0.0005)
    chk("flagged after", CLAIMED["flag_after"], out["after"][2], 0.0005)
    chk("flagged p", CLAIMED["flag_p"], p, 0.005, fmt_p)
    out, _, p = two_period(df, "mis")
    chk("misaligned before", CLAIMED["mis_before"], out["before"][2], 0.0005)
    chk("misaligned after", CLAIMED["mis_after"], out["after"][2], 0.0005)
    chk("misaligned p", CLAIMED["mis_p"], p, 0.0005, fmt_p)
    share = types_full / types_full.sum(axis=0)
    chk("phantom share before", CLAIMED["phantom_before"], share.at["phantom_changes", "before"], 0.005)
    chk("phantom share after", CLAIMED["phantom_after"], share.at["phantom_changes", "after"], 0.005)
    chk("understated share before", CLAIMED["under_before"], share.at["understated_scope", "before"], 0.005)
    chk("understated share after", CLAIMED["under_after"], share.at["understated_scope", "after"], 0.005)
    _, pt, _, _, _ = chi2_2xk(merge_rare(types_full).values)
    chk("type test p", CLAIMED["type_p"], pt, 0.00005, fmt_p)
    out, _, p = two_period(df, "empty")
    chk("empty-diff before", CLAIMED["empty_before"], out["before"][2], 0.0005)
    chk("empty-diff after", CLAIMED["empty_after"], out["after"][2], 0.0005)
    # The slide's p is the chi-square over the whole diff-status mix (empty/ok/partial/patch_unavailable).
    mix_p = chi2_2xk(pd.crosstab(df["diff_status"], df["period"]).values)[1]
    chk("empty-diff p (slide: test over the whole diff-status mix)", CLAIMED["empty_p"], mix_p, 0.005, fmt_p)
    rows.append(["empty-diff p, direct test of empty vs not (not on slide)", "-", fmt_p(p), "-"])
    for agent, key in (("Copilot", "copilot"), ("OpenAI_Codex", "codex")):
        for p_ in PERIODS:
            g = df[(df["agent"] == agent) & (df["period"] == p_)]
            chk(f"{agent} flag rate {p_}", CLAIMED[f"{key}_{p_}"], g["flag"].mean(), 0.005)
    o, _, _, op = agent_or(df, "flag")
    chk("agent-adjusted OR", CLAIMED["agent_or"], o, 0.005, lambda x: f"{x:.2f}")
    chk("agent-adjusted OR p", CLAIMED["agent_or_p"], op, 0.005, fmt_p)
    checked = [r for r in rows if r[-1] != "-"]
    bad = sum(r[-1] != "yes" for r in checked)
    return (f"## Check against slide 8\n\n{len(checked) - bad} of {len(checked)} numbers reproduced independently"
            f"{'.' if not bad else f'; {bad} differ.'}\n\n"
            "Note: the slide's empty-diff p (0.06) tests the whole diff-status mix. Testing the empty-diff share "
            "directly gives p 0.009, which is stronger but still not significant after Holm correction "
            "(see Multiple comparisons).\n\n"
            + md_table(rows, ["number", "claimed", "recomputed", "match"]) + "\n"), bad


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    df = load()
    pvals = []
    full_text, types_full = section(df, "Full", pvals)
    read_text, _ = section(df, "Readable-diff", pvals)
    empty_text = without_empty(df, pvals)
    check, bad = verify(df, types_full)
    mix = pd.crosstab(df["agent"], df["period"])
    header = ("# Drift evaluation (Q3)\n\n"
              "Frozen detector (prompt v2) on two random AIDev v4 samples drawn the same way: "
              f"before = {PERIODS['before']}, after = {PERIODS['after']}. Rows with status `ok` only "
              f"({(df['period'] == 'before').sum()} before, {(df['period'] == 'after').sum()} after; 2 per period "
              "hit the reply cap). Generated by `evaluation/eval_drift.py` from the committed run files.\n\n"
              "Agent mix is identical by design: "
              + ", ".join(f"{a} {mix.at[a, 'before']}/{mix.at[a, 'after']}" for a in mix.index)
              + " (before/after). Percentages in brackets are 95% Wilson CIs. Chi-square p-values use scipy's "
              "default Yates correction on 2x2 tables, as the slides do.\n")
    parts = [header, full_text, read_text, empty_text, multiplicity(pvals), check]
    path = write_report("drift.md", "\n".join(parts))
    print("\n".join(parts))
    print(f"\nwrote {path}")
    return bad


if __name__ == "__main__":
    main()
