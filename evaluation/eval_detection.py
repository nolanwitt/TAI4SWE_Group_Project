"""Q1/Q2 detection evaluation on the held-out test split (649 PRs), recomputed from the committed predictions.

    python eval_detection.py          # writes results/detection.md and results/detection_metrics.csv

Systems (all scored on the same test PRs):
  rule        "empty diff or no file rows => misaligned" (no model)
  embedding   Qwen3-Embedding-0.6B description-vs-diff distance; threshold picked on the dev split only
  llm_v1      prompt v1 (runs/v1_medium, restricted to test PRs)
  llm_v2      prompt v2, the frozen detector (runs/v2_test)
  llm_v2fs    prompt v2 + 6 few-shot examples (runs/v2fs_test)

Adds to what the slides report: 95% bootstrap CIs, paired tests (bootstrap + McNemar) against the frozen v2,
per-type P/R/F1, a type confusion matrix, 3-class agreement (Cohen's kappa), threshold-free AUC / AP,
per-agent F1, and error examples. Ends with a check of every number on slide 7 / FROZEN.md.
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, cohen_kappa_score, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score)

from common import (HIGH, LABELS, SETS, TYPES, empty_diff_rule, load_run, md_table, subset,
                    write_report)
from stats_utils import bootstrap_ci, f1, fmt_p, mcnemar_p, paired_f1_diff, prf

SYSTEMS = ["rule", "embedding", "llm_v1", "llm_v2", "llm_v2fs"]
NAMES = {"rule": "Rule: empty diff = misaligned", "embedding": "Embedding (Qwen3-0.6B)",
         "llm_v1": "LLM, prompt v1", "llm_v2": "LLM, prompt v2 (frozen)",
         "llm_v2fs": "LLM, prompt v2 few-shot"}

# Numbers as presented on slide 7 and in detector/FROZEN.md, to verify against.
CLAIMED_F1 = {
    ("rule", "Full", "misaligned"): 0.878, ("rule", "Full", "partial+misaligned"): 0.658,
    ("rule", "Readable-diff", "partial+misaligned"): 0.000,
    ("embedding", "Full", "misaligned"): 0.835, ("embedding", "Full", "partial+misaligned"): 0.713,
    ("embedding", "Readable-diff", "partial+misaligned"): 0.479,
    ("embedding", "Readable-diff", "misaligned"): 0.341,
    ("llm_v1", "Full", "misaligned"): 0.886, ("llm_v1", "Full", "partial+misaligned"): 0.780,
    ("llm_v1", "Readable-diff", "partial+misaligned"): 0.525, ("llm_v1", "Readable-diff", "misaligned"): 0.444,
    ("llm_v2", "Full", "misaligned"): 0.873, ("llm_v2", "Full", "partial+misaligned"): 0.819,
    ("llm_v2", "Readable-diff", "partial+misaligned"): 0.640, ("llm_v2", "Readable-diff", "misaligned"): 0.353,
    ("llm_v2fs", "Full", "misaligned"): 0.886, ("llm_v2fs", "Full", "partial+misaligned"): 0.817,
    ("llm_v2fs", "Readable-diff", "partial+misaligned"): 0.633,
    ("llm_v2fs", "Readable-diff", "misaligned"): 0.291,
}
CLAIMED_TYPE_ACC = {"llm_v1": 0.517, "llm_v2": 0.582, "llm_v2fs": 0.590}
CLAIMED_PARTIAL_CAUGHT = {"llm_v1": 30, "llm_v2": 49, "llm_v2fs": 58}   # of 115 partial test PRs
CLAIMED_ALIGNED_FLAGGED = {"llm_v1": 33, "llm_v2": 45, "llm_v2fs": 48}  # of 355 aligned test PRs


# ---------- predictions ----------

def best_threshold(gold, score):
    """Threshold maximising F1 of (score >= t); ties go to the lowest threshold, scanned in sorted order."""
    best_t, best_f = np.inf, -1.0
    for t in np.unique(score):
        f = f1(gold, score >= t)
        if f > best_f:
            best_t, best_f = t, f
    return best_t


def load_systems():
    """Test-split predictions for every system, plus the dev-split embedding rows (for thresholds)."""
    llm = {"llm_v1": load_run("v1_medium"), "llm_v2": load_run("v2_test"), "llm_v2fs": load_run("v2fs_test")}
    llm = {k: v[v["split"] == "test"].set_index("pr_id") for k, v in llm.items()}
    emb = load_run("embedding_Qwen3-Embedding-0.6B", ok_only=False).set_index("pr_id")
    base = llm["llm_v2"]  # the frozen detector's test PRs are the reference set
    rule = base[["diff_status", "has_readable_diff", "gold_label", "gold_type", "agent"]].copy()
    rule["pred_label"] = empty_diff_rule(rule)
    return {"rule": rule, **llm}, emb


def embedding_flags(emb, set_name, high):
    """Binary flag on test PRs from a threshold chosen on dev PRs of the same set and definition."""
    dev, test = emb[emb["split"] == "dev"], emb[emb["split"] == "test"]
    dev, test = subset(dev, set_name), subset(test, set_name)
    t = best_threshold(dev["gold_label"].isin(high).to_numpy(), dev["mci_distance"].to_numpy())
    return test["mci_distance"] >= t, t


# ---------- sections ----------

def binary_section(systems, emb):
    rows, records, thresholds = [], [], {}
    for set_name in SETS:
        for h, high in HIGH.items():
            for s in SYSTEMS:
                if s == "embedding":
                    flag, t = embedding_flags(emb, set_name, high)
                    thresholds[(set_name, h)] = t
                    gold = subset(emb[emb["split"] == "test"], set_name).loc[flag.index, "gold_label"].isin(high)
                else:
                    df = subset(systems[s], set_name)
                    gold, flag = df["gold_label"].isin(high), df["pred_label"].isin(high)
                g, p_ = gold.to_numpy(), flag.to_numpy()
                p, r, f = prf(g, p_)
                lo, hi = bootstrap_ci(f1, g, p_)
                records.append({"system": s, "set": set_name, "high": h, "n": len(g), "positives": int(g.sum()),
                                "precision": p, "recall": r, "f1": f, "f1_lo": lo, "f1_hi": hi})
                rows.append([NAMES[s], set_name, h, len(g), int(g.sum()), f"{p:.3f}", f"{r:.3f}",
                             f"**{f:.3f}**" if s == "llm_v2" else f"{f:.3f}", f"[{lo:.3f}, {hi:.3f}]"])
    text = ("## 1. Binary detection on the test split\n\n"
            "95% CIs: percentile bootstrap over PRs (2,000 resamples). `n` = PRs scored, `pos` = human high-MCI.\n\n"
            + md_table(rows, ["system", "set", "high =", "n", "pos", "P", "R", "F1", "F1 95% CI"])
            + "\n\nEmbedding thresholds (fit on dev only): "
            + "; ".join(f"{s} / {h}: distance >= {t:.4f}" for (s, h), t in thresholds.items()) + "\n")
    return text, pd.DataFrame(records)


def paired_section(systems, emb):
    """Frozen v2 vs every other system on exactly the same PRs."""
    rows = []
    v2 = systems["llm_v2"]
    for set_name in SETS:
        for h, high in HIGH.items():
            for other in ["rule", "embedding", "llm_v1", "llm_v2fs"]:
                if other == "embedding":
                    flag, _ = embedding_flags(emb, set_name, high)
                    other_flag = flag
                else:
                    other_flag = subset(systems[other], set_name)["pred_label"].isin(high)
                a = subset(v2, set_name)
                ids = a.index.intersection(other_flag.index)
                gold = a.loc[ids, "gold_label"].isin(high).to_numpy()
                pa = a.loc[ids, "pred_label"].isin(high).to_numpy()
                pb = other_flag.loc[ids].to_numpy()
                d, lo, hi, p_le = paired_f1_diff(gold, pa, pb)
                p_mc, only_a, only_b = mcnemar_p(gold, pa, pb)
                rows.append([NAMES[other], set_name, h, len(ids), f"{d:+.3f}", f"[{lo:+.3f}, {hi:+.3f}]",
                             f"{only_a} / {only_b}", fmt_p(p_mc)])
    return ("## 2. Is the frozen v2 really better? Paired comparisons\n\n"
            "ΔF1 = F1(v2) − F1(other) on the same PRs, paired bootstrap 95% CI. "
            "McNemar (exact) on per-PR correctness; 'v2-only / other-only' = PRs only that system gets right. "
            "A CI that includes 0 means the difference is not established at this sample size.\n\n"
            + md_table(rows, ["v2 vs", "set", "high =", "n", "ΔF1", "95% CI", "v2-only / other-only",
                              "McNemar p"]) + "\n")


def type_section(systems):
    out = ["## 3. 8-type classification\n",
           "On test PRs the humans labeled partial or misaligned. A PR the detector calls `aligned` gets no type "
           "and counts as wrong (as in score.py). Macro-F1 is the unweighted mean over the 8 types, so rare types "
           "count as much as common ones. *Accuracy if flagged* = type accuracy only on PRs the detector did flag, "
           "which separates 'found the problem but named it wrong' from 'missed it'.\n"]
    rows = []
    for s in ["llm_v1", "llm_v2", "llm_v2fs"]:
        df = systems[s]
        df = df[df["gold_type"].notna()]
        gold, pred = df["gold_type"], df["pred_type"].fillna("(none)")
        flagged = df["pred_label"] != "aligned"
        _, _, f_per, sup = precision_recall_fscore_support(gold, pred, labels=TYPES, zero_division=0)
        acc = float((gold == pred).mean())
        lo, hi = bootstrap_ci(lambda g, p: np.mean(g == p), gold.to_numpy(), pred.to_numpy())
        rows.append([NAMES[s], len(df), f"{acc:.3f} [{lo:.3f}, {hi:.3f}]", f"{f_per.mean():.3f}",
                     f"{(gold[flagged] == pred[flagged]).mean():.3f} ({flagged.sum()} flagged)"])
    out.append(md_table(rows, ["system", "n", "accuracy [95% CI]", "macro-F1", "accuracy if flagged"]))

    df = systems["llm_v2"]
    df = df[df["gold_type"].notna()]
    gold, pred = df["gold_type"], df["pred_type"].fillna("(none)")
    p, r, f, sup = precision_recall_fscore_support(gold, pred, labels=TYPES, zero_division=0)
    out.append("\n### Per type, frozen v2\n")
    out.append(md_table([[t, int(n), f"{a:.3f}", f"{b:.3f}", f"{c:.3f}"] for t, n, a, b, c in zip(TYPES, sup, p, r, f)],
                        ["type", "support", "P", "R", "F1"]))
    cols = TYPES + ["(none)"]
    cm = confusion_matrix(gold, pred, labels=cols)[: len(TYPES)]
    short = {t: t.split("_")[0][:9] for t in cols}
    out.append("\n### Type confusion, frozen v2 (rows = human, columns = detector; (none) = called aligned)\n")
    out.append(md_table([[t] + list(map(int, row)) for t, row in zip(TYPES, cm)],
                        ["human \\ detector"] + [short[c] for c in cols]))
    return "\n".join(out) + "\n"


def agreement_section(systems):
    rows = []
    for s in ["llm_v1", "llm_v2", "llm_v2fs"]:
        df = systems[s]
        for set_name in SETS:
            d = subset(df, set_name)
            acc = float((d["gold_label"] == d["pred_label"]).mean())
            k = cohen_kappa_score(d["gold_label"], d["pred_label"], labels=LABELS)
            kw = cohen_kappa_score(d["gold_label"], d["pred_label"], labels=LABELS, weights="linear")
            rows.append([NAMES[s], set_name, len(d), f"{acc:.3f}", f"{k:.3f}", f"{kw:.3f}"])
    d = systems["llm_v2"]
    cm = confusion_matrix(d["gold_label"], d["pred_label"], labels=LABELS)
    return ("## 4. 3-class agreement with the human labels\n\n"
            "Cohen's kappa corrects accuracy for chance; linear-weighted kappa treats aligned→partial as a smaller "
            "error than aligned→misaligned. Rough guide: 0.4–0.6 moderate, 0.6–0.8 substantial.\n\n"
            + md_table(rows, ["system", "set", "n", "accuracy", "kappa", "weighted kappa"])
            + "\n\nFrozen v2, all test PRs (rows = human, columns = detector):\n\n"
            + md_table([[g] + list(map(int, r)) for g, r in zip(LABELS, cm)], ["human \\ detector"] + LABELS) + "\n")


def ranking_section(systems, emb):
    """Threshold-free view: does the score rank high-MCI PRs above the rest?"""
    rows = []
    test_emb = emb[emb["split"] == "test"]
    for set_name in SETS:
        for h, high in HIGH.items():
            for name, df, col in (("LLM v2 mci_score", systems["llm_v2"], "mci_score"),
                                  ("Embedding distance", test_emb, "mci_distance")):
                d = subset(df, set_name)
                g = d["gold_label"].isin(high).to_numpy()
                sc = d[col].to_numpy(float)
                auc = roc_auc_score(g, sc)
                lo, hi = bootstrap_ci(lambda a, b: roc_auc_score(a, b) if 0 < a.sum() < len(a) else np.nan, g, sc)
                rows.append([name, set_name, h, f"{auc:.3f} [{lo:.3f}, {hi:.3f}]",
                             f"{average_precision_score(g, sc):.3f}", f"{g.mean():.3f}"])
    return ("## 5. Threshold-free ranking quality\n\n"
            "ROC-AUC (0.5 = random) and average precision (AP; compare with the base rate) of the continuous score. "
            "The LLM's mci_score is coarse (a few score bands), which limits its AUC.\n\n"
            + md_table(rows, ["score", "set", "high =", "ROC-AUC [95% CI]", "AP", "base rate"]) + "\n")


def agent_section(systems):
    rows = []
    for set_name in SETS:
        df = subset(systems["llm_v2"], set_name)
        for agent, g in df.groupby("agent"):
            gold = g["gold_label"].isin(HIGH["partial+misaligned"])
            p, r, f = prf(gold, g["pred_label"].isin(HIGH["partial+misaligned"]))
            rows.append([set_name, agent, len(g), int(gold.sum()), f"{p:.3f}", f"{r:.3f}", f"{f:.3f}"])
    return ("## 6. Frozen v2 by agent (high = partial+misaligned)\n\n"
            "Small groups: treat as descriptive only.\n\n"
            + md_table(rows, ["set", "agent", "n", "pos", "P", "R", "F1"]) + "\n")


def errors_section(systems, k=5):
    d = subset(systems["llm_v2"], "Readable-diff").reset_index()
    fn = d[d["gold_label"].isin(HIGH["partial+misaligned"]) & (d["pred_label"] == "aligned")]
    fn = fn.assign(_o=fn["gold_label"].map({"misaligned": 0, "partial": 1})).sort_values(["_o", "pr_id"])
    fp = d[(d["gold_label"] == "aligned") & (d["pred_label"] != "aligned")].sort_values("pr_id")

    def rows(x):
        return [[r.pr_id, r.agent, r.gold_label, r.gold_type or "-", r.pred_label, r.pred_type or "-",
                 str(r.evidence or "").replace("|", "/").replace("\n", " ")[:220]] for r in x.head(k).itertuples()]

    hdr = ["pr_id", "agent", "human", "human type", "detector", "detector type", "detector evidence (trimmed)"]
    return ("## 7. Error examples (readable-diff test PRs, frozen v2)\n\n"
            f"{len(fn)} missed (human partial/misaligned, detector aligned); {len(fp)} false alarms "
            "(human aligned, detector flagged). First few of each, misaligned misses first. Each PR's link is "
            "its `html_url` in data/prmci_pairs.jsonl.\n\n"
            "**Missed**\n\n" + md_table(rows(fn), hdr) + "\n\n**False alarms**\n\n" + md_table(rows(fp), hdr) + "\n")


def verify_section(records, systems):
    """Recompute each claimed number under the definition the slides used (documented in the notes)."""
    rows, bad = [], 0
    # The slides count the few-shot run's 2 output_truncated replies as "aligned" (n = 649); section 1 above
    # drops them (n = 647). Recompute the claims their way.
    fs_all = load_run("v2fs_test", ok_only=False)
    fs_all.loc[fs_all["status"] != "ok", "pred_label"] = "aligned"
    for (s, set_name, h), claimed in CLAIMED_F1.items():
        if s == "llm_v2fs":
            d = subset(fs_all, set_name)
            ours = prf(d["gold_label"].isin(HIGH[h]), d["pred_label"].isin(HIGH[h]))[2]
        else:
            ours = records.query("system == @s and set == @set_name and high == @h")["f1"].iloc[0]
        ok = abs(ours - claimed) < 0.0015
        bad += not ok
        rows.append([NAMES[s], set_name, h, f"{claimed:.3f}", f"{ours:.3f}", "yes" if ok else "**NO**"])
    for s, claimed in CLAIMED_TYPE_ACC.items():
        df = systems[s][systems[s]["gold_type"].notna()]
        ours = float((df["gold_type"] == df["pred_type"].fillna("(none)")).mean())
        ok = abs(ours - claimed) < 0.0015
        bad += not ok
        rows.append([NAMES[s], "Full", "8-type accuracy", f"{claimed:.3f}", f"{ours:.3f}", "yes" if ok else "**NO**"])
    for s, claimed in CLAIMED_PARTIAL_CAUGHT.items():
        df = systems[s][systems[s]["gold_label"] == "partial"]
        ours, flagged = int((df["pred_label"] == "partial").sum()), int((df["pred_label"] != "aligned").sum())
        ok = ours == claimed
        bad += not ok
        rows.append([NAMES[s], "Full", f"partial PRs labeled exactly partial (of {len(df)}); "
                     f"flagged at all: {flagged}", claimed, ours, "yes" if ok else "**NO**"])
    for s, claimed in CLAIMED_ALIGNED_FLAGGED.items():
        df = systems[s][systems[s]["gold_label"] == "aligned"]
        ours = int((df["pred_label"] != "aligned").sum())
        ok = ours == claimed
        bad += not ok
        rows.append([NAMES[s], "Full", f"aligned PRs flagged (of {len(df)})", claimed, ours, "yes" if ok else "**NO**"])
    head = (f"## 8. Check against slide 7 / FROZEN.md\n\n"
            f"{len(rows) - bad} of {len(rows)} reported numbers reproduced independently"
            f"{'.' if not bad else f'; {bad} differ (see NO rows).'}\n\n"
            "Definitions the slides use, found while checking:\n"
            "- Few-shot F1: the 2 replies that hit the reply cap count as `aligned` (n = 649). Section 1 drops "
            "them instead (n = 647), which moves F1 by at most 0.003.\n"
            "- \"Partial PRs caught\" (slide 10) means labeled exactly `partial`. Counting any flag "
            "(partial or misaligned), the frozen v2 flags more of them; see the row.\n\n")
    return head + md_table(rows, ["system", "set", "metric", "claimed", "recomputed", "match"]) + "\n", bad


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    systems, emb = load_systems()
    v2 = systems["llm_v2"]
    header = ("# Detection evaluation (Q1, Q2)\n\n"
              f"Test split: {len(v2)} PRs ({', '.join(f'{l} {n}' for l, n in v2['gold_label'].value_counts().items())}); "
              f"readable-diff test PRs: {int(v2['has_readable_diff'].sum())}. "
              "Generated by `evaluation/eval_detection.py` from the committed run files; no model calls.\n\n"
              "Note: the paper's heuristic F1 0.630 is on all 974 PRs, not on this split, so it is not directly "
              "comparable with the numbers below.\n")
    sec1, records = binary_section(systems, emb)
    verify, bad = verify_section(records, systems)
    parts = [header, sec1, paired_section(systems, emb), type_section(systems), agreement_section(systems),
             ranking_section(systems, emb), agent_section(systems), errors_section(systems), verify]
    path = write_report("detection.md", "\n".join(parts))
    records.to_csv(path.with_name("detection_metrics.csv"), index=False)
    print("\n".join(parts))
    print(f"\nwrote {path}")
    return bad


if __name__ == "__main__":
    main()
