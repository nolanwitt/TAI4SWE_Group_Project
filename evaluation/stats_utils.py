"""Metrics and statistical tests used by the evaluation scripts."""
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.contingency_tables import StratifiedTable, mcnemar
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

B_DEFAULT = 2000
SEED = 591


def prf(gold, pred):
    """Precision, recall, F1 for boolean arrays (0 when undefined, as in scikit-learn's zero_division=0)."""
    gold, pred = np.asarray(gold, bool), np.asarray(pred, bool)
    tp = np.sum(gold & pred)
    fp = np.sum(~gold & pred)
    fn = np.sum(gold & ~pred)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return float(p), float(r), float(2 * p * r / (p + r) if p + r else 0.0)


def f1(gold, pred):
    return prf(gold, pred)[2]


def bootstrap_ci(stat, *arrays, B=B_DEFAULT, seed=SEED, alpha=0.05):
    """Percentile CI of stat(*arrays) over PR-level resamples (same indices for every array)."""
    arrays = [np.asarray(a) for a in arrays]
    n = len(arrays[0])
    rng = np.random.default_rng(seed)
    vals = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, n, n)
        vals[b] = stat(*(a[idx] for a in arrays))
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def paired_f1_diff(gold, pred_a, pred_b, B=B_DEFAULT, seed=SEED):
    """F1(a) - F1(b) on the same PRs, with a paired bootstrap CI and the share of resamples where a <= b."""
    gold, pred_a, pred_b = (np.asarray(x, bool) for x in (gold, pred_a, pred_b))
    rng = np.random.default_rng(seed)
    n = len(gold)
    diffs = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, n, n)
        diffs[b] = f1(gold[idx], pred_a[idx]) - f1(gold[idx], pred_b[idx])
    return (f1(gold, pred_a) - f1(gold, pred_b), float(np.quantile(diffs, 0.025)),
            float(np.quantile(diffs, 0.975)), float(np.mean(diffs <= 0)))


def mcnemar_p(gold, pred_a, pred_b):
    """Exact McNemar test on per-PR correctness of two binary classifiers."""
    gold, pred_a, pred_b = (np.asarray(x, bool) for x in (gold, pred_a, pred_b))
    ca, cb = pred_a == gold, pred_b == gold
    table = [[np.sum(ca & cb), np.sum(ca & ~cb)], [np.sum(~ca & cb), np.sum(~ca & ~cb)]]
    return float(mcnemar(table, exact=True).pvalue), int(table[0][1]), int(table[1][0])


def wilson(k, n):
    lo, hi = proportion_confint(k, n, method="wilson")
    return float(lo), float(hi)


def chi2_2xk(table):
    """Chi-square of independence (scipy default: Yates correction on 2x2 tables)."""
    table = np.asarray(table)
    table = table[table.sum(axis=1) > 0]
    chi2, p, dof, expected = stats.chi2_contingency(table)
    n = table.sum()
    v = np.sqrt(chi2 / (n * (min(table.shape) - 1)))  # Cramér's V, effect size
    return float(chi2), float(p), int(dof), float(v), expected


def cmh(strata):
    """Mantel-Haenszel pooled odds ratio, its 95% CI and the continuity-corrected CMH test p-value.

    strata: list of 2x2 tables [[a, b], [c, d]] (one per agent). Strata with an empty row or column carry
    no information and are dropped.
    """
    tables = [np.asarray(t, float) for t in strata]
    tables = [t for t in tables if (t.sum(axis=0) > 0).all() and (t.sum(axis=1) > 0).all()]
    st = StratifiedTable(tables)
    lo, hi = st.oddsratio_pooled_confint()
    return float(st.oddsratio_pooled), float(lo), float(hi), float(st.test_null_odds(correction=True).pvalue)


def adjust(pvals, method):
    return multipletests(pvals, method=method)[1]


def median_ci(x, B=B_DEFAULT, seed=SEED):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return float("nan"), float("nan")
    return bootstrap_ci(np.median, x, B=B, seed=seed)


def fmt_p(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "n/a"
    if p == 0:
        return "<1e-300"  # underflow: scipy/statsmodels report these as exactly 0
    return f"{p:.2g}" if p < 0.001 else f"{p:.3f}"


def pct(x, d=1):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.{d}f}%"


def as_bool(series: pd.Series) -> np.ndarray:
    return series.astype(bool).to_numpy()
