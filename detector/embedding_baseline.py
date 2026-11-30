"""Embedding baseline: flag MCI when a PR's description and its diff are semantically far apart.

    python embedding_baseline.py                 # embed (cached), then score
    python embedding_baseline.py --score-only    # rescore from the cached embeddings

Score per PR = 1 - cosine(embed(description), embed(diff summary + diff)); higher = more likely MCI.
A threshold turns the score into a binary flag. To avoid tuning on the PRs we report, the threshold is
picked by stratified 5-fold cross-validation (best F1 on the 4 training folds, applied to the held-out
fold) and the held-out predictions are pooled. AUC is threshold-free. The "best possible threshold"
row (tuned on all PRs) is an optimistic upper bound, reported only for reference.

Binary only: a similarity score says nothing about which of the 8 MCI types applies.

Output in runs/embedding_<model>/: embeddings.npz (cache, gitignored), results.jsonl (per-PR score and
CV flags), config.json.
"""
import argparse
import json
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from prompts import NO_DIFF_TEXT, diff_stats
from score import HIGH, prf, trivial

HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE.parent / "data" / "prmci_pairs.jsonl"
DEFAULT_MODEL = "Qwen/Qwen3-Embedding-0.6B"
QUERY_INSTRUCTION = ("Instruct: Given a pull request description, retrieve the code diff that implements it\n"
                     "Query: ")


# ---------- texts ----------

def description_text(rec):
    return f"{rec.get('title') or ''}\n\n{rec.get('body') or ''}".strip()


def diff_text(rec):
    """Same view of the change the LLM detector gets: summary line, then the patch (or why there is none)."""
    return diff_stats(rec) + "\n\n" + (rec["diff"] or NO_DIFF_TEXT.get(rec["diff_status"], "(empty diff)"))


# ---------- embedding (torch imported lazily so tests and --score-only don't need it) ----------

def embed(texts, model_name, max_tokens, token_budget=8192):
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    model = AutoModel.from_pretrained(model_name, dtype=torch.float16).cuda().eval()
    revision = getattr(model.config, "_commit_hash", None)

    lengths = [len(t) for t in texts]
    order = sorted(range(len(texts)), key=lambda i: -lengths[i])  # longest first: fail fast on OOM
    out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    i = 0
    while i < len(order):
        # batch size from a token budget: one 8K-token diff alone, many short descriptions together
        est = min(max_tokens, lengths[order[i]] // 3 + 16)
        size = max(1, token_budget // est)
        idx = order[i:i + size]
        batch = tok([texts[j] for j in idx], padding=True, truncation=True, max_length=max_tokens,
                    return_tensors="pt").to("cuda")
        with torch.no_grad():
            hidden = model(**batch).last_hidden_state
        vec = torch.nn.functional.normalize(hidden[:, -1].float(), dim=-1)  # left padding: last token
        out[idx] = vec.cpu().numpy()
        i += len(idx)
        print(f"  {i}/{len(texts)} embedded", flush=True)
    del model
    torch.cuda.empty_cache()
    return out, revision


# ---------- evaluation ----------

def auc(gold, score):
    """Probability a random positive scores above a random negative (ties count half)."""
    pos = [s for g, s in zip(gold, score) if g]
    neg = [s for g, s in zip(gold, score) if not g]
    if not pos or not neg:
        return float("nan")
    s = np.asarray(score)
    ranks = np.empty(len(s))
    ranks[np.argsort(s, kind="mergesort")] = np.arange(1, len(s) + 1)
    for v in np.unique(s):  # average ranks for ties
        m = s == v
        ranks[m] = ranks[m].mean()
    r_pos = ranks[np.asarray(gold, dtype=bool)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def best_threshold(gold, score):
    """Threshold t maximising F1 of the flag (score >= t)."""
    best_t, best_f = float("inf"), -1.0
    for t in sorted(set(score)):
        f = prf(gold, [s >= t for s in score])[2]
        if f > best_f:
            best_t, best_f = t, f
    return best_t


def cv_flags(gold, score, folds=5, seed=0):
    """Out-of-fold flags: each PR's threshold is picked on the other folds (stratified by gold)."""
    rng = random.Random(seed)
    fold_of = [0] * len(gold)
    for cls in (True, False):
        idx = [i for i, g in enumerate(gold) if g == cls]
        rng.shuffle(idx)
        for k, i in enumerate(idx):
            fold_of[i] = k % folds
    flags = [False] * len(gold)
    for f in range(folds):
        train = [i for i in range(len(gold)) if fold_of[i] != f]
        t = best_threshold([gold[i] for i in train], [score[i] for i in train])
        for i in range(len(gold)):
            if fold_of[i] == f:
                flags[i] = score[i] >= t
    return flags


def evaluate(rows):
    """Per evaluation set and high-MCI definition: AUC, CV P/R/F1, best-threshold F1, trivial rule."""
    out = {}
    sets = {"Full": rows, "Readable-diff": [r for r in rows if r["has_readable_diff"]]}
    for set_name, rs in sets.items():
        for h, high in HIGH.items():
            gold = [r["gold_label"] in high for r in rs]
            score = [r["mci_distance"] for r in rs]
            t = best_threshold(gold, score)
            out[(set_name, h)] = {
                "n": len(rs), "positives": sum(gold), "auc": auc(gold, score),
                "cv": prf(gold, cv_flags(gold, score)),
                "best_threshold": prf(gold, [s >= t for s in score]),
                "trivial": prf(gold, [trivial(r) in high for r in rs]),
            }
    return out


def report(results, model_name):
    print(f"\nEmbedding baseline ({model_name}); score = 1 - cos(description, diff)")
    for (set_name, h), m in results.items():
        print(f"\n=== {set_name}, high = {h}: {m['n']} PRs, {m['positives']} positive   AUC {m['auc']:.3f}")
        print(f"{'':<40}{'P':>7}{'R':>7}{'F1':>7}")
        for label, key in (("embedding, 5-fold CV threshold", "cv"),
                           ("embedding, best threshold (optimistic)", "best_threshold"),
                           ("trivial empty-diff rule", "trivial")):
            p, r, f = m[key]
            print(f"{label:<40}{p:7.3f}{r:7.3f}{f:7.3f}")
    print("\n(paper: embedding baseline F1 0.150, heuristic F1 0.630; high = misaligned, all 974)")


# ---------- main ----------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--max-tokens", type=int, default=8192, help="truncate each text to this many tokens")
    ap.add_argument("--score-only", action="store_true", help="reuse cached embeddings")
    args = ap.parse_args(argv)

    with open(args.data, encoding="utf-8") as f:
        recs = [json.loads(l) for l in f if l.strip()]
    run_dir = HERE / "runs" / f"embedding_{args.model.split('/')[-1]}"
    run_dir.mkdir(parents=True, exist_ok=True)
    cache = run_dir / "embeddings.npz"
    ids = np.array([r["pr_id"] for r in recs])

    if args.score_only or (cache.exists() and np.array_equal(np.load(cache)["pr_id"], ids)
                           and int(np.load(cache)["max_tokens"]) == args.max_tokens):
        z = np.load(cache)
        d_vec, c_vec, revision = z["description"], z["diff"], str(z["revision"])
        print(f"using cached embeddings {cache}")
    else:
        print(f"embedding {len(recs)} descriptions + {len(recs)} diffs with {args.model} "
              f"(max {args.max_tokens} tokens each)")
        d_vec, revision = embed([QUERY_INSTRUCTION + description_text(r) for r in recs],
                                args.model, args.max_tokens)
        c_vec, _ = embed([diff_text(r) for r in recs], args.model, args.max_tokens)
        np.savez_compressed(cache, pr_id=ids, description=d_vec, diff=c_vec,
                            revision=str(revision), max_tokens=args.max_tokens)

    distance = 1.0 - (d_vec * c_vec).sum(axis=1)
    rows = [{"pr_id": r["pr_id"], "diff_status": r["diff_status"], "has_readable_diff": r["has_readable_diff"],
             "gold_label": r["label"]["alignment"], "gold_type": r["label"]["mci_type"],
             "mci_distance": round(float(s), 6)} for r, s in zip(recs, distance)]
    results = evaluate(rows)

    with open(run_dir / "results.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    (run_dir / "config.json").write_text(json.dumps({
        "model": args.model, "revision": revision, "max_tokens": args.max_tokens,
        "query_instruction": QUERY_INSTRUCTION, "data": str(args.data), "cv_folds": 5, "cv_seed": 0,
        "scored": datetime.now(timezone.utc).isoformat(timespec="seconds")}, indent=2))
    report(results, args.model)


if __name__ == "__main__":
    main()
