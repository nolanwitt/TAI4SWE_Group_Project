"""Run the MCI detector over data/prmci_pairs.jsonl through a local llama-server.

    python run.py --name v1_medium                      # full run (resumable: rerun the same command)
    python run.py --name v1_medium --dry-run            # build every prompt, report sizes/truncation, no model calls
    python run.py --name smoke --limit 10               # first 10 PRs of the shuffled order
    python run.py --name v2_dev --prompt prompt_v2.md --split dev   # tune on dev; report on test

Output in runs/<name>/:
    config.json      the settings this run was started with (a resume with different settings is refused)
    results.jsonl    one row per attempt; append + fsync, so a crash loses at most the PR in flight
    exchanges/       full prompt, reply and model reasoning per PR (large, gitignored)

Resume skips PRs whose latest row has a finished status. backend_error rows are retried.
"""
import argparse
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from backend import BackendError, ContextOverflow, LlamaServer
from prompts import SCHEMA, Prompt, fit
from score import split_of

HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE.parent / "data" / "prmci_pairs.jsonl"
DONE_STATUSES = {"ok", "parse_failed", "output_truncated", "context_overflow", "invalid_answer"}
CONFIG_KEYS = ("prompt", "prompt_hash", "think", "temperature", "seed", "reply_tokens",
               "model_file", "build", "n_ctx")


# ---------- results file ----------

def append_row(path, row):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def load_rows(path):
    if not Path(path).exists():
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # half-written last line from a hard crash
    return rows


def latest_by_pr(rows):
    latest = {}
    for r in rows:
        latest[r["pr_id"]] = r
    return latest


def finished_ids(path):
    return {pid for pid, r in latest_by_pr(load_rows(path)).items() if r["status"] in DONE_STATUSES}


# ---------- one PR ----------

def judge(reply_text, finish_reason):
    """Map a model reply to (status, parsed_answer)."""
    if finish_reason == "length":
        return "output_truncated", {}
    try:
        ans = json.loads(reply_text)
    except json.JSONDecodeError:
        return "parse_failed", {}
    # the schema should guarantee these; check anyway so a bad row never scores silently
    if ans.get("alignment") not in ("aligned", "partial", "misaligned"):
        return "invalid_answer", ans
    if (ans["alignment"] == "aligned") != (ans.get("mci_type") is None):
        return "invalid_answer", ans
    return "ok", ans


def run_one(rec, prompt, server, cfg, exchanges_dir):
    lab = rec.get("label") or {}  # unlabeled data (e.g. the new AIDev sample) has no human label
    row = {"pr_id": rec["pr_id"], "agent": rec["agent"], "task_type": rec["task_type"],
           "diff_status": rec["diff_status"], "has_readable_diff": rec.get("has_readable_diff"),
           "gold_label": lab.get("alignment"), "gold_type": lab.get("mci_type"),
           "pred_label": None, "pred_type": None, "mci_score": None, "evidence": None,
           "truncated": None, "diff_lines_kept": None, "diff_lines_total": None,
           "prompt_tokens": None, "completion_tokens": None, "finish_reason": None,
           **{k: cfg[k] for k in CONFIG_KEYS}}
    start = time.monotonic()

    def finish(status):
        row.update(status=status, seconds=round(time.monotonic() - start, 1),
                   timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        return row

    try:
        user, est, kept, total = fit(prompt, rec, server.tokenize, cfg["n_ctx"], cfg["reply_tokens"])
    except ValueError:
        return finish("context_overflow")
    row.update(truncated=kept < total, diff_lines_kept=kept, diff_lines_total=total)

    try:
        c = server.complete(prompt.system, user, schema=SCHEMA, think=cfg["think"],
                            max_tokens=cfg["reply_tokens"], temperature=cfg["temperature"], seed=cfg["seed"])
    except ContextOverflow:
        return finish("context_overflow")
    except BackendError as e:
        row["error"] = str(e)[:300]
        return finish("backend_error")

    row.update(prompt_tokens=c.prompt_tokens, completion_tokens=c.completion_tokens,
               finish_reason=c.finish_reason)
    (exchanges_dir / f"{rec['pr_id']}.json").write_text(json.dumps(
        {"pr_id": rec["pr_id"], "user": user, "reply": c.text, "reasoning": c.reasoning},
        ensure_ascii=False, indent=1), encoding="utf-8")
    status, ans = judge(c.text, c.finish_reason)
    row.update(pred_label=ans.get("alignment"), pred_type=ans.get("mci_type"),
               mci_score=ans.get("mci_score"), evidence=ans.get("evidence"))
    return finish(status)


# ---------- setup ----------

def load_records(path, order_seed, limit, split=None):
    with open(path, encoding="utf-8") as f:
        recs = [json.loads(l) for l in f if l.strip()]
    if split:
        recs = [r for r in recs if split_of(r["pr_id"]) == split]
    # The data file is sorted by pr_id (~ date/agent). Shuffle with a fixed seed so a run that
    # stops early is still a representative sample.
    random.Random(order_seed).shuffle(recs)
    return recs[:limit] if limit else recs


def make_config(args, prompt, server):
    d = server.describe()
    return {"prompt": prompt.name, "prompt_hash": prompt.hash, "think": args.think,
            "temperature": args.temperature, "seed": args.seed, "reply_tokens": args.reply_tokens,
            "model_file": d["model_file"], "build": d["build"], "n_ctx": d["n_ctx"],
            "server_temperature": d["server_temperature"], "server_top_p": d["server_top_p"],
            "order_seed": args.order_seed, "data": str(args.data)}


def check_config(run_dir, cfg):
    """First start writes config.json; a resume must match it on every setting that changes results."""
    path = run_dir / "config.json"
    if not path.exists():
        path.write_text(json.dumps({**cfg, "started": datetime.now(timezone.utc).isoformat(
            timespec="seconds")}, indent=2))
        return
    old = json.loads(path.read_text())
    changed = [k for k in CONFIG_KEYS if old.get(k) != cfg[k]]
    if changed:
        raise SystemExit(f"{run_dir.name} was started with different settings: "
                         + ", ".join(f"{k} {old.get(k)!r} -> {cfg[k]!r}" for k in changed)
                         + ". Use a new --name.")


def banner(cfg, n_total, n_done, run_dir):
    print(f"detector start {datetime.now(timezone.utc).isoformat(timespec='seconds')}")
    print(f"  model     {cfg['model_file']} @ {cfg['build']}  ctx {cfg['n_ctx']}")
    print(f"  sampling  think {cfg['think']}  temperature {cfg['temperature'] if cfg['temperature'] is not None else 'server ' + str(cfg['server_temperature'])}"
          f"  seed {cfg['seed']}  reply cap {cfg['reply_tokens']}")
    print(f"  prompt    {cfg['prompt']} ({cfg['prompt_hash']})")
    print(f"  plan      {n_total} PRs, {n_done} already done, {n_total - n_done} to run -> {run_dir}")


def dry_run(prompt, server, recs, cfg):
    sizes, truncated = [], 0
    for i, rec in enumerate(recs, 1):
        _, n, kept, total = fit(prompt, rec, server.tokenize, cfg["n_ctx"], cfg["reply_tokens"])
        sizes.append(n)
        truncated += kept < total
        if i % 50 == 0:
            print(f"  {i}/{len(recs)} prompts built", flush=True)
    sizes.sort()
    q = lambda p: sizes[int(p * (len(sizes) - 1))]
    print(f"{len(recs)} prompts: tokens median {q(.5)}, p90 {q(.9)}, max {sizes[-1]}; "
          f"{truncated} truncated to fit {cfg['n_ctx']} - {cfg['reply_tokens']} reply tokens")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="run name: output goes to runs/<name>/")
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--prompt", type=Path, default=HERE / "prompt_v2.md", help="default: the frozen prompt (FROZEN.md)")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080",
                    help="127.0.0.1, not localhost: on Windows localhost adds ~2 s per request")
    ap.add_argument("--think", default="medium", choices=["low", "medium", "high"])
    ap.add_argument("--temperature", type=float, default=None, help="default: the server's setting")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--reply-tokens", type=int, default=4096, help="cap on reasoning + answer tokens")
    ap.add_argument("--order-seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--split", choices=["dev", "test"], help="only PRs in this split (see score.split_of)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    prompt = Prompt(args.prompt)
    server = LlamaServer(args.base_url)
    cfg = make_config(args, prompt, server)
    recs = load_records(args.data, args.order_seed, args.limit, args.split)
    if args.dry_run:
        return dry_run(prompt, server, recs, cfg)

    run_dir = HERE / "runs" / args.name
    exchanges = run_dir / "exchanges"
    exchanges.mkdir(parents=True, exist_ok=True)
    check_config(run_dir, cfg)
    results = run_dir / "results.jsonl"
    done = finished_ids(results)
    todo = [r for r in recs if r["pr_id"] not in done]
    banner(cfg, len(recs), len(recs) - len(todo), run_dir)

    t0, failures_in_a_row = time.monotonic(), 0
    for i, rec in enumerate(todo, 1):
        row = run_one(rec, prompt, server, cfg, exchanges)
        append_row(results, row)
        eta = (time.monotonic() - t0) / i * (len(todo) - i) / 60
        if row["status"] != "ok":
            mark = "!!"
        elif row["gold_label"] is None:
            mark = "--"  # unlabeled
        else:
            mark = "ok" if row["pred_label"] == row["gold_label"] else "XX"
        print(f"[{len(recs) - len(todo) + i}/{len(recs)}] {mark} {row['pr_id']} {row['status']:<16} "
              f"{row['diff_status']:<17} gold={row['gold_label'] or '-':<10} pred={row['pred_label']} "
              f"{row['seconds']:5.1f}s{' TRUNC' if row['truncated'] else ''} | ETA {eta:.0f} min", flush=True)
        failures_in_a_row = failures_in_a_row + 1 if row["status"] == "backend_error" else 0
        if failures_in_a_row >= 3:
            sys.exit("3 backend errors in a row (server down?). Fix it and rerun the same command to resume.")


if __name__ == "__main__":
    main()
