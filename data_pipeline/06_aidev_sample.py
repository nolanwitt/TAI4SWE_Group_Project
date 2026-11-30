"""Step 6 (Q3 drift): two random, unlabeled AIDev samples, before and after the PR-MCI cutoff.

    python 06_aidev_sample.py                # 1500 PRs per period -> ../data/aidev_before.jsonl, aidev_after.jsonl

Why two samples and not "new sample vs. the 974": the 974 are not a random sample. PR-MCI picked them
stratified by their similarity score, with extra empty-diff and taxonomy cases, so their MCI rate says
nothing about the population. Comparing them with a random new sample would mix up time and sampling.
Instead both periods are sampled the same way and judged by the same frozen detector; the 974 are only
used to measure how accurate that detector is.

  before  created 2025-05-01 .. 2025-07-31  (the last 3 months PR-MCI could see; the 974 end 2025-07-30)
  after   created 2025-08-01 .. 2025-10-31  (everything after the cutoff in AIDev v4, which ends 2025-10-24)

Population: AIDev v4 pull_request (the >100-star subset PR-MCI used), with PR-MCI's filters
(code/01_prepare_data.py): closed PRs, the 5 agents, MIT or Apache-2.0 repos, English descriptions, task
type one of feat/fix/docs/test/refactor/chore. Also: has commit-detail rows, not one of the 974.

Each period gets the same number of PRs per agent, in the 974's agent mix, so a change in which agents
are popular cannot show up as drift (drift.py still reports agent-adjusted numbers).

Two substitutions, applied the same way to both periods:
  - task type: AIDev's LLM task labels (v3 pr_task_type) stop at July 2025, so a title rule (conventional
    commit prefix, else keywords) is used instead; its agreement with AIDev's labels is printed.
  - English: PR-MCI used a language detector; here, at most 20% of the letters may be non-ASCII.
Everything is read from the AIDev files on Hugging Face (cached locally); no GitHub API calls.
"""
import argparse
import importlib
import json
import re

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from common import HF_REPO, HF_REVISION, LABELS_PARQUET, ROOT

build = importlib.import_module("04_build_jsonl")

AGENTS = ["Claude_Code", "Copilot", "OpenAI_Codex", "Cursor", "Devin"]
TASK_TYPES = ["feat", "fix", "docs", "test", "refactor", "chore"]
LICENSES = {"MIT", "Apache-2.0"}
PERIODS = {"before": ("2025-05-01", "2025-08-01"), "after": ("2025-08-01", "2025-11-01")}

PREFIX = re.compile(r"^\s*(?:\[[^\]]*\]\s*)*([a-z]+)(?:\([^)]*\))?!?\s*:", re.I)
PREFIX_MAP = {"feat": "feat", "feature": "feat", "fix": "fix", "bugfix": "fix", "hotfix": "fix",
              "doc": "docs", "docs": "docs", "test": "test", "tests": "test", "refactor": "refactor",
              "chore": "chore", "build": "build", "ci": "ci", "perf": "perf", "style": "style",
              "revert": "revert"}
KEYWORDS = [  # checked in order on the first words of the title
    ("fix", r"fix|fixes|fixed|fixing|resolve|resolves|correct|bug|handle|prevent|patch"),
    ("docs", r"docs?|documentation|readme|document|documents|comment|comments|changelog"),
    ("test", r"tests?|testing|unit|coverage|e2e"),
    ("refactor", r"refactor|refactoring|rename|renames|clean|cleanup|simplify|restructure|reorganize|extract|move|migrate|consolidate"),
    ("chore", r"bump|upgrade|chore|update dependencies|deps|dependency|remove unused|config|configure|ci|build|lint|format"),
    ("feat", r"add|adds|added|implement|implements|create|introduce|support|enable|new|allow|feat"),
]


def task_type(title):
    """feat/fix/docs/test/refactor/chore; other conventional types (build, ci, ...) are returned as-is
    so they can be filtered out like PR-MCI did."""
    title = title or ""
    m = PREFIX.match(title)
    if m and m.group(1).lower() in PREFIX_MAP:
        return PREFIX_MAP[m.group(1).lower()]
    words = " ".join(re.sub(r"\[[^\]]*\]", " ", title).lower().split()[:3])
    for t, pat in KEYWORDS:
        if re.search(rf"\b(?:{pat})\b", words):
            return t
    return "feat"  # most common type (41% of the 974)


def english(title, body):
    letters = [c for c in f"{title or ''} {body or ''}" if c.isalpha()]
    return not letters or sum(not c.isascii() for c in letters) / len(letters) <= 0.2


def quotas(n, shares):
    """Largest-remainder split of n by shares (dict agent -> fraction)."""
    raw = {a: n * s for a, s in shares.items()}
    q = {a: int(v) for a, v in raw.items()}
    for a in sorted(raw, key=lambda a: raw[a] - q[a], reverse=True)[: n - sum(q.values())]:
        q[a] += 1
    return q


def stream(filename, cols, wanted):
    path = hf_hub_download(HF_REPO, filename, repo_type="dataset", revision=HF_REVISION)
    parts = []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=20_000, columns=cols):
        t = batch.to_pandas()
        t = t[t["pr_id"].isin(wanted)]
        if len(t):
            parts.append(t)
    return pd.concat(parts, ignore_index=True)


def population():
    path = hf_hub_download(HF_REPO, "pull_request.parquet", repo_type="dataset", revision=HF_REVISION)
    pr = pd.read_parquet(path)
    pr["created"] = pd.to_datetime(pr.created_at, utc=True)
    repos = pd.read_parquet(hf_hub_download(HF_REPO, "repository.parquet", repo_type="dataset",
                                            revision=HF_REVISION))
    licensed = set(repos.loc[repos.license.isin(LICENSES), "id"])
    detail_path = hf_hub_download(HF_REPO, "pr_commit_details.parquet", repo_type="dataset", revision=HF_REVISION)
    with_files = set(pq.read_table(detail_path, columns=["pr_id"]).column(0).to_pylist())
    labeled = set(pd.read_parquet(LABELS_PARQUET).pr_id)

    pr["task_type"] = pr.title.map(task_type)
    steps = [("closed", pr.state.eq("closed")),
             ("5 agents", pr.agent.isin(AGENTS)),
             ("MIT/Apache repo", pr.repo_id.isin(licensed)),
             ("English", pd.Series([english(t, b) for t, b in zip(pr.title, pr.body)], index=pr.index)),
             ("task type in 6", pr.task_type.isin(TASK_TYPES)),
             ("has commit details", pr.id.isin(with_files)),
             ("not in the 974", ~pr.id.isin(labeled))]
    keep = pd.Series(True, index=pr.index)
    for name, (lo, hi) in PERIODS.items():
        in_p = (pr.created >= lo) & (pr.created < hi)
        line, k = [f"{in_p.sum()} in period"], in_p
        for step, mask in steps:
            k = k & mask
            line.append(f"{step} {k.sum()}")
        print(f"{name}: " + " -> ".join(line))
    for _, mask in steps:
        keep &= mask
    return pr[keep]


def check_task_rule(sample):
    """Agreement of the title rule with AIDev's LLM task labels, where those exist (before period)."""
    t = pd.read_parquet(hf_hub_download(HF_REPO, "pr_task_type.parquet", repo_type="dataset", revision="v3"))
    m = sample.merge(t[["id", "type"]].drop_duplicates("id"), on="id")
    if len(m):
        print(f"task-type title rule vs AIDev labels: {(m.task_type == m.type).mean():.1%} agree on {len(m)} PRs")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=1500, help="PRs per period")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    shares = pd.read_parquet(LABELS_PARQUET).agent.value_counts(normalize=True).to_dict()
    q = quotas(a.n, shares)
    pop = population()
    samples = {}
    for name, (lo, hi) in PERIODS.items():
        p = pop[(pop.created >= lo) & (pop.created < hi)]
        parts = []
        for agent, k in q.items():
            g = p[p.agent == agent]
            if len(g) < k:
                raise SystemExit(f"{name}: only {len(g)} {agent} PRs for a quota of {k}; lower --n")
            parts.append(g.sample(k, random_state=a.seed))
        samples[name] = pd.concat(parts)
        print(f"{name}: sampled {len(samples[name])} " + str(samples[name].agent.value_counts().to_dict()))
    check_task_rule(samples["before"])

    wanted = set().union(*(set(s.id) for s in samples.values()))
    files = stream("pr_commit_details.parquet",
                   ["pr_id", "sha", "filename", "status", "additions", "deletions", "patch"], wanted)
    commits = stream("pr_commits.parquet", ["pr_id", "sha", "message"], wanted)
    files_by_pr = {k: g for k, g in files.groupby("pr_id", sort=False)}
    commits_by_pr = {k: g for k, g in commits.groupby("pr_id", sort=False)}

    for name, s in samples.items():
        out = ROOT / "data" / f"aidev_{name}.jsonl"
        status = {}
        with open(out, "w", encoding="utf-8", newline="\n") as fh:
            for m in s.sort_values("id").itertuples(index=False):
                m = m._asdict()
                rec = build.build_record(m["id"], m, files_by_pr.get(m["id"]), commits_by_pr.get(m["id"]),
                                         m["agent"], m["task_type"])
                rec["period"], rec["created_at"] = name, str(m["created_at"])
                status[rec["diff_status"]] = status.get(rec["diff_status"], 0) + 1
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"wrote {len(s)} records to {out} ({out.stat().st_size / 1e6:.1f} MB); diff status {status}")


if __name__ == "__main__":
    main()
