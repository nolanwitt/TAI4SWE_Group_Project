"""Turn a data/prmci_pairs.jsonl record into the detector prompt, truncating the diff to fit the context."""
import hashlib
import re
from pathlib import Path

TYPES = ["phantom_changes", "understated_scope", "placeholder_or_incomplete_description",
         "misleading_specifics", "overstated_scope", "vague_or_generic_claim",
         "intent_or_change_type_mismatch", "other_mixed"]

# JSON schema the server enforces on the reply (so every reply parses).
SCHEMA = {
    "type": "object",
    "properties": {
        "evidence": {"type": "string"},
        "alignment": {"enum": ["aligned", "partial", "misaligned"]},
        "mci_type": {"enum": TYPES + [None]},
        "mci_score": {"type": "number", "minimum": 0, "maximum": 1},
    },
    "required": ["evidence", "alignment", "mci_type", "mci_score"],
    "additionalProperties": False,
}

TEMPLATE_OVERHEAD = 50  # chat-template tokens around system + user
MAX_CHARS_PER_TOKEN = 6  # pre-cut huge diffs by characters before tokenizing (code is ~3-4 chars/token)

DOC_EXT = (".md", ".rst", ".txt", ".adoc")
CONFIG_EXT = (".json", ".yml", ".yaml", ".toml", ".cfg", ".ini", ".lock", ".xml", ".gradle")

# Shown instead of a diff when there is no patch text, by the pipeline's diff_status.
# patch_unavailable must NOT read as "empty": lines changed, the data source just lacks the text.
NO_DIFF_TEXT = {
    "empty": "(empty diff: the PR's commits change no files)",
    "no_file_rows": "(empty diff: the PR has no recorded file changes)",
    "patch_unavailable": "(patch text unavailable from the data source; the diff summary above shows "
                         "the real scope. Do not treat this as an empty diff.)",
}


class Prompt:
    def __init__(self, path):
        text = Path(path).read_text(encoding="utf-8")
        self.name = Path(path).name
        self.hash = hashlib.sha256(text.replace("\r\n", "\n").encode()).hexdigest()[:12]
        self.system = self._block(text, "System prompt")
        self.template = self._block(text, "User prompt template")

    @staticmethod
    def _block(text, heading):
        m = re.search(rf"## {heading}\n+```\n(.*?)\n```", text.replace("\r\n", "\n"), re.S)
        if not m:
            raise ValueError(f"prompt file has no '## {heading}' code block")
        return m.group(1)


def diff_stats(rec):
    """One-line summary like the paper's patch representation, from the pipeline's files/stats."""
    kinds = {"src": 0, "tests": 0, "docs": 0, "config": 0}
    for f in sorted({f["filename"] for f in rec["files"] if f.get("filename")}):
        low = f.lower()
        if "test" in low:
            kinds["tests"] += 1
        elif low.endswith(DOC_EXT) or low.startswith("docs/"):
            kinds["docs"] += 1
        elif low.endswith(CONFIG_EXT) or "dockerfile" in low:
            kinds["config"] += 1
        else:
            kinds["src"] += 1
    s = rec["stats"]
    line = (f"Task: {rec['task_type']}. Files: " + ", ".join(f"{k}/{v}" for k, v in kinds.items())
            + f". Scope: {s['n_unique_files']} files, +{s['additions']}/-{s['deletions']} lines.")
    if rec["diff_status"] == "partial":
        line += f" Note: patch text for {s['n_missing_patch']} file change(s) was unavailable and is not shown."
    return line


def file_list(rec, limit=60):
    """One line per changed file: status and +/- lines, biggest first (files repeat across commits: summed).

    Shows the full scope even when the diff is truncated, and shows renames / binary changes, which have
    no patch lines. Used by templates with a {file_list} placeholder (v2+); v1 prompts are unchanged.
    """
    agg = {}
    for f in rec["files"]:
        name = f.get("filename")
        if not name:
            continue
        a = agg.setdefault(name, {"status": f.get("status") or "modified", "add": 0, "del": 0})
        a["status"] = f.get("status") or a["status"]  # latest commit's status
        a["add"] += int(f.get("additions") or 0)
        a["del"] += int(f.get("deletions") or 0)
    if not agg:
        return "(no files)"
    items = sorted(agg.items(), key=lambda kv: -(kv[1]["add"] + kv[1]["del"]))
    lines = [f"{v['status']:<9} +{v['add']}/-{v['del']}  {k}" for k, v in items[:limit]]
    rest = items[limit:]
    if rest:
        lines.append(f"... and {len(rest)} more files (+{sum(v['add'] for _, v in rest)}"
                     f"/-{sum(v['del'] for _, v in rest)} lines)")
    return "\n".join(lines)


def build_user(template, rec, diff, truncation_note=""):
    description = f"{rec.get('title') or ''}\n\n{rec.get('body') or ''}".strip()
    if not diff:
        diff = NO_DIFF_TEXT.get(rec["diff_status"], "(empty diff)")
    # str.replace, not .format: descriptions and diffs contain braces
    out = template.replace("{description}", description).replace("{diff_stats}", diff_stats(rec))
    if "{file_list}" in out:
        out = out.replace("{file_list}", file_list(rec))
    return out.replace("{truncation_note}", truncation_note).replace("{diff}", diff)


def fit(prompt, rec, count_tokens, n_ctx, reply_tokens):
    """Build the user message, cutting the diff by whole lines until prompt + reply fit in n_ctx.

    count_tokens(text) -> int. Returns (user_message, prompt_tokens, kept_lines, total_lines).
    kept_lines < total_lines means truncated.
    """
    budget = n_ctx - reply_tokens
    lines = rec["diff"].splitlines()
    keep, diff, note = len(lines), rec["diff"], ""
    # Some diffs are megabytes: cut by characters first so we never tokenize far more than can fit.
    if len(diff) > budget * MAX_CHARS_PER_TOKEN:
        chars = keep = 0
        for line in lines:
            chars += len(line) + 1
            if chars > budget * MAX_CHARS_PER_TOKEN:
                break
            keep += 1
        diff = "\n".join(lines[:keep])
        note = f" (TRUNCATED: showing first {keep} of {len(lines)} lines)"
    while True:
        user = build_user(prompt.template, rec, diff, note)
        n = count_tokens(prompt.system + user) + TEMPLATE_OVERHEAD
        if n <= budget:
            return user, n, keep, len(lines)
        if keep == 0:
            raise ValueError(f"PR {rec['pr_id']}: prompt does not fit even with no diff ({n} tokens)")
        keep = max(0, min(keep - 1, int(keep * budget / n * 0.97)))
        diff = "\n".join(lines[:keep])
        note = f" (TRUNCATED: showing first {keep} of {len(lines)} lines)"
