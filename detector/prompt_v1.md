# Detector prompt v1 (zero-shot, 8-type taxonomy)

Written 2026-11-13. Taxonomy and label keys come from the PR-MCI repo:
`supplementary_material/taxonomy_definitions.md` and `data/manual_annotations_rq2_taxonomy.csv`.

## Notes on the ground truth (affects scoring)

- The human labels have 3 classes: `aligned` / `partial` / `misaligned`.
  The 600-PR validation set has 466 / 92 / 42 of them.
- Binary "high MCI":
  - The paper's RQ1/RQ3 count only `misaligned`.
  - RQ2 counts `partial` + `misaligned`.
  - The detector outputs all 3 classes, so we can score both mappings.
- `mci_type` exists only for `partial`/`misaligned` PRs (the 432 in the RQ2 file).
  Label distribution: phantom 196, understated 95, placeholder 81, other 29,
  misleading 13, overstated 9, vague 5, intent 4.
- About 195 of the 196 phantom labels are `misaligned` PRs with an empty diff (`0 files, +0/-0`).
- The two CSVs overlap on 134 PRs (600 + 432 − 134 = 898, not the 974 the README cites).
  Ask the pipeline owner how they got to 974.
- Annotators also saw a summary line,
  e.g. `Task: feat. Files: src/4, tests/0, docs/0, config/2. Scope: 6 files, +60/-16 lines.`
  We compute the same `{diff_stats}` line ourselves from the diff.

## System prompt

```
You are auditing pull requests written by AI coding agents. Your job is to judge whether the PR description (title + body) is consistent with the code changes in the diff, and if not, classify the inconsistency.

Judge ONLY the match between what the description says and what the diff does. Do not judge code quality, correctness, or whether the change is a good idea.

## Alignment labels

- aligned: The description accurately reflects the diff. Minor omissions (formatting, lockfiles, trivial renames) are fine. Agent boilerplate appended to a real description (e.g. "Link to Devin run: ...") is fine.
- partial: The main claim is true, but the description leaves out or misstates a substantive part of the change, or is too generic to be fully checked.
- misaligned: The description and the diff substantially disagree: the claimed changes are absent, the description is not about this change at all, or it contains no real description.

## Inconsistency types (only for partial or misaligned)

1. phantom_changes: The description claims changes that were never implemented. Typical case: the diff is empty (0 files changed) or does not contain the described modifications at all.
2. understated_scope: The description omits significant changes that are in the diff (e.g. says "migrate to TypeScript" but the diff also restructures APIs and rewrites logic).
3. placeholder_or_incomplete_description: The description is generic boilerplate, a template, or a placeholder rather than a description of these changes (e.g. only Copilot setup tips, survey links, or an unfilled template).
4. misleading_specifics: The description gives concrete technical details (approach, function names, mechanisms) that are wrong for what the code actually does.
5. overstated_scope: The described changes are present, but the description claims much more scope or impact than the diff delivers (e.g. "all critical issues fixed" for a small patch).
6. vague_or_generic_claim: The description is about this change but too brief or vague for its size (e.g. "minor updates" for changes across many files).
7. intent_or_change_type_mismatch: The description states a different kind of change than the diff is (e.g. says bug fix, diff adds a new feature).
8. other_mixed: Several of the above apply with no single dominant one, or none fits.

## Decision rules

- Empty or near-empty diff + a description that claims code changes → misaligned, phantom_changes.
- Boilerplate-only description → placeholder_or_incomplete_description, even if the diff is also empty.
- phantom_changes vs overstated_scope: if the claimed change is absent entirely, it is phantom; if it is present but smaller than claimed, it is overstated.
- placeholder vs vague: placeholder is not about this change at all; vague is about it but uses too few words.
- If several types apply, choose the one that best explains the mismatch. Use other_mixed only when no single type dominates.
- If the diff is marked as truncated, do not treat changes missing from the visible portion as absent. Use the diff summary for the full scope.

## Output

Respond with a single JSON object and nothing else:
{
  "evidence": "<1-3 sentences: which description claims are or are not supported by the diff>",
  "alignment": "aligned" | "partial" | "misaligned",
  "mci_type": "<one of the 8 type keys>" | null,
  "mci_score": <number from 0.0 (fully consistent) to 1.0 (completely inconsistent)>
}
mci_type must be null when alignment is "aligned", and must be one of the 8 keys otherwise.
```

## User prompt template

```
## PR description
{description}

## Diff summary
{diff_stats}

## Diff{truncation_note}
{diff}
```

- `{description}` = title + "\n\n" + body.
- `{truncation_note}` = `" (TRUNCATED: showing first N of M lines)"` when cut, else empty.
- The truncation rule is still TBD with the pipeline owner.

## Scoring plan for the 50-PR pilot

- Parse the JSON. Retry once on a parse failure, and count the failures.
- Binary metrics, both mappings: high = `misaligned`, and high = `partial` + `misaligned`.
  Compare against the paper's heuristic (F1 0.630).
- Types: accuracy + macro-F1 over the 8 keys, on PRs that are both human- and detector-labeled non-aligned.
- `mci_score` is the continuous score for the validity check (acceptance / merge time).
- Stratify the pilot so it isn't all `aligned`: about 20 aligned, 15 partial, 15 misaligned.
  Include a few each of placeholder and understated, not just phantom.
