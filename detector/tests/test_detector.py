"""Tests that need no GPU or server.  Run from detector/:  python -m unittest discover tests"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import backend  # noqa: E402
import run  # noqa: E402
import score  # noqa: E402
from backend import Completion, RetryableError  # noqa: E402
from prompts import NO_DIFF_TEXT, Prompt, build_user, diff_stats, fit  # noqa: E402

PROMPT = Path(__file__).resolve().parent.parent / "prompt_v1.md"


def rec(diff="", status="ok", pr_id=1, label="aligned", mci_type=None, files=None, **stats):
    files = files if files is not None else [{"filename": "src/a.py"}, {"filename": "tests/test_a.py"},
                                             {"filename": "README.md"}, {"filename": "pyproject.toml"}]
    s = {"n_unique_files": len(files), "additions": 10, "deletions": 2, "n_missing_patch": 0}
    s.update(stats)
    return {"pr_id": pr_id, "agent": "Devin", "task_type": "feat", "title": "Add {thing}",
            "body": "Body with {braces}", "files": files, "diff": diff, "diff_status": status,
            "has_readable_diff": status in ("ok", "partial"), "stats": s,
            "label": {"alignment": label, "mci_type": mci_type}}


def chars_as_tokens(text):  # fake tokenizer: 1 token per 4 chars
    return len(text) // 4


class FakeServer:
    """Stands in for LlamaServer."""

    def __init__(self, replies):
        self.replies = list(replies)

    def tokenize(self, text):
        return chars_as_tokens(text)

    def complete(self, system, user, **kw):
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def reply(alignment="aligned", mci_type=None, finish="stop"):
    text = json.dumps({"evidence": "e", "alignment": alignment, "mci_type": mci_type, "mci_score": 0.0})
    return Completion(text, "thinking...", 100, 50, finish)


CFG = {"prompt": "p", "prompt_hash": "h", "think": "medium", "temperature": None, "seed": None,
       "reply_tokens": 500, "model_file": "m.gguf", "build": "b", "n_ctx": 4000}


class TestPrompt(unittest.TestCase):
    def setUp(self):
        self.p = Prompt(PROMPT)

    def test_prompt_file_parses_and_has_no_leftover_placeholders_in_system(self):
        self.assertIn("phantom_changes", self.p.system)
        self.assertNotIn("{", self.p.system.split("Output")[0])  # no template placeholders in the rules
        for ph in ("{description}", "{diff_stats}", "{diff}", "{truncation_note}"):
            self.assertIn(ph, self.p.template)

    def test_braces_in_description_survive(self):
        user = build_user(self.p.template, rec(diff="+x"), "+x")
        self.assertIn("Add {thing}", user)
        self.assertIn("Body with {braces}", user)

    def test_no_diff_texts(self):
        for status in ("empty", "no_file_rows", "patch_unavailable"):
            user = build_user(self.p.template, rec(status=status), "")
            self.assertIn(NO_DIFF_TEXT[status], user)
        self.assertFalse(NO_DIFF_TEXT["patch_unavailable"].startswith("(empty diff"))

    def test_diff_stats_categories_and_partial_note(self):
        line = diff_stats(rec(status="partial", n_missing_patch=3))
        self.assertIn("Files: src/1, tests/1, docs/1, config/1", line)
        self.assertIn("+10/-2", line)
        self.assertIn("3 file change(s) was unavailable", line)

    def test_fit_no_truncation_when_small(self):
        user, n, kept, total = fit(self.p, rec(diff="+a\n+b"), chars_as_tokens, 8000, 500)
        self.assertEqual((kept, total), (2, 2))
        self.assertNotIn("TRUNCATED", user)

    def test_fit_truncates_to_budget(self):
        big = "\n".join(f"+line {i} " + "x" * 80 for i in range(5000))
        user, n, kept, total = fit(self.p, rec(diff=big), chars_as_tokens, 8000, 500)
        self.assertLessEqual(n, 8000 - 500)
        self.assertLess(kept, total)
        self.assertIn(f"TRUNCATED: showing first {kept} of {total} lines", user)

    def test_fit_precuts_huge_diff_before_tokenizing(self):
        huge = "\n".join("+" + "x" * 99 for _ in range(100_000))  # 10M chars
        seen = []
        count = lambda t: seen.append(len(t)) or chars_as_tokens(t)
        user, n, kept, total = fit(self.p, rec(diff=huge), count, 8000, 500)
        self.assertLessEqual(max(seen), 7500 * 6 + len(self.p.system) + 2000)
        self.assertLessEqual(n, 7500)
        self.assertIn(f"TRUNCATED: showing first {kept} of {total} lines", user)

    def test_fit_raises_when_nothing_fits(self):
        with self.assertRaises(ValueError):
            fit(self.p, rec(diff="+a"), chars_as_tokens, 600, 500)

    def test_prompt_hash_ignores_line_endings(self):
        with tempfile.TemporaryDirectory() as d:
            crlf = Path(d) / "p.md"
            crlf.write_bytes(PROMPT.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
            self.assertEqual(Prompt(crlf).hash, self.p.hash)
            self.assertEqual(Prompt(crlf).system, self.p.system)


class TestRun(unittest.TestCase):
    def setUp(self):
        self.p = Prompt(PROMPT)
        self.tmp = tempfile.TemporaryDirectory()
        self.ex = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_ok_row_and_exchange_saved(self):
        row = run.run_one(rec(diff="+a", label="partial", mci_type="understated_scope"), self.p,
                          FakeServer([reply("partial", "understated_scope")]), CFG, self.ex)
        self.assertEqual(row["status"], "ok")
        self.assertEqual((row["pred_label"], row["pred_type"]), ("partial", "understated_scope"))
        self.assertEqual(row["model_file"], "m.gguf")
        saved = json.loads((self.ex / "1.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["reasoning"], "thinking...")

    def test_statuses(self):
        cases = [(reply(finish="length"), "output_truncated"),
                 (Completion("not json", None, 1, 1, "stop"), "parse_failed"),
                 (reply("aligned", "phantom_changes"), "invalid_answer"),
                 (backend.BackendError("boom"), "backend_error"),
                 (backend.ContextOverflow("too long"), "context_overflow")]
        for r, want in cases:
            row = run.run_one(rec(diff="+a"), self.p, FakeServer([r]), CFG, self.ex)
            self.assertEqual(row["status"], want, r)

    def test_resume_skips_finished_but_retries_backend_errors(self):
        path = self.ex / "results.jsonl"
        run.append_row(path, {"pr_id": 1, "status": "ok"})
        run.append_row(path, {"pr_id": 2, "status": "backend_error"})
        run.append_row(path, {"pr_id": 3, "status": "backend_error"})
        run.append_row(path, {"pr_id": 3, "status": "parse_failed"})
        with open(path, "a", encoding="utf-8") as f:
            f.write('{"pr_id": 4, "sta')  # half-written line from a crash
        self.assertEqual(run.finished_ids(path), {1, 3})

    def test_config_mismatch_refused(self):
        run.check_config(self.ex, CFG)
        run.check_config(self.ex, dict(CFG))  # same settings: fine
        with self.assertRaises(SystemExit):
            run.check_config(self.ex, {**CFG, "think": "low"})

    def test_order_is_shuffled_and_reproducible(self):
        data = self.ex / "d.jsonl"
        data.write_text("".join(json.dumps({"pr_id": i}) + "\n" for i in range(50)), encoding="utf-8")
        a = [r["pr_id"] for r in run.load_records(data, 0, None)]
        self.assertEqual(a, [r["pr_id"] for r in run.load_records(data, 0, None)])
        self.assertNotEqual(a, sorted(a))


class TestRetries(unittest.TestCase):
    def test_retries_then_succeeds(self):
        calls = []

        def flaky():
            calls.append(1)
            if len(calls) < 3:
                raise RetryableError("down")
            return "ok"
        self.assertEqual(backend.with_retries(flaky, sleep=lambda s: None, log=lambda m: None), "ok")
        self.assertEqual(len(calls), 3)

    def test_non_retryable_raises_immediately(self):
        def bad():
            raise backend.BackendError("400")
        with self.assertRaises(backend.BackendError):
            backend.with_retries(bad, sleep=lambda s: None, log=lambda m: None)


class TestScore(unittest.TestCase):
    def row(self, gold, pred, status="ok", gtype=None, ptype=None):
        return {"gold_label": gold, "pred_label": pred, "gold_type": gtype, "pred_type": ptype,
                "diff_status": status, "has_readable_diff": status in ("ok", "partial")}

    def test_prf(self):
        self.assertEqual(score.prf([True, True, False], [True, False, True]), (0.5, 0.5, 0.5))

    def test_metrics_and_trivial_baseline(self):
        rows = [self.row("misaligned", "misaligned", "empty", "phantom_changes", "phantom_changes"),
                self.row("partial", "aligned", "ok", "understated_scope", None),
                self.row("aligned", "aligned")]
        m = score.metrics(rows)
        self.assertAlmostEqual(m["accuracy"], 2 / 3)
        self.assertEqual(m["binary[misaligned]"], (1.0, 1.0, 1.0))
        self.assertEqual(m["trivial[misaligned]"], (1.0, 1.0, 1.0))
        self.assertEqual(m["binary[partial+misaligned]"][1], 0.5)  # missed the partial
        self.assertEqual(m["types"]["accuracy"], 0.5)


class TestPromptV2(unittest.TestCase):
    V2 = Path(__file__).resolve().parent.parent / "prompt_v2.md"

    def test_v2_parses_and_has_file_list(self):
        p = Prompt(self.V2)
        self.assertIn("{file_list}", p.template)
        self.assertNotIn("{", p.system.split("## Output")[0])
        files = [{"filename": "a.py", "status": "modified", "additions": 3, "deletions": 1},
                 {"filename": "a.py", "status": "modified", "additions": 2, "deletions": 0},
                 {"filename": "old/b.md", "status": "renamed", "additions": 0, "deletions": 0}]
        user = build_user(p.template, rec(diff="+x", files=files), "+x")
        self.assertIn("modified  +5/-1  a.py", user)  # summed across commits
        self.assertIn("renamed   +0/-0  old/b.md", user)
        self.assertNotIn("{file_list}", user)

    def test_fewshot_is_v2_plus_dev_examples(self):
        import re
        v2, fs = Prompt(self.V2), Prompt(self.V2.with_name("prompt_v2_fewshot.md"))
        self.assertEqual(fs.template, v2.template)
        self.assertTrue(fs.system.startswith(v2.system))
        self.assertEqual(fs.system.count("### Example "), 6)
        header = self.V2.with_name("prompt_v2_fewshot.md").read_text(encoding="utf-8").split("## System prompt")[0]
        ids = [int(i) for i in re.findall(r"\| \d \| (\d{10}) ", header)]
        self.assertEqual(len(ids), 6)
        self.assertTrue(all(score.split_of(i) == "dev" for i in ids))  # never leak test PRs

    def test_frozen_prompt_unchanged(self):
        # prompt_v2.md is the frozen detector (FROZEN.md). Editing it breaks comparability with the
        # 974-PR results; make a prompt_v3.md instead.
        self.assertEqual(Prompt(self.V2).hash, "c4e29f4087ed")
        self.assertEqual(run.HERE / "prompt_v2.md", self.V2)

    def test_unlabeled_record_runs(self):
        r = rec(diff="+a")
        del r["label"], r["has_readable_diff"]
        with tempfile.TemporaryDirectory() as d:
            row = run.run_one(r, Prompt(self.V2), FakeServer([reply("partial", "understated_scope")]), CFG, Path(d))
        self.assertEqual(row["status"], "ok")
        self.assertIsNone(row["gold_label"])
        self.assertEqual(row["pred_label"], "partial")

    def test_v1_prompt_unchanged_by_file_list(self):
        p = Prompt(PROMPT)
        self.assertNotIn("Changed files", build_user(p.template, rec(diff="+x"), "+x"))

    def test_file_list_caps_long_lists(self):
        from prompts import file_list
        files = [{"filename": f"f{i}", "status": "added", "additions": i, "deletions": 0} for i in range(100)]
        out = file_list(rec(files=files), limit=10).splitlines()
        self.assertEqual(len(out), 11)
        self.assertTrue(out[0].endswith("f99"))
        self.assertIn("and 90 more files", out[-1])

    def test_split_is_fixed_and_about_30_percent(self):
        ids = range(3_000_000_000, 3_000_002_000)
        dev = sum(score.split_of(i) == "dev" for i in ids)
        self.assertTrue(500 < dev < 700, dev)
        self.assertEqual(score.split_of(3119937148), score.split_of(3119937148))


class TestValidityAndDrift(unittest.TestCase):
    def test_mantel_haenszel(self):
        from validity import mantel_haenszel
        or_, p = mantel_haenszel([((10, 20), (30, 40))])
        self.assertAlmostEqual(or_, 10 * 40 / (20 * 30))
        or_, p = mantel_haenszel([((10, 10), (10, 10)), ((5, 5), (20, 20))])
        self.assertAlmostEqual(or_, 1.0)
        self.assertGreater(p, 0.5)

    def test_load_results_later_paths_win(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "a.jsonl", Path(d) / "b.jsonl"
            run.append_row(a, {"pr_id": 1, "v": "a"})
            run.append_row(a, {"pr_id": 2, "v": "a"})
            run.append_row(b, {"pr_id": 1, "v": "b"})
            got = score.load_results([a, b])
        self.assertEqual((got[1]["v"], got[2]["v"]), ("b", "a"))

    def test_drift_runs_and_flags_a_shift(self):
        import contextlib
        import io

        import drift

        def rows(n_flag, n_ok, start):
            out = {}
            for i in range(n_flag + n_ok):
                flagged = i < n_flag
                out[start + i] = {"pr_id": start + i, "status": "ok", "agent": "Devin",
                                  "pred_label": "misaligned" if flagged else "aligned",
                                  "pred_type": "phantom_changes" if flagged else None,
                                  "diff_status": "ok", "has_readable_diff": True}
            return out
        with tempfile.TemporaryDirectory() as d:
            for name, r in (("ref", rows(20, 80, 0)), ("new", rows(60, 40, 1000))):
                for row in r.values():
                    run.append_row(Path(d) / f"{name}.jsonl", row)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                drift.main(["--ref", str(Path(d) / "ref.jsonl"), "--new", str(Path(d) / "new.jsonl")])
        out = buf.getvalue()
        self.assertIn("high = misaligned: ref 20.0%, new 60.0%", out)
        self.assertRegex(out, r"flag \(misaligned\): chi2 [\d.]+, dof 1, p [\d.e-]+")


class TestEmbeddingBaseline(unittest.TestCase):
    def test_auc(self):
        import embedding_baseline as eb
        self.assertEqual(eb.auc([True, True, False, False], [0.9, 0.8, 0.2, 0.1]), 1.0)
        self.assertEqual(eb.auc([True, False], [0.5, 0.5]), 0.5)
        self.assertAlmostEqual(eb.auc([True, False, True, False], [0.9, 0.8, 0.3, 0.1]), 0.75)

    def test_cv_flags_separable(self):
        import embedding_baseline as eb
        gold = [i % 3 == 0 for i in range(60)]
        score = [0.9 if g else 0.1 for g in gold]
        self.assertEqual(eb.cv_flags(gold, score), gold)

    def test_diff_text_uses_no_diff_text(self):
        import embedding_baseline as eb
        self.assertIn(NO_DIFF_TEXT["empty"], eb.diff_text(rec(status="empty")))


if __name__ == "__main__":
    unittest.main()
