"""splice_verify_pr.py pure pins: diff parsing, seam boundaries, engine args.

The PR verification harness decides which files a change may touch and
which seam's tests must run; these pins cover the pure decisions:

- changed_paths: the union of rename/copy from+to, diff --git old+new,
  and ---/+++ header paths, /dev/null-safe, sorted;
- stage_boundary: prefix rules (trailing / or _ means startswith, else
  exact), CORE files always outside, path-traversal guard, and the
  error text naming up to five offenders;
- engine_entry's argument refusal (name pattern, layers>=2, existing
  model path, positive steps, comma-separated numeric prompt-ids).
"""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

TOOLS = Path(__file__).resolve().parents[1] / "tools"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


svp = _load("splice_verify_pr")


class ChangedPaths(unittest.TestCase):
    def test_unified_diff_sources(self):
        diff = (
            "diff --git a/tools/a.py b/tools/a.py\n"
            "--- a/tools/a.py\n"
            "+++ b/tools/a.py\n"
            "diff --git a/gone.py b/renamed.py\n"
            "rename from gone.py\n"
            "rename to renamed.py\n"
            "--- /dev/null\n"
            "+++ b/new_file.py\n"
        )
        self.assertEqual(
            svp.changed_paths(diff),
            ["gone.py", "new_file.py", "renamed.py", "tools/a.py"])

    def test_dev_null_and_duplicates_are_handled(self):
        diff = "--- /dev/null\n+++ b/only.py\ndiff --git a/only.py b/only.py\n"
        self.assertEqual(svp.changed_paths(diff), ["only.py"])

    def test_rename_and_copy_lines_count_without_a_diff_header(self):
        diff = "rename from old.py\nrename to new.py\ncopy from a.py\ncopy to b.py\n"
        self.assertEqual(svp.changed_paths(diff), ["a.py", "b.py", "new.py", "old.py"])

    def test_a_mode_only_change_is_read_from_the_diff_header(self):
        diff = "diff --git a/run.sh b/run.sh\nold mode 100644\nnew mode 100755\n"
        self.assertEqual(svp.changed_paths(diff), ["run.sh"])

    def test_empty_diff_is_empty(self):
        self.assertEqual(svp.changed_paths(""), [])


class StageBoundary(unittest.TestCase):
    def test_in_seam_prefix_and_exact_rules(self):
        # xkv seam: dirs end with /; the tier2 seam mixes /, _ and an exact file
        # node.py is a CORE file; a non-CORE sibling goes in-seam
        out = svp.stage_boundary(["xkv-bridge/xkv/client.py"], "kv")
        self.assertTrue(out["ok"])
        self.assertEqual(out["in_seam"], ["xkv-bridge/xkv/client.py"])
        core = svp.stage_boundary(["xkv-bridge/xkv/node.py"], "kv")
        self.assertFalse(core["ok"])  # CORE files are outside every seam
        out = svp.stage_boundary(
            ["layer-splice/tier2-ane/model.py",
             "layer-splice/native/splice-core/src/tier2_block.zig",
             "layer-splice/tests/unit/test_tier2_ane.py"], "tier2")
        self.assertTrue(out["ok"])

    def test_non_prefix_same_dirname_is_outside(self):
        # tier2-ane/ prefix does not cover a sibling named tier2-ane2/
        out = svp.stage_boundary(["layer-splice/tier2-ane2/other.py"], "tier2")
        self.assertFalse(out["ok"])
        self.assertIn("outside the tier2 seam", out["error"])

    def test_core_files_always_outside_even_inside_a_dir_prefix(self):
        out = svp.stage_boundary(["layer-splice/layersplice/planner.py"], "tier2")
        self.assertFalse(out["ok"])

    def test_error_lists_up_to_five_offenders(self):
        paths = [f"stray_{i}.py" for i in range(7)]
        out = svp.stage_boundary(paths, "kv")
        self.assertFalse(out["ok"])
        self.assertEqual(len(out["outside"]), 7)
        self.assertIn("7 file(s) outside the kv seam", out["error"])
        # the error text truncates the offender list at five
        shown = out["error"].split(": [", 1)[1].rstrip("]").count(", ") + 1
        self.assertEqual(shown, 5)
        self.assertIn("'stray_0.py'", out["error"])
        self.assertNotIn("'stray_5.py'", out["error"])

    def test_traversal_is_outside(self):
        # Both paths start with the kv prefix, so only the path guards refuse them.
        for path in ("xkv-bridge/xkv/../../escape.py", "xkv-bridge/xkv//client.py"):
            out = svp.stage_boundary([path], "kv")
            self.assertFalse(out["ok"], path)
            self.assertEqual(out["outside"], [path])


class EngineArgRefusal(unittest.TestCase):
    def test_missing_or_malformed_args_refuse_before_anything_else(self):
        # The model path exists, so each case is refused for its own field.
        ok = {"engine": "ok-name", "layers": 4, "model": __file__, "steps": 1,
              "prompt_ids": "1,2"}
        with self.assertRaisesRegex(ValueError, "no engine manifest for ok-name"):
            svp.engine_entry(SimpleNamespace(**ok), [], "repo")  # the full set gets past this gate
        for field, value in (("engine", None), ("engine", "Bad_Name"), ("layers", 1),
                             ("steps", 0), ("prompt_ids", "1;x")):
            with self.subTest(field=field, value=value), self.assertRaisesRegex(
                    ValueError, "engine verification needs --engine"):
                svp.engine_entry(SimpleNamespace(**{**ok, field: value}), [], "repo")

    def test_nonexistent_model_path_refuses(self):
        args = SimpleNamespace(engine="ok-name", layers=4,
                               model="/nonexistent/model", steps=1,
                               prompt_ids="1,2")
        with self.assertRaisesRegex(ValueError, "needs --engine"):
            svp.engine_entry(args, [], "repo")


if __name__ == "__main__":
    unittest.main()
