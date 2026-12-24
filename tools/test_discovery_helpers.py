"""Hardware-discovery helper pins for the two uncovered door tools.

asil_linux_door_matrix.py and fleet_engine_load.py are network probes, but
each carries pure discovery logic that decides which engine a probe talks
to: model selection (explicit preference beats discovery; alias entries are
skipped; an empty advertisement refuses) and conductor-advisory file
collection (sorted, missing dir is empty, None is empty). These pins lock
that behavior so a refactor of the HTTP plumbing cannot silently change
what the probes target.

Network functions are not exercised: _get is patched at the module level.
"""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parents[1] / "tools"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(
        name, TOOLS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


asil = _load("asil_linux_door_matrix")
fleet = _load("fleet_engine_load")


class AsilModelPick(unittest.TestCase):
    def test_explicit_preference_skips_discovery(self):
        with mock.patch.object(asil, "_get") as g:
            self.assertEqual(
                asil.pick_model("http://d", 5, "qwen4-35b-a3b"),
                "qwen4-35b-a3b")
            g.assert_not_called()

    def test_first_advertised_non_alias_model_wins(self):
        adv = {"data": [
            {"id": "alias-of-nemo", "alias_of": "nemo"},
            {"id": "  nemo-q4  "},
            {"id": "other"},
        ]}
        with mock.patch.object(asil, "_get", return_value=adv):
            self.assertEqual(asil.pick_model("http://d", 5, None), "nemo-q4")

    def test_blank_and_missing_ids_are_skipped(self):
        adv = {"data": [{"id": ""}, {}, {"id": "real"}]}
        with mock.patch.object(asil, "_get", return_value=adv):
            self.assertEqual(asil.pick_model("http://d", 5, None), "real")

    def test_no_model_advertised_refuses(self):
        with mock.patch.object(asil, "_get", return_value={"data": []}):
            with self.assertRaises(ValueError):
                asil.pick_model("http://d", 5, None)


class ConductorFiles(unittest.TestCase):
    def test_sorted_names_only(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for n in ("conductor-b.json", "conductor-a.json", "keep.txt"):
                (root / n).write_text("{}", encoding="utf-8")
            self.assertEqual(
                asil.conductor_files(str(root)),
                ["conductor-a.json", "conductor-b.json"])

    def test_missing_dir_and_none_are_empty(self):
        self.assertEqual(asil.conductor_files("/nonexistent/xyz"), [])
        self.assertEqual(asil.conductor_files(None), [])


class FleetModelPick(unittest.TestCase):
    def test_first_id_wins_without_alias_filtering(self):
        adv = {"data": [{"id": "first"}, {"id": "second"}]}
        with mock.patch.object(fleet, "_get", return_value=adv):
            self.assertEqual(fleet.pick_model("http://d", 5), "first")

    def test_no_id_refuses_with_tool_prefix(self):
        with mock.patch.object(fleet, "_get", return_value={"data": []}), \
                self.assertRaises(SystemExit) as cm:
            fleet.pick_model("http://d", 5)
        self.assertIn("fleet_engine_load:", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
