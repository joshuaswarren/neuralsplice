"""layersplice_plan solve: MATRIX.json schema rejections name the field, and a good matrix plans.

Every bad shape below used to die as a KeyError two layers down (``doc["stages"]`` and friends);
now ``main`` answers exit 2 with the field named on stderr. A matrix that passes the schema goes
through the real Viterbi planner and writes plan.json. Pure CPU: no mailbox, no native library.
"""

import json

from layersplice.cli import main


def matrix(**over):
    doc = {
        "stages": [{"layer": 0, "component": "attention"}, {"layer": 1, "component": "ffn"}],
        "engines": ["e1", "e2"],
        "lat_us": {"0:e1": 40.0, "0:e2": 20.0, "1:e1": 80.0, "1:e2": 90.0},
        "parity": {"0:e1": True, "0:e2": True, "1:e1": True, "1:e2": True},
        "switch_us": {"e1:e2": 3.5, "e2:e1": 3.5},
    }
    doc.update(over)
    return doc


def solve(tmp_path, doc):
    m = tmp_path / "MATRIX.json"
    m.write_text(json.dumps(doc))
    out = tmp_path / "out"
    code = main(["solve", str(m), "--out", str(out)])
    return code, out / "plan.json"


def rejected(tmp_path, capsys, doc, word):
    m = tmp_path / "bad.json"
    m.write_text(json.dumps(doc))
    assert main(["solve", str(m), "--out", str(tmp_path)]) == 2
    err = capsys.readouterr().err
    assert word in err, err


def test_a_good_matrix_plans_and_writes_the_plan(tmp_path):
    code, plan = solve(tmp_path, matrix())
    assert code == 0 and plan.exists()
    written = json.loads(plan.read_text())
    assert written["abi"] == 1 and [st["engine"] for st in written["stages"]] == ["e2", "e1"]


def test_missing_top_level_keys_name_the_field(tmp_path, capsys):
    for key in ("stages", "engines", "lat_us", "parity"):
        doc = matrix()
        del doc[key]
        rejected(tmp_path, capsys, doc, "missing")


def test_an_empty_stage_or_engine_list_is_named(tmp_path, capsys):
    for key in ("stages", "engines"):
        rejected(tmp_path, capsys, matrix(**{key: []}), "at least one")


def test_a_stage_without_layer_or_component_is_named(tmp_path, capsys):
    rejected(tmp_path, capsys, matrix(stages=[{"layer": 0, "component": "attention"}, {"layer": 1}]), "stages[1]")


def test_pair_keys_without_a_colon_are_named(tmp_path, capsys):
    doc = matrix(lat_us={"0e1": 40.0, "0:e2": 20.0, "1:e1": 80.0, "1:e2": 90.0})
    rejected(tmp_path, capsys, doc, "<stage>:<engine>")


def test_switch_keys_with_two_colons_are_named(tmp_path, capsys):
    rejected(tmp_path, capsys, matrix(switch_us={"e1:e2:e3": 3.5}), "<from>:<to>")


def test_a_non_object_matrix_is_named(tmp_path, capsys):
    (tmp_path / "array.json").write_text("[]")
    assert main(["solve", str(tmp_path / "array.json"), "--out", str(tmp_path)]) == 2
    assert "JSON object" in capsys.readouterr().err
