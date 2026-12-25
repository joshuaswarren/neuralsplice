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


def test_a_table_that_is_not_an_object_is_named(tmp_path, capsys):
    for key in ("lat_us", "parity", "switch_us"):
        rejected(tmp_path, capsys, matrix(**{key: ["0:e1"]}), "JSON object")


def test_a_non_integer_or_out_of_range_stage_key_is_named(tmp_path, capsys):
    for key in ("x:e1", "5:e1"):
        doc = matrix()
        doc["parity"][key] = True
        rejected(tmp_path, capsys, doc, "<stage>:<engine>")


def test_a_pair_key_for_an_unlisted_engine_is_named(tmp_path, capsys):
    doc = matrix()
    doc["parity"]["0:e3"] = True
    rejected(tmp_path, capsys, doc, "<stage>:<engine>")


def test_a_non_numeric_latency_is_named(tmp_path, capsys):
    doc = matrix()
    doc["lat_us"]["0:e1"] = "fast"
    rejected(tmp_path, capsys, doc, "finite number")


def test_a_latency_past_the_float_range_is_named(tmp_path, capsys):
    # json.loads restores an integer of any size; math.isfinite() raises
    # OverflowError on one past the float range, which main() does not name
    doc = matrix()
    doc["lat_us"]["0:e1"] = 10**400
    rejected(tmp_path, capsys, doc, "finite number")


def test_a_switch_cost_past_the_float_range_is_named(tmp_path, capsys):
    doc = matrix(switch_us={"e1:e2": 10**400})
    rejected(tmp_path, capsys, doc, "finite number")


def test_a_non_boolean_parity_is_named(tmp_path, capsys):
    doc = matrix()
    doc["parity"]["0:e1"] = "yes"
    rejected(tmp_path, capsys, doc, "true or false")


def test_a_parity_true_pair_without_a_latency_is_named(tmp_path, capsys):
    # solve() reads lat_us[(i, e)] unguarded for every parity-true pair
    doc = matrix()
    del doc["lat_us"]["1:e2"]
    rejected(tmp_path, capsys, doc, "no lat_us entry")


def test_a_parity_blocked_matrix_refuses_cleanly(tmp_path, capsys):
    # planner.solve raises RuntimeError here; it must answer exit 2, not a traceback
    doc = matrix()
    doc["parity"] = {k: False for k in doc["parity"]}
    rejected(tmp_path, capsys, doc, "no feasible assignment")


def test_a_colocate_entry_that_is_not_a_list_is_named(tmp_path, capsys):
    doc = looped()
    doc["colocate"] = [[0, 4], 3]
    rejected(tmp_path, capsys, doc, "colocate")


def test_a_stage_layer_that_is_not_an_int_is_named(tmp_path, capsys):
    rejected(tmp_path, capsys, matrix(stages=[{"layer": "0", "component": "attention"}]), "stages[0]")


def looped():
    """Two passes over a 4-layer trunk: stage 2's pass prefers e1, stage 6's pass prefers e2."""
    doc = matrix()
    doc["stages"] = [{"layer": i, "component": "attention"} for i in range(8)]
    doc["lat_us"] = {}
    for i in range(8):
        doc["lat_us"][f"{i}:e1"] = 10.0
        doc["lat_us"][f"{i}:e2"] = 30.0
    doc["lat_us"]["2:e2"] = 90.0
    doc["lat_us"]["6:e2"] = 10.0
    doc["lat_us"]["6:e1"] = 90.0
    doc["parity"] = {f"{i}:{e}": True for i in range(8) for e in ("e1", "e2")}
    return doc


def test_unconstrained_plan_splits_the_looped_layer(tmp_path):
    code, plan = solve(tmp_path, looped())
    assert code == 0
    engines = [s["engine"] for s in json.loads(plan.read_text())["stages"]]
    assert engines[2] == "e1" and engines[6] == "e2"


def test_loop_forces_each_pass_of_a_physical_layer_onto_one_engine(tmp_path):
    m = tmp_path / "MATRIX.json"
    m.write_text(json.dumps(looped()))
    out = tmp_path / "out"
    assert main(["solve", str(m), "--out", str(out), "--loop", "0:4:2"]) == 0
    engines = [s["engine"] for s in json.loads((out / "plan.json").read_text())["stages"]]
    assert engines[2] == engines[6]


def test_matrix_colocate_groups_force_one_engine(tmp_path):
    doc = looped()
    doc["colocate"] = [[0, 4], [1, 5], [2, 6], [3, 7]]
    code, plan = solve(tmp_path, doc)
    assert code == 0
    engines = [s["engine"] for s in json.loads(plan.read_text())["stages"]]
    assert engines[2] == engines[6]


def test_a_malformed_loop_is_named(tmp_path, capsys):
    m = tmp_path / "m.json"
    m.write_text(json.dumps(matrix()))
    assert main(["solve", str(m), "--out", str(tmp_path), "--loop", "bogus"]) == 2
    assert "--loop" in capsys.readouterr().err
