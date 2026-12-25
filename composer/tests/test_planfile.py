"""Unit tests for hccomposer.planfile.load_modes receipt-path entries — the
documented contract that a plan entry may name a `bench` or `probe-link` receipt
file (read relative to the plan file, so measured numbers are never copied by
hand) instead of inlining the numbers. Every other fixture inlines dicts, so the
string form and its plan-relative resolution were previously untested."""
import json

import pytest

from hccomposer.planfile import load_modes
from hccomposer.planner import Single, SpecFabric


def _write_receipts(root):
    bench = {"engine": {"name": "b60", "prefill_s": [0.4, 0.8, 1.6], "decode_s": [0.01, 0.02],
                        "basis": "measured", "kv_export_Bps": 1e9, "kv_import_Bps": 2e9}}
    (root / "b60-bench.json").write_text(json.dumps(bench))
    (root / "receipts").mkdir()
    link = {"link": {"rtt_s": 0.0005, "Bps": 2.8e8}}
    (root / "receipts" / "probe-100g.json").write_text(json.dumps(link))


def _write_plan(root):
    plan = {
        "engines": {
            "apple": {"name": "apple", "prefill_s": [0.1, 0.2, 0.4],
                      "decode_s": [0.005, 0.01], "basis": "given"},
            "b60": "b60-bench.json",
        },
        "links": {"100g": "receipts/probe-100g.json"},
        "modes": [
            {"type": "single", "engine": "b60"},
            {"type": "specfabric", "draft": "apple", "target": "b60", "link": "100g",
             "acceptance": 0.8, "scoring": "batched"},
        ],
    }
    (root / "plan.json").write_text(json.dumps(plan))


def test_receipt_path_entries_are_read_relative_to_the_plan(tmp_path, monkeypatch):
    _write_receipts(tmp_path)
    _write_plan(tmp_path)
    monkeypatch.chdir(tmp_path.parent)  # entries must follow the plan file, not the cwd
    modes = load_modes(tmp_path / "plan.json")
    assert len(modes) == 2
    single, split = modes[0][0], modes[1][0]
    assert isinstance(single, Single)
    assert single.engine.name == "b60"
    assert single.engine.basis == "measured"
    assert single.engine.kv_export_Bps == 1e9
    assert isinstance(split, SpecFabric)
    assert split.link.name == "100g"
    assert split.link.Bps == 2.8e8
    assert split.target.kv_import_Bps == 2e9
    assert split.draft.basis == "given"  # inline and receipt-path entries mix
    assert modes[0][1] is None and modes[1][1] is None


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -0.01])
def test_a_plan_with_an_unphysical_engine_cost_is_refused(tmp_path, bad):
    """A NaN coefficient would reach choose()'s min() as 'no change' — the
    corrupt mode listed first would win every route — and a negative one
    prices its engine below every honest cost. Refused at load."""
    plan = {
        "engines": {"bad": {"name": "bad", "prefill_s": [0.1, bad, 0.0],
                            "decode_s": [0.01, 0.0], "basis": "given"}},
        "modes": [{"type": "single", "engine": "bad"}],
    }
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="prefill_s"):
        load_modes(tmp_path / "plan.json")
