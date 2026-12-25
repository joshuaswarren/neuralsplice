"""receipts/2026-12-17-gb10-strata-mtp-panel/pool.py must name the leg it
refuses on. The panel directory holds an ABORTED leg log; an aborted run has
no decode or SUMMARY lines, and the pooled divisions used to die as bare
ZeroDivisionError / AttributeError instead of saying which leg was unusable.
"""
import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
POOL = REPO / "receipts" / "2026-12-17-gb10-strata-mtp-panel" / "pool.py"
spec = importlib.util.spec_from_file_location("panel_pool", POOL)
pool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pool)

GOOD_PLAIN = "seed\nplain decode 192 tokens 6.50 s\nplain decode 192 tokens 6.52 s\n"
GOOD_SUMMARY = "SUMMARY: 12 / 12 prompts identical\n"
GOOD_SPEC = (
    "spec K={k}: 192 tokens, 24 rounds (8.0 tok/round), decode 3.00 s\n"
    "spec K={k}: 192 tokens, 24 rounds (8.0 tok/round), decode 3.20 s\n"
)


def _write_legs(base, k="1", plain=GOOD_PLAIN, spec=GOOD_SPEC, summary=GOOD_SUMMARY):
    for leg in pool.LEGS:
        d = Path(base) / f"strata-panel-k{k}"
        d.mkdir(parents=True, exist_ok=True)
        body = (plain if not leg.startswith("M") else spec.format(k=k)) + summary
        (d / f"{leg}.txt").write_text(body, encoding="utf-8")


def test_valid_legs_pool_to_the_expected_numbers(tmp_path):
    _write_legs(tmp_path)
    out = pool.pooled("1", base=tmp_path)
    # plain: 768 tokens over 26.04 s; spec: 768 tokens over 12.40 s
    assert out["plain_tok_s"] == pytest.approx(768 / 26.04, abs=0.01)
    assert out["spec_tok_s"] == pytest.approx(768 / 12.4, abs=0.01)
    assert out["speedup"] == pytest.approx((768 / 12.4) / (768 / 26.04), abs=0.001)
    assert out["tokens_per_round"] == 8.0
    assert out["prompt_legs_identical"] == "48/48"


def test_an_aborted_leg_is_a_named_refusal_not_a_zero_division(tmp_path):
    _write_legs(tmp_path)
    # panel-k1-ABORTED.log exists in the real receipt: an aborted leg has no
    # decode lines, which used to divide by a zero sum.
    (Path(tmp_path) / "strata-panel-k1" / "P2.txt").write_text(
        "panel aborted before decode\n", encoding="utf-8")
    with pytest.raises(ValueError, match="panel-k1: a leg produced no usable"):
        pool.pooled("1", base=tmp_path)


def test_a_missing_summary_line_names_the_leg(tmp_path):
    _write_legs(tmp_path)
    (Path(tmp_path) / "strata-panel-k1" / "M1.txt").write_text(
        "spec K=1: 192 tokens, 24 rounds (8.0 tok/round), decode 3.00 s\n",
        encoding="utf-8")
    with pytest.raises(ValueError, match="panel-k1/M1.txt: no 'SUMMARY"):
        pool.pooled("1", base=tmp_path)


def test_a_malformed_number_no_longer_crashes_float(tmp_path):
    # 1.2.3 used to match [\d.]+ and kill float() with a bare ValueError.
    _write_legs(tmp_path)
    (Path(tmp_path) / "strata-panel-k1" / "P1.txt").write_text(
        "plain decode 192 tokens 1.2.3 s\n", encoding="utf-8")
    with pytest.raises(ValueError, match="panel-k1: a leg produced no usable"):
        pool.pooled("1", base=tmp_path)


def test_the_real_receipt_legs_still_pool(tmp_path, monkeypatch):
    """The tightened regexes must not change the pooled numbers on the real
    legs: copy the shipped receipt directory and recompute."""
    src = POOL.parent
    for entry in src.iterdir():
        if entry.name.startswith("strata-panel-k") and entry.is_dir():
            for f in entry.iterdir():
                d = tmp_path / entry.name
                d.mkdir(exist_ok=True)
                d.joinpath(f.name).write_bytes(f.read_bytes())
    ks = {k: pool.pooled(k, base=tmp_path) for k in pool.KS}
    best = max(ks, key=lambda k: ks[k]["speedup"])
    assert int(best) in (1, 2, 3)
    shipped = json.loads((src / "panel-summary.json").read_text())
    assert {k: dict(ks[k]) for k in ks} == {k: dict(shipped["ks"][k]) for k in shipped["ks"]}
