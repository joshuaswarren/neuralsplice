"""receipts/2026-12-18-rtx3090-strata-placement-vs-speed/placement_table.py:
every absence and degenerate fit is a named refusal, not a ZeroDivisionError
or a None subscript. The sibling receipt holds an aborted leg; a log without
decode lines used to divide zero by zero.
"""
import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
SCRIPT = (REPO / "receipts" / "2026-12-18-rtx3090-strata-placement-vs-speed"
          / "placement_table.py")
spec = importlib.util.spec_from_file_location("placement_table", SCRIPT)
pt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pt)


def test_parse_log_reads_a_full_log(tmp_path):
    log = tmp_path / "run.log"
    log.write_text(
        "of 4096 MiB of experts on the card (37.5 %\n"
        "card free before 12.50 GiB\n"
        "plain decode 192 tokens 6.5 s\n"
        "plain decode 192 tokens 6.5 s\n",
        encoding="utf-8")
    pct, free, tps = pt.parse_log("run", log)
    assert (pct, free) == (37.5, 12.5)
    assert tps == pytest.approx(192 / 6.5)


@pytest.mark.parametrize("body, why", [
    ("nothing useful here", "no 'experts on the card'"),
    ("of 4096 MiB of experts on the card (37.5 %\n", "no 'experts on the card'"),
    ("of 4096 MiB of experts on the card (37.5 %\n"
     "card free before 12.50 GiB\n", "no plain decode lines"),
])
def test_every_absence_names_the_run(tmp_path, body, why):
    log = tmp_path / "run.log"
    log.write_text(body, encoding="utf-8")
    with pytest.raises(ValueError, match=why):
        pt.parse_log("BW fast K2", log)


def test_degenerate_fit_is_a_named_refusal():
    with pytest.raises(ValueError, match="degenerate fit"):
        pt.fit_line([37.5, 37.5, 37.5], [100.0, 200.0, 300.0])
    with pytest.raises(ValueError, match="degenerate fit"):
        pt.fit_line([1.0, 2.0, 3.0], [100.0, 100.0, 100.0])


def test_a_real_fit_survives():
    b, a, r = pt.fit_line([0.0, 50.0, 100.0], [100.0, 150.0, 200.0])
    assert b == pytest.approx(1.0)
    assert a == pytest.approx(100.0)
    assert r == pytest.approx(1.0)
