import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import render_sparse_spec as rs


def report(**over):
    base = {"target": "T-Q8_0.gguf", "verdict": "PASS", "reasons": [],
            "workload": {"prefix_len": 4096, "root_prefix": 3840}, "speedup": 3.21, "ci95": [3.0, 3.4],
            "baseline": {"tok_s": 100.0}, "splice": {"tok_s": 321.234},
            "parity": {"identical": 16, "total": 16, "differences": []}, "spec": {"offered": 1044, "accepted": 412},
            "decode": {"ratio": 0.71}, "drafter": {"file": "d-Q8_0.gguf", "variant": "dflash2"},
            "stock_cache_control": None}
    return base | over


def test_row_and_reasons(tmp_path):
    difference = {"request": 3, "index": 45, "baseline_id": 1, "splice_id": 2, "stock_cache_id": 2}
    quality = {"parity": 0.9431, "served": {"log": {"ppl": 10.4383}}, "reference": {"log": {"ppl": 9.8441}}}
    paths = []
    for i, r in enumerate([report(),
                           report(target="U.gguf", verdict="FAIL", speedup=None, ci95=[None, None],
                                  parity={"identical": 15, "total": 16, "differences": [difference]},
                                  spec={"offered": 0, "accepted": 0}, decode={"ratio": None}, splice={"tok_s": None},
                                  stock_cache_control={"identical_to_baseline": 15, "splice_identical_to_it": 16,
                                                       "total": 16},
                                  reasons=["outputs differ on 1/16 paired requests; first at request 3 index 45",
                                           "speedup n/a below 2.0x"]),
                           report(target="V-Q4_0.gguf", quality=quality)]):
        paths.append(tmp_path / f"r{i}.json")
        paths[-1].write_text(json.dumps(r))
    text = rs.render([json.loads(p.read_text()) for p in paths])
    rows = text.splitlines()
    assert rows[0] == ("| Target | Drafter | Root/prefix | Stock tok/s | Combined tok/s | Speedup | 95% CI | "
                       "Parity | Quality | Drafts | Decode-only | Stock cache | Verdict |")
    assert rows[1] == "|---|---|---:|---:|---:|---:|---:|---|---|---|---:|---:|---|"
    # a report from before the quality gate has no quality: n/a, and the old columns are unchanged
    assert rows[2] == ("| T-Q8_0.gguf | d-Q8_0.gguf (dflash2) | 3840/4096 | 100.00 | 321.23 | 3.21x | "
                       "[3.00x, 3.40x] | 16/16 | n/a | 412/1044 | 0.71x | n/a | PASS |")
    assert rows[3] == ("| U.gguf | d-Q8_0.gguf (dflash2) | 3840/4096 | 100.00 | n/a | n/a | n/a | 15/16 | n/a | 0/0 | "
                       "n/a | C=A 15/16, B=C 16/16 | FAIL; first at request 3 index 45: A 1 B 2 C 2 |")
    # the quality parity as a percentage, with the served and the reference perplexity
    assert rows[4] == ("| V-Q4_0.gguf | d-Q8_0.gguf (dflash2) | 3840/4096 | 100.00 | 321.23 | 3.21x | [3.00x, 3.40x] | "
                       "16/16 | 94.3% (10.44/9.84) | 412/1044 | 0.71x | n/a | PASS |")
    assert rows[5] == "- U.gguf: speedup n/a below 2.0x"
    assert rows[6] == rs.SPEED_NOTE and rows[7] == rs.QUALITY_NOTE
    # a view only: a failing receipt never fails the step that shows it
    assert rs.main([str(p) for p in paths]) == 0


def test_main_prints_and_needs_a_path(capsys, tmp_path):
    path = tmp_path / "r.json"
    path.write_text(json.dumps(report()))
    assert rs.main([str(path)]) == 0
    assert "3.21x" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="render_sparse_spec.py report.json"):
        rs.main([])
