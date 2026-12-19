"""Reject incomplete or corrupt paired measurements before comparing rates."""
import importlib
from pathlib import Path

import pytest


@pytest.fixture
def measured(monkeypatch):
    native = Path(__file__).resolve().parents[2] / 'native'
    monkeypatch.chdir(native)
    monkeypatch.syspath_prepend(str(native))
    bench = importlib.import_module('conductor_abba')

    prompts = {name: list(range(2048)) for name in bench.panel()}
    rows = []
    for i, arm in enumerate(bench.ORDER):
        for name in prompts:
            cost = {'k5': 95, 'conductor': 90}.get(arm, 120)
            rows.append(dict(leg=i, arm=arm, name=name, ids=[1, 2, 3], finish='stop',
                             offered=int(arm != 'plain'), accepted=int(arm != 'plain'),
                             decode_us=cost, wall_us=cost + 1000))
    return bench, rows, prompts


def test_fastest_fixed_depth_blocks_a_false_win(measured):
    bench, rows, prompts = measured
    assert bench.negative_control(rows, prompts)
    result = bench.score(rows, prompts)
    assert result['decode']['best_static'] == 'k5'
    assert result['decode']['ratios']['plain'] == pytest.approx(120/90)
    assert not result['decode']['double_digit']
    for row in rows:
        if row['arm'] == 'conductor':
            row['decode_us'] = 80
    result = bench.score(rows, prompts)
    assert result['decode']['double_digit'] and not result['end_to_end']['double_digit']


@pytest.mark.parametrize('field,value', [('decode_us', 0), ('wall_us', float('nan')), ('finish', 'length'),
                                         ('leg', 0), ('accepted', 1000), ('ids', [1, 2])])
def test_invalid_row_invalidates_the_whole_panel(measured, field, value):
    bench, rows, prompts = measured
    rows[-1][field] = value
    with pytest.raises(ValueError):
        bench.score(rows, prompts)
    with pytest.raises(ValueError, match='incomplete'):
        bench.score(rows[:-1], prompts)
