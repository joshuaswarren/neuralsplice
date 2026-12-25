import ctypes as ct
import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def reflex(tmp_path_factory):
    if not shutil.which("zig"):
        pytest.skip("requires Zig")
    lib = tmp_path_factory.mktemp("reflex") / "libreflex.so"
    src = Path(__file__).parents[1] / "native/splice-core/src/reflex_strategy.zig"
    subprocess.run(["zig", "build-lib", "-dynamic", "-lc", "-OReleaseFast", str(src), f"-femit-bin={lib}"], check=True)
    import reflex_strategy as rs

    return rs.load(lib)


def records() -> Iterator[dict]:
    for case, prompt in enumerate(([300, 501, 1080, 995], [42, 73] * 60, list(range(50)))):
        for i, arm in enumerate(("native", "ngram8", "dflash")):
            yield dict(
                split="dev",
                request_id=str(case),
                input_ids=prompt,
                token_ids=[50, 60, 30],
                finish="limit",
                libcuda_sha="abcdef",
                verify_env=["LS_CUDA_VERIFY=0"],
                arm=arm,
                wall_ms=0.5 if i == case else 2.0,
            )


def test_resident_price_requires_real_actions_and_excludes_first_token():
    import reflex_strategy as rs

    rows = [dict(r, selected=i % 3, proposed=i % 3, accepted=0, predicted_ms=6.5, predicted_n=3)
            for i, r in enumerate(records())]
    rows[1]["proposed"] = 0  # a real lookup miss, still part of its cost
    assert rs.resident_plain_us(rows) == 3250
    for change in (dict(selected=2), dict(selected=False), dict(proposed=1),
                   dict(predicted_ms=float("nan")), dict(predicted_n=2), dict(accepted=1)):
        with pytest.raises(ValueError):
            rs.resident_plain_us([{**rows[0], **change}, *rows[1:]])
    with pytest.raises(ValueError):
        rs.resident_plain_us([{**r, "proposed": 0} for r in rows])
    for change in (dict(predicted_ms=0), dict(predicted_n=3.0)):
        with pytest.raises(ValueError):
            rs.resident_plain_us([{**rows[0], **change}, *rows[1:]])
    assert rs.resident_plain_us([{**r, "predicted_ms": 0.002} for r in rows]) == 1
    for ms in (0, True, 0.0001, 2**31 * 2 / 1000):
        with pytest.raises(ValueError):
            rs.resident_plain_us([{**r, "predicted_ms": ms} for r in rows])
    for change in (dict(accepted=-1), dict(proposed=True), dict(accepted=0.5)):
        with pytest.raises(ValueError):
            rs.resident_plain_us([*rows[:-1], {**rows[-1], **change}])
    assert rs.resident_plain_us([{**r, "accepted": r["proposed"]} for r in rows]) == 3250


def test_a_dev_row_refuses_by_name_not_a_keyerror_or_overflow():
    import reflex_strategy as rs

    row = next(records())
    # a whole number past the float range parsed math.isfinite to
    # OverflowError, where the contract is a named ValueError
    for ms in (10 ** 400, "1.2", None, float("nan"), -1.0, True):
        with pytest.raises(ValueError):
            rs.check_row({**row, "wall_ms": ms})
    for key in ("split", "request_id", "arm", "wall_ms", "input_ids", "token_ids"):
        with pytest.raises(ValueError):
            rs.check_row({k: v for k, v in row.items() if k != key})
    # an unhashable request_id would TypeError inside pairs.setdefault
    with pytest.raises(ValueError):
        rs.check_row({**row, "request_id": [1, 2]})
    # ids must be lists of in-range ints, not just indexable objects
    for key, value in (("input_ids", {"a": 1}), ("input_ids", "abc"),
                       ("token_ids", "abc"), ("token_ids", [1.5, 2])):
        with pytest.raises(ValueError):
            rs.check_row({**row, key: value})
    # the same refusal reaches the pairing pass, including a missing finish
    with pytest.raises(ValueError):
        rs.paired([{k: v for k, v in row.items() if k != "finish"}])


def test_resident_plain_timing_refuses_a_ms_past_the_float_range():
    import reflex_strategy as rs

    rows = [dict(r, selected=i % 3, proposed=i % 3, accepted=0, predicted_ms=6.5, predicted_n=3)
            for i, r in enumerate(records())]
    rows[1]["proposed"] = 0
    for ms in (10 ** 400, float("inf")):
        with pytest.raises(ValueError):
            rs.resident_plain_us([{**rows[0], "predicted_ms": ms}, *rows[1:]])


def test_serve_trained_head(reflex, tmp_path):
    import reflex_strategy as rs

    path = tmp_path / "policy.splm"
    rows = list(records())
    rs.train(reflex, rows, path)
    policy = reflex.neural_reflex_load(bytes(path))
    assert policy
    try:
        for i, row in enumerate(rows[::3]):
            ids = row["input_ids"]
            assert reflex.neural_reflex_pick(policy, (ct.c_int32 * len(ids))(*ids), len(ids)) == i
    finally:
        reflex.neural_reflex_free(policy)
    path.write_bytes(path.read_bytes()[:-1])
    assert not reflex.neural_reflex_load(bytes(path))


def test_refuse_unpaired_or_non_exact(reflex, tmp_path):
    import reflex_strategy as rs

    path = tmp_path / "bad.splm"
    for change in (
        {"split": "heldout"},
        {"request_id": ""},
        {"arm": "other"},
        {"wall_ms": True},
        {"wall_ms": float("inf")},
        {"finish": "eos"},
        {"verify_env": ["LS_CUDA_VERIFY=1"]},
        {"libcuda_sha": "other"},
        {"libcuda_sha": None},
        {"verify_env": []},
        {"input_ids": [8]},
        {"token_ids": [50, 60]},
        {"wall_ms": float("nan")},
        {"arm": "native"},
        {"request_id": "unpaired"},
    ):
        rows = list(records())
        rows[1].update(change)
        with pytest.raises(ValueError):
            rs.train(reflex, rows, path)
        assert not path.exists()
    rows = list(records())
    rows[1]["wall_ms"] = 0
    with pytest.raises(ValueError, match="invalid wall time"):
        rs.train(reflex, rows, path)
    for bad in ([], list(records())[:-1], [*records(), next(records())]):
        with pytest.raises(ValueError):
            rs.train(reflex, bad, path)
        assert not path.exists()
