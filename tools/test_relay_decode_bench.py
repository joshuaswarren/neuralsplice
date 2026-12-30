"""tools/relay_decode_bench.py: its figures on runs timed by hand, and the whole path over loopback stand-ins."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "composer" / "tests"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "composer" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import relay_decode_bench as bench
from hccomposer.relay import make_relay
from test_router import FakeLlama, serving

SINGLES, RELAY = ("single:a", "single:b"), "xkv:a->b via relay"
GPUS = [{"name": "a", "kind": "gpu", "description": "A"}, {"name": "b", "kind": "gpu", "description": "B"}]


def row(arm, elapsed, tokens=(1, 2, 3), *, prompt=0, tok_s=None, **stages):
    return {"records": 4, "prompt": prompt, "round": 0, "arm": arm, "elapsed_s": elapsed, "prompt_tokens": 60,
            "stages": stages, "decode_tok_s": tok_s, "token_ids": list(tokens)}


def relayed(elapsed, tokens=(1, 2, 3), *, prompt=0, tok_s=None):
    return row(RELAY, elapsed, tokens, prompt=prompt, tok_s=tok_s, prefill_s=0.5, export_s=0.25, transfer_s=0.5,
               import_s=0.25, decode_s=elapsed - 1.5, erase_s=0.0, kv_bytes=2**20)


def test_the_gap_is_against_the_faster_single_device():
    [cell] = bench.summarize([row("single:a", 2.0), row("single:b", 3.0), relayed(4.0)], SINGLES, RELAY)
    assert cell["best_single"] == "single:a"
    assert cell["speedup"] == 0.5 and cell["gap_percent"] == 50.0
    assert cell["speedup_by_single"] == {"single:a": 0.5, "single:b": 0.75}
    assert cell["move_s"] == 1.0 and cell["no_transfer_speedup"] == pytest.approx(2 / 3)


def test_a_faster_relay_has_a_negative_gap():
    [cell] = bench.summarize([row("single:a", 6.0), row("single:b", 5.0), relayed(4.0)], SINGLES, RELAY)
    assert cell["speedup"] == 1.25 and cell["gap_percent"] == -25.0


def test_parity_is_judged_against_the_decode_device():
    runs = [row("single:a", 1, (9, 9, 9)), row("single:b", 1), relayed(2),
            row("single:a", 1, prompt=1), row("single:b", 1, prompt=1), relayed(2, (1, 2, 7), prompt=1),
            row("single:b", 1, prompt=2), row("single:b", 1, (1, 5, 3), prompt=2), relayed(2, prompt=2)]
    [cell] = bench.summarize(runs, SINGLES, RELAY)
    assert cell["parity"] == {"prompts": 3, "exact": 1, "differs": [{"prompt": 1, "first_difference": 2}],
                              "reference_unstable": [2]}


@pytest.mark.parametrize("a, b, at", [([1, 2], [1, 2], None), ([1, 2], [1, 3], 1), ([1, 2], [1], 1), ([], [4], 0)])
def test_first_difference(a, b, at):
    assert bench.first_difference(a, b) == at


def test_decode_throughput_is_judged_against_the_decode_device():
    cells = bench.summarize([row("single:a", 1.0, tok_s=50.0), row("single:b", 1.0, tok_s=100.0),
                             relayed(2.0, tok_s=98.0)], SINGLES, RELAY)
    rate = cells[0]["decode_throughput"]
    assert rate["decode_device_tok_s"] == 100.0 and rate["relay_tok_s"] == 98.0
    assert rate["ratio"] == pytest.approx(0.98) and rate["gap_percent"] == pytest.approx(2.0)
    total = bench.verdict(cells, GPUS)
    assert total["decode_gap_percent"] == pytest.approx(2.0) and total["decode_within_5pct"]


def test_a_decode_throughput_gap_over_five_percent_is_flagged():
    cells = bench.summarize([row("single:a", 1.0, tok_s=100.0), row("single:b", 1.0, tok_s=100.0),
                             relayed(2.0, tok_s=90.0)], SINGLES, RELAY)
    total = bench.verdict(cells, GPUS)
    assert total["decode_gap_percent"] == pytest.approx(10.0) and not total["decode_within_5pct"]


def test_missing_server_rates_leave_the_decode_metric_empty():
    cells = bench.summarize([row("single:a", 1.0), row("single:b", 1.0), relayed(2.0)], SINGLES, RELAY)
    assert cells[0]["decode_throughput"] is None
    total = bench.verdict(cells, GPUS)
    assert total["decode_gap_percent"] is None and total["decode_within_5pct"] is None


def result_of(runs):
    cells = bench.summarize(runs, SINGLES, RELAY)
    return {"schema": bench.SCHEMA, "created_at": "2026-01-01T00:00:00+00:00", "commit": "c" * 40,
            "router_host": "test", "model": "m", "max_tokens": 4, "devices": GPUS, "notes": [],
            "arms": {"singles": list(SINGLES), "relay": RELAY}, "summary": bench.verdict(cells, GPUS),
            "cells": cells, "runs": runs}


def test_render_reports_the_decode_throughput_bar():
    runs = [row("single:a", 1.0, tok_s=100.0), row("single:b", 1.0, tok_s=100.0), relayed(2.0, tok_s=99.0)]
    printed = bench.render(result_of(runs))
    assert "Relay decode throughput: 0.990x the decode device alone" in printed
    assert "within the 5% bar" in printed


def test_render_rebuilds_the_decode_throughput_of_a_receipt_saved_before_it():
    runs = [row("single:a", 1.0, tok_s=100.0), row("single:b", 1.0, tok_s=100.0), relayed(2.0, tok_s=90.0)]
    result = result_of(runs)
    result["summary"] = {k: v for k, v in result["summary"].items() if not k.startswith("decode")}
    result["cells"][0] = {k: v for k, v in result["cells"][0].items() if k != "decode_throughput"}
    printed = bench.render(result)
    assert "Relay decode throughput: 0.900x the decode device alone" in printed
    assert "OUTSIDE the 5% bar" in printed


def test_only_two_gpus_make_a_gpu_gap():
    cells = bench.summarize([row("single:a", 2.0), row("single:b", 3.0), relayed(4.0)], SINGLES, RELAY)
    assert bench.verdict(cells, GPUS)["multi_gpu"]
    assert not bench.verdict(cells, [GPUS[0], {**GPUS[1], "kind": "cpu"}])["multi_gpu"]


def reply(mode, tokens, **timings):
    return {"composer": {"mode": mode, "elapsed_s": 1.0, "prompt_tokens": 9, "stages": {}}, "token_ids": tokens,
            "timings": timings}


@pytest.mark.parametrize("answer, message", [
    (reply("single:b", [1, 2]), "single:b answered"),
    (reply("single:a", [1]), "returned 1 token IDs"),
    (reply("single:a", [1, 2], cache_n=5), "cache_n=5"),
    (reply("single:a", [1, 2]), "cache_n=None"),
])
def test_a_run_that_did_not_do_the_work_is_refused(answer, message):
    with pytest.raises(ValueError, match=message):
        bench.run_once(lambda body: answer, "single:a", "p", 2)


ON_GPU = ("llama_prepare_model_devices: using device CUDA0 (NVIDIA GeForce RTX 3090) (0000:01:00.0) - 23000 MiB free\n"
          "load_tensors: offloaded 29/29 layers to GPU\n")


def test_a_gpu_is_proved_by_its_startup_log():
    assert bench.gpu_evidence(ON_GPU) == "CUDA0 (NVIDIA GeForce RTX 3090); offloaded 29/29 layers"


@pytest.mark.parametrize("log", [
    "", "warning: no usable GPU found, --gpu-layers option will be ignored\n", ON_GPU.replace("29/29", "12/29"),
    ON_GPU.replace("NVIDIA GeForce RTX 3090", "llvmpipe")])
def test_a_server_on_the_cpu_is_not_a_gpu(log):
    with pytest.raises(ValueError):
        bench.gpu_evidence(log)


@pytest.fixture
def pair(tmp_path):
    """Two servers with a slot directory each, and a slot relay in front of the prefill one."""
    engines = {name: FakeLlama(name, tmp_path / name, []) for name in ("a", "b")}
    for name in engines:
        (tmp_path / name).mkdir()
        (tmp_path / f"{name}.log").write_text(ON_GPU)
    with serving(engines["a"].server()) as a, serving(engines["b"].server()) as b, \
            serving(make_relay(tmp_path / "a", "127.0.0.1", 0)) as relay:
        yield engines, ["--prefill", f"a={a}", "--decode", f"b={b}", "--relay", relay, "--slot-dir",
                        str(tmp_path / "b"), "--model", "m", "--records", "2,4", "--prompts", "2", "--max-tokens", "4",
                        "--server-log", f"a={tmp_path / 'a.log'}", "--server-log", f"b={tmp_path / 'b.log'}",
                        "--out", str(tmp_path / "out" / "result.json")], tmp_path / "out" / "result.json"


def test_the_whole_path_through_the_router_and_the_slot_relay(pair, capsys):
    _, argv, out = pair
    assert bench.main([*argv, "--device", "a=gpu:A", "--device", "b=gpu:B", "--require-parity"]) == 0
    printed = capsys.readouterr().out
    result = json.loads(out.read_text())
    assert result["summary"]["parity_exact"] == result["summary"]["parity_prompts"] == 4
    assert [run["arm"] for run in result["runs"][:6]] == [
        "single:a", "single:b", RELAY, RELAY, "single:b", "single:a"]
    assert all("transfer_s" in run["stages"] for run in result["runs"] if run["arm"] == RELAY)
    assert all(cell["move_s"] > 0 and cell["kv_bytes"] > 0 for cell in result["cells"])
    assert "**Multi-GPU gap:" in printed and len(result["cells"]) == 2
    assert bench.main(["--render", str(out)]) == 0
    assert capsys.readouterr().out == printed


def test_a_cpu_run_never_prints_a_gpu_gap(pair, capsys):
    _, argv, _ = pair
    assert bench.main([*argv, "--device", "a=gpu:A", "--device", "b=cpu:B"]) == 0
    assert "Not a GPU gap" in capsys.readouterr().out


def test_a_decode_server_that_recomputes_the_prompt_fails_the_run(pair):
    engines, argv, out = pair
    engines["b"].fault = "nocache"
    with pytest.raises(Exception, match="reused 0 of its"):
        bench.main([*argv, "--device", "a=gpu:A", "--device", "b=gpu:B"])
    assert not out.exists()


def test_a_gpu_whose_server_fell_back_to_the_cpu_is_refused(pair, capsys):
    _, argv, out = pair
    (out.parent.parent / "b.log").write_text("warning: no usable GPU found, --gpu-layers option will be ignored\n")
    with pytest.raises(SystemExit):
        bench.main([*argv, "--device", "a=gpu:A", "--device", "b=gpu:B"])
    assert "b: the server log does not show a GPU" in capsys.readouterr().err


def test_every_server_needs_a_device(pair):
    _, argv, _ = pair
    with pytest.raises(SystemExit):
        bench.main([*argv, "--device", "a=gpu:A"])


REPO = Path(__file__).resolve().parents[1]


def test_ci_requires_exact_relay_tokens_for_every_family():
    """No relay parity case is left out: four families, both KV types, both transports, the long prompts too."""
    workflow = (REPO / ".github/workflows/relay-decode-bench.yaml").read_text(encoding="utf-8")
    assert "b13791" in workflow and "b13001" not in workflow
    for family in ("qwen3", "llama", "gemma3", "lfm2"):
        assert family in workflow
    assert "were not run" not in workflow
    assert "records=8,16\n" not in workflow
    assert "relay_decode_family_parity.py" in workflow
    parity_source = (REPO / "tools/relay_decode_family_parity.py").read_text(encoding="utf-8")
    assert "pytest.skip" not in parity_source and "skipif" not in parity_source
    assert "xfail" not in parity_source and "records=8,16" not in parity_source
    assert 'RECORDS = "8,16,48"' in parity_source


def test_the_family_parity_file_lists_the_four_families_and_asserts_token_ids():
    sys.path.insert(0, str(REPO / "tools"))
    import relay_decode_family_parity as parity

    assert sorted(parity.FAMILIES) == ["gemma3", "lfm2", "llama", "qwen3"]
    assert parity.FAMILIES["gemma3"]["flags"] == ["--swa-full"]
    assert parity.KV_TYPES == ("f16", "q8_0") and parity.TRANSPORTS == ("relay", "shared")
    assert parity.RECORDS == "8,16,48" and parity.PROMPTS == 4 and parity.MAX_TOKENS == 48
    assert parity.selected() == list(parity.FAMILIES)


def test_every_prompt_shorter_and_longer_than_the_window_is_checked():
    import relay_decode_family_parity as parity

    result = {
        "arms": {"singles": ("single:a", "single:b"), "relay": "xkv:a->b via relay"},
        "summary": {"parity_exact": 12, "parity_prompts": 12},
        "cells": [
            {"prompt_tokens": 120, "parity": {"differs": [], "reference_unstable": []}},
            {"prompt_tokens": 250, "parity": {"differs": [], "reference_unstable": []}},
            {"prompt_tokens": 743, "parity": {"differs": [], "reference_unstable": []}},
        ],
        "runs": [
            {"records": size, "prompt": prompt, "arm": arm, "token_ids": [1, 2, 3, 4]}
            for size in (8, 16, 48) for prompt in range(4)
            for arm in ("single:a", "single:b", "xkv:a->b via relay", "xkv:a->b via relay", "single:b")
        ],
    }
    parity.assert_token_exact(result)


def test_a_differing_relay_token_fails_the_assertion():
    import relay_decode_family_parity as parity

    correct = {
        "arms": {"singles": ("single:a", "single:b"), "relay": "xkv:a->b via relay"},
        "summary": {"parity_exact": 0, "parity_prompts": 12},
        "cells": [
            {"prompt_tokens": 120, "parity": {"differs": [], "reference_unstable": []}},
            {"prompt_tokens": 250, "parity": {"differs": [], "reference_unstable": []}},
            {"prompt_tokens": 743, "parity": {"differs": [], "reference_unstable": []}},
        ],
        "runs": [
            {"records": size, "prompt": prompt, "arm": arm,
             "token_ids": [1, 2, 3, 4] if arm != "xkv:a->b via relay" or prompt != 0 else [1, 2, 9, 4]}
            for size in (8, 16, 48) for prompt in range(4)
            for arm in ("single:a", "single:b", "xkv:a->b via relay", "xkv:a->b via relay", "single:b")
        ],
    }
    with pytest.raises(AssertionError, match="first difference at token 2"):
        parity.assert_token_exact(correct)


def test_only_short_prompts_fail_the_window_guard():
    import relay_decode_family_parity as parity

    result = {
        "arms": {"singles": ("single:a", "single:b"), "relay": "xkv:a->b via relay"},
        "summary": {"parity_exact": 12, "parity_prompts": 12},
        "cells": [
            {"prompt_tokens": 120, "parity": {"differs": [], "reference_unstable": []}},
            {"prompt_tokens": 250, "parity": {"differs": [], "reference_unstable": []}},
            {"prompt_tokens": 320, "parity": {"differs": [], "reference_unstable": []}},
        ],
        "runs": [
            {"records": size, "prompt": prompt, "arm": arm, "token_ids": [1, 2, 3, 4]}
            for size in (8, 16, 48) for prompt in range(4)
            for arm in ("single:a", "single:b", "xkv:a->b via relay", "xkv:a->b via relay", "single:b")
        ],
    }
    with pytest.raises(AssertionError, match=r"\[120, 250, 320\]"):
        parity.assert_token_exact(result)
