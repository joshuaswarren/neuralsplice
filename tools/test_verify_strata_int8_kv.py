"""The INT8 KV gate end to end over the worker's real record loop, with a fake engine, GPU query and pack."""
import copy
import fcntl
import json
import os
import shutil
import subprocess
import sys

import pytest
import verify_strata_int8_kv as gate

NATIVE = gate.ROOT / "layer-splice/native"
POOL = {"fp16": 5.0, "int8": 2.58}  # GiB at 262,144 tokens: 10 layers x 2048 or 1056 bytes a token

# Prints what ls-worker-strata-q4 prints at startup, then becomes the real loop over FakeQ4Engine.
WORKER = """#!{python}
import os, sys
if "--capabilities" in sys.argv:
    print("cap=kv_precision supported ({precisions})")
    raise SystemExit
arg = dict(zip(sys.argv[1:], sys.argv[2:]))
kv, pool = arg["--kv"], {pool}
print("ls-worker-strata-q4: kv_format=%s elastic_kv_full=%.2f GiB reserve=1.00 GiB" % (kv, pool[kv]))
print("ls-worker-strata-q4: experts 10240 VRAM (8.00 GiB), 0 host (0.00 GiB), bw=1 exact=1")
print("ls-worker-strata-q4: snap n=8 bytes=9 tier=miss dev_bytes=0 host_bytes=0 disk_bytes=0")
print("ls-worker-strata-q4: snap n=4096 bytes=123456 tier=host dev_bytes=0 host_bytes=123456 disk_bytes=0", flush=True)
open(arg["--ready-file"], "w").close()
os.execv({loop!r}, ["loop", "--serve", arg["--session"], "in", "out", "-1"])
"""

SMI = """#!{python}
import sys, time
if any("compute-apps" in a for a in sys.argv):
    print({apps!r})
elif "-lms" in sys.argv:
    while True:
        print(700, flush=True)
        time.sleep(0.05)
else:
    print("Fake GPU, 1.0, 24576")
"""


def script(path, text, **values):
    path.write_text(text.format(python=sys.executable, **values))
    path.chmod(0o755)


@pytest.fixture(scope="session")
def loop(tmp_path_factory):
    cc, cxx = shutil.which("cc"), shutil.which("c++")
    if not cc or not cxx:
        pytest.skip("C/C++ compiler unavailable")
    out = tmp_path_factory.mktemp("loop")
    subprocess.run([cc, "-O1", "-std=c99", "-c", NATIVE / "lsp1.c", "-o", out / "lsp1.o"], check=True)
    subprocess.run([cxx, "-O1", "-std=c++17", "-I", NATIVE, NATIVE / "test_strata_q4_worker.cpp", out / "lsp1.o",
                    "-lpthread", "-o", out / "loop"], check=True)
    return str(out / "loop")


@pytest.fixture
def rig(tmp_path, monkeypatch, loop):
    """argv for a run that should pass, and the directory its fakes live in."""
    (tmp_path / "bin").mkdir()
    script(tmp_path / "bin/nvidia-smi", SMI, apps="4242, 700, qmd")
    script(tmp_path / "worker", WORKER, precisions="fp16, int8", pool=POOL, loop=loop)
    (tmp_path / "pack.strata").write_bytes(b"STRATA\0")
    for name in ("pack-ple-q8_0.gguf", "dflash2-q8.pack", "tokenizer.json"):
        (tmp_path / name).write_text("{}")
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(gate, "host_memory", lambda: (32 * gate.GIB, 64 * gate.GIB))
    # The fake engine reuses prefixes in blocks of 4 tokens, so a question stays under one block.
    root = [i % 16 for i in range(gate.CHUNK)]
    monkeypatch.setattr(gate, "build_prompts", lambda a: [[*root, 1, 2, 5], [*root, 3, 4, 9]])
    return tmp_path, ["--model", str(tmp_path / "pack.strata"), "--worker", str(tmp_path / "worker"),
                      "--out", str(tmp_path / "out"), "--lock", str(tmp_path / "lock"), "--root-tokens", str(gate.CHUNK),
                      "--gen", "24", "--load-timeout", "60"]


def test_a_full_run_passes_and_records_what_it_measured(rig):
    tmp, argv = rig
    assert gate.main(argv) == 0
    result = json.loads((tmp / "out/result.json").read_text())
    assert result["ok"] and len(result["checks"]) == 8
    arms = result["arms"]
    assert [r["reused"] for r in arms["int8-managed"]["requests"]] == [0, gate.CHUNK, gate.CHUNK]
    assert [r["question"] for r in arms["int8-managed"]["requests"]] == [1, 0, 1]
    assert all(len(r["ids"]) == 24 for arm in arms.values() for r in arm["requests"])
    assert result["notes"]["pool_saved_gib"] == 2.42
    assert result["notes"]["int8_agrees_when_forced"] == "48/48"
    assert arms["fp16-plain"]["peak_mib"] == 700
    assert (arms["int8-plain"]["root_snapshot_bytes"], arms["int8-plain"]["root_snapshot_tier"]) == (123456, "host")
    assert arms["int8-plain"]["snapshots_refused"] == 1
    assert json.loads((tmp / "out/arms.json").read_text()) == arms


def test_the_worker_still_logs_what_the_gate_reads():
    source = (NATIVE / "ls_worker_strata_q4.cpp").read_text() + (NATIVE / "ls_strata_q4_loop.h").read_text()
    for line in ("kv_format=%s elastic_kv_full=%.2f GiB", "experts %d VRAM (%.2f GiB), %d host",
                 "snap n=%d bytes=%zu tier=%s dev_bytes=%zu host_bytes=%zu disk_bytes=%zu",
                 "prefill pos=%d reused=%d ms=%.3f"):
        assert line in source, line


@pytest.fixture
def arms():
    def arm(kv, order, drafts):
        requests = [{"question": q, "ids": [q, 7, 8], "reused": 4096 if i else 0, "offered": drafts, "accepted": drafts}
                    for i, q in enumerate(order)]
        return {"requests": requests, "kv_format": kv, "kv_pool_gib": POOL[kv], "experts_on_card": 9000, "forced": [3, 2]}
    return {f"{kv}-{name}": arm(kv, order, drafts) for kv in ("fp16", "int8")
            for name, order, drafts in (("plain", (0, 1, 0), 0), ("managed", (1, 0, 1), 5))}


@pytest.mark.parametrize(("check", "damage"), [
    ("int8_exact", lambda a: a["int8-managed"]["requests"][1].update(ids=[0, 7, 9])),
    ("fp16_exact", lambda a: a["fp16-plain"]["requests"][2].update(ids=[0, 7])),
    ("int8_reuse", lambda a: a["int8-plain"]["requests"][1].update(reused=0)),
    ("fp16_reuse", lambda a: a["fp16-managed"]["requests"][0].update(reused=4096)),
    ("int8_drafted", lambda a: a["int8-managed"]["requests"][0].update(accepted=0)),
    ("int8_pool", lambda a: a["int8-plain"].update(kv_pool_gib=5.0)),
    ("int8_pool", lambda a: a["int8-managed"].update(kv_format="fp16")),
])
def test_each_failure_trips_only_its_own_check(arms, check, damage):
    assert all(gate.evaluate(arms, POOL, 4096)[0].values())
    broken = copy.deepcopy(arms)
    damage(broken)
    assert [name for name, ok in gate.evaluate(broken, POOL, 4096)[0].items() if not ok] == [check]


def test_a_difference_between_formats_is_reported_not_failed(arms):
    for name in ("int8-plain", "int8-managed"):
        for r in arms[name]["requests"]:
            r["ids"] = [r["question"], 7, 1]
    checks, notes = gate.evaluate(arms, POOL, 4096)
    assert all(checks.values())
    assert notes["fp16_vs_int8_first_divergence"] == [2, 2]
    assert notes["int8_agrees_when_forced"] == "5/6"


def test_it_does_not_start_beside_another_process(rig, capsys):
    tmp, argv = rig
    script(tmp / "bin/nvidia-smi", SMI, apps="208579, 15214, llama-server")
    assert gate.main(argv) == 3
    assert "pid 208579 15214 MiB llama-server" in capsys.readouterr().out
    assert not (tmp / "out").exists()


def test_it_does_not_start_when_the_lock_is_held(rig, capsys):
    tmp, argv = rig
    with open(tmp / "lock", "a") as other:
        fcntl.flock(other, fcntl.LOCK_EX)
        assert gate.main(argv) == 3
    assert "held by another run" in capsys.readouterr().out


def test_ram_check_counts_the_parked_root_and_a_locked_ple_table(rig, capsys, monkeypatch):
    tmp, argv = rig
    with open(tmp / "pack-ple-q8_0.gguf", "r+b") as f:
        f.truncate(20 * gate.GIB)  # sparse
    # 240K fp16 root: 4.7 GiB of KV, 0.5 of other state, 10 kept free, and the table when it is locked.
    argv = [*argv, "--root-tokens", "245760", "--check"]
    monkeypatch.setattr(gate, "host_memory", lambda: (31 * gate.GIB, 63 * gate.GIB))
    assert gate.main(argv) == 3
    assert "31.0 GiB available, 35.2 needed; --ple-io mmap needs less" in capsys.readouterr().out
    assert gate.main([*argv, "--ple-io", "mmap"]) == 0
    monkeypatch.setattr(gate, "host_memory", lambda: (15 * gate.GIB, 63 * gate.GIB))
    assert gate.main([*argv, "--ple-io", "mmap"]) == 3


def test_check_names_an_old_worker_and_then_reports_ready(rig, capsys, loop):
    tmp, argv = rig
    script(tmp / "worker", WORKER, precisions="fp16", pool=POOL, loop=loop)
    assert gate.main([*argv, "--check"]) == 3
    assert "built before int8 KV" in capsys.readouterr().out
    script(tmp / "worker", WORKER, precisions="fp16, int8", pool=POOL, loop=loop)
    assert gate.main([*argv, "--check"]) == 0
    assert not (tmp / "out").exists()
