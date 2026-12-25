"""The automatic plan against machines made up here.

`Machine` stands in for llama-bench. It knows how fast each made-up device really is, so a plan can be checked against
the true best choice, worked out from those speeds by brute force. No GPU and no llama.cpp are involved.
"""

import json
import random
import struct
import subprocess
import sys
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

import pytest
from hccomposer import autosplit, cli, devices
from hccomposer.autosplit import MIN_GAIN, Footprint, NothingFits, footprint, plan, to_plan_file
from hccomposer.devices import BusLink, Device, Discovery
from hccomposer.hardware import Accelerator, HostInventory
from hccomposer.planfile import load_modes
from hccomposer.planner import Single, XKVBridge

GIB = 2**30
SIZE = Footprint(n_layers=40, weight_bytes=10 * GIB, kv_bytes_per_token=100_000, headroom_bytes=2 * GIB)
MODEL = Path("/models/m.gguf")


@dataclass(frozen=True)
class Speed:
    read: float  # prompt tokens per second
    write: float  # tokens per second at an empty context
    slows: float = 0.0  # extra seconds per written token, per token of context


class Machine:
    def __init__(self, **speeds: Speed):
        self.speeds, self.calls = speeds, []

    def __call__(self, argv):
        flags = dict(zip(argv[1::2], argv[2::2], strict=True))
        self.calls.append(flags)
        speed, rows = self.speeds[flags["-dev"]], []
        generated = int(flags["-n"])
        for prompt in map(int, flags["-p"].split(",")):
            for depth in map(int, flags.get("-d", "0").split(",")):
                if prompt:
                    rows.append((prompt, 0, depth, prompt / speed.read))
                if generated:
                    rows.append((0, generated, depth,
                                 generated * (1 / speed.write + speed.slows * (depth + generated / 2))))
        return json.dumps([{"n_prompt": p, "n_gen": g, "n_depth": d, "avg_ns": round(s * 1e9)} for p, g, d, s in rows])


def device(id_: str, *accelerators: int, free: int = 24 * GIB, Bps: float | None = 16e9, **facts) -> Device:
    link = BusLink(Bps, "PCIe" if Bps else "USB4 or Thunderbolt tunnel: the OS does not report its rate")
    return Device(id_, id_.rstrip("0123456789"), f"name of {id_}", 24 * GIB, free, accelerators,
                  **{"unified_memory": False, "link": link} | facts)


def made(found, machine, **options):
    return plan(found, MODEL, SIZE, bench="llama-bench", run=machine, **options)


def true_seconds(reader, writer, speeds, prompt, output):
    """One request by the made-up speeds themselves, with none of the planner's code."""
    total = prompt / speeds[reader.id].read
    if reader is not writer:
        total += 0.2 + prompt * SIZE.kv_bytes_per_token * (1 / reader.link.Bps + 1 / writer.link.Bps)
    s = speeds[writer.id]
    return total + sum(1 / s.write + s.slows * (prompt + 1 + i) for i in range(output - 1))


def winner_at(segments, prompt):
    return next(s.winner for s in segments if s.first_prompt_tokens <= prompt <= s.last_prompt_tokens)


# ---- which device does what ------------------------------------------------------------------------

def test_the_fast_reader_reads_and_the_fast_writer_writes():
    found = (device("CUDA0", 0), device("Vulkan1", 1))
    machine = Machine(CUDA0=Speed(read=8000, write=20), Vulkan1=Speed(read=400, write=60))
    out = made(found, machine)
    assert [type(m) for m in out.modes] == [Single, Single, XKVBridge]
    assert out.modes[2].label == "xkv:CUDA0->Vulkan1 via bus:CUDA0+Vulkan1"
    assert winner_at(out.segments, 7000) == out.modes[2].label
    assert winner_at(out.segments, 16) == "single:Vulkan1"  # nothing to read, so nothing to hand over
    # Until the split has passed parity: Vulkan1 for short prompts, CUDA0 for long ones.
    assert [s.winner for s in out.single_segments] == ["single:Vulkan1", "single:CUDA0"]
    assert "never 1.1x" in out.left_out["Vulkan1->CUDA0"]
    # A handoff that costs nothing would split a prompt of 16 tokens. One that costs a minute never pays.
    assert winner_at(made(found, machine, handoff_s=0.0).segments, 16) == out.modes[2].label
    assert "never 1.1x" in made(found, machine, handoff_s=60.0).left_out["CUDA0->Vulkan1"]


def test_the_roles_follow_the_measurements_and_nothing_else():
    """Swap the speeds and the roles swap: neither the id, the backend, the order nor the name has a say."""
    found = (device("CUDA0", 0), device("Vulkan1", 1))
    reader, writer = Speed(8000, 20), Speed(400, 60)
    assert made(found, Machine(CUDA0=reader, Vulkan1=writer)).modes[-1].label.startswith("xkv:CUDA0->Vulkan1")
    assert made(found, Machine(CUDA0=writer, Vulkan1=reader)).modes[-1].label.startswith("xkv:Vulkan1->CUDA0")
    renamed = tuple(replace(d, name="Zyx Photon 9900") for d in reversed(found))
    assert made(renamed, Machine(CUDA0=reader, Vulkan1=writer)).modes[-1].label.startswith("xkv:CUDA0->Vulkan1")


@pytest.mark.parametrize("seed", range(40))
def test_the_plan_is_the_true_best_on_random_machines(seed):
    rng = random.Random(seed)
    found = tuple(device(f"X{i}", i, Bps=rng.choice([2e9, 8e9, 32e9])) for i in range(rng.randint(2, 4)))
    speeds = {d.id: Speed(rng.uniform(200, 9000), rng.uniform(10, 120), rng.uniform(0, 3e-6)) for d in found}
    output = rng.choice([16, 128, 512])
    out = made(found, Machine(**speeds), output_tokens=output)
    by_id = {d.id: d for d in found}
    for prompt in (16, 100, 1000, 4000, 7600):
        truth = {(r.id, w.id): true_seconds(r, w, speeds, prompt, output) for r in found for w in found}
        planned = {
            (m.engine.name,) * 2 if isinstance(m, Single) else (m.prefill.name, m.decode.name): m.label
            for m in out.modes}
        chosen = next(pair for pair, label in planned.items() if label == winner_at(out.segments, prompt))
        # The best of what is in the plan, no slower than any one device, and within the margin of every pair there is.
        assert truth[chosen] <= min(truth[pair] for pair in planned) * 1.001
        assert truth[chosen] <= min(truth[name, name] for name in by_id) * 1.001
        assert truth[chosen] <= min(truth.values()) * MIN_GAIN * 1.001, (prompt, chosen, truth)


# ---- what is left out, and why ----------------------------------------------------------------------

def test_a_device_without_room_is_never_loaded():
    machine = Machine(CUDA0=Speed(1000, 30))
    out = made((device("CUDA0", 0), device("CUDA1", 1, free=12 * GIB)), machine)
    assert {call["-dev"] for call in machine.calls} == {"CUDA0"}
    assert out.left_out == {"CUDA1": "12.0 GiB free, and the model with 8192 tokens needs 12.8 GiB"}


@pytest.mark.parametrize("failure, reason", [
    (subprocess.CalledProcessError(1, "x", stderr="loading\nerror: failed to load model\n"),
     "llama-bench exit 1: error: failed to load model"),
    (subprocess.TimeoutExpired("x", 1800), "llama-bench ran past 1800 s"),
    ("not json", "Expecting value"), ("[]", "gave no time"), ('{"n_prompt": 512}', "gave no time"),
    ('[{"n_prompt": 512, "n_gen": 0, "n_depth": 0, "avg_ns": 0}]', "gave no time"),
])
def test_one_device_that_cannot_be_measured_does_not_stop_the_others(failure, reason):
    good = Machine(CUDA0=Speed(1000, 30))

    def run(argv):
        if "CUDA1" not in argv:
            return good(argv)
        if isinstance(failure, Exception):
            raise failure
        return failure

    out = made((device("CUDA0", 0), device("CUDA1", 1)), run)
    assert [m.label for m in out.modes] == ["single:CUDA0"]
    assert out.left_out["CUDA1"].startswith("not measured: ") and reason in out.left_out["CUDA1"]


def test_nothing_that_fits_is_an_answer_with_reasons():
    with pytest.raises(NothingFits) as caught:
        made((device("CUDA0", 0, free=GIB),), Machine())
    assert list(caught.value.reasons) == ["CUDA0"]
    with pytest.raises(NothingFits, match="drives no device"):
        made((), Machine())


def test_one_gpu_under_two_backends_is_not_split_with_itself():
    speeds = {"CUDA0": Speed(8000, 20), "Vulkan0": Speed(400, 60)}
    one = made((device("CUDA0", 0), device("Vulkan0", 0)), Machine(**speeds))
    assert [m.label for m in one.modes] == ["single:CUDA0", "single:Vulkan0"] and one.left_out == {}
    twins = made((device("CUDA0", 0, 1), device("Vulkan0", 0, 1)), Machine(**speeds))
    assert len(twins.modes) == 2 and set(twins.left_out) == {"CUDA0->Vulkan0", "Vulkan0->CUDA0"}
    assert "one GPU under two backends" in twins.left_out["CUDA0->Vulkan0"]


def test_a_thunderbolt_egpu_joins_a_split_once_its_bus_is_measured():
    """An unknown rate must not count as a free one."""
    found = (device("CUDA0", 0), device("Vulkan1", 1, Bps=None))
    machine = Machine(CUDA0=Speed(400, 60), Vulkan1=Speed(8000, 20))
    out = made(found, machine)
    assert not any(isinstance(m, XKVBridge) for m in out.modes)
    assert "tunnel" in out.left_out["Vulkan1->CUDA0"] and "--bus-bps" in out.left_out["Vulkan1->CUDA0"]
    out = made(found, machine, bus_Bps={"Vulkan1": 2.5e9})
    split = out.modes[-1]
    assert isinstance(split, XKVBridge) and split.link.Bps == pytest.approx(1 / (1 / 2.5e9 + 1 / 16e9))
    assert "never" in made(found, machine, bus_Bps={"Vulkan1": 2e7}).left_out["Vulkan1->CUDA0"]  # too slow to pay
    with pytest.raises(ValueError, match="names no device here: Vulkan7"):
        made(found, machine, bus_Bps={"Vulkan7": 1e9})


def test_a_gpu_that_shares_the_hosts_memory_has_no_bus_to_cross():
    soc = device("Vulkan0", 0, unified_memory=True, link=None)
    out = made((soc, device("CUDA0", 1, Bps=8e9)), Machine(Vulkan0=Speed(300, 60), CUDA0=Speed(9000, 15)))
    assert out.modes[-1].label.startswith("xkv:CUDA0->Vulkan0") and out.modes[-1].link.Bps == pytest.approx(8e9)
    both = made((soc, replace(soc, id="CUDA0", backend="CUDA", accelerators=(1,))),
                Machine(Vulkan0=Speed(300, 60), CUDA0=Speed(9000, 15)))
    assert "share the host's memory" in both.left_out["CUDA0->Vulkan0"]


def test_what_llama_bench_is_asked():
    machine = Machine(CUDA0=Speed(1000, 30))
    out = made((device("CUDA0", 0),), machine, context=32768)
    reading, writing = machine.calls
    assert (reading["-p"], reading["-n"]) == ("512,2048,8192", "0")
    assert (writing["-p"], writing["-n"], writing["-d"]) == ("0", "32", "512,8160")
    for call in machine.calls:
        assert (call["-m"], call["-dev"], call["-sm"], call["-ngl"]) == (str(MODEL), "CUDA0", "none", "999")
    assert out.measured_to_tokens == 8192 and out.context == 32768
    for bad in (dict(context=2048), dict(output_tokens=0), dict(context=4096, output_tokens=4096)):
        with pytest.raises(ValueError, match="context of at least 4096"):
            made((device("CUDA0", 0),), machine, **bad)


# ---- the plan file and the command ---------------------------------------------------------------------

def test_the_plan_file_keeps_every_split_gated(tmp_path, capsys):
    found = (device("CUDA0", 0), device("Vulkan1", 1))
    out = made(found, Machine(CUDA0=Speed(8000, 20), Vulkan1=Speed(400, 60, 1e-6)))
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(to_plan_file(out, SIZE)))
    loaded = load_modes(path)
    assert [mode.label for mode, _ in loaded] == [mode.label for mode in out.modes]
    assert [identity for _, identity in loaded] == [None] * 3
    split = loaded[2][0]
    assert split.shape.kv_bytes_per_token == SIZE.kv_bytes_per_token and split.prefill.basis == "measured"
    assert cli.main(["plan", str(path), "--prompt", "7000"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["gated"] == [split.label] and report["plan"]["chosen"]["label"].startswith("single:")


def gguf(path: Path, **keys) -> Path:
    def text(value: str) -> bytes:
        return struct.pack("<Q", len(value)) + value.encode()

    body = b"".join(
        text(key) + (struct.pack("<I", 8) + text(value) if isinstance(value, str) else struct.pack("<II", 4, value))
        for key, value in keys.items())
    path.write_bytes(struct.pack("<IIQQ", 0x46554747, 3, 0, len(keys)) + body + bytes(1000))
    return path


LLAMA = {"general.architecture": "llama", "llama.block_count": 32, "llama.embedding_length": 4096,
         "llama.attention.head_count": 32, "llama.attention.head_count_kv": 8, "llama.feed_forward_length": 14336,
         "llama.context_length": 131072, "llama.vocab_size": 128256}


def test_the_footprint_is_read_from_the_model(tmp_path):
    pytest.importorskip("layersplice")
    path = gguf(tmp_path / "m.gguf", **LLAMA)
    size = footprint(path)
    assert (size.n_layers, size.weight_bytes) == (32, path.stat().st_size)
    assert size.kv_bytes_per_token == 2 * 32 * 8 * 128 * 2  # K and V, layers, KV heads, head size, f16
    assert size.needs(1000) == size.weight_bytes + size.kv_bytes_per_token * 1000 + size.headroom_bytes
    with pytest.raises(ValueError, match="not a GGUF"):
        (tmp_path / "x.gguf").write_bytes(bytes(100))
        footprint(tmp_path / "x.gguf")


@pytest.fixture
def two_gpus(monkeypatch):
    host = HostInventory("h", "linux", "7", "x86_64", "CPU", 8, 64 * GIB, (), ("vulkaninfo: not installed",), "now")
    found = Discovery(host, (device("CUDA0", 0), device("Vulkan1", 1)), ("AMD XDNA NPU",), host.notes)
    monkeypatch.setattr(devices, "discover", lambda **_: found)
    monkeypatch.setattr(devices, "find_llama_bench", lambda: "/opt/llama-bench")
    monkeypatch.setattr(autosplit, "footprint", lambda _: SIZE)
    machine = Machine(CUDA0=Speed(8000, 20), Vulkan1=Speed(400, 60))
    monkeypatch.setattr(autosplit, "plan", partial(plan, run=machine))
    return machine


def test_the_command_writes_a_plan_and_says_what_to_serve_now(two_gpus, tmp_path, capsys):
    path = tmp_path / "plan.json"
    assert cli.main(["auto-plan", str(MODEL), "--plan-out", str(path)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["modes"][-1].startswith("xkv:CUDA0->Vulkan1") and out["plan_file"] == str(path)
    assert all(s["winner"].startswith("single:") for s in out["serve_now"])
    assert out["after_parity"][-1]["winner"].startswith("xkv:")
    assert out["undriven"] == ["AMD XDNA NPU"] and out["notes"] == ["vulkaninfo: not installed"]
    assert len(load_modes(path)) == 3


STUB = """#!{python}
import json, sys
SPEED = {{"CUDA0": (8000, 20), "Vulkan1": (400, 60)}}
if "--list-devices" in sys.argv:
    print("load_backend: loaded CUDA backend", file=sys.stderr)
    print("Available devices:")
    print("  CUDA0: Card That Reads (24576 MiB, 24000 MiB free)")
    print("  Vulkan1: Card That Writes (24576 MiB, 24000 MiB free)")
    print("  Vulkan2: Card Too Small (8 MiB, 4 MiB free)")
    sys.exit()
flags = dict(zip(sys.argv[1::2], sys.argv[2::2]))
read, write = SPEED[flags["-dev"]]
rows = [(int(p), 0, 0, int(p) / read) for p in flags["-p"].split(",") if int(p)]
rows += [(0, int(flags["-n"]), int(d), int(flags["-n"]) / write) for d in flags.get("-d", "").split(",") if d]
print(json.dumps([dict(n_prompt=p, n_gen=g, n_depth=d, avg_ns=int(s * 1e9), backends="x") for p, g, d, s in rows]))
"""


@pytest.mark.skipif(sys.platform == "win32", reason="the stub is a script with a shebang")
def test_end_to_end_with_a_stub_llama_bench_on_path(tmp_path, monkeypatch, capsys):
    """The real argv, the real parsing and a real process, on a host with two GPUs on faked PCIe."""
    pytest.importorskip("layersplice")
    stub = tmp_path / "bin/llama-bench"
    stub.parent.mkdir()
    stub.write_text(STUB.format(python=sys.executable))
    stub.chmod(0o755)
    monkeypatch.setenv("PATH", str(stub.parent))
    rates = {"Card That Reads": 16e9, "Card That Writes": 8e9, "Card Too Small": 8e9}
    cards = tuple(Accelerator("gpu", "unknown", name, "d", bus=name) for name in rates)
    monkeypatch.setattr(devices, "probe_host", lambda **_: HostInventory(
        "h", "linux", "7", "x86_64", "CPU", 8, 64 * GIB, cards, (), "now"))
    monkeypatch.setattr(devices, "bus_link", lambda bus, root: BusLink(rates[bus], "PCIe"))
    model, out = gguf(tmp_path / "m.gguf", **LLAMA), tmp_path / "plan.json"
    assert cli.main(["auto-plan", str(model), "--plan-out", str(out)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["modes"] == ["single:CUDA0", "single:Vulkan1", "xkv:CUDA0->Vulkan1 via bus:CUDA0+Vulkan1"]
    assert set(report["left_out"]) == {"Vulkan2", "Vulkan1->CUDA0"} and report["undriven"] == []
    split = load_modes(out)[2][0]
    assert split.link.Bps == pytest.approx(1 / (1 / 16e9 + 1 / 8e9))
    assert split.prefill.prefill(4000) == pytest.approx(4000 / 8000, rel=1e-6)
    assert split.decode.decode(4000) == pytest.approx(1 / 60, rel=1e-6)


def test_the_command_fails_with_the_reason(two_gpus, monkeypatch, capsys):
    monkeypatch.setattr(autosplit, "footprint", lambda _: replace(SIZE, weight_bytes=99 * GIB))
    assert cli.main(["auto-plan", str(MODEL)]) == 1
    assert set(json.loads(capsys.readouterr().out)["left_out"]) == {"CUDA0", "Vulkan1"}
    assert two_gpus.calls == []
    with pytest.raises(SystemExit, match="names no device here"):
        cli.main(["auto-plan", str(MODEL), "--bus-bps", "CUDA9=1e9"])
    for bad in ("CUDA0", "CUDA0=fast", "=1e9", "CUDA0=-1", "CUDA0=inf", "CUDA0=nan"):
        with pytest.raises(SystemExit):
            cli.main(["auto-plan", str(MODEL), "--bus-bps", bad])
    for bad in ("soon", "-0.1", "inf", "nan"):
        with pytest.raises(SystemExit):
            cli.main(["auto-plan", str(MODEL), "--handoff-s", bad])
    monkeypatch.setattr(devices, "find_llama_bench", lambda: None)
    with pytest.raises(SystemExit, match="llama-bench"):
        cli.main(["auto-plan", str(MODEL)])


def test_a_context_that_leaves_no_writing_depth_is_refused_before_any_run(tmp_path):
    calls = []

    def run(*_a, **_k):
        calls.append(1)
        raise AssertionError("measure must refuse before shelling out")

    dev = device("gpu0")
    with pytest.raises(ValueError, match="no writing depth"):
        autosplit.measure(dev, tmp_path / "model.gguf", bench="llama-bench",
                          context=autosplit.GENERATED, run=run)
    with pytest.raises(ValueError, match="no writing depth"):
        autosplit.measure(dev, tmp_path / "model.gguf", bench="llama-bench",
                          context=autosplit.GENERATED - 1, run=run)
    assert not calls


def test_a_context_above_the_floor_still_reaches_the_bench(tmp_path):
    def run(*_a, **_k):
        return "[]"

    dev = device("gpu0")
    # the guard passes and the bench itself is allowed to fail its fit: the
    # point is that the refusal happens at the right layer
    with pytest.raises(ValueError, match="gave no time"):
        autosplit.measure(dev, tmp_path / "model.gguf", bench="llama-bench",
                          context=autosplit.GENERATED + 1, run=run)

def test_a_banner_polluted_probe_answer_gets_a_named_error_not_a_traceback(monkeypatch):
    monkeypatch.setattr(autosplit, "run_bench",
                        lambda _argv: "warning: legacy gguf shim\n{\"n_layers\": 1}")

    with pytest.raises(ValueError, match="facts probe printed no readable JSON"):
        footprint(Path("x.gguf"))


def test_an_empty_probe_answer_gets_a_named_error_with_the_fact_named(monkeypatch):
    monkeypatch.setattr(autosplit, "run_bench", lambda _argv: "")

    with pytest.raises(ValueError, match="the probe printed nothing"):
        footprint(Path("x.gguf"))


def test_a_missing_facts_key_gets_a_named_error_not_a_keyerror(monkeypatch):
    monkeypatch.setattr(autosplit, "run_bench", lambda _argv: '{"weight_bytes": 1}')

    with pytest.raises(ValueError, match="facts probe printed no readable JSON"):
        footprint(Path("x.gguf"))
