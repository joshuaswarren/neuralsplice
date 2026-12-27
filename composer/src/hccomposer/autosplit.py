"""Which device should read the prompt and which should write the answer, from measurements on this machine.

`devices.discover` finds the devices. Here each one that can hold the model runs llama-bench on it, and the planner
compares every device alone with every pair: one reads the prompt, its KV state crosses the bus, the other writes.
No speed is assumed for any GPU. A device that cannot be measured, a pair that may be one GPU under two backends and
a bus whose rate nobody reports are left out, each with its reason.

The result is an ordinary plan file. Its split modes name no identity, so `splice route` keeps them gated until a
parity receipt passes, and serves the best single device meanwhile.
"""

from __future__ import annotations

import itertools
import json
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from hccomposer.devices import Device, same_hardware
from hccomposer.planner import (
    EngineCost,
    LinkCost,
    Mode,
    ModelShape,
    Request,
    Segment,
    Single,
    XKVBridge,
    crossover_segments,
    estimate,
    fit_engine_cost,
)
from hccomposer.system import CommandRunner

MIN_CONTEXT = 4096
MAX_BENCH_TOKENS = 8192  # longer prompts are extrapolated from the fit, and the plan says from where on
GENERATED = 32
BENCH_TIMEOUT_S = 1800
# A split has to beat the best single device by this factor at some prompt length. The bus rates are line rates, so a
# narrower win is not evidence of one.
MIN_GAIN = 1.1
# What one handoff costs besides the bytes. Nobody has measured it between two llama.cpp servers. This is the only
# figure in the repo for an engine saving and restoring its state through the door (service.AUTO_SPEC_ROUND_OVERHEAD_S:
# about 0.2 s). At zero, every short prompt would be split.
HANDOFF_S = 0.2


@dataclass(frozen=True)
class Footprint:
    """What a model takes on a device."""

    n_layers: int
    weight_bytes: int
    kv_bytes_per_token: float
    headroom_bytes: int
    recurrent_bytes: int = 0

    def needs(self, context: int) -> int:
        return self.weight_bytes + int(self.kv_bytes_per_token * context) + self.recurrent_bytes + self.headroom_bytes

    @property
    def shape(self) -> ModelShape:
        return ModelShape(self.n_layers, 1, 1, 1, 1, kv_per_token_override=self.kv_bytes_per_token)


@dataclass(frozen=True)
class SplitPlan:
    context: int
    output_tokens: int
    measured_to_tokens: int
    modes: tuple[Mode, ...]
    segments: tuple[Segment, ...]  # the winner by prompt length once the splits have passed parity
    single_segments: tuple[Segment, ...]  # and until then
    left_out: Mapping[str, str]


def footprint(model: Path) -> Footprint:
    """Read from the GGUF by the layer budget's own code, so both agree on what fits.

    Lanes never import each other: the read happens in a layer-splice subprocess."""
    try:
        out = run_bench((sys.executable, "-m", "layersplice.gguf_facts", str(model)))
    except subprocess.CalledProcessError as error:
        lines = (error.stderr or "").strip().splitlines()
        detail = lines[-1][:200] if lines else f"the probe exited {error.returncode}"
        if "No module named" in detail:
            detail = "the layer-splice package is not installed: pip install -e ./layer-splice"
        raise ValueError(f"{model}: {detail}") from error
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError("reading the model needs the layer-splice package: "
                         "pip install -e ./layer-splice") from error
    try:
        facts = json.loads(out)
        return Footprint(int(facts["n_layers"]), int(facts["weight_bytes"]),
                         float(facts["kv_bytes_per_token"]), int(facts["headroom_bytes"]),
                         int(facts.get("recurrent_bytes", 0)))
    except (ValueError, KeyError, TypeError) as error:
        # The probe exited 0 but printed no readable JSON (a banner, a warning,
        # or nothing): answer with the named ValueError contract the callers
        # already handle instead of a bare JSONDecodeError traceback.
        detail = out.strip().splitlines()[0][:200] if out.strip() else "the probe printed nothing"
        raise ValueError(f"{model}: the facts probe printed no readable JSON ({detail})") from error


def run_bench(argv: Sequence[str]) -> str:
    return subprocess.run(argv, check=True, capture_output=True, text=True, timeout=BENCH_TIMEOUT_S).stdout


def _seconds(rows: Any, **test: int) -> float:
    """The mean time of one llama-bench test, picked by its n_prompt, n_gen and n_depth."""
    for row in rows if isinstance(rows, list) else ():
        if isinstance(row, dict) and all(row.get(key) == value for key, value in test.items()):
            nanoseconds = row.get("avg_ns")
            if type(nanoseconds) in (int, float) and nanoseconds > 0:
                return nanoseconds / 1e9
    raise ValueError(f"llama-bench gave no time for {test}")


def measure(device: Device, model: Path, *, bench: str, context: int, run: CommandRunner = run_bench) -> EngineCost:
    """Time the whole model on one device: three prompt lengths, and writing at two depths."""
    longest = min(MAX_BENCH_TOKENS, context)
    if longest <= GENERATED:
        # the writing leg needs at least one token of depth to measure: a
        # negative or zero -d is a bogus fit point for the split decision,
        # not a measurement, and some runners would accept it quietly
        raise ValueError(
            f"context {context} leaves no writing depth to bench (needs more than {GENERATED} tokens)")
    prompts, depths = (512, 2048, longest), (512, longest - GENERATED)
    base = (bench, "-m", str(model), "-dev", device.id, "-sm", "none", "-ngl", "999", "-r", "3", "-o", "json")
    reading = json.loads(run((*base, "-p", ",".join(map(str, prompts)), "-n", "0")))
    writing = json.loads(run((*base, "-p", "0", "-n", str(GENERATED), "-d", ",".join(map(str, depths)))))
    return fit_engine_cost(
        device.id,
        [(n, _seconds(reading, n_prompt=n, n_gen=0, n_depth=0)) for n in prompts],
        [(depth + GENERATED / 2, _seconds(writing, n_prompt=0, n_gen=GENERATED, n_depth=depth) / GENERATED)
         for depth in depths],
    )


def _bus_Bps(device: Device, given: Mapping[str, float]) -> float | None:
    if device.id in given:
        return given[device.id]
    return device.link.Bps if device.link else None


def _link(reader: Device, writer: Device, given: Mapping[str, float]) -> LinkCost:
    """KV state goes from one GPU to host memory and from there to the other, one bus after the other.
    A GPU that shares the host's memory has no bus to cross."""
    seconds_per_byte = 0.0
    for device in (reader, writer):
        if device.unified_memory and device.id not in given:
            continue
        rate = _bus_Bps(device, given)
        if not rate:
            why = device.link.detail if device.link else "no link is reported"
            raise ValueError(f"the bus rate of {device.id} is not known ({why}); measure it and pass --bus-bps")
        seconds_per_byte += 1 / rate
    if not seconds_per_byte:
        raise ValueError("both share the host's memory, so there is no transfer to price")
    return LinkCost(f"bus:{reader.id}+{writer.id}", 0.0, 1 / seconds_per_byte)


def _pays(split: Mode, singles: Sequence[Mode], output_tokens: int, longest_prompt: int) -> bool:
    prompt = 16
    while prompt <= longest_prompt:
        request = Request(prompt, output_tokens)
        if estimate(split, request).total_s * MIN_GAIN <= min(estimate(m, request).total_s for m in singles):
            return True
        prompt = longest_prompt if prompt < longest_prompt < prompt * 2 else prompt * 2
    return False


def plan(
    found: Sequence[Device],
    model: Path,
    size: Footprint,
    *,
    bench: str,
    context: int = 8192,
    output_tokens: int = 256,
    bus_Bps: Mapping[str, float] | None = None,
    handoff_s: float = HANDOFF_S,
    run: CommandRunner = run_bench,
) -> SplitPlan:
    if context < MIN_CONTEXT or not 0 < output_tokens < context - 16:
        raise ValueError(f"need a context of at least {MIN_CONTEXT} tokens and an output that fits in it")
    given = dict(bus_Bps or {})
    if unknown := sorted(set(given) - {device.id for device in found}):
        raise ValueError(f"--bus-bps names no device here: {', '.join(unknown)}")
    left_out: dict[str, str] = {}
    costs: dict[str, EngineCost] = {}
    need = size.needs(context)
    for device in found:
        if device.free_bytes < need:
            left_out[device.id] = (f"{device.free_bytes / 2**30:.1f} GiB free, and the model with {context} tokens "
                                   f"needs {need / 2**30:.1f} GiB")
            continue
        try:
            costs[device.id] = measure(device, model, bench=bench, context=context, run=run)
        except (OSError, subprocess.SubprocessError, ValueError) as error:
            left_out[device.id] = f"not measured: {_reason(error)}"
    if not costs:
        raise NothingFits(left_out)
    singles = tuple(Single(cost) for cost in costs.values())
    longest_prompt = context - output_tokens
    splits = []
    for reader, writer in itertools.permutations([d for d in found if d.id in costs], 2):
        same = same_hardware(reader, writer)
        if same:
            continue
        pair = f"{reader.id}->{writer.id}"
        if same is None:
            left_out[pair] = "these may be one GPU under two backends"
            continue
        try:
            link = _link(reader, writer, given)
        except ValueError as error:
            left_out[pair] = str(error)
            continue
        # llama.cpp hands a sequence over only after its whole prompt is read.
        split = XKVBridge(costs[reader.id], costs[writer.id], link, size.shape, layer_pipelined=False,
                          handoff_s=handoff_s)
        if _pays(split, singles, output_tokens, longest_prompt):
            splits.append(split)
        else:
            left_out[pair] = f"never {MIN_GAIN:g}x as fast as the best single device"
    modes = (*singles, *splits)
    return SplitPlan(
        context, output_tokens, min(MAX_BENCH_TOKENS, context), modes,
        crossover_segments(modes, output_tokens, max_prompt=longest_prompt),
        crossover_segments(singles, output_tokens, max_prompt=longest_prompt), left_out)


class NothingFits(Exception):
    """No device here can run the model; `reasons` has one entry per device."""

    def __init__(self, reasons: Mapping[str, str]):
        super().__init__("; ".join(f"{name}: {why}" for name, why in reasons.items()) or "the engine drives no device")
        self.reasons = reasons


def _reason(error: Exception) -> str:
    if isinstance(error, subprocess.CalledProcessError):
        lines = (error.stderr or "").strip().splitlines()
        return f"llama-bench exit {error.returncode}" + (f": {lines[-1]:.200}" if lines else "")
    if isinstance(error, subprocess.TimeoutExpired):
        return f"llama-bench ran past {error.timeout:g} s"
    return str(error)


def to_plan_file(split_plan: SplitPlan, size: Footprint) -> dict[str, Any]:
    """The plan in the format `planfile.load_modes` reads."""
    engines, links, modes = {}, {}, []
    for mode in split_plan.modes:
        if isinstance(mode, Single):
            engines[mode.engine.name] = {
                "prefill_s": mode.engine.prefill_s, "decode_s": mode.engine.decode_s, "basis": mode.engine.basis}
            modes.append({"type": "single", "engine": mode.engine.name})
        elif isinstance(mode, XKVBridge):
            links[mode.link.name] = {"rtt_s": mode.link.rtt_s, "Bps": mode.link.Bps}
            modes.append({"type": "xkv", "prefill": mode.prefill.name, "decode": mode.decode.name,
                          "link": mode.link.name, "layer_pipelined": mode.layer_pipelined,
                          "handoff_s": mode.handoff_s})
    return {"model": asdict(size.shape), "engines": engines, "links": links, "modes": modes}
