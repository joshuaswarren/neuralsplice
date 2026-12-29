"""First run: name the hardware, find the engines it already has, pick the engine pair, finish the install.

One rule runs through this module: a speed number is printed only when a pinned receipt carries it
(`Measured.pin` names its key in paper/verified_receipts.json, and a test checks the number against it).
Every managed-decode receipt in this repo is on llama.cpp, so a partner engine's speed under NeuralSplice
reads "not measured" until a receipt says otherwise. `splice up` does the measuring on the user's own machine.

The pair table below says which second engine to pair with the managed-decode engine. It ranks by evidence
strength, not by speed. `recommend.py` answers a different question (what would beat the engine running now)
and is left as it was.
"""

from __future__ import annotations

import glob
import json
import os
import shutil
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from hccomposer import discovery, drafters, recommend
from hccomposer.hardware import HostInventory, probe_host

PORTABLE = "llamacpp"


@dataclass(frozen=True)
class Measured:
    """One pinned receipt. `ratio` is managed (or the engine's own) over plain tok/s; None means parity only."""

    engine: str
    host: str
    what: str
    ratio: float | None
    pin: str
    receipt: str
    managed: bool = True  # False: the engine's own speculation, no NeuralSplice worker took part


M_3090_DFLASH = Measured(
    "llamacpp", "RTX 3090", "DFlash2 draft, Qwen4-35B-A3B IQ3_XXS", 1.06, "ENGLLAMA3090",
    "receipts/2026-12-16-rtx3090-qwen4-dflash2-managed/heldout-k2/receipt.json")
M_5060_NGRAM = Measured(
    "llamacpp", "RTX 5060 Ti", "ngram-simple, Qwen4-35B IQ2X-mix", 1.057, "ENGNG5060",
    "receipts/2026-12-16-5060ti-ngram-managed/receipt.json")
M_5060_ADAPTIVE = Measured(
    "llamacpp", "RTX 5060 Ti", "adaptive draft depth, Qwen3-4B Q4_K_M", 1.446, "ENGADAPT5060",
    "receipts/2026-12-16-5060ti-adaptive-k-mixed/README.md")
M_3090_STRATA_MANAGED = Measured(
    "strata", "RTX 3090", "Strata Q4Lite + DFlash2 managed decode, Qwen4-35B-A3B Compact "
    "(303.79 tok/s decode; 280.35 HTTP wall)",
    2.20, "ENGSTRATA3090",
    "receipts/2026-12-19-rtx3090-strata-e2e-managed/receipt.json")
M_STRATA_OWN = Measured(
    "strata", "RTX 5060 Ti", "Strata's own MTP, Qwen4-35B-A3B Compact", 1.42, "STRATAK1",
    "receipts/2026-12-17-strata-qwen4-compact-5060ti/README.md", managed=False)
M_PRISM_PARITY = Measured(
    "prism", "RTX 3090", "PTQ1_0 managed decode, parity only", None, "ENGPRISMML",
    "receipts/2026-12-16-rtx3090-prismml-ptq10-managed/managed-live.log")
M_MLX_PARITY = Measured(
    "omlx", "CPU", "oMLX and mlx-lm workers, parity only", None, "ENGMLXCPU",
    "receipts/2026-12-16-mlx-family-managed-door-cpu/summary.json")
M_M1_NGRAM = Measured(
    "llamacpp", "Apple M1 Max (Linux, Vulkan)", "ngram-simple, Qwen4-35B IQ2X-mix", 1.141, "ENGNGM1MAX",
    "receipts/2026-12-16-m1-max-ngram-managed/receipt.json")
M_M1_VULKAN = Measured(
    "llamacpp", "Apple M1 Max (Linux, Vulkan)", "split VERIFY, Qwen4-35B IQ2X-mix", 0.84, "ENGVULKANM1",
    "receipts/2026-12-16-m1-max-vulkan-split-verify/run/receipt.json")


@dataclass(frozen=True)
class Pair:
    """The second engine to run beside the managed-decode engine, on one hardware class.

    families: model families the partner serves ("*" = any). formats: weight formats this row is
    for (empty = any). basis: "receipt" (a receipt in this repo is on this partner, this class),
    "upstream" (the partner's own published claim), "dev" (documented as a development path).
    """

    partner: str
    why: str
    basis: str
    managed: str = PORTABLE
    families: tuple[str, ...] = ("*",)
    formats: tuple[str, ...] = ()
    isas: tuple[str, ...] = ()  # see recommend.runs_on_isa
    measured: tuple[Measured, ...] = ()
    model_note: str = ""


_APPLE_LINUX_NOTE = (
    "omarchy-mlx reads MLX-format model directories; llama.cpp reads GGUF. Keep one of each for the same model.")

_TENSORFOLD_NOTE = (
    "TensorFold pulls its own checkpoints (`tensorfold pull`); `tensorfold models` lists the ones that fit this "
    "machine. Its supported-models table, not this one, decides which model runs on which card.")

_YASAKANI_NOTE = (
    "YASAKANI reads its own `.yskn`/quickstart model packs (the START.sh wizard downloads and verifies them); "
    "it cannot load GGUF. It builds from Apache-2.0 source only — the prebuilt Windows DLLs are not an install "
    "path here. `yasakani report` runs the per-GPU wide-copy check that decides which edit widths your card keeps.")

PAIRS: dict[str, tuple[Pair, ...]] = {
    "nvidia-cuda": (
        Pair("strata", "Strata runs the Qwen4 MoE packs on its own CUDA engine with built-in MTP speculation",
             "receipt", families=("qwen4exp",),
             measured=(M_3090_STRATA_MANAGED, M_3090_DFLASH, M_5060_NGRAM, M_STRATA_OWN),
             model_note="Strata reads its own .strata packs (Qwen4-35B-A3B on the strata-engine Hugging Face "
                        "repository, with published SHA256SUMS); it cannot load a GGUF. Keep the GGUF for llama.cpp."),
        Pair("tqllm", "tqLLM is the second engine that decodes PTQ1_0 ternary weights on CUDA", "upstream",
             managed="prism", formats=("ptq1-ternary",), measured=(M_PRISM_PARITY,)),
        Pair("tensorfold", "TensorFold is a single Zig binary with CUDA kernels; its docs list an RTX 3090, "
             "RTX PRO 6000, RTX A4500 and GB10 as checked", "upstream", model_note=_TENSORFOLD_NOTE),
        Pair("yasakani", "YASAKANI serves its own Qwen3.8-27B / Qwen4-35B-A3B packs with in-engine DFlash2 "
             "speculation and 4-bit RotG4 KV on one RTX card; developer-tested on RTX 5090, community-verified "
             "on RTX 3090/4090", "upstream",
             families=("qwen4exp", "qwen4", "qwen38", "inkling", "gemma"), model_note=_YASAKANI_NOTE),
        Pair("vllm", "vLLM serves safetensors checkpoints with paged continuous batching on CUDA", "upstream",
             measured=(M_3090_DFLASH, M_5060_NGRAM, M_5060_ADAPTIVE),
             model_note="vLLM reads Hugging Face safetensors checkpoints; llama.cpp reads GGUF."),
    ),
    "apple-silicon": (
        Pair("mlx-serve", "mlx-serve is the Tier-1 Metal engine that serves the DeepSeek-V4.1 pack", "upstream",
             families=("deepseek_v41",)),
        Pair("omlx", "oMLX serves MLX models on Metal with continuous batching and a prefix cache", "upstream",
             measured=(M_MLX_PARITY,),
             model_note="oMLX reads MLX-format model directories; llama.cpp reads GGUF. Keep one of each."),
        Pair("tensorfold", "TensorFold is a single Zig binary with Metal kernels, installed by one Homebrew command",
             "upstream", model_note=_TENSORFOLD_NOTE),
    ),
    "apple-silicon-linux": (
        Pair("omarchy-mlx", "omarchy-mlx is the MLX runtime on the Honeykrisp Vulkan driver for Apple Silicon on Linux",
             "receipt", measured=(M_M1_NGRAM, M_M1_VULKAN), model_note=_APPLE_LINUX_NOTE),
        Pair("tensorfold", "omarchy-mlx's engine notes record TensorFold working on Apple Silicon under Linux for one "
             "video workload, with patches against another fork; the stock release has no Apple GPU path on Linux",
             "dev", model_note=_TENSORFOLD_NOTE),
    ),
    "amd-vulkan": (
        Pair("tensorfold", "TensorFold documents Linux AMD ROCm/HIP and records an R9700 (gfx1201) check; no other AMD "
             "card is listed", "upstream", isas=("gfx1201",), model_note=_TENSORFOLD_NOTE),
        Pair("omarchy-mlx", "omarchy-mlx runs on other Vulkan 1.3 GPUs only as a documented development path "
             "(MLX_OMARCHY_ALLOW_NON_APPLE=1); AMD RADV has no recorded hardware run there", "dev",
             model_note=_APPLE_LINUX_NOTE),
        Pair("plasm", "Plasm ships bare-metal kernels for RDNA4 (gfx1201) and Strix Halo (gfx1151) over /dev/kfd",
             "upstream", isas=("gfx1201", "gfx1151"), families=("qwen3", "qwen4")),
        Pair("yasakani", "YASAKANI's source tree carries experimental Wave32 HIP kernels for RDNA3/RDNA4 "
             "(gfx1100/gfx1200/gfx1201/gfx1151) with community reports on R9700 and RX 9070 XT; upstream "
             "marks them compile-verified, not developer-run", "upstream",
             isas=("gfx1100", "gfx1200", "gfx1201", "gfx1151"), families=("qwen4exp", "qwen38"),
             model_note=_YASAKANI_NOTE),
    ),
    "intel-xe": (
        Pair("omarchy-mlx", "omarchy-mlx runs on other Vulkan 1.3 GPUs only as a documented development path "
             "(MLX_OMARCHY_ALLOW_NON_APPLE=1); its recorded Intel run is a UHD 770 runtime test, not inference", "dev",
             model_note=_APPLE_LINUX_NOTE),
    ),
}

# Executables that show an engine is installed even when no server is running. Engines absent here
# (plasm, the PrismML fork, which also installs as llama-server) count only while a server answers.
BINARIES: dict[str, tuple[str, ...]] = {
    "llamacpp": ("llama-server",),
    "omlx": ("omlx",),
    "omarchy-mlx": ("mlx-omarchy", "mlx-omarchy-serve"),
    "mlx-serve": ("mlx-serve",),
    "strata": ("strata", "strata-q4-lite"),
    "vllm": ("vllm",),
    "tqllm": ("tqllm",),
    "tensorfold": ("tensorfold",),
    "yasakani": ("yasakani",),
    "ollama": ("ollama",),
    "lmstudio": ("lms",),
    "sushi": ("sushi",),
}

# Engines with an automated install on one hardware class only (the catalog entry is the class-agnostic manual one).
AUTO_ON: dict[tuple[str, str], tuple[tuple[str, ...], ...]] = {
    ("tensorfold", "apple-silicon"): (("brew", "install", "ashhart/tensorfold/tensorfold"),),
}

# Where a build of llama.cpp leaves llama-server, in the checkout our own build steps name. An install off PATH is
# common (a service unit calls the binary by full path), and an engine found there is installed, not missing.
BUILD_DIRS = ("~/llama.cpp/build/bin", "/opt/llama.cpp/build/bin", "/opt/*/llama.cpp/build/bin")

# Tools an automated install needs first, and how to get them: no install path ends at "command not found".
TOOL_HINTS = {
    "brew": "install Homebrew from https://brew.sh (macOS and Linux)",
    "pipx": "python3 -m pip install --user pipx && python3 -m pipx ensurepath",
    "winget": "install App Installer (winget) from the Microsoft Store, or download from https://github.com/ggml-org/llama.cpp/releases",
}
LLAMACPP_BACKEND = {
    "nvidia-cuda": "-DGGML_CUDA=ON",
    "amd-vulkan": "-DGGML_VULKAN=ON",
    "intel-xe": "-DGGML_VULKAN=ON",
    "apple-silicon-linux": "-DGGML_VULKAN=ON",
    "apple-silicon": "",
}
TRIAL_SENTENCE = (
    "`splice up` benches every engine it finds and routes each request by model ID. "
    "`splice up MODEL.gguf` also trials managed decode against the standalone llama-server "
    "(and mlx_lm.server for MLX directories) and keeps it only when the text is identical and the median is lower."
)

Probe = Callable[[str], "discovery.DiscoveredEngine"]
Which = Callable[[str], str | None]


def _which(name: str) -> str | None:
    return shutil.which(name)  # looked up per call so a test (or a PATH change) is seen


def _launcher(directory: str | Path, names: Sequence[str]) -> str | None:
    suffixes = (".exe", ".cmd", ".bat") if sys.platform == "win32" else ("",)
    for name in names:
        for suffix in suffixes:
            candidate = os.path.join(directory, name + suffix)
            if os.path.isfile(candidate) and (suffix or os.access(candidate, os.X_OK)):
                return candidate
    return None


def _off_path(family: str, build_dirs: Sequence[str]) -> str | None:
    """An executable of `family` in a conventional build directory (llama.cpp only), else None."""
    if family != PORTABLE:
        return None
    for pattern in build_dirs:
        for directory in sorted(glob.glob(os.path.expanduser(pattern))):
            if found := _launcher(directory, BINARIES[family]):
                return found
    return None


def _locate(family: str, which: Which, build_dirs: Sequence[str]) -> tuple[str | None, bool]:
    """(path of the engine's binary, whether PATH finds it); (None, False) when no binary is known."""
    for name in BINARIES.get(family, ()):
        if found := which(name):
            return found, True
    return _off_path(family, build_dirs), False


def _sandrunes_install(which: Which, env: Mapping[str, str]) -> bool:
    if which("sandrunes"):
        return True
    configured = env.get("SANDRUNES_ROOT")
    roots = [Path(configured).expanduser()] if configured else [Path.home() / "src" / name
                                                              for name in ("SandRunes", "sandrunes")]
    dirs = [root / sub for root in roots for sub in ("bin", "build/bin", "lib")]
    if bin_dir := env.get("SANDRUNES_BIN_DIR"):
        dirs.insert(0, Path(bin_dir).expanduser())
    return any((directory / "libllama-server-impl.so").is_file()
               or _launcher(directory, ("sandrunes", "llama-server"))
               for directory in dirs)


def detect_installed(which: Which = _which, env: Mapping[str, str] | None = None,
                     build_dirs: Sequence[str] | None = None) -> tuple[str, ...]:
    """Families whose binary exists regardless of any running server — the
    'installed, maybe not serving' half of detect_engines. Cheap: no ports
    are probed, so callers that already know the ports are silent use this."""
    env = os.environ if env is None else env
    build_dirs = BUILD_DIRS if build_dirs is None else build_dirs
    installed = tuple(
        family for family, names in BINARIES.items()
        if any(which(n) for n in names) or _off_path(family, build_dirs)
        or (family == PORTABLE and env.get("LS_LLAMA_SERVER_BIN"))
    )
    return (*installed, "sandrune") if _sandrunes_install(which, env) else installed


def detect_engines(which: Which = _which, probe: Probe | None = None,
                   env: Mapping[str, str] | None = None, build_dirs: Sequence[str] | None = None) -> dict[str, str]:
    """family -> "running" | "installed". Running wins: a server that answers is the strongest evidence."""
    found: dict[str, str] = {family: "installed" for family in detect_installed(which, env, build_dirs)}
    probe = probe or (lambda url: discovery.probe_endpoint(
        url, clock=time.perf_counter, now=lambda: datetime.now(UTC)))
    for engine in discovery.probe_all(discovery.default_endpoint_urls(), probe):
        if engine.healthy and (engine.family in recommend.ENGINE_CATALOG or engine.family == "sandrune"):
            found[engine.family] = "running"
    return found


def _rows(hw: recommend.HwClass, family: str, fmt: str) -> tuple[list[Pair], list[Pair]]:
    """(rows that apply to this model, rows that apply only to another model or format)."""

    def applies(row: Pair) -> bool:
        if row.formats:
            if fmt not in row.formats:
                return False
        elif fmt == "ptq1-ternary":
            return False
        if family in recommend.OWN_ROWS_ONLY:
            return family in row.families
        # an unnamed model only matches rows that serve any family
        return "*" in row.families or (family != "*" and family in row.families)

    # a row for another GPU instruction set is not an alternative at all; only model/format mismatches are listed
    rows = [r for r in PAIRS.get(hw.cls, ()) if recommend.runs_on_isa(hw.isa, r.isas)]
    return [r for r in rows if applies(r)], [r for r in rows if not applies(r)]


def _steps(family: str, hw: recommend.HwClass, which: Which, *, system: str | None = None) -> dict[str, Any]:
    """How to get one engine. Always a runnable command or numbered steps, never a bare 'not found'."""
    info = recommend.ENGINE_CATALOG[family]
    spec = recommend.resolve_install_spec(info.install, system) if info.install else None
    commands = [list(c) for c in spec.commands] if spec else []
    steps = list(spec.manual_steps) if spec else []
    kind = spec.kind if spec else "manual"
    if (family, hw.cls) in AUTO_ON:
        kind, commands = "brew", [list(c) for c in AUTO_ON[(family, hw.cls)]]
    if family == PORTABLE and kind == "brew" and not which("brew"):
        flag = LLAMACPP_BACKEND.get(hw.cls, "")
        kind, commands = "manual", []
        steps = ["git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp",
                 f"cmake -B build {flag}".rstrip() + " && cmake --build build -j --target llama-server",
                 "put build/bin/llama-server on your PATH (or set LS_LLAMA_SERVER_BIN)"]
    elif kind != "manual" and commands and not which(commands[0][0]):
        tool = commands[0][0]
        run_all = " && ".join(" ".join(c) for c in commands)
        steps = [f"first, {TOOL_HINTS.get(tool, f'install {tool}')}", "then run: " + run_all +
                 "  (or re-run `splice init --install`)"]
        kind, commands = "manual", []
    return {"kind": kind, "commands": commands, "steps": steps,
            "launch": (spec.launch if spec else ""), "upstream": info.upstream}


def build_plan(host: HostInventory, found: Mapping[str, str], *, model: str = "",
               which: Which = _which, partner: str = "",
               build_dirs: Sequence[str] | None = None,
               draft_rows: Sequence[Mapping[str, Any]] = ()) -> dict[str, Any]:
    hw = recommend.classify_host(host)
    family = recommend.classify_model(model) if model else "*"
    wf = recommend.detect_weight_format(model) if model else None
    fmt = wf.fmt if wf else "unknown"
    fits, others = _rows(hw, family, fmt)
    if partner:
        # the user's choice wins over the ranking, but only among engines the table lists for this hardware
        row = next((r for r in PAIRS.get(hw.cls, ())
                    if r.partner == partner and recommend.runs_on_isa(hw.isa, r.isas)), None)
        if row is None:
            listed = sorted({r.partner for r in PAIRS.get(hw.cls, ())})
            have = f"the table has: {', '.join(listed)}" if listed else "no second engine is listed for it yet"
            raise ValueError(f"{partner!r} is not listed for {hw.cls}; {have}")
        fits = [row] + [r for r in fits if r is not row]
        others = [r for r in others if r is not row]
    pair = fits[0] if fits else None
    managed = (pair.managed if pair else ("prism" if fmt == "ptq1-ternary" else PORTABLE))
    chosen = [managed] + ([pair.partner] if pair else [])
    build_dirs = BUILD_DIRS if build_dirs is None else build_dirs
    engines = []
    for fam in chosen:
        status = found.get(fam, "missing")
        path, on_path = _locate(fam, which, build_dirs) if status != "missing" else (None, False)
        engines.append({"family": fam, "title": recommend.ENGINE_CATALOG[fam].title, "status": status,
                        "path": path, "on_path": on_path,
                        "get": None if status != "missing" else _steps(fam, hw, which, system=host.os)})
    ready = bool(pair) and all(e["status"] != "missing" for e in engines)
    measured = [m for m in (pair.measured if pair else ()) if m.engine in chosen or m.managed]
    partner_speed = any(m.engine == (pair.partner if pair else "") and m.managed and m.ratio for m in measured)
    return {
        "hardware": {"class": hw.cls, "chip": hw.chip, "isa": hw.isa, "note": hw.accel_note},
        "model": {"given": model or None, "family": family, "weight_format": fmt},
        "pair": {"managed": managed, "partner": pair.partner, "why": pair.why, "basis": pair.basis,
                 "model_note": pair.model_note} if pair else None,
        "no_pair": None if pair else _no_pair_reason(hw, fmt, family, bool(PAIRS.get(hw.cls))),
        "engines": engines,
        "measured": [{"engine": m.engine, "host": m.host, "what": m.what, "ratio": m.ratio,
                      "own_speculation": not m.managed, "receipt": m.receipt} for m in measured],
        "partner_speed_under_neuralsplice": "measured" if partner_speed else "not measured",
        "alternatives": [{"partner": r.partner, "families": list(r.families), "formats": list(r.formats),
                          "basis": r.basis, "fits_this_model": r in fits} for r in fits[1:] + others],
        "drafters": [dict(row) for row in draft_rows],
        "ready": ready,
        "trial": TRIAL_SENTENCE,
    }


def _no_pair_reason(hw: recommend.HwClass, fmt: str, family: str, has_rows: bool) -> str:
    if family in recommend.OWN_ROWS_ONLY:
        return ("this model is served whole by one engine across several server GPUs; "
                f"see `splice engines recommend --model-family {family}`")
    if fmt == "ptq1-ternary":
        return "this weight format is decoded only by the PrismML llama.cpp fork on this hardware"
    if has_rows:
        return "no second engine in the table runs this model on this hardware"
    return f"no second engine has been verified on {hw.cls}; llama.cpp alone is the verified path"


def render(plan: Mapping[str, Any]) -> str:
    hw, out = plan["hardware"], []
    chip = hw["chip"] + (f", {hw['note']}" if hw["note"] else "")
    out += ["NeuralSplice first run", f"  Hardware  {chip}  [{hw['class']}]"]
    mod = plan["model"]
    fmt = "" if mod["weight_format"] == "unknown" else f", {mod['weight_format']} weights"
    out.append("  Model     " + (f"{mod['given']} ({mod['family']} family{fmt})" if mod["given"]
                                 else "not given; pass --model PATH_OR_ID to pick the pair that can serve it"))
    out.append("  Engines   " + ", ".join(
        f"{e['title']}: {e['status']}" + (f" (not on PATH: {e['path']})" if e["path"] and not e["on_path"] else "")
        for e in plan["engines"]))
    pair = plan["pair"]
    if pair:
        out += [f"  Pair      {plan['engines'][0]['title']} + {plan['engines'][1]['title']}  [{pair['basis']}]",
                f"  Why       {pair['why']}"]
        if pair["model_note"]:
            out.append(f"  Models    {pair['model_note']}")
    else:
        out.append(f"  Pair      none: {plan['no_pair']}")
    for i, row in enumerate(plan["drafters"]):
        label = "  Drafters  " if i == 0 else "            "
        where = row["gguf"] or row["state"]
        provenance = row["source"] + (f", {row['lineage']}" if row["lineage"] else "")
        out.append(f"{label}{row['spec']}  {row['repo']}  {where}  [{provenance}]")
    if any(row["state"] == drafters.PENDING_PROBE for row in plan["drafters"]):
        out.append("            a candidate is used only after the door's token parity and speed probes pass")
    out.append("")
    out.append("What is measured (pinned receipts in this repository):")
    if plan["measured"]:
        for m in plan["measured"]:
            speed = f"{m['ratio']:g}x plain" if m["ratio"] else "no speed claim"
            own = " (the engine's own speculation, no NeuralSplice worker)" if m["own_speculation"] else ""
            title = recommend.ENGINE_CATALOG[m["engine"]].title
            out.append(f"  {title}, {m['host']}, {m['what']}: {speed}{own}")
    else:
        out.append("  nothing for this hardware class")
    if pair:
        out.append(f"  {plan['engines'][1]['title']} under NeuralSplice managed decode: "
                   f"{plan['partner_speed_under_neuralsplice']}. "
                   "No pair is claimed faster than a single engine until `splice up` measures it here.")
    out += ["", plan["trial"], ""]
    todo = [e for e in plan["engines"] if e["get"]]
    if todo:
        out.append("To finish the pair:" if pair else "To get started:")
        for e in todo:
            got = e["get"]
            out.append(f"  {e['title']}  ({got['upstream']})")
            if got["commands"]:
                out.append("    run: " + " && ".join(" ".join(c) for c in got["commands"])
                           + "      or let `splice init --install` run it after asking")
            for i, step in enumerate(got["steps"], 1):
                out.append(f"    {i}. {step}")
        auto = any(e["get"]["commands"] for e in todo)
        out.append("  " + ("`splice init --install` runs the automated commands above after asking. " if auto else "")
                   + "When the steps are done, run `splice init` again to check the pair.")
    elif plan["ready"]:
        out.append("Both engines are present. Start each with your model, then run `splice up`:")
        for e in plan["engines"]:
            launch = recommend.ENGINE_CATALOG[e["family"]].install
            if launch and launch.launch and e["status"] == "installed":
                command = launch.launch
                if e["path"] and not e["on_path"]:  # off PATH: name the binary where it is
                    command = command.replace(os.path.basename(e["path"]), e["path"], 1)
                out.append(f"    {command}")
        out.append("    splice up MODEL.gguf     # managed decode, then check: splice doctor")
    for alt in plan["alternatives"]:
        scope = "/".join(alt["formats"] or alt["families"]).replace("*", "any model")
        label = "Also fits" if alt["fits_this_model"] else "For another model"
        out.append(f"  {label}: {alt['partner']} ({scope}) [{alt['basis']}]")
    return "\n".join(out)


def run(args: Any, *, host: HostInventory | None = None, found: Mapping[str, str] | None = None,
        which: Which = _which, out=None, err=None,
        runner: Callable[[Sequence[str], float], None] | None = None) -> int:
    """`splice init`. Exit 0 when both engines are present, 1 when the pair is incomplete."""
    out, err = out or sys.stdout, err or sys.stderr  # looked up per call, so redirected streams are honoured
    host = host or probe_host()
    found = dict(detect_engines(which) if found is None else found)
    drafts = []
    if args.model and not getattr(args, "no_auto_draft", False):
        drafts = drafters.discover(args.model, hf_repo=getattr(args, "hf_repo", ""))
    try:
        plan = build_plan(host, found, model=args.model, which=which, partner=args.partner,
                          draft_rows=drafts)
    except ValueError as error:
        print(f"splice init: {error}", file=err)
        return 2
    if args.install:
        for engine in plan["engines"]:
            got = engine["get"]
            if not got or not got["commands"]:
                continue
            try:
                _, rc = recommend.run_install(engine["family"], auto=args.yes, dry_run=False,
                                              run=runner, err=err, system=host.os)
            except RuntimeError as error:
                # A custom runner can still raise; one engine's failed
                # install must not abort the whole init.
                print(f"splice init: install of {engine['title']} failed — {error}", file=err)
                continue
            if rc == 0:
                found[engine["family"]] = "installed"
        plan = build_plan(host, found, model=args.model, which=which, partner=args.partner,
                          draft_rows=drafts)
    print(json.dumps(plan, indent=2) if args.json else render(plan), file=out)
    return 0 if plan["ready"] else 1
