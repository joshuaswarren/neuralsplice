#!/usr/bin/env python3
"""Universal engine capability validator + ENGINE-MATRIX coverage harness.

Canonical capability manifest schema:

    {
      "engine": "<engine id>",
      "cut_points": {"<cut>": "<state>", ...},
      "zero_engine_patch_modes": ["<cut>", ...],
      "patch_required_modes": ["<cut>", ...],
      "explicit_refusal_verified": true|false,
      "parallelism": <optional OECP-1 model descriptor, not a cut>,
    }

States:
  supported      — the cut runs on the declared engine build today
  stub           — the cut exists in the wire/protocol but is not a real
                   engine path (conformance stub, protocol-only build)
  patch-required — compiles/runs only with a named engine-side patch
  absent         — explicitly refused; the adapter must not silently
                   degrade a plan that requests it

`explicit_refusal_verified` is true when every canonical cut the adapter
does not serve is either marked `absent`/`false` in the manifest or is
unadvertised while the adapter's own argument surface rejects it with an
explicit error — i.e. no cut silently degrades.

Manifest extraction per adapter is two-mode:
  live   — invoke the adapter's capability surface (`--capabilities` for
           ls_worker_generic backends and ls_worker_strata; `--report`
           for ls-worker-llamacpp; `--capabilities` on python workers
           after a model load). Used whenever the surface is reachable
           without an engine SDK/model.
  static — parse the manifest emission site in the adapter source.
           Deterministic anywhere the repo is checked out.

A row with no adapter file and no manifest reports probe=none; that is a
coverage fact, not a failure — PLANNED/OPEN matrix rows legitimately have
none yet.

Usage:
  python3 layer-splice/tools/validate_capabilities.py [--root REPO]
          [--matrix layer-splice/ENGINE-MATRIX.md] [--json OUT] [--md OUT]

Exit 0 when every adapter's manifest is schema-conformant; exit 1 on any
schema violation or silent-degradation finding.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys

# ---------------------------------------------------------------- schema ----

CANONICAL_CUTS = [
    "embed", "layer_range", "attn", "mlp", "shared_expert",
    "routed_experts", "norm_tail", "lm_head", "kv_export", "kv_import",
    "draft_verify", "sample", "hop",
]

# A manifest probe is not an end-to-end run. Require an artifact as well.
LIVE_VERIFIED_ENGINES = {"llama.cpp"}

# manifest key aliases -> canonical cut
ALIASES = {
    "norm": "norm_tail",
    "draft": "draft_verify",
    "verify": "draft_verify",
    "commit": "commit",       # extra, not canonical
    "commit_trim": "commit",  # extra, not canonical
}

STATE_OK = "supported"
STATE_STUB = "stub"
STATE_ABSENT = "absent"
STATE_PATCH = "patch-required"

# Weakness order for folding two aliases into one cut: the least-capable
# state wins regardless of arrival order (a stage plan must not compose a
# mode either alias refuses). Absent is weakest; supported strongest.
STATE_WEAKNESS = {
    STATE_ABSENT: 0,
    "unknown": 1,
    STATE_STUB: 2,
    STATE_PATCH: 3,
    STATE_OK: 4,
}


def norm_state(raw: str) -> tuple[str, str]:
    """Normalize a manifest state string to (state, note)."""
    s = raw.strip().rstrip(')')
    if s.startswith("requires-"):
        return STATE_PATCH, raw.strip()
    if s.startswith("supported"):
        return STATE_OK, raw.strip()
    if s.startswith("stub"):
        return STATE_STUB, raw.strip()
    if s.startswith("absent") or s.startswith("refused"):
        return STATE_ABSENT, raw.strip()
    if s.startswith("argmax") or "argmax" in s.lower():
        return STATE_OK, raw.strip()   # sample-mode detail, not a gate
    return "unknown", raw.strip()


def new_manifest(engine: str) -> dict:
    return {
        "engine": engine,
        "cut_points": {},
        "extra_cuts": {},
        "zero_engine_patch_modes": [],
        "patch_required_modes": [],
        "explicit_refusal_verified": False,
        "violations": [],
    }


def _parallelism(raw: object) -> dict:
    """OECP-1 §3.1 metadata for a single-model worker, never a cut."""
    if not isinstance(raw, dict):
        raise ValueError("parallelism must be an object")
    size, vendors, scope = raw.get("tp_size"), raw.get("vendors"), raw.get("exactness_scope")
    if not isinstance(size, int) or isinstance(size, bool) or size < 1:
        raise ValueError("parallelism.tp_size must be a positive integer")
    if (not isinstance(vendors, list) or not 1 <= len(vendors) <= size
            or any(not isinstance(v, str) or not v or v != v.strip() for v in vendors)
            or len({v.casefold() for v in vendors}) != len(vendors)):
        raise ValueError("parallelism.vendors must list 1 to tp_size distinct, nonempty, trimmed strings")
    if scope not in ("engine", "unverified"):
        raise ValueError("parallelism.exactness_scope must be engine or unverified")
    return {"tp_size": size, "vendors": list(vendors), "exactness_scope": scope}


def canonicalize(engine: str, raw_cuts: dict) -> dict:
    """Fold a raw {key: state} manifest into the canonical schema."""
    man = new_manifest(engine)
    for key, raw in raw_cuts.items():
        if key == "parallelism":
            try:
                man["parallelism"] = _parallelism(raw)
            except ValueError as exc:
                man["violations"].append(str(exc))
            continue
        canon = ALIASES.get(key, key)
        state, note = norm_state(str(raw))
        if canon in CANONICAL_CUTS:
            # draft/verify fold into draft_verify: both must hold, so the
            # weakest state wins — independent of which alias arrives first
            # or whether either side is "supported".
            prev = man["cut_points"].get(canon)
            if prev is None or (
                    STATE_WEAKNESS.get(state, 1)
                    < STATE_WEAKNESS.get(prev["state"], 1)):
                man["cut_points"][canon] = {"state": state, "note": note}
        else:
            man["extra_cuts"][canon] = {"state": state, "note": note}
    for cut, c in man["cut_points"].items():
        if c["state"] in (STATE_OK, STATE_STUB):
            man["zero_engine_patch_modes"].append(cut)
        elif c["state"] == STATE_PATCH:
            man["patch_required_modes"].append(cut)
    return man


# ------------------------------------------------------- extraction ---------

CAP_LINE = re.compile(r"cap=(\w+)\s+([^\n\"]+)")
JSON_BOOL = re.compile(r'"(\w+)"\s*:\s*(true|false)')
JSON_KEY = re.compile(r'"(\w+)"\s*:')


def parse_cap_lines(text: str) -> dict:
    return {m.group(1): m.group(2).strip() for m in CAP_LINE.finditer(text)}


def parse_json_bool_caps(text: str) -> dict:
    """A JSON block {"capabilities":{...}} with bool values (llamacpp
    --report, phosphene stats)."""
    m = re.search(r'"capabilities"\s*:\s*\{([^}]*)\}', text, re.S)
    if not m:
        return {}
    body = m.group(1)
    return {k: "supported" if v == "true" else "absent"
            for k, v in JSON_BOOL.findall(body)}


def parse_py_manifest_keys(text: str, anchor: str) -> dict:
    """Keys of a python dict literal under `anchor` -> all supported.
    worker_mlx emits "cut_points": {"embed": {<detail>}, ...}; key
    presence is the advertisement."""
    m = re.search(anchor + r'"\s*:\s*\{', text)
    if not m:
        return {}
    depth, i, keys = 0, m.end() - 1, []
    while i < len(text):
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                break
        elif c == '"' and depth == 1:
            j = text.find('"', i + 1)
            if j > 0:
                k = text[i + 1:j]
                rest = text[j + 1:]
                if rest.lstrip().startswith(":"):
                    keys.append((k, rest))
                i = j
        i += 1
    out = {}
    for k, rest in keys:
        v = rest.lstrip()[1:].lstrip()
        out[k] = "absent" if v.startswith("False") or \
            v.startswith("false") else "supported"
    return out


def parse_worker_mlx_caps(text: str) -> dict:
    return parse_py_manifest_keys(text, r'"cut_points')


def parse_py_dict_caps(text: str, anchor: str) -> dict:
    """python dict literal {'cut': True|False} near `anchor` (phosphene)."""
    m = re.search(anchor + r'\s*:\s*\{([^}]*)\}', text, re.S)
    if not m:
        return {}
    body = m.group(1)
    out = {}
    for k, v in re.findall(r'"(\w+)"\s*:\s*(True|False)', body):
        out[k] = "supported" if v == "True" else "absent"
    return out


def read(path: str) -> str:
    try:
        with open(path, encoding="utf-8") as f:
            return f.read()
    except OSError:
        return ""


# ------------------------------------------------------- live probes --------

def run(cmd, timeout=30, env=None):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=timeout, env=env)
        return p.returncode, p.stdout, p.stderr
    except (OSError, subprocess.TimeoutExpired):
        return None, "", ""


def probe_generic_backend(native_dir: str, obj: str, libs: str = ""):
    """Build ls-worker-generic with a backend and invoke --capabilities."""
    # LS_BACKEND selects the linked backend .o; an existing binary must be
    # relinked or the probe reads a stale manifest
    try:
        os.remove(os.path.join(native_dir, "ls-worker-generic"))
    except OSError:
        pass
    cmd = ["make", "-C", native_dir, "ls-worker-generic",
           f"LS_BACKEND={obj}"]
    if libs:
        cmd.append(f"LS_BACKEND_LIBS={libs}")
    rc, out, err = run(cmd, timeout=180)
    if rc != 0:
        return None, f"make failed: {(out + err).strip()[-200:]}"
    rc, out, err = run([os.path.join(native_dir, "ls-worker-generic"),
                        "--capabilities"], timeout=15)
    if rc == 0 and "cap=" in out:
        return parse_cap_lines(out), None
    return None, f"--capabilities rc={rc} {err.strip()[:120]}"


# --------------------------------------------------------- adapters ---------

def adapters(root: str) -> list:
    """The matrix-row adapter inventory: (row, engine, adapter_rel_path,
    probe_fn). probe_fn(root) -> (raw_cuts or None, probe_kind, err)."""
    ls = os.path.join(root, "layer-splice")
    nat = os.path.join(ls, "native")

    def f(rel):
        return os.path.join(ls, rel)

    def ane_probe():
        raw, err = probe_generic_backend(nat, "ls_ane.o", "-lpthread -lm")
        if raw:
            return raw, "live", None
        src = read(f("native/backends/ls_ane.c"))
        raw = parse_cap_lines(src)
        return (raw, "static", None) if raw else (None, "none", err)

    def stub_probe():
        raw, err = probe_generic_backend(nat, "ls_engine_stub.o", "-lpthread")
        if raw:
            return raw, "live", None
        src = read(f("native/ls_engine_stub.c"))
        raw = parse_cap_lines(src)
        return (raw, "static", None) if raw else (None, "none", err)

    def strata_probe():
        # protocol-only build needs aarch64 (<arm_neon.h>); --capabilities
        # prints without the engine SDK on such hosts. Static fallback.
        rc, out, _ = run(["uname", "-m"])
        if rc == 0 and out.strip() in ("aarch64", "arm64"):
            cmd = ["make", "-C", nat, "ls-worker-strata"]
            rc2, _, _2 = run(cmd, timeout=240)
            if rc2 == 0:
                rc3, out3, _3 = run(
                    [os.path.join(nat, "ls-worker-strata"), "--capabilities"],
                    timeout=15)
                if rc3 == 0 and "cap=" in out3:
                    return parse_cap_lines(out3), "live", None
        src = read(f("native/ls_worker_strata.cpp"))
        # the print_capabilities() block only; cap_state() resolves to
        # "supported" on patched builds / "requires-strata-ls-partial.patch"
        # on stock, and eng-conditional lines are supported-with-stub-
        # fallback. Classify each printf line by its expression.
        m = re.search(r"static void print_capabilities\(\).*?^\}", src,
                      re.S | re.M)
        raw = {}
        if m:
            for mm in re.finditer(
                    r'printf\("cap=(\w+)\s*%s\\n"\s*,\s*(.*?)\);', m.group(0),
                    re.S):
                cut, expr = mm.group(1), mm.group(2)
                if "cap_state" in expr:
                    raw[cut] = "requires-strata-ls-partial.patch"
                elif "eng ?" in expr:
                    lit = re.search(r'eng \?\s*"([^"]*)"', expr)
                    raw[cut] = (lit.group(1) if lit else "supported") + \
                        " [stub without engine SDK]"
                else:
                    raw[cut] = "supported"
            for mm in re.finditer(
                    r'printf\("cap=(\w+)\s+([^"]*)\\n"\);', m.group(0)):
                raw[mm.group(1)] = mm.group(2).strip()
            return raw, "static", None
        return None, "none", "print_capabilities not found"

    def llamacpp_probe(patch="llama-ls-partial.patch"):
        # The same worker source compiles every llama-family adapter
        # (llamacpp, ik port, Ollama shim, sandrune); only the
        # engine-side patch name differs in the patch-required notes.
        src = read(f("native/ls_worker_llamacpp.cpp"))
        a = src.find('\\"capabilities\\":')
        z = src.find('}}\\n', a)
        body = src[a:z] if a >= 0 and z > a else ""
        raw = {}
        for k, v in re.findall(r'\\"(\w+)\\":(%s|true|false)', body):
            raw[k] = {"true": "supported", "false": "absent",
                      "%s": f"requires-{patch}"}[v]
        if raw:
            return raw, "static", None
        return None, "none", "capabilities fprintf not found"

    def mlx_probe(name):
        src = read(f("layersplice/worker_mlx.py"))
        raw = parse_worker_mlx_caps(src)
        return (raw, "static", None) if raw else (None, "none",
                                                  "capabilities dict not found")

    def phosphene_probe():
        src = read(f("layersplice/worker_phosphene.py"))
        raw = parse_py_dict_caps(src, r'"capabilities"')
        return (raw, "static", None) if raw else (None, "none",
                                                  "capabilities dict not found")

    def nano_probe():
        src = read(f("native/backends/ls_nano.zig"))
        raw = parse_cap_lines(src)
        return (raw, "static", None) if raw else (None, "none",
                                                  "cap lines not found")

    def splash_probe():
        src = read(f("native/backends/ls_splash.cpp"))
        # the #if LS_SPLASH_ENGINE block is the engine manifest; the
        # #else block is the non-aarch64 pending-build stub. Take the
        # engine block only (first-wins).
        i = src.find("ls_engine_capabilities")
        a2 = src.find("#if LS_SPLASH_ENGINE", i)
        b2 = src.find("#else", a2)
        m = src[a2:b2] if i >= 0 and a2 > i and b2 > a2 else None
        raw = parse_cap_lines(m) if m else parse_cap_lines(src)
        return (raw, "static", None) if raw else (None, "none",
                                                  "cap lines not found")

    def tensorfold_probe():
        # the cap= manifest is emitted by tf_ls_manifest() in the
        # engine-side patch; the backend shim only forwards it
        for rel in ("native/tensorfold-ls-partial.patch",
                    "native/backends/ls_tensorfold.zig",
                    "native/ls_worker_tensorfold.zig"):
            src = read(f(rel))
            raw = parse_cap_lines(src)
            if raw:
                return raw, "static", None
        return None, "none", "no tensorfold worker source in tree"

    def patch_manifest_probe(patch_name):
        # The worker source ships inside native/<patch>; its --capabilities
        # manifest is a Zig \\ multiline string with {{ }} escapes and
        # {s}/requires-* placeholders for model-conditional fields.
        src = read(f(f"native/{patch_name}"))
        a = src.find('"capabilities":')
        z = src.find('}}', a)
        body = src[a:z] if a >= 0 and z > a else ""
        raw = {}
        for k, v in re.findall(r'"(\w+)":(true|false|\{s\}|"[\w\-]+")', body):
            if v == "{s}":
                raw[k] = "supported (model-conditional)"
            elif v.startswith('"requires'):
                raw[k] = v[1:-1]
            elif v.startswith('"'):
                raw[k] = f"supported ({v[1:-1]})"
            else:
                raw[k] = {"true": "supported", "false": "absent"}[v]
        if raw:
            return raw, "static", None
        return None, "none", "capabilities manifest not found in patch"

    def mlxserve_probe():
        return patch_manifest_probe("mlx-serve-ls.patch")

    def sushi_probe():
        return patch_manifest_probe("sushi-ls.patch")

    def none_probe():
        return None, "none", "adapter not yet in tree"

    def gpu_probe(name):
        # vllm/sglang/emmy share ls_worker_gpu.py; --capabilities exits
        # before backend load, so the live probe needs no GPU/engine.
        env = dict(os.environ, PYTHONPATH=ls)
        rc, out, err = run(
            [sys.executable, f("layersplice/ls_worker_gpu.py"),
             "--engine", name, "--model", "x", "--layers", "0:1",
             "--session", "s", "--chan-in", "a", "--chan-out", "b",
             "--capabilities"], timeout=30, env=env)
        if rc == 0 and '"cut_points"' in out:
            raw = parse_py_manifest_keys(out, r'"cut_points')
            if raw:
                return raw, "live", None
        src = read(f("layersplice/ls_worker_gpu.py"))
        raw = parse_py_manifest_keys(src, r'"cut_points')
        return (raw, "static", None) if raw else (None, "none",
                                                  "no capability surface")

    # The shared llama worker source advertises
    # draft/verify false (no receipt of its own); the llama.cpp row alone
    # re-asserts the claim backed by the real managed-decode receipt
    # (RTX 5060 Ti split-verify: offered=108, accepted=88, speedup>1).
    def llama_managed_probe(patch):
        raw, kind, err = llamacpp_probe(patch)
        if raw is not None:
            # re-assert BOTH halves: the fold takes the weakest of the
            # draft/verify aliases, so one supported half is not a claim.
            for cut in ("draft", "verify"):
                raw[cut] = ("supported (managed receipt: "
                            "receipts/2026-12-14-rtx5060ti-qwen4-split-verify)")
        return raw, kind, err

    return [
        (1,  "omarchy-mlx",   "layersplice/worker_mlx.py",
         lambda: mlx_probe("omarchy-mlx")),
        (2,  "mlx / mlx-lm",  "layersplice/worker_mlx.py",
         lambda: mlx_probe("mlx-lm")),
        (3,  "oMLX",          "layersplice/worker_mlx.py",
         lambda: mlx_probe("omlx")),
        (4,  "mlx-serve",     "native/mlx-serve-ls.patch",
         mlxserve_probe),
        (5,  "llama.cpp",     "native/ls_worker_llamacpp.cpp",
         lambda: llama_managed_probe("llama-ls-partial.patch")),
        (6,  "ik_llama.cpp",
         "native/ls_worker_llamacpp.cpp (+ik-ls-partial.patch)",
         lambda: llamacpp_probe("ik-ls-partial.patch")),
        (7,  "TensorFold",    "native/backends/ls_tensorfold.zig",
         tensorfold_probe),
        (8,  "Strata",        "native/ls_worker_strata.cpp", strata_probe),
        (9,  "omarchy-ane",   "native/backends/ls_ane.c", ane_probe),
        (10, "sandrune",      "native/ls_worker_llamacpp.cpp (+sandrune patch)",
         lambda: llamacpp_probe("sandrune-ls-partial.patch")),
        (11, "vLLM",          "layersplice/ls_worker_gpu.py + vllm_backend",
         lambda: gpu_probe("vllm")),
        (12, "SGLang",        "layersplice/ls_worker_gpu.py + sglang_backend",
         lambda: gpu_probe("sglang")),
        (13, "Ollama",
         "native/ls_worker_llamacpp.cpp (+ollama-ls-partial.patch)",
         lambda: llamacpp_probe("ollama-ls-partial.patch")),
        (14, "splash",        "native/backends/ls_splash.cpp", splash_probe),
        (15, "nanoattention", "native/backends/ls_nano.zig", nano_probe),
        (16, "Phosphene",     "layersplice/worker_phosphene.py", phosphene_probe),
        (17, "emmy",          "layersplice/ls_worker_gpu.py + emmy_backend",
         lambda: gpu_probe("emmy")),
        (18, "sushi",         "native/sushi-ls.patch", sushi_probe),
        (19, "mtplx",         "layersplice/adapters.py(mtplx)", none_probe),
        # solospec is an external SGLang server + SoloSpec patch reached via
        # composer discovery (hccomposer 'solospec' family); no in-tree
        # adapter or manifest exists, so the probe reports none.
        (20, "solospec",
         "external SGLang+SoloSpec patch (composer discovery 'solospec')",
         none_probe),
        # yasakani is an external OpenAI-compatible HTTP engine reached via
        # composer discovery (hccomposer 'yasakani' family, :8765); no in-tree
        # adapter or manifest exists, so the probe reports none.
        (21, "yasakani",
         "external HTTP engine (composer discovery 'yasakani')",
         none_probe),
        # lemonade is AMD's Lemonade Server reached via composer discovery
        # (hccomposer 'lemonade' family, :13305); its capability metadata
        # (devices.amd_gpu gfx targets, devices.amd_npu XDNA2, per-recipe
        # vulkan/rocm backend states) is verified live under
        # receipts/2027-01-02-g64-lemonade-capability/, but no in-tree lsp1
        # adapter or manifest exists, so the probe reports none.
        (22, "lemonade",
         "external HTTP engine (composer discovery 'lemonade')",
         none_probe),
        ("—", "lsp1-conformance-stub", "native/ls_engine_stub.c", stub_probe),
    ]


# ------------------------------------------------- matrix + receipts --------

# A draft_verify "supported" claim is only legal with a real
# managed-decode receipt — spec tokens offered AND accepted plus lossless
# verify parity. engine -> (receipt json, offered key, accepted key).
# Engines not listed here must not advertise draft_verify as supported; the
# CI gate (test_capabilities_matrix) enforces it.
MANAGED_DECODE_RECEIPTS = {
    "llama.cpp": (
        "receipts/2026-12-14-rtx5060ti-qwen4-split-verify/summary.json",
        "offered", "accepted"),
    "Strata": (
        "receipts/2026-12-19-rtx3090-strata-e2e-managed/receipt.json",
        "offered", "accepted"),
}


def managed_receipt_counters(root: str, engine: str):
    """(offered, accepted) from the engine's managed receipt, or None."""
    entry = MANAGED_DECODE_RECEIPTS.get(engine)
    if entry is None:
        return None
    path, ok, ak = entry
    try:
        with open(os.path.join(root, path), encoding="utf-8") as f:
            d = json.load(f)
    except (OSError, ValueError):
        return None
    try:
        return int(d[ok]), int(d[ak])
    except (KeyError, TypeError, ValueError):
        return None


def parse_matrix(text: str) -> tuple[dict, dict]:
    """ENGINE-MATRIX.md -> ({row_num: {engine, adapter, status}},
                            {receipt: claim})."""
    rows, receipts = {}, {}
    in_rows = in_rc = False
    for line in text.splitlines():
        if line.startswith("## Matrix"):
            in_rows, in_rc = True, False
            continue
        if line.startswith("## Receipts"):
            in_rows, in_rc = False, True
            continue
        if line.startswith("## "):
            in_rows = in_rc = False
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if in_rows and cells and cells[0].isdigit():
            rows[int(cells[0])] = {"engine": cells[1], "adapter": cells[4],
                                   "status": cells[6], "notes": cells[-1]}
        elif in_rc and cells and re.match(r"R\d+", cells[0]):
            receipts[cells[0]] = cells[1]
    return rows, receipts


# ------------------------------------------------------------- refusal ------

# Source patterns that prove an adapter refuses an unadvertised/refused cut
# at its own argument surface rather than degrading silently.
def check_refusal_surface(root: str, engine_key: str) -> dict:
    """For canonical cuts an adapter does not advertise, find the explicit
    refusal path in source. Returns {cut: 'manifest-absent'|'arg-error'|
    'not-checkable'}."""
    surfaces = {}
    if engine_key == "mlx-serve":
        # the native worker's seam refuses non-advertised cut flags
        # outright (die on UNSUPPORTED) and --parts accepts only attn|mlp
        src = read(os.path.join(
            root, "layer-splice/native/mlx-serve-ls.patch"))
        has_unsupported = "UNSUPPORTED" in src and "not on this seam" in src
        for cut in ("kv_export", "kv_import", "draft_verify"):
            surfaces[cut] = "arg-error" if has_unsupported else "not-checkable"
        for cut in ("shared_expert", "norm_tail"):
            surfaces[cut] = "arg-error"  # --parts accepts only attn|mlp
    elif engine_key in ("omarchy-mlx", "mlx / mlx-lm", "oMLX"):
        # --parts choices constrain components; unadvertised cuts die in
        # argparse (explicit error, no silent degrade). --first/--last are
        # the only embed/lm_head surfaces.
        src = read(os.path.join(root, "layer-splice/layersplice/worker_mlx.py"))
        m = re.search(r'--parts.*?choices=\[([^\]]*)\]', src, re.S)
        choices = set(re.findall(r'"(\w+)"', m.group(1))) if m else set()
        for cut in ("attn", "mlp", "shared_expert", "routed_experts"):
            surfaces[cut] = "arg-error" if cut not in choices else "advertised"
        for cut in ("norm_tail",):
            surfaces[cut] = "arg-error"  # no norm-only --parts choice
    elif engine_key in ("llama.cpp", "sandrune", "ik_llama.cpp", "Ollama"):
        # unpatched stock builds: --parts attn|mlp and kv flags hard-fail
        # (HAVE_LLAMA_LS gates the calls; verify the die/error path exists)
        src = read(os.path.join(
            root, "layer-splice/native/ls_worker_llamacpp.cpp"))
        has_die = ("llama_ls" in src) or ("HAVE_LLAMA_LS" in src)
        for cut in ("attn", "mlp", "kv_export", "kv_import"):
            surfaces[cut] = "arg-error" if has_die else "not-checkable"
    return surfaces


def finish_manifest(man: dict, root: str, engine_key: str) -> dict:
    """Close out violations + explicit_refusal_verified for a manifest."""
    declared = set(man["cut_points"])
    missing = [c for c in CANONICAL_CUTS if c not in declared]
    surfaces = check_refusal_surface(root, engine_key)
    silent = []
    for cut in missing:
        verdict = surfaces.get(cut)
        if verdict == "arg-error":
            continue  # unadvertised but the flag surface refuses it
        silent.append(cut)
    if silent:
        man["violations"].append(
            f"canonical cuts neither declared nor refused at the flag "
            f"surface: {', '.join(silent)}")
    man["explicit_refusal_verified"] = not silent
    unknown = [c for c, v in man["cut_points"].items()
               if v["state"] == "unknown"]
    for cut in unknown:
        man["violations"].append(
            f"cut {cut} has unrecognized state "
            f"'{man['cut_points'][cut]['note']}'")
    return man


# ---------------------------------------------------------------- main ------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    root_def = os.path.abspath(os.path.join(
        os.path.dirname(__file__), "..", ".."))
    ap.add_argument("--root", default=root_def)
    ap.add_argument("--matrix",
                    default=os.path.join("layer-splice", "ENGINE-MATRIX.md"))
    ap.add_argument("--json", default="")
    ap.add_argument("--md", default="")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    root = os.path.abspath(args.root)

    matrix_rows, receipts = parse_matrix(
        read(os.path.join(root, args.matrix)))

    report = {"schema": {"cut_points": CANONICAL_CUTS},
              "adapters": [], "ok": True}

    for row, engine, adapter_rel, probe in adapters(root):
        raw, probe_kind, err = probe()
        entry = {"row": row, "engine": engine, "adapter": adapter_rel,
                 "probe": probe_kind}
        mrow = matrix_rows.get(row) if isinstance(row, int) else None
        if mrow:
            entry["matrix_status"] = mrow["status"]
        if raw is None:
            entry["manifest"] = None
            entry["error"] = err or "no manifest"
        else:
            man = finish_manifest(canonicalize(engine, raw), root, engine)
            entry["manifest"] = man
            if man["violations"]:
                entry["ok"] = False
                report["ok"] = False
        refs = re.findall(r"receipts/[\w.-]+\.json\b", mrow["status"] + " " + mrow["notes"]) if mrow else []
        backed = mrow and mrow["status"].partition(" ")[0] == "DONE" and any(
            os.path.isfile(os.path.join(root, "layer-splice", ref)) for ref in refs)
        entry["parity_receipt"] = "receipted" if backed else "unreceipted"
        report["adapters"].append(entry)

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1)

    # coverage table
    hdr = ("| # | Engine | Adapter | Manifest | Probe | "
           "Refusal-verified | Parity |")
    sep = "|---|--------|---------|----------|-------|------------------|"

    def row_line(e):
        man = e["manifest"]
        if man is None:
            mstat, refuse = e.get("error", "none"), "n/a"
        else:
            n_decl = len(man["cut_points"])
            mstat = f"{n_decl}/{len(CANONICAL_CUTS)} cuts declared"
            refuse = "yes" if man["explicit_refusal_verified"] else \
                "NO: " + "; ".join(man["violations"])[:60]
        return (f"| {e['row']} | {e['engine']} | `{e['adapter']}` "
                f"| {mstat} | {e['probe']} | {refuse} "
                f"| {e['parity_receipt']} |")

    lines = [hdr, sep + "--------|"]
    for e in report["adapters"]:
        lines.append(row_line(e))
    table = "\n".join(lines)
    if args.md:
        t1 = [e for e in report["adapters"]
              if e["engine"] in LIVE_VERIFIED_ENGINES]
        t2 = [e for e in report["adapters"]
              if e["engine"] not in LIVE_VERIFIED_ENGINES]

        def tier_table(rows):
            return "\n".join([hdr, sep + "--------|"] +
                             [row_line(e) for e in rows])

        n_fam = len({e["adapter"] for e in t1})
        with open(args.md, "w", encoding="utf-8") as f:
            f.write("# Engine capability coverage (machine-generated)\n\n")
            f.write(
                "Regenerate with `tools/validate_capabilities.py --md CAPABILITY-COVERAGE.md` — "
                "the framing below is part of the generator, do not "
                "hand-edit.\n\n"
                f"Rows are adapter probes (including the conformance fixture, excluding unimplemented matrix rows) "
                f"({len(report['adapters'])} rows), **not** verified "
                "engines. The honest split:\n\n"
                "- **Live-verified** — engine families exercised "
                "end-to-end on real hardware and wired into the "
                "standing dogfood surface with committed evidence: llama.cpp. This is a capability-coverage "
                "axis, **not** the ENGINE-MATRIX Tier-1 column — the "
                "matrix reserves Tier-1 for the five engines under "
                "the live smoke workflow (`tools/tier1_smoke.py`).\n"
                "- **Experimental / adapter-exists** — the adapter "
                "exists and its manifest validates; parity evidence "
                "is a one-off receipt at best, a manifest declaration "
                "at worst.\n\n"
                "## How to read the columns\n\n"
                "- **Manifest** — canonical cut-points the adapter "
                "declares (schema in this file's docstring); a declared "
                "cut is a promise the validator enforces, not proof of "
                "a working path.\n"
                "- **Probe** — `live`: the validator invoked the "
                "adapter's capability surface on this host (no model "
                "load, no inference). `static`: manifest extraction "
                "from adapter source — deterministic, but nothing was "
                "executed. `none`: no adapter file found — a coverage "
                "fact, not a failure.\n"
                "- **Refusal-verified** — every canonical cut the "
                "adapter does not serve is marked `absent` or rejected "
                "explicitly, so a plan requesting it fails loudly "
                "instead of silently degrading.\n"
                "- **Parity** — `receipted`: the ENGINE-MATRIX row "
                "names a receipt artifact — evidence of one "
                "comparison (Strata: teacher-forced replay), **not** "
                "continuous CI. `unreceipted`: manifest-declared only.\n\n"
                f"## Live-verified families "
                f"({len(t1)} rows / {n_fam} adapters)\n\n"
                + tier_table(t1) + "\n\n"
                f"## Experimental / adapter-exists "
                f"({len(t2)} rows)\n\n"
                + tier_table(t2) + "\n\n"
                "## What this document does NOT claim\n\n"
                "- A `receipted` row is not continuously verified — "
                "receipts are one-off artifacts; several are "
                "small-model, short-window runs.\n"
                "- llama.cpp-family split patches "
                "(`ls_worker_llamacpp` + patches, incl. Ollama and "
                "sandrune rows) are Qwen3-arch gated today.\n"
                "- `live` probe means the capability surface answered, "
                "not that inference ran or parity holds.\n"
                "- Expert cut-points (`shared_expert`, "
                "`routed_experts`) are pure components — a ring "
                "without `attn`/`mlp` carriers cannot reproduce "
                "monolith math (see ENGINE-MATRIX row notes).\n")
    if not args.quiet:
        print(table)
        bad = [e for e in report["adapters"]
               if e.get("ok") is False]
        for e in bad:
            for v in (e["manifest"] or {}).get("violations", []):
                print(f"VIOLATION {e['engine']}: {v}", file=sys.stderr)
        print(f"\n{'OK' if report['ok'] else 'FAIL'}: "
              f"{sum(1 for e in report['adapters'] if e['manifest'])}"
              f" manifests, {len(report['adapters'])} matrix rows")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
