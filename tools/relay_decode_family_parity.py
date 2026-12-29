"""Exact token parity of greedy relay decode for every model family.

Not collected by ``pytest tools`` (this filename is not ``test_*.py``). The
``relay-decode-bench`` job runs it after fetching llama.cpp and one model:

    LLAMA_SERVER=... RELAY_DECODE_FAMILY=gemma3 RELAY_DECODE_MODEL=... \\
        python3 -m pytest -q tools/relay_decode_family_parity.py

llama.cpp b13001 saved no sliding-window cell behind the window, so a restored
Gemma 3 f16 slot landed at new indices and the CPU attention sum rounded
differently. b13791 keeps every cell when the server is started with
``--swa-full``. This file requires that match, including prompts longer than
the 512-token window, and it does not skip a family, a KV type, or a transport.
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import relay_decode_bench as bench  # noqa: E402

LLAMA_CPP = "b13791"
LLAMA_SHA256 = "231c2c3a7c6390f41f88a6de35aaa21fc6e6fc969e66981aeb3eecc79ab25884"
LLAMA_URL = (
    "https://github.com/ggml-org/llama.cpp/releases/download/"
    f"{LLAMA_CPP}/llama-{LLAMA_CPP}-bin-ubuntu-x64.tar.gz"
)
# 8 and 16 records stay inside Gemma 3's 512-token window; 48 records pass it.
# b13001 left that f16 cell out. It is required here, for every family.
RECORDS = "8,16,48"
PROMPTS = 4
MAX_TOKENS = 48
KV_TYPES = ("f16", "q8_0")
TRANSPORTS = ("relay", "shared")
WINDOW = 512

FAMILIES = {
    "qwen3": {
        "repo": "Qwen/Qwen3-0.6B-GGUF/resolve/23749fefcc72300e3a2ad315e1317431b06b590a",
        "model": "Qwen3-0.6B-Q8_0.gguf",
        "sha256": "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031",
        "flags": [],
    },
    "llama": {
        "repo": "bartowski/SmolLM2-135M-Instruct-GGUF/resolve/09816acd5d99df7be770d85ea30822623dab342c",
        "model": "SmolLM2-135M-Instruct-Q8_0.gguf",
        "sha256": "5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83",
        "flags": [],
    },
    "gemma3": {
        "repo": "ggml-org/gemma-3-270m-it-GGUF/resolve/e7647be17ae1108f2f605ed061ca0608b171afff",
        "model": "gemma-3-270m-it-Q8_0.gguf",
        "sha256": "0ef57d2c838458a1952664260dcba38e5bdda37494f3af732f06e4add24068e3",
        "flags": ["--swa-full"],
    },
    "lfm2": {
        "repo": "LiquidAI/LFM2-350M-GGUF/resolve/8fdc9d526b7ed346b19257551b05816c7912ecc2",
        "model": "LFM2-350M-Q8_0.gguf",
        "sha256": "b7bfeab6495a1ae3ae78811c1297df9f301b35261ff9580d42fb30dc4dc9034b",
        "flags": [],
    },
}


def selected() -> list[str]:
    raw = os.environ.get("RELAY_DECODE_FAMILY", "").strip()
    if not raw:
        return list(FAMILIES)
    names = [part.strip() for part in raw.split(",") if part.strip()]
    unknown = [name for name in names if name not in FAMILIES]
    if unknown:
        raise RuntimeError(f"unknown relay-decode family {unknown}; known: {list(FAMILIES)}")
    return names


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fetch(url: str, dest: Path, sha256: str) -> Path:
    if dest.is_file() and _sha256(dest) == sha256:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(dest.suffix + ".partial")
    subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", str(partial), url], check=True)
    if _sha256(partial) != sha256:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"sha256 mismatch downloading {url}")
    partial.replace(dest)
    return dest


def llama_server() -> Path:
    if override := os.environ.get("LLAMA_SERVER"):
        path = Path(override)
        if not path.is_file():
            raise RuntimeError(f"LLAMA_SERVER={path} is not a file")
        return path
    cache = Path(os.environ.get("RELAY_DECODE_CACHE", "/tmp/relay-decode-parity"))
    archive = _fetch(LLAMA_URL, cache / f"llama-{LLAMA_CPP}-bin-ubuntu-x64.tar.gz", LLAMA_SHA256)
    root = cache / f"llama-{LLAMA_CPP}"
    if not any(root.glob("**/llama-server")):
        root.mkdir(parents=True, exist_ok=True)
        subprocess.run(["tar", "-xzf", str(archive), "-C", str(root)], check=True)
    found = next(root.glob("**/llama-server"), None)
    if found is None:
        raise RuntimeError(f"llama-server was not in {archive}")
    return found


def model_path(family: str) -> Path:
    spec = FAMILIES[family]
    if override := os.environ.get("RELAY_DECODE_MODEL"):
        if len(selected()) != 1:
            raise RuntimeError("RELAY_DECODE_MODEL applies only when one RELAY_DECODE_FAMILY is set")
        path = Path(override)
        if not path.is_file():
            raise RuntimeError(f"RELAY_DECODE_MODEL={path} is not a file")
        return path
    cache = Path(os.environ.get("RELAY_DECODE_MODEL_DIR", "/tmp/relay-models"))
    url = f"https://huggingface.co/{spec['repo']}/{spec['model']}"
    return _fetch(url, cache / spec["model"], spec["sha256"])


def _ports() -> tuple[int, int, int]:
    base = int(os.environ.get("RELAY_DECODE_PORT_BASE", "18081"))
    return base, base + 1, base + 10


def _wait_health(port: int, proc: subprocess.Popen[bytes], log: Path, timeout: float = 120) -> None:
    deadline = time.monotonic() + timeout
    url = f"http://127.0.0.1:{port}/health"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"process for port {port} exited {proc.returncode}: {_tail(log)}")
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError):
            time.sleep(0.4)
    raise TimeoutError(f"nothing healthy on port {port}: {_tail(log)}")


def _tail(path: Path, limit: int = 2000) -> str:
    if not path.is_file():
        return "(no log)"
    return path.read_text(encoding="utf-8", errors="replace")[-limit:]


def _spawn(cmd: list[str], log_path: Path, env: dict[str, str] | None = None) -> tuple[subprocess.Popen[bytes], object]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handle = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=handle, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    return proc, handle


def _kill(proc: subprocess.Popen[bytes] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=5)


def assert_token_exact(result: dict) -> None:
    """Every relay token id equals the decode server's own, at every prompt size."""
    decode = result["arms"]["singles"][1]
    relay = result["arms"]["relay"]
    prompts = sorted({(run["records"], run["prompt"]) for run in result["runs"]})
    expected = PROMPTS * len(RECORDS.split(","))
    assert len(prompts) == expected, prompts
    mismatches = []
    for records, prompt in prompts:
        reference = [run["token_ids"] for run in result["runs"]
                     if (run["records"], run["prompt"], run["arm"]) == (records, prompt, decode)]
        relayed = [run["token_ids"] for run in result["runs"]
                   if (run["records"], run["prompt"], run["arm"]) == (records, prompt, relay)]
        assert reference and relayed, (records, prompt, len(reference), len(relayed))
        if any(tokens != reference[0] for tokens in reference):
            mismatches.append(f"records {records} prompt {prompt}: decode server is not stable")
            continue
        for tokens in relayed:
            if tokens != reference[0]:
                at = bench.first_difference(reference[0], tokens)
                mismatches.append(f"records {records} prompt {prompt}: first difference at token {at}")
    lengths = [cell["prompt_tokens"] for cell in result["cells"]]
    assert lengths and min(lengths) < WINDOW < max(lengths), lengths
    assert not mismatches, "\n".join(mismatches)
    summary = result["summary"]
    assert summary["parity_exact"] == summary["parity_prompts"] == expected
    assert all(cell["parity"]["differs"] == [] and cell["parity"]["reference_unstable"] == []
               for cell in result["cells"])


def _run_cell(family: str, kv: str, via: str, out: Path) -> dict:
    spec = FAMILIES[family]
    binary, weights = llama_server(), model_path(family)
    alias = spec["model"]
    prefill_port, decode_port, relay_port = _ports()
    prefill_dir, decode_dir = out / "prefill", out / "decode"
    if via == "shared":
        prefill_dir = decode_dir
    for directory in (prefill_dir, decode_dir):
        directory.mkdir(parents=True, exist_ok=True)
    prefill = decode = relay = None
    handles = []
    try:
        prefill, handle = _spawn([
            str(binary), "--model", str(weights), "--alias", alias, "--host", "127.0.0.1",
            "--port", str(prefill_port), "--ctx-size", "4096", "--parallel", "1", "--threads", "4",
            "--flash-attn", "on", "--cache-type-k", kv, "--cache-type-v", kv, *spec["flags"],
            "--slots", "--slot-save-path", str(prefill_dir),
        ], out / "prefill-server.log")
        handles.append(handle)
        decode, handle = _spawn([
            str(binary), "--model", str(weights), "--alias", alias, "--host", "127.0.0.1",
            "--port", str(decode_port), "--ctx-size", "4096", "--parallel", "1", "--threads", "4",
            "--flash-attn", "on", "--cache-type-k", kv, "--cache-type-v", kv, *spec["flags"],
            "--slots", "--slot-save-path", str(decode_dir),
        ], out / "decode-server.log")
        handles.append(handle)
        env = {**os.environ, "PYTHONPATH": str(REPO / "composer" / "src")}
        relay, handle = _spawn([
            sys.executable, "-m", "hccomposer.cli", "slot-relay", str(prefill_dir), "--port", str(relay_port),
        ], out / "relay.log", env)
        handles.append(handle)
        _wait_health(prefill_port, prefill, out / "prefill-server.log")
        _wait_health(decode_port, decode, out / "decode-server.log")
        _wait_health(relay_port, relay, out / "relay.log")
        result_path = out / "result.json"
        argv = [
            "--prefill", f"cpu-a=http://127.0.0.1:{prefill_port}",
            "--decode", f"cpu-b=http://127.0.0.1:{decode_port}",
            "--slot-dir", str(decode_dir), "--model", alias,
            "--device", "cpu-a=cpu:hosted runner", "--device", "cpu-b=cpu:hosted runner",
            "--records", RECORDS, "--prompts", str(PROMPTS), "--rounds", "1",
            "--max-tokens", str(MAX_TOKENS), "--require-parity", "--out", str(result_path),
        ]
        if via == "relay":
            argv[4:4] = ["--relay", f"http://127.0.0.1:{relay_port}"]
        print(f"## {family}, {kv} KV, {via}", file=sys.stderr, flush=True)
        rc = bench.main(argv)
        result = json.loads(result_path.read_text(encoding="utf-8"))
        assert_token_exact(result)
        assert rc == 0, f"{family} {kv} {via} exited {rc}"
        return result
    finally:
        for proc in (prefill, decode, relay):
            _kill(proc)
        for handle in handles:
            handle.close()


@pytest.mark.parametrize("family", selected())
def test_relay_decode_tokens_match_the_decode_server(family: str) -> None:
    """Greedy relay decode emits the decode server's token ids, for both KV types and both transports."""
    root = Path(os.environ.get("RELAY_DECODE_OUT", "/tmp/relay-decode-parity"))
    mismatches = []
    for kv in KV_TYPES:
        for via in TRANSPORTS:
            try:
                _run_cell(family, kv, via, root / family / f"{kv}-{via}")
            except Exception as error:  # keep going so one cell does not hide another
                mismatches.append(f"{family} {kv} {via}: {error}")
    assert not mismatches, "\n".join(mismatches)
