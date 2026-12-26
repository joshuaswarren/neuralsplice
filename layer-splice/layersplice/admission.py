"""The Neural Conductor's launch decision for one model on one machine, kept.

`splice serve` measures every native arm, the routing door and any managed arm
before it serves, and starts only the fastest arm that is token-identical to
the native greedy reference. That measurement costs one model load per arm on
every start. The record kept here is what the Conductor learned from it: which
arm won, the native reference token IDs it was verified against, and the
measured speeds. A decision is recorded only when every required comparison
had a usable token holdout.

On the next start only the recorded native reference and the recorded arm are
measured. The arm is replayed when both still produce the recorded token IDs
exactly (100% token parity), a door or managed arm still beats the native
reference measured now, and the arm is not slower than recorded by more than
`REGRESSION_TOLERANCE`. Anything else rolls the decision back: the record moves
to its history with the reason and every arm is measured again.

A record is never replayed on anything other than what it was measured on: the
live hardware signature (`splice probe-host`) and the size and mtime of the
model, the door and every engine binary are part of it, and any change
discards it.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path

# v2 could pin a winner from an incomplete comparison; it did not record
# enough about the rejected arms to tell those decisions apart on replay.
VERSION = 3
# Replayed arms are timed once, like the arm they replace; one run on a shared
# machine moves by a few percent. A replay slower than its record by more than
# this is a regression, and every arm is measured again.
REGRESSION_TOLERANCE = 0.10
HISTORY = 8
CHOICES = ("native", "door", "managed")
MANAGED_SPECS = frozenset({"draft-dflash2", "draft-dspark", "draft-eagle3"})


def identity(paths) -> dict:
    """Size and mtime of every file a decision depends on; None for a missing one."""
    found = {}
    for path in sorted({str(p) for p in paths if p}):
        try:
            st = os.stat(path)
        except OSError:
            found[path] = None
            continue
        found[path] = [st.st_size, st.st_mtime_ns]
    return found


def run_state(profile_path: str) -> dict:
    """Power and thermal state from a host profile file, kept beside a decision so a
    reader can see what the machine was doing when it was measured."""
    try:
        data = json.loads(Path(profile_path).read_text()) if profile_path else {}
    except (OSError, ValueError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    return {key: str(data.get(key) or "unknown") for key in ("power", "thermal")}


def _number(value) -> bool:
    # json.loads also accepts NaN, Infinity and integers outside float range.
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value) and value >= 0
    except OverflowError:
        return False


def timing_ok(profile) -> bool:
    """Usable profile-http timing, even when the server cannot return token IDs."""
    if not isinstance(profile, dict):
        return False
    cost, samples = profile.get("us_per_token"), profile.get("samples")
    return (_number(cost) and cost > 0
            and isinstance(samples, list) and bool(samples)
            and all(isinstance(s, dict) and type(s.get("tokens")) is int and s["tokens"] > 0
                    and isinstance(s.get("text"), str)
                    and _number(s.get("elapsed_us")) and s["elapsed_us"] > 0 for s in samples))


def has_holdout(profile) -> bool:
    """A usable timing receipt with a holdout; does not imply token parity."""
    if not timing_ok(profile):
        return False
    ids = profile.get("ids")
    return (_number(profile.get("holdout_us"))
            and isinstance(ids, list) and bool(ids) and all(type(t) is int for t in ids))


def _record_ok(data: dict) -> bool:
    choice = data.get("choice")
    managed = data.get("managed")
    if choice == "managed" and not (
        isinstance(managed, dict) and isinstance(managed.get("spec"), str)
        and managed["spec"] in MANAGED_SPECS and isinstance(managed.get("path"), str) and managed["path"]
        and type(managed.get("k", 0)) is int
    ):
        return False
    return (choice in CHOICES and has_holdout(data.get("native")) and has_holdout(data.get("winner"))
            and isinstance(data.get("native_cmd"), list) and bool(data["native_cmd"])
            and all(isinstance(a, str) for a in data["native_cmd"])
            and all(isinstance(data.get(k), str) for k in ("measured_at", "hardware_signature"))
            and isinstance(data.get("identity"), dict))


def _read(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError, RecursionError):
        return None
    return data if isinstance(data, dict) and data.get("version") == VERSION else None


def _history(data: dict | None) -> list[dict]:
    """Keep valid diagnostic summaries, without propagating corrupt legacy fields."""
    history = (data or {}).get("history")
    if not isinstance(history, list):
        return []
    text_keys = ("measured_at", "hardware_signature", "retired_at", "reason")
    cost_keys = ("native_us_per_token", "winner_us_per_token")
    return [
        {k: h[k] for k in ("choice", *text_keys, *cost_keys)}
        for h in history
        if isinstance(h, dict) and h.get("choice") in CHOICES
        and all(isinstance(h.get(k), str) for k in text_keys)
        and all(_number(h.get(k)) and h[k] > 0 for k in cost_keys)
    ]


def load(path: Path, *, signature: str, files: dict) -> tuple[dict | None, str]:
    """(record, '') when the decision may be replayed, else (None, why not)."""
    data = _read(path)
    if data is None:
        return None, "no decision recorded" if not path.exists() else "unreadable record"
    if data.get("choice") is None:
        return None, "no decision recorded"
    if not _record_ok(data):
        return None, "unreadable record"
    if not signature or data["hardware_signature"] != signature:
        return None, "measured on other hardware" if signature else "this machine's hardware could not be read"
    if data["identity"] != files:
        changed = sorted(k for k in set(files) | set(data["identity"]) if files.get(k) != data["identity"].get(k))
        return None, f"changed since measured: {', '.join(changed)}"
    return data, ""


def _write(path: Path, data: dict) -> None:
    """Replace the record whole: a reader never sees a half-written decision, and two
    writers never share a temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as out:
            out.write(json.dumps(data, indent=1) + "\n")
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _summary(data: dict, reason: str) -> dict:
    """Summarize a record that passed _record_ok."""
    return {"choice": data["choice"], "measured_at": data["measured_at"],
            "native_us_per_token": data["native"]["us_per_token"],
            "winner_us_per_token": data["winner"]["us_per_token"],
            "hardware_signature": data["hardware_signature"],
            "retired_at": datetime.now(UTC).isoformat(), "reason": reason}


def save(path: Path, decision: dict, *, signature: str, state: dict, files: dict) -> None:
    """Record a measured decision, keeping the one it replaces in the history."""
    previous = _read(path)
    history = _history(previous)
    # A record refused for replay may still declare a recognized choice.
    # Replacing it must not trust or dereference its unvalidated profiles.
    if previous and _record_ok(previous):
        history.append(_summary(previous, "re-measured"))
    _write(path, {
        "version": VERSION,
        "choice": decision["choice"],
        "native_cmd": decision["native_cmd"],
        "native": decision["native"],
        "winner": decision["winner"],
        "managed": decision.get("managed"),
        "hardware_signature": signature,
        "power": state["power"],
        "thermal": state["thermal"],
        "identity": files,
        "measured_at": datetime.now(UTC).isoformat(),
        "history": history[-HISTORY:],
    })


def retire(path: Path, reason: str) -> None:
    """Roll a decision back: keep it in the history with the reason, replay nothing."""
    previous = _read(path)
    if previous is None or previous.get("choice") not in CHOICES:
        return
    history = _history(previous)
    if _record_ok(previous):
        history.append(_summary(previous, reason))
    _write(path, {"version": VERSION, "choice": None, "history": history[-HISTORY:]})


def measured_elsewhere(root: Path, signature: str) -> int:
    """How many recorded decisions under `root` were measured on other hardware."""
    records = (_read(path) for path in sorted(Path(root).glob("conductor-*.json")))
    return sum(1 for r in records if r and r.get("choice") in CHOICES and r.get("hardware_signature") != signature)


def same_tokens(reference: dict, measured) -> bool:
    """Token-identical: the same IDs and the same sampled outputs, never a near match."""
    return (has_holdout(reference) and has_holdout(measured) and reference["ids"] == measured["ids"]
            and [(s["tokens"], s["text"]) for s in reference["samples"]]
            == [(s["tokens"], s["text"]) for s in measured["samples"]])


def regressed(record: dict, measured: dict) -> bool:
    return measured["us_per_token"] > record["winner"]["us_per_token"] * (1 + REGRESSION_TOLERANCE)
