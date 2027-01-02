"""Full-pack ANE decoder over an lsp1 channel.

The upstream decoder stays read-only. This module imports it from ANE_SRC
and never writes that tree. A cut of the program list is refused: the
worker admits a full pack with the first and last stages together, or it
does not start. One decoder owns the device lock. close() releases it.
"""

from __future__ import annotations

import hashlib
import struct
from typing import Callable

import numpy as np

DTYPE_F16 = 1
DTYPE_U32 = 4
_DTYPE_NP = {DTYPE_F16: np.float16, DTYPE_U32: np.uint32}
_NP_DTYPE = {np.dtype(v): k for k, v in _DTYPE_NP.items()}
_EOG_SHIFT = 16


class Refuse(RuntimeError):
    """The request cannot be done losslessly. Nothing is installed."""


def require_full_pack(first: bool, last: bool, n_prog: int, admitted: int) -> None:
    if not first or not last or admitted != n_prog or n_prog < 1:
        raise Refuse("full pack only: first and last together, no cut")


def snapshot_host_state(decoder) -> list[dict]:
    """Drain deferred writes, then copy every host-visible port."""
    decoder.drain()
    if getattr(decoder, "resident_states", False):
        raise Refuse("resident state cannot be read fully; export refused")
    return [{k: np.array(v, copy=True) for k, v in st.items()} for st in decoder.states]


def restore_host_state(decoder, snap: list[dict]) -> None:
    decoder.drain()
    if getattr(decoder, "resident_states", False):
        raise Refuse("resident state cannot be written fully; restore refused")
    decoder.states = [{k: np.array(v, copy=True) for k, v in st.items()} for st in snap]


def manifest_hash(package_id: str, ports: list[tuple[int, str]]) -> bytes:
    body = package_id.encode() + b"\0" + b"\0".join(
        f"{i}:{name}".encode() for i, name in ports)
    return hashlib.sha256(body).digest()


def _wire_dtype(arr: np.ndarray) -> int:
    code = _NP_DTYPE.get(arr.dtype)
    if code is None:
        raise Refuse(f"state port dtype {arr.dtype} is not on the wire")
    return code


def pack_exact_state(pos: int, states: list[dict], ports: list[tuple[int, str]],
                     bound: bytes) -> bytes:
    """Exact contiguous payloads. Not stride-32 padded transport."""
    if len(bound) != 32:
        raise Refuse("state channel requires a 32-byte manifest hash")
    chunks = [bound, struct.pack("<II", pos, len(ports))]
    for prog, name in ports:
        arr = np.ascontiguousarray(states[prog][name])
        code = _wire_dtype(arr)
        payload = arr.tobytes()
        dims = arr.shape
        chunks.append(struct.pack("<IIII", prog, _port_id(name), code, len(dims)))
        chunks.append(struct.pack("<" + "I" * len(dims), *dims))
        chunks.append(struct.pack("<Q", len(payload)))
        chunks.append(payload)
    body = b"".join(chunks)
    return body + hashlib.sha256(body).digest()


def unpack_exact_state(blob: bytes, ports: list[tuple[int, str]], bound: bytes):
    if blob[:32] != bound or hashlib.sha256(blob[:-32]).digest() != blob[-32:]:
        raise Refuse("state channel manifest hash does not match")
    pos, count = struct.unpack_from("<II", blob, 32)
    if count != len(ports):
        raise Refuse("state channel entry count does not match the manifest")
    off = 40
    restored: list[dict] = [{} for _ in range(max((p for p, _ in ports), default=-1) + 1)]
    for prog, name in ports:
        prog_i, port_i, dtype, rank = struct.unpack_from("<IIII", blob, off)
        off += 16
        dims = struct.unpack_from("<" + "I" * rank, blob, off)
        off += 4 * rank
        nbytes = struct.unpack_from("<Q", blob, off)[0]
        off += 8
        payload = blob[off:off + nbytes]
        off += nbytes
        np_dt = _DTYPE_NP.get(dtype)
        if prog_i != prog or port_i != _port_id(name) or np_dt is None:
            raise Refuse("state channel entry does not match the manifest")
        if len(payload) != nbytes or nbytes != int(np.dtype(np_dt).itemsize) * int(np.prod(dims or (1,))):
            raise Refuse("state channel payload does not match the declared shape")
        try:
            restored[prog][name] = np.frombuffer(payload, dtype=np_dt).reshape(dims).copy()
        except ValueError as exc:
            raise Refuse("state channel payload does not match the declared shape") from exc
    if off != len(blob) - 32:
        raise Refuse("state channel has trailing bytes")
    return pos, restored


def _port_id(name: str) -> int:
    return int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "little")


def host_head(head: np.ndarray, hidden: np.ndarray) -> np.ndarray:
    """Original host FP32 head. The label is the return, not a skipped block."""
    return (head @ hidden).astype(np.float32, copy=False)


def greedy_ids(decoder, prompt_ids, n_new, cos, sin, embed, head, forced=None):
    """Same loop as the upstream decode_prompt. No block is skipped."""
    decoder.reset()
    ids = list(prompt_ids)
    token, pos, gen, execs = ids[0], 0, [], []
    while len(gen) < n_new and pos < decoder.max_len - 1:
        hidden, timing = decoder.step(token, pos, cos, sin, embed, None)
        nprog = len(timing)
        if nprog != len(decoder.progs):
            raise Refuse(f"step executed {nprog} programs, pack has {len(decoder.progs)}")
        if pos >= len(ids) - 1:
            logits = host_head(head, hidden)
            top1 = int(np.argmax(logits))
            token = forced[len(gen)] if forced is not None else top1
            gen.append(top1)
            execs.append(nprog)
        else:
            token = ids[pos + 1]
        pos += 1
    return gen, execs


class Chain:
    """Target decoder plus an optional draft decoder with its own state."""

    def __init__(self, decoder, embed, head, cos, sin, *, draft=None, eos=None):
        self.decoder = decoder
        self.draft = draft
        self.embed = embed
        self.head = head
        self.cos = cos
        self.sin = sin
        self.eos = eos
        self.pos = 0
        self.draft_pos = 0
        self.history: list[int] = []
        self.exec_counts: list[int] = []
        self._snap = None
        self._window_inputs: list[int] = []
        self._window_ids: list[int] = []
        self._window_pos = 0
        self._draft_snap = None
        self._draft_inputs: list[int] = []
        self._draft_ids: list[int] = []
        self._draft_window_pos = 0
        self.closed = False
        self.advisory = None

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self.decoder.close()
        if self.draft is not None:
            self.draft.close()

    def step_token(self, token: int, pos: int, which="target"):
        dec = self.decoder if which == "target" else self.draft
        if dec is None:
            raise Refuse("draft pack is not loaded")
        dec.drain()
        hidden, timing = dec.step(token, pos, self.cos, self.sin, self.embed, None)
        if len(timing) != len(dec.progs):
            raise Refuse("a step skipped a program")
        top1 = int(np.argmax(host_head(self.head, hidden)))
        if which == "target":
            self.exec_counts.append(len(timing))
        return top1

    def begin_window(self) -> None:
        self._snap = snapshot_host_state(self.decoder)
        self._window_inputs = []
        self._window_ids = []
        self._window_pos = self.pos

    def verify_serial(self, ids: list[int]) -> list[int]:
        """One step per id. Returns the argmax id of each step, in order."""
        self.begin_window()
        out = []
        for token in ids:
            top1 = self.step_token(token, self.pos)
            out.append(top1)
            self._window_inputs.append(token)
            self._window_ids.append(top1)
            self.history.append(top1)
            self.pos += 1
        return out

    def draft_k(self, anchor: int, k: int) -> list[int]:
        if self.draft is None:
            raise Refuse("draft pack is not loaded")
        self._draft_snap = snapshot_host_state(self.draft)
        self._draft_inputs = []
        self._draft_ids = []
        self._draft_window_pos = self.draft_pos
        out = []
        token = anchor
        for _ in range(k):
            top1 = self.step_token(token, self.draft_pos, "draft")
            out.append(top1)
            self._draft_inputs.append(token)
            self._draft_ids.append(top1)
            token = top1
            self.draft_pos += 1
        return out

    def trim_target(self, n_discard: int) -> None:
        if n_discard < 0 or self._snap is None:
            raise Refuse("trim has no window snapshot")
        if n_discard == 0:
            return
        source = self._window_inputs if self._window_inputs else self._window_ids
        if n_discard > len(source):
            raise Refuse("target trim exceeds the window")
        keep_in = source[:-n_discard]
        restore_host_state(self.decoder, self._snap)
        self.pos = self._window_pos
        self.history = self.history[:len(self.history) - len(self._window_ids)]
        self._window_inputs = []
        self._window_ids = []
        for in_tok in keep_in:
            top1 = self.step_token(in_tok, self.pos)
            self._window_inputs.append(in_tok)
            self._window_ids.append(top1)
            self.history.append(top1)
            self.pos += 1

    def trim_draft(self, n_discard: int) -> None:
        if self.draft is None or n_discard < 0:
            raise Refuse("draft trim refused")
        if n_discard == 0:
            return
        if self._draft_snap is None:
            raise Refuse("draft trim refused")
        source = self._draft_inputs if self._draft_inputs else self._draft_ids
        if n_discard > len(source):
            raise Refuse("draft trim exceeds the draft cursor")
        keep_in = source[:-n_discard]
        restore_host_state(self.draft, self._draft_snap)
        self.draft_pos = self._draft_window_pos
        self._draft_inputs = []
        self._draft_ids = []
        for in_tok in keep_in:
            top1 = self.step_token(in_tok, self.draft_pos, "draft")
            self._draft_inputs.append(in_tok)
            self._draft_ids.append(top1)
            self.draft_pos += 1

    def feed_draft_once(self, token: int) -> None:
        self.step_token(token, self.draft_pos, "draft")
        self.draft_pos += 1

    def accept(self, draft_ids: list[int], verified: list[int]) -> int:
        """j matches. Trim target by K-j and draft by K-1-j.

        A full accept feeds the missing next verified id to the draft once.
        """
        k = len(draft_ids)
        j = 0
        while j < k and j < len(verified) and draft_ids[j] == verified[j]:
            j += 1
        self.trim_target(k - j)
        self.trim_draft(max(k - 1 - j, 0))
        if j == k and j < len(verified):
            self.feed_draft_once(verified[j])
        return j

    def commit(self, n_trim: int, reset: bool) -> None:
        if reset:
            self.decoder.reset()
            if self.draft is not None:
                self.draft.reset()
            self.pos = 0
            self.draft_pos = 0
            self.history.clear()
            self._snap = None
            self._window_inputs = []
            self._window_ids = []
            self._draft_snap = None
            self._draft_inputs = []
            self._draft_ids = []
            return
        if n_trim == 0:
            return
        self.trim_target(n_trim)

    def export_exact(self, ports: list[tuple[int, str]], package_id: str = "") -> bytes:
        snap = snapshot_host_state(self.decoder)
        bound = manifest_hash(package_id, ports)
        blob = pack_exact_state(self.pos, snap, ports, bound)
        if blob[:32] != bound:
            raise Refuse("export did not bind the manifest hash")
        return blob

    def import_exact(self, blob: bytes, ports: list[tuple[int, str]], package_id: str = "") -> None:
        bound = manifest_hash(package_id, ports)
        pos, restored = unpack_exact_state(blob, ports, bound)
        self.decoder.drain()
        for prog, name in ports:
            self.decoder.states[prog][name] = restored[prog][name]
        self.pos = pos


def advisory_after_job(sidecar, *, job_open: bool):
    """Run the sidecar only between completed decoder jobs.

    Missing, stale, or stopped sidecars fail open. The return value is an
    advisory. It is never a token id.
    """
    if job_open or sidecar is None:
        return None
    if not getattr(sidecar, "online", False):
        return None
    try:
        changed = sidecar.step_once()
    except Exception:
        return None
    if not changed:
        return None
    return getattr(sidecar, "last_advisory", None)


def eog_flags(ids: list[int], eos: int | None) -> int:
    if eos is None:
        return 0
    for i, tok in enumerate(ids, 1):
        if tok == eos:
            return i << _EOG_SHIFT
    return 0


def load_upstream(ane_src: str):
    """Import the pinned upstream decoder. Does not modify that tree."""
    import sys
    from pathlib import Path
    root = Path(ane_src)
    tools = root / "tools"
    if not (tools / "h13_qwen_decode.py").is_file():
        raise Refuse("ANE_SRC has no tools/h13_qwen_decode.py")
    if str(tools) not in sys.path:
        sys.path.insert(0, str(tools))
    import h13_qwen_decode as h13
    import qwen_m2_decode as dec
    return h13, dec
