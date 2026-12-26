"""LayerSplice live bench: split-model pipeline vs each engine alone.

Engines are mlx worker PROCESSES pinned to different Vulkan devices:
  g13c = default packaged ICD (Apple iGPU), b60 = foreign-ICD Intel eGPU.

Arms:
  g13c  -> one worker, layers 0..N on the iGPU
  b60   -> one worker, layers 0..N on the eGPU
  split -> worker A layers 0..K on g13c, worker B layers K+1..N-1 on b60,
           prompt chunked and pipelined (A runs chunk c+1 shallow while B
           finishes chunk c deep), decode steps flow through the same pipe.
           With --repat, B streams its KV to a pre-warmed G13C worker C
           during the flag-token forward and decode continues on G13C.
  cpusplit -> like split but B is a foreign engine worker on CPU
           (iGPU+CPU unified-memory split, no eGPU/ANE);
           engine via --bengine (e.g. llamacpp-cpu), weights via --bmodel.

Receipt fields: per-engine forward latencies, shm microbench, ABBA wall
times, exact greedy token parity vs the g13c single-engine reference.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

from layersplice import adapters
from layersplice import mailbox as mb

HERE = os.path.dirname(__file__)
WORKER = os.path.join(HERE, "worker_mlx.py")
PKG_ROOT = os.path.dirname(HERE)  # dir containing layersplice/

EXPORT_KV = mb.FLAG_EXPORT_KV
SEND_LOGITS = mb.FLAG_SEND_LOGITS
VERIFY = mb.FLAG_VERIFY

_NP_DTYPE = {mb.DTYPE_FP16: np.float16, mb.DTYPE_BF16: np.uint16,
             mb.DTYPE_FP32: np.float32, mb.DTYPE_U32: np.uint32}

B60_ENV = {
    "VK_ICD_FILENAMES": "/usr/share/vulkan/icd.d/intel_icd.json",
    "MLX_OMARCHY_FOREIGN_ICD": "/usr/share/vulkan/icd.d/intel_icd.json",
    "HK_SYSMEM": "8G",  # cap host-mapped heap; shared eGPU host memory is scarce
}


class Chan:
    """One driver/worker endpoint: produce (writer) or consume (reader) with
    numpy array framing over per-record shape+flags."""

    def __init__(self, ep):
        self.ep = ep

    def produce(self, arr, flags=0, end=False):
        arr = np.ascontiguousarray(arr)
        self.ep.send_frame(arr.tobytes(), tuple(arr.shape),
                           flags | (mb.FLAG_END_OF_SESSION if end else 0))

    def consume(self, timeout_s):
        buf, shape, flags, _end = self.ep.recv_frame(int(timeout_s * 1e9))
        arr = np.frombuffer(buf, dtype=_NP_DTYPE[self.ep.info.dtype])
        return arr.reshape(shape), flags

    def close(self):
        self.ep.close()


def spawn_worker(py, model, lo, hi, session, chan_in, chan_out, env_extra,
                 engine, first=False, last=False, report="", ready="",
                 chan_kv="", chan_kv_in="", parts="all", hop=False,
                 chan_hop_in="", chan_hop_out="", loaded="", log_path="",
                 device="gpu"):
    env = dict(os.environ)
    env["PYTHONPATH"] = PKG_ROOT
    env["LS_ENGINE"] = engine
    env.update(env_extra)
    cmd = [py, WORKER, "--model", model, "--layers", f"{lo}:{hi}",
           "--session", session, "--chan-in", chan_in, "--chan-out", chan_out,
           "--parts", parts, "--device", device]
    if hop:
        cmd += ["--hop", "--chan-hop-in", chan_hop_in,
                "--chan-hop-out", chan_hop_out]
    if first:
        cmd.append("--first")
    if last:
        cmd.append("--last")
    if report:
        cmd += ["--report", report]
    if ready:
        cmd += ["--ready-file", ready]
    if loaded:
        cmd += ["--loaded-file", loaded]
    if chan_kv:
        cmd += ["--chan-kv", chan_kv]
    if chan_kv_in:
        cmd += ["--chan-kv-in", chan_kv_in]
    log = open(log_path or f"/tmp/ls-{engine}-{lo}-{parts}.log", "w")
    return subprocess.Popen(cmd, env=env, stdout=log, stderr=log)


def run_pipeline(drv_in, stage_out, chunks, n_decode, repat=None,
                 want_logits=False):
    """Feed chunks through the pipe; return (tokens, t_prefill, t_decode, gaps).

    Single-slot channels force an interleave: produce chunk i+1 while the
    last stage still computes chunk i, then consume output i. Feeding all
    chunks first deadlocks once a stage needs to emit its second output.

    repat(flag_token) — optional KV repatriation hook run once after
    prefill: it returns the new stage-out channel to consume during
    decode, or None to keep stage_out.

    want_logits — request the SEND_LOGITS extra record per decode step;
    gaps collects (top1 - top2) logit margins for near-tie analysis.
    """
    gaps = []
    dec_flags = SEND_LOGITS if want_logits else 0

    def consume_step():
        arr, fl = stage_out.consume(600.0)
        if fl & SEND_LOGITS:
            # logits ride the u32 token channel as raw fp16 payload; the
            # record shape counts fp16 elements, the returned buffer is sized
            # in u32 channel units — take the first prod(shape)*2 bytes.
            buf, shape, _fl, _e = stage_out.ep.recv_frame(int(600e9))
            nb = int(np.prod(shape)) * 2
            lg = np.frombuffer(buf[:nb], dtype=np.float16)
            top2 = np.partition(lg.reshape(-1).astype(np.float32), -2)[-2:]
            gaps.append(float(top2[1] - top2[0]))
        return arr

    t0 = time.perf_counter()
    drv_in.produce(np.array([chunks[0]], dtype=np.uint32))
    arr = None
    for i in range(len(chunks)):
        if i + 1 < len(chunks):
            drv_in.produce(np.array([chunks[i + 1]], dtype=np.uint32))
        arr, _ = stage_out.consume(600.0)
    t_prefill = time.perf_counter() - t0
    tokens = [int(arr.reshape(-1)[0])]
    t1 = time.perf_counter()
    if repat is not None:
        nxt = tokens[-1]
        drv_in.produce(np.array([[nxt]], dtype=np.uint32), flags=EXPORT_KV)
        arr = consume_step()
        tokens.append(int(arr.reshape(-1)[0]))
        stage_out = repat() or stage_out
    for _ in range(len(tokens), n_decode):
        nxt = int(arr.reshape(-1)[0])
        drv_in.produce(np.array([[nxt]], dtype=np.uint32), flags=dec_flags)
        arr = consume_step()
        tokens.append(int(arr.reshape(-1)[0]))
    t_decode = time.perf_counter() - t1
    return tokens, t_prefill, t_decode, gaps


def run_phasesplit(drv_in, prefill_out, dec_in, dec_out, chunks, n_decode,
                   dec_ready, dec_proc=None, want_logits=False):
    """1-handoff phase split: prefill on worker P (drv_in/prefill_out), one
    KV+state handoff over kvbc, decode on worker D (dec_in/dec_out).

    The final prefill chunk carries EXPORT_KV: P streams every layer's
    [n_kv,s,hd] K/V records to D (pre-warmed under prefill cover — model
    load and kernel warmup already done) and retires. D's ready file
    lands once the import completes; decode then runs entirely on D.

    Returns (tokens, t_prefill, t_handoff, t_decode_incl_handoff, gaps).
    t_decode starts at end-of-prefill so the repat wait is priced in.
    """
    gaps = []
    dec_flags = SEND_LOGITS if want_logits else 0
    n = len(chunks)
    t0 = time.perf_counter()
    drv_in.produce(np.array([chunks[0]], dtype=np.uint32),
                   flags=EXPORT_KV if n == 1 else 0)
    arr = None
    for i in range(n):
        if i + 1 < n:
            drv_in.produce(np.array([chunks[i + 1]], dtype=np.uint32),
                           flags=EXPORT_KV if i + 1 == n - 1 else 0)
        arr, _ = prefill_out.consume(600.0)
    t_prefill = time.perf_counter() - t0
    tokens = [int(arr.reshape(-1)[0])]
    t1 = time.perf_counter()
    deadline = time.monotonic() + 1800
    while not os.path.exists(dec_ready):
        if dec_proc is not None and dec_proc.poll() is not None:
            raise RuntimeError("decode worker died during KV import")
        if time.monotonic() > deadline:
            raise RuntimeError("decode worker never ready")
        time.sleep(0.25)
    os.unlink(dec_ready)
    t_handoff = time.perf_counter() - t1
    for _ in range(len(tokens), n_decode):
        nxt = int(arr.reshape(-1)[0])
        dec_in.produce(np.array([[nxt]], dtype=np.uint32), flags=dec_flags)
        arr, fl = dec_out.consume(600.0)
        if fl & SEND_LOGITS:
            buf, shape, _f, _e = dec_out.ep.recv_frame(int(600e9))
            nb = int(np.prod(shape)) * 2
            lg = np.frombuffer(buf[:nb], dtype=np.float16)
            top2 = np.partition(lg.reshape(-1).astype(np.float32), -2)[-2:]
            gaps.append(float(top2[1] - top2[0]))
        tokens.append(int(arr.reshape(-1)[0]))
    t_decode = time.perf_counter() - t1
    return tokens, t_prefill, t_handoff, t_decode, gaps
def ngram_draft(history, k, max_n=3):
    """CPU-side prompt-lookup draft: longest prior occurrence of the tail
    pattern, emit its continuation. Stateless — no draft KV to roll back."""
    for n in range(min(max_n, len(history) - 2), 0, -1):
        pat = history[-n:]
        for j in range(len(history) - n - 1, -1, -1):
            if history[j:j + n] == pat:
                return history[j + n:j + n + k]
    return []


class ModelDrafter:
    """CPU draft-model worker over a second mailbox session. Ingests are
    plain u32 records (one argmax emit each); COMMIT-flagged records carry
    the KV trim. After target verify the drafter's KV is realigned with a
    trim, or one extra ingest when all K drafts were accepted (the last
    draft was never fed back)."""

    def __init__(self, d2w, w2d, draft_op=False):
        self.inp, self.out = d2w, w2d
        self.ingest_ms = 0.0
        self.n_ingest = 0
        self.draft_op = draft_op
        # committed tokens the target took in plain steps that this KV has not seen yet
        self.behind = []

    def prefill_send(self, ch):
        # unflagged ingest: worker emits one argmax per record
        self.inp.produce(np.array([ch], dtype=np.uint32))

    def prefill_drain(self):
        self.out.consume(600.0)

    def _ingest(self, toks):
        t0 = time.perf_counter()
        self.inp.produce(np.array([toks], dtype=np.uint32))
        arr, _ = self.out.consume(600.0)
        self.ingest_ms += (time.perf_counter() - t0) * 1e3
        self.n_ingest += 1
        return int(arr.reshape(-1)[-1])

    def skip(self, tok):
        """The target took a plain step on tok; the drafter ingests it before its next draft."""
        self.behind.append(tok)

    def _catch_up(self):
        # Deferred so a run of plain steps costs the drafter one forward per record, not one per step.
        while self.behind:
            width = self.inp.ep.info.capacity // 4
            self._ingest(self.behind[:width])
            del self.behind[:width]

    def draft(self, t_last, k):
        self._catch_up()
        if self.draft_op:
            # FLAG_DRAFT: one {anchor, K} record -> worker autoregresses
            # internally, emits (1,1,K); KV lands at anchor + first K-1
            # proposals, same bookkeeping as the serial-ingest path.
            # Read the raw slot: the 21:33 worker stamps the emit shape
            # (1,1) but writes K u32 of payload.
            t0 = time.perf_counter()
            self.inp.produce(np.array([[t_last, k]], dtype=np.uint32),
                             flags=mb.FLAG_DRAFT)
            view, _end = self.out.ep.peek(int(600e9))
            toks = np.frombuffer(bytes(view[:k * 4]), dtype=np.uint32)
            self.out.ep.ack()
            self.ingest_ms += (time.perf_counter() - t0) * 1e3
            self.n_ingest += 1
            return [int(x) for x in toks[:k]]
        out = []
        t = t_last
        for _ in range(k):
            t = self._ingest([t])
            out.append(t)
        return out

    def _commit(self, trim, done):
        # spec COMMIT: worker seq_rm's the trailing rows, emits nothing.
        self.inp.produce(np.array([[trim]], dtype=np.uint32),
                         flags=mb.FLAG_COMMIT, end=done)

    def commit(self, m, drafts, done):
        # draft KV currently ends at drafts[-2] (drafts[-1] never ingested);
        # desired tail = anchor + accepted drafts = m + 1 rows of the K added
        if m < len(drafts):
            self._commit(len(drafts) - 1 - m, done)
        elif done:
            self._commit(0, True)
        else:
            self._ingest([drafts[-1]])


class MarginVeto:
    """Tier-2 learned spec-round gate.

    Logistic score over pre-round state features (rolling match rate,
    accept/reject streaks, last verify's top1-top2 margins); trained by
    layer-splice/tools/train_margin_veto.py on --veto-log records. A
    vetoed round takes one plain monolith decode step instead of a
    draft+verify round; emitted tokens are target argmaxes either way,
    so the chain stays lossless by construction.
    """
    FEATS = ["has_hist", "ema_match", "streak_rej", "streak_acc",
             "last_match_frac", "last_gap_mean", "last_gap_min",
             "veto_run"]

    def __init__(self, w, b, thr):
        self.w, self.b, self.thr = w, b, thr

    @classmethod
    def load(cls, path):
        """Weights saved by train_margin_veto.py. Anything this build cannot
        trust is refused whole: a gate with wrong weights vetoes the wrong rounds."""
        try:
            with open(path) as f:
                d = json.load(f)
        except json.JSONDecodeError as e:
            raise ValueError(f"{path}: not a complete veto file ({e})") from e
        # Files written before the field existed are schema 1.
        if d.get("version", 1) != 1:
            raise ValueError(f"{path}: veto schema version {d.get('version')!r}, this build reads 1")
        if d.get("type") != "margin-veto-logreg":
            raise ValueError(f"{path}: veto type {d.get('type')!r}, expected margin-veto-logreg")
        if d.get("feats") != cls.FEATS:
            raise ValueError(f"{path}: veto feature order differs from this build's")
        w = d.get("w")
        if not isinstance(w, list) or len(w) != len(cls.FEATS):
            raise ValueError(f"{path}: veto weights do not match the {len(cls.FEATS)} features")
        numbers = [*w, d.get("b"), d.get("thr")]
        try:
            finite = all(isinstance(x, (int, float)) and not isinstance(x, bool)
                         and math.isfinite(x) for x in numbers)
        except OverflowError:
            # A whole number past the float range overflows isfinite itself.
            finite = False
        if not finite:
            raise ValueError(f"{path}: veto weights, bias and threshold must be finite numbers")
        return cls(w, d["b"], d["thr"])

    def decide(self, f):
        z = self.b + sum(wi * fi for wi, fi in zip(self.w, f))
        return z >= self.thr


def run_spec_pipeline(drv_in, stage_out, chunks, prompt_ids, n_decode,
                      n_draft=4, drafter=None, want_gaps=False,
                      veto=None, rounds_log=None, tie_eps=0.5,
                      probe_every=0):
    """Lossless speculative decode: CPU n-gram draft + iGPU batch verify.

    Each step feeds [committed token] + [drafts] as one VERIFY forward;
    the worker replies with per-position argmaxes, the driver commits the
    longest draft-matching prefix plus the target's next token, and the
    commit record trims the rejected KV rows. Emitted tokens are always
    target argmaxes, so the chain is lossless by construction.

    With veto set (specveto arm), each round is first scored by the
    learned margin veto; a vetoed round emits the target argmax through
    a plain single-token decode and skips drafting entirely.
    rounds_log, when given, appends one JSONL record per round carrying
    the pre-round feature vector plus per-round timings for offline
    calibration.
    """
    t0 = time.perf_counter()
    drv_in.produce(np.array([chunks[0]], dtype=np.uint32))
    if drafter:
        drafter.prefill_send(chunks[0])
    arr = None
    for i in range(len(chunks)):
        if i + 1 < len(chunks):
            drv_in.produce(np.array([chunks[i + 1]], dtype=np.uint32))
            if drafter:
                drafter.prefill_send(chunks[i + 1])
        if drafter:
            drafter.prefill_drain()  # emit for chunk i, overlapped
        arr, _ = stage_out.consume(600.0)
    t_prefill = time.perf_counter() - t0
    tokens = [int(arr.reshape(-1)[0])]
    history = list(prompt_ids) + tokens
    t1 = time.perf_counter()
    n_spec_offered = 0
    n_spec_accepted = 0
    gaps = []
    pending = None  # (anchor_tok, drafts) optimistic CPU prefetch
    prev_full = False  # prefetch only during accept streaks
    rlog = open(rounds_log, "a") if rounds_log else None
    # tier-2 veto state: features are always computed BEFORE the round so
    # the logged vector is the decision input, not a post-hoc outcome
    st = {"seen": 0, "ema_match": 0.0, "streak_rej": 0, "streak_acc": 0,
          "last_match_frac": 0.0, "last_gap_mean": 0.0, "last_gap_min": 0.0,
          "veto_run": 0, "n_veto": 0, "n_tie_guard": 0}
    while len(tokens) < n_decode:
        feats = [1.0 if st["seen"] else 0.0, st["ema_match"],
                 min(st["streak_rej"], 4) / 4.0,
                 min(st["streak_acc"], 4) / 4.0,
                 st["last_match_frac"], st["last_gap_mean"],
                 st["last_gap_min"], min(st["veto_run"], 8) / 8.0]
        t_r0 = time.perf_counter()
        probe = (probe_every and st["seen"] and
                 st["seen"] % probe_every == probe_every - 1)
        # A veto is decided only after a speculative round: a plain step brings no news about the drafter, and a
        # gate fed its own vetoes (veto_run, the frozen margins) can veto to the end of the request (#100: 61 %).
        if probe or (veto is not None and st["veto_run"] == 0 and veto.decide(feats)):
            if pending is not None:
                # prefetch KV holds the anchor row (== last committed
                # token) plus the first len(pending[1]) - 1 proposal
                # rows; the last proposal was never ingested, so trim
                # only the proposal rows before monolith decode
                drafter._commit(len(pending[1]) - 1,
                                len(tokens) + 1 >= n_decode)
                pending = None
            elif len(tokens) + 1 >= n_decode and drafter:
                drafter._commit(0, True)
            elif drafter:
                # without this the drafter's KV has a hole at tokens[-1] for the rest of the request
                drafter.skip(tokens[-1])
            drv_in.produce(np.array([[tokens[-1]]], dtype=np.uint32))
            arr, _ = stage_out.consume(600.0)
            tok = int(arr.reshape(-1)[0])
            tokens.append(tok)
            history.append(tok)
            st["seen"] += 1
            st["veto_run"] += 1
            st["n_veto"] += 1
            st["streak_rej"] = st["streak_acc"] = 0
            st["ema_match"] = 0.7 * st["ema_match"] + 0.3
            st["last_match_frac"] = 1.0
            prev_full = False
            if rlog:
                rlog.write(json.dumps({
                    "feats": feats, "mono": True, "probe": bool(probe),
                    "emitted": 1, "offered": 0, "matched": 0,
                    "t_round_ms": round(
                        (time.perf_counter() - t_r0) * 1e3, 3)}) + "\n")
            continue
        _ing0 = drafter.ingest_ms if drafter else 0.0
        if pending is not None and pending[0] == tokens[-1]:
            draft = pending[1]
            pending = None
        else:
            draft = (drafter.draft(tokens[-1], n_draft) if drafter
                     else ngram_draft(history, n_draft))
        batch = [tokens[-1]] + draft
        s = len(batch)
        drv_in.produce(np.array([batch], dtype=np.uint32),
                       flags=VERIFY | (SEND_LOGITS if want_gaps else 0))
        # overlap: draft worker predicts the next round's drafts from the
        # last draft token while the iGPU verifies this batch. On full
        # accept + matching continuation, the K+1 emitted tokens give the
        # next round's draft for free; on miss the speculative rows are
        # trimmed below. Gated on prev_full: acceptance is temporally
        # correlated, so after a rejected step the prefetch is almost
        # always discarded and only serialises another K+1 draft tokens.
        pref = (drafter.draft(draft[-1], n_draft + 1)
                if drafter and len(draft) == n_draft and prev_full
                else None)
        arr, _ = stage_out.consume(600.0)
        amax = [int(x) for x in arr.reshape(-1)[:s]]
        if want_gaps:
            # fp16 payload on the u32 channel, same as SEND_LOGITS records
            buf, shape, _fl, _e = stage_out.ep.recv_frame(int(600e9))
            nb = int(np.prod(shape)) * 2
            round_gaps = [float(x) for x in
                          np.frombuffer(buf[:nb], dtype=np.float16)[:s]]
        m = 0
        while m < len(draft) and amax[m] == draft[m]:
            m += 1
        # near-tie guard: a verify-emitted argmax with margin < tie_eps is
        # fragile under batch-vs-serial numerics. Keep only the safe
        # emitted prefix (m_eff matched drafts), commit it, then emit the
        # fragile position with a serial mono decode -- the same 1-row
        # path the reference arm uses, so its argmax sees only context
        # drift rather than a different batch kernel.
        tie_j = None
        if want_gaps and tie_eps > 0:
            tie_j = next((k for k in range(m + 1)
                          if round_gaps[k] < tie_eps), None)
        m_eff = tie_j if tie_j is not None else m
        prev_full = tie_j is None and m == len(draft)
        emit = amax[:m_eff] if tie_j is not None else amax[:m + 1]
        if os.environ.get("LS_BENCH_DEBUG"):
            print(f"[specdbg] batch={batch} amax={amax} m={m} emit={emit} pos={len(history)}", flush=True)
        if want_gaps:
            gaps += round_gaps[:len(emit)]
        n_spec_offered += len(draft)
        n_spec_accepted += m_eff
        tokens += emit
        history += emit
        done = len(tokens) >= n_decode
        # commit record: trim count = rejected speculative KV rows.
        # FLAG_COMMIT is explicit for the llamacpp verify worker; worker_mlx
        # consumes this frame inside its VERIFY handling either way.
        # The KV keeps every emitted token except tokens[-1], which the next
        # step feeds. A guarded round emits only m_eff rows, so batch row
        # m_eff (now tokens[-1], re-fed by the serial decode) goes too.
        n_trim = s - m_eff if tie_j is not None else s - 1 - m_eff
        drv_in.produce(np.array([[n_trim]], dtype=np.uint32),
                       flags=mb.FLAG_COMMIT, end=done)
        if drafter:
            if pref is None:
                drafter.commit(m_eff, draft, done)
            else:
                k = len(draft)
                if m_eff < k or tie_j is not None:
                    trim = 2 * k - m_eff
                elif pref[0] == emit[-1]:
                    trim, pending = 0, (emit[-1], pref[1:])
                else:
                    trim = k
                if trim or done:
                    drafter._commit(trim, done)
        mono_emit = False
        if tie_j is not None:
            st["n_tie_guard"] += 1
            if not done:
                # pos rewound by the COMMIT trim; the serial decode now
                # lands exactly where the fragile verify row stood
                drv_in.produce(np.array([[tokens[-1]]], dtype=np.uint32))
                arr, _ = stage_out.consume(600.0)
                tok = int(arr.reshape(-1)[0])
                tokens.append(tok)
                history.append(tok)
                gaps.append(round_gaps[tie_j])
                mono_emit = True
                done = len(tokens) >= n_decode
        st["seen"] += 1
        st["veto_run"] = 0
        frac = m_eff / max(1, len(draft))
        st["ema_match"] = 0.7 * st["ema_match"] + 0.3 * frac
        st["last_match_frac"] = frac
        st["streak_rej"] = st["streak_rej"] + 1 if m_eff == 0 else 0
        st["streak_acc"] = st["streak_acc"] + 1 if prev_full else 0
        if want_gaps:
            st["last_gap_mean"] = sum(round_gaps[:m_eff + 1]) / (m_eff + 1)
            st["last_gap_min"] = min(round_gaps[:m_eff + 1])
        if rlog:
            rlog.write(json.dumps({
                "feats": feats, "mono": False,
                "tie_guard": tie_j is not None,
                "emitted": len(emit) + (1 if mono_emit else 0),
                "offered": len(draft), "matched": m_eff,
                "t_draft_ms": round(
                    (drafter.ingest_ms - _ing0) if drafter else 0.0, 3),
                "gap_mean": round(st["last_gap_mean"], 4) if want_gaps
                else None,
                "gap_min": round(st["last_gap_min"], 4) if want_gaps
                else None,
                "t_round_ms": round(
                    (time.perf_counter() - t_r0) * 1e3, 3)}) + "\n")
        if done:
            break
    t_decode = time.perf_counter() - t1
    if rlog:
        rlog.close()
    return tokens[:n_decode], t_prefill, t_decode, gaps, {
        "offered": n_spec_offered, "accepted": n_spec_accepted,
        "vetoed": st["n_veto"], "rounds": st["seen"],
        "tie_guarded": st["n_tie_guard"]}


def microbench(session, shape=(1, 1, 2560), iters=300):
    import multiprocessing as mp
    mp_ctx = mp.get_context("fork")

    def consumer(sid):
        r = mb.ChannelReader.open(sid, "mb")
        for _ in range(iters):
            r.recv_frame(int(30 * 1e9))
        r.close()

    arr = np.zeros(shape, dtype=np.float16)
    prod = mb.ChannelWriter.create(session, "mb", shape, "fp16")
    p = mp_ctx.Process(target=consumer, args=(session,))
    p.start()
    time.sleep(0.05)
    t0 = time.perf_counter_ns()
    for _ in range(iters):
        prod.send_frame(arr.tobytes(), shape)
    us = (time.perf_counter_ns() - t0) / 1e3 / iters
    p.join(15)
    prod.close()
    mb.destroy(session, "mb")
    return us


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt", default="Explain how a transformer works.")
    ap.add_argument("--prompt-file", default=None,
                    help="tokenize this text file as the prompt instead of "
                    "the synthetic ramp (honest n-gram acceptance rates)")
    ap.add_argument("--n-tokens", type=int, default=32)
    ap.add_argument("--prompt-tokens", type=int, default=512)
    ap.add_argument("--cut", type=int, default=18)
    ap.add_argument("--chunks", type=int, default=4)
    ap.add_argument("--session", default="bench")
    ap.add_argument("--out", default="")
    ap.add_argument("--arms", default="g13c,b60,split")
    ap.add_argument("--send-logits", action="store_true",
                    help="request per-step logits; receipt gets top1-top2 gaps")
    ap.add_argument("--repat", action="store_true",
                    help="repatriate KV to G13C for split-arm decode")
    ap.add_argument("--amodel", default="",
                    help="override model path for the A worker (xcompsplit)")
    ap.add_argument("--bengine", default="llamacpp",
                    choices=list(adapters.SPECS),
                    help="foreign engine for xcompsplit B (adapters.SPECS key)")
    ap.add_argument("--bmodel", default="",
                    help="model path for the foreign B worker (xcompsplit)")
    ap.add_argument("--pengine", default="g13c",
                    help="prefill engine for phasesplit (SPECS key or g13c)")
    ap.add_argument("--pmodel", default="",
                    help="model path for the phasesplit prefill worker")
    ap.add_argument("--dengine", default="g13c",
                    help="decode engine for phasesplit (SPECS key or g13c)")
    ap.add_argument("--dmodel", default="",
                    help="model path for the phasesplit decode worker")
    ap.add_argument("--n-draft", type=int, default=4,
                    help="max n-gram draft tokens per verify step (specsplit)")
    ap.add_argument("--draft-model", default=None,
                    help="small model dir for a CPU draft worker (specsplit); "
                    "default is the CPU n-gram drafter")
    ap.add_argument("--draft-py", default=None,
                    help="python for the draft worker (needs an mlx with a "
                    "CPU backend); default LS_DRAFT_PY or this interpreter")
    ap.add_argument("--draft-bin", default=None,
                    help="llamacpp worker binary for a .gguf draft model; "
                    "default LS_DRAFT_BIN or discovered ls-worker-llamacpp")
    ap.add_argument("--draft-layers", type=int, default=28,
                    help="layer count of a .gguf draft model")
    ap.add_argument("--draft-threads", type=int, default=8,
                    help="threads for a .gguf draft worker")
    ap.add_argument("--draft-op", action="store_true",
                    help="use FLAG_DRAFT worker-internal autoregression "
                    "(requires FLAG_DRAFT support)")
    ap.add_argument("--draft-gpu-layers", type=int, default=0,
                    help="GPU layers for a .gguf draft worker (0=CPU)")
    ap.add_argument("--target-bin", default=None,
                    help="llamacpp worker binary as the g13c/specsplit "
                    "target worker; must implement FLAG_VERIFY")
    ap.add_argument("--target-ctx", type=int, default=8192)
    ap.add_argument("--target-gpu-layers", type=int, default=-1)
    ap.add_argument("--target-threads", type=int, default=8)
    ap.add_argument("--gguf-layers", type=int, default=0,
                    help="layer count when --model is a .gguf file")
    ap.add_argument("--gguf-vocab", type=int, default=151936)
    ap.add_argument("--prompt-ids-file", default=None,
                    help="json list of pre-tokenized prompt ids "
                    "(transformers-free prompt)")
    ap.add_argument("--veto-file", default=None,
                    help="tier-2 margin veto json (specveto arm); trained "
                    "by layer-splice/tools/train_margin_veto.py")
    ap.add_argument("--veto-log", default=None,
                    help="append per-round JSONL records (features + "
                    "timings) for offline veto calibration")
    ap.add_argument("--veto-probe-every", type=int, default=0,
                    help="calibration: force a monolith step every N "
                    "rounds to sample live mono cost in-window")
    args = ap.parse_args()

    py = sys.executable
    sid = args.session
    if args.model.endswith(".gguf"):
        n_layers = args.gguf_layers
        if not n_layers:
            ap.error("--model is .gguf; --gguf-layers required")
        hidden, n_kv, vocab, head_dim = 4096, 8, args.gguf_vocab, 128
    else:
        cfg = json.load(open(os.path.join(args.model, "config.json")))
        n_layers = cfg["num_hidden_layers"]
        hidden = cfg["hidden_size"]
        n_kv = cfg["num_key_value_heads"]
        vocab = cfg["vocab_size"]
        head_dim = cfg.get("head_dim") or hidden // cfg["num_attention_heads"]
    clen = max(1, args.prompt_tokens // args.chunks)

    report = {"model": args.model, "session": sid, "arms": {},
              "prompt_file": args.prompt_file}

    def dump():
        if args.out:
            os.makedirs(os.path.dirname(args.out), exist_ok=True)
            with open(args.out, "w") as f:
                f.write(json.dumps(report, indent=2) + "\n")

    shm_us = microbench(sid + "mb")
    report["shm_handoff_us"] = round(shm_us, 2)

    ref_tokens = None
    for arm in args.arms.split(","):
        # (name, max record shape, dtype) — producers attach, consumers open
        if arm == "xcompsplit":
            drv_name, out_name = "tok", "b_out"
        elif arm == "phasesplit":
            drv_name, out_name = "ptok", "p2drv"
        else:
            drv_name, out_name = "drv2a", "b2drv"
        chans = [
            (drv_name, (1, clen), "u32"),
            ("a2b", (1, clen, hidden), "fp32"),
            # capacity+rank must cover a [1,1,V] fp16 logits record (SEND_LOGITS)
            # or a (1,S) u32 argmax record (VERIFY spec decode)
            (out_name, (1, 1, vocab)
             if (args.send_logits or arm in ("specsplit", "specveto"))
             else (1, 1), "u32")]
        if arm in ("compsplit", "compsplit_same", "xcompsplit"):
            chans += [("b2a", (1, clen, hidden), "fp32")]
        if arm == "phasesplit":
            chans += [("dtok", (1, 1), "u32"),
                      ("d2drv", (1, 1, vocab) if args.send_logits
                                else (1, 1), "u32"),
                      ("kvbc", (n_kv, args.prompt_tokens + args.n_tokens + 4,
                                head_dim), "bf16")]
        if arm == "split" and args.repat:
            chans += [("kvbc", (n_kv, args.prompt_tokens + args.n_tokens + 4,
                               head_dim), "bf16"),
                      ("c2drv", (1, 1), "u32")]
        for ch, shape, dt in chans:
            try:
                os.unlink(mb.channel_path(sid, ch))
            except FileNotFoundError:
                pass
            mb.ChannelWriter.create(sid, ch, shape, dt).close()
        drv2a = Chan(mb.ChannelWriter.attach(sid, drv_name))
        b2drv = Chan(mb.ChannelReader.open(sid, out_name))

        ready = []
        pc = None
        pd = None
        for stale in (f"/tmp/ls-a-{sid}.json", f"/tmp/ls-b-{sid}.json",
                      f"/tmp/ls-c-{sid}.json", f"/tmp/ls-{arm}-{sid}.json",
                      f"/tmp/ls-ra-{sid}", f"/tmp/ls-rb-{sid}",
                      f"/tmp/ls-rbl-{sid}", f"/tmp/ls-rc-{sid}",
                      f"/tmp/ls-r-{arm}-{sid}"):
            try:
                os.unlink(stale)
            except OSError:
                pass
        if arm == "xcompsplit":
            # cross-engine hop ring: mlx attn worker (A) on g13c ->
            # ls-worker-llamacpp mlp worker (B) on CUDA — channel names per
            # the ring contract: tok(u32)/a2b(f32)/b2a(f32)/b_out(u32)
            ra, rb = f"/tmp/ls-ra-{sid}", f"/tmp/ls-rb-{sid}"
            pa = spawn_worker(py, args.amodel or args.model, 0, n_layers, sid,
                              "tok", "a2b", {}, "g13c", first=True,
                              parts="attn", hop=True, chan_hop_in="b2a",
                              report=f"/tmp/ls-a-{sid}.json", ready=ra)
            # ring-B channel assignment differs per worker contract:
            # llamacpp emits post-mlp h on chan-out and the argmax on
            # chan-out2; worker_mlx emits h on chan-hop-out and the argmax
            # on chan-out.
            bkw = (dict(chan_out="b2a", chan_out2="b_out")
                   if args.bengine.startswith("llamacpp")
                   else dict(chan_out="b_out", chan_hop_out="b2a"))
            b_cmd, b_env = adapters.foreign_cmd(
                args.bengine, model=args.bmodel,
                layers=f"0:{n_layers}", session=sid,
                chan_in="a2b", last=True, hop=True, parts="mlp",
                ready=rb, report=f"/tmp/ls-b-{sid}.json", **bkw)
            blog = open(f"/tmp/ls-{args.bengine}-0-mlp.log", "w")
            pb = subprocess.Popen(b_cmd, env=b_env,
                                  stdout=blog, stderr=blog)
            ready = [ra, rb]
        elif arm == "phasesplit":
            # 1-handoff phase split: P runs prefill and retires, D (pre-
            # warmed under P's cover) imports the KV stream and owns decode.
            ra, rb = f"/tmp/ls-ra-{sid}", f"/tmp/ls-rb-{sid}"
            rbl = f"/tmp/ls-rbl-{sid}"

            def eng_spawn(engine, model, c_in, c_out, role="w", kv="",
                          kv_in="", ready="", report="", envx=None,
                          loaded=""):
                if engine in ("g13c", "b60"):
                    return spawn_worker(
                        py, model, 0, n_layers, sid, c_in, c_out,
                        B60_ENV if engine == "b60" else {}, engine,
                        first=True, last=True, chan_kv=kv, chan_kv_in=kv_in,
                        report=report, ready=ready, loaded=loaded,
                        log_path=f"/tmp/ls-{engine}-{role}-all.log")
                cmd, env = adapters.foreign_cmd(
                    engine, model=model, layers=f"0:{n_layers}",
                    session=sid, chan_in=c_in, chan_out=c_out,
                    first=True, last=True, chan_kv=kv, chan_kv_in=kv_in,
                    ready=ready, report=report)
                if loaded:
                    cmd += ["--loaded-file", loaded]
                if envx:
                    env.update(envx)
                log = open(f"/tmp/ls-{engine}-{role}-all.log", "w")
                return subprocess.Popen(cmd, env=env, stdout=log, stderr=log)

            pa = eng_spawn(args.pengine, args.pmodel or args.model,
                           "ptok", "p2drv", role="p", kv="kvbc",
                           ready=ra, report=f"/tmp/ls-a-{sid}.json")
            pb = eng_spawn(args.dengine, args.dmodel or args.model,
                           "dtok", "d2drv", role="d", kv_in="kvbc",
                           ready=rb, report=f"/tmp/ls-b-{sid}.json",
                           loaded=rbl)
            # rbl gates D's load+warmup out of the timed arm (like the
            # standalone arms' ready files); rb (KV import done) is awaited
            # post-prefill inside run_phasesplit — that wait IS the handoff.
            ready = [ra, rbl]
        elif arm == "cpusplit":
            # iGPU+CPU unified-memory split: A = mlx on the iGPU,
            # B = ls-worker-llamacpp CPU-only (--n-gpu-layers 0), one
            # handoff boundary, no eGPU/ANE, zero PCIe copy.
            ra, rb = f"/tmp/ls-ra-{sid}", f"/tmp/ls-rb-{sid}"
            pa = spawn_worker(py, args.model, 0, args.cut,
                              sid, "drv2a", "a2b", {}, "g13c", first=True,
                              parts="all",
                              report=f"/tmp/ls-a-{sid}.json", ready=ra)
            b_cmd, b_env = adapters.foreign_cmd(
                args.bengine, model=args.bmodel,
                layers=f"{args.cut}:{n_layers}", session=sid,
                chan_in="a2b", chan_out="b2drv", last=True,
                ready=rb, report=f"/tmp/ls-b-{sid}.json")
            blog = open(f"/tmp/ls-{args.bengine}-{args.cut}-cpu.log", "w")
            pb = subprocess.Popen(b_cmd, env=b_env,
                                  stdout=blog, stderr=blog)
            ready = [ra, rb]
        elif arm in ("split", "compsplit", "compsplit_same"):
            ra, rb = f"/tmp/ls-ra-{sid}", f"/tmp/ls-rb-{sid}"
            pa_parts, pb_parts = ("all", "all") if arm == "split" \
                else ("attn", "mlp")
            pa_lo, pa_hi = (0, args.cut) if arm == "split" else (0, n_layers)
            pb_lo, pb_hi = (args.cut, n_layers) if arm == "split" else (0, n_layers)
            hop = arm in ("compsplit", "compsplit_same")
            pb_env, pb_engine = ({}, "g13c") if arm == "compsplit_same" \
                else (B60_ENV, "b60")
            pa = spawn_worker(py, args.model, pa_lo, pa_hi,
                              sid, "drv2a", "a2b", {}, "g13c", first=True,
                              parts=pa_parts, hop=hop, chan_hop_in="b2a",
                              report=f"/tmp/ls-a-{sid}.json", ready=ra)
            pb = spawn_worker(py, args.model, pb_lo, pb_hi,
                              sid, "a2b", "b2drv", pb_env, pb_engine,
                              last=True, parts=pb_parts, hop=hop,
                              chan_hop_out="b2a",
                              chan_kv="kvbc" if (arm == "split" and args.repat) else "",
                              report=f"/tmp/ls-b-{sid}.json", ready=rb)
            if arm == "split" and args.repat:
                # repatriation target warms up under prefill cover; its a2b
                # consumer cursor opens post-import at the live write position
                rc = f"/tmp/ls-rc-{sid}"
                pc = spawn_worker(py, args.model, args.cut, n_layers, sid,
                                  "a2b", "c2drv", {}, "g13c", last=True,
                                  chan_kv_in="kvbc",
                                  report=f"/tmp/ls-c-{sid}.json", ready=rc)
            ready = [ra, rb]
        elif arm in ("g13c", "b60", "specsplit", "specveto"):
            envx = B60_ENV if arm == "b60" else {}
            ra = f"/tmp/ls-r-{arm}-{sid}"
            if args.target_bin:
                t_cmd = [args.target_bin, "--model", args.model,
                         "--session", sid, "--layers", f"0:{n_layers}",
                         "--chan-in", "drv2a", "--chan-out", "b2drv",
                         "--first", "--last",
                         "--n-ctx", str(args.target_ctx),
                         "--n-gpu-layers", str(args.target_gpu_layers),
                         "--threads", str(args.target_threads),
                         # Target COMMITs only trim inside the last verify
                         # ubatch, so the default n_rs_seq=32 covers them
                         # natively — no per-round snapshot serialize.
                         # LS_TGT_N_RS_SEQ=0 forces the snapshot path.
                         "--n-rs-seq", os.environ.get("LS_TGT_N_RS_SEQ", "32"),
                         "--ready-file", ra,
                         "--report", f"/tmp/ls-{arm}-{sid}.json"]
                tlog = open(f"/tmp/ls-tgt-{arm}-{sid}.log", "w")
                pa = subprocess.Popen(t_cmd, stdout=tlog, stderr=tlog)
            else:
                pa = spawn_worker(py, args.model, 0, n_layers, sid, "drv2a",
                                  "b2drv", envx, arm, first=True, last=True,
                                  report=f"/tmp/ls-{arm}-{sid}.json", ready=ra)
            pb = None
            ready = [ra]
            if arm in ("specsplit", "specveto") and args.draft_model:
                # CPU draft-model worker on its own session: driver ->
                # d2w (ingests + COMMIT trims), worker -> w2d (argmaxes)
                dsid = sid + "d"
                for ch, shape in (("d2w", (1, clen)), ("w2d", (1, clen))):
                    try:
                        os.unlink(mb.channel_path(dsid, ch))
                    except FileNotFoundError:
                        pass
                    mb.ChannelWriter.create(dsid, ch, shape, "u32").close()
                rd = f"/tmp/ls-rd-{sid}"
                if os.environ.get("LS_DRAFT_REMOTE"):
                    # Draft worker lives on another host: channels stay
                    # local, an external shm<->TCP bridge + worker bring
                    # themselves up and write the ready file.
                    pass
                elif args.draft_model.endswith(".gguf"):
                    d_bin = (args.draft_bin or os.environ.get("LS_DRAFT_BIN") or
                             adapters._resolve_bin("ls-worker-llamacpp"))
                    d_cmd = [d_bin, "--model", args.draft_model,
                             "--session", dsid,
                             "--layers", f"0:{args.draft_layers}",
                             "--chan-in", "d2w", "--chan-out", "w2d",
                             "--first", "--last", "--n-ctx", "8192",
                             "--n-gpu-layers", str(args.draft_gpu_layers),
                             "--threads", str(args.draft_threads),
                             "--n-rs-seq", "0",
                             "--ready-file", rd,
                             "--report", f"/tmp/ls-d-{sid}.json"]
                    dlog = open(f"/tmp/ls-draft-{dsid}.log", "w")
                    # The draft shares the target's card only when asked to.
                    denv = dict(os.environ) if args.draft_gpu_layers else dict(os.environ, CUDA_VISIBLE_DEVICES="")
                    pd = subprocess.Popen(d_cmd, env=denv,
                                          stdout=dlog, stderr=dlog)
                else:
                    dcfg = json.load(open(os.path.join(
                        args.draft_model, "config.json")))
                    pd = spawn_worker(
                        args.draft_py or os.environ.get("LS_DRAFT_PY", py),
                        args.draft_model, 0, dcfg["num_hidden_layers"], dsid,
                        "d2w", "w2d", {}, "draft", first=True, last=True,
                        device="cpu", ready=rd)
                ready.append(rd)

        ok = True
        for rf in ready:
            deadline = time.monotonic() + 1800
            while not os.path.exists(rf):
                dead = pa.poll() is not None or (pb and pb.poll() is not None)
                if dead or time.monotonic() > deadline:
                    ok = False
                    break
                time.sleep(0.5)
            if ok:
                os.unlink(rf)
            else:
                break
        if not ok:
            report["arms"][arm] = {"error": "worker failed to reach ready"}
            dump()
            for p in (pa, pb, pc, pd):
                if p:
                    p.kill()
            continue

        if args.prompt_ids_file:
            _ids = json.load(open(args.prompt_ids_file))
            prompt_ids = (_ids * (args.prompt_tokens // max(1, len(_ids)) + 1)
                          )[:args.prompt_tokens]
        elif args.prompt_file:
            from transformers import AutoTokenizer
            _ids = AutoTokenizer.from_pretrained(args.model)(
                open(args.prompt_file).read()).input_ids
            prompt_ids = (_ids * (args.prompt_tokens // max(1, len(_ids)) + 1)
                          )[:args.prompt_tokens]
        else:
            prompt_ids = [i % 3000 + 10 for i in range(args.prompt_tokens)]
        chunks = [prompt_ids[i:i + clen]
                  for i in range(0, args.prompt_tokens, clen)]

        repat = None
        repat_s = [None]
        if arm == "split" and args.repat:
            def repat():
                t_repat = time.perf_counter()
                rc = f"/tmp/ls-rc-{sid}"
                deadline = time.monotonic() + 1800
                while not os.path.exists(rc):
                    if time.monotonic() > deadline or pc.poll() is not None:
                        raise RuntimeError("repatriation worker never ready")
                    time.sleep(0.5)
                os.unlink(rc)
                repat_s[0] = round(time.perf_counter() - t_repat, 3)
                return Chan(mb.ChannelReader.open(sid, "c2drv"))

        t_start = time.perf_counter()
        handoff_s = [None]
        spec = {}
        drafter = None
        if arm in ("specsplit", "specveto") and args.draft_model:
            dsid = sid + "d"
            drafter = ModelDrafter(
                Chan(mb.ChannelWriter.attach(dsid, "d2w")),
                Chan(mb.ChannelReader.open(dsid, "w2d")),
                draft_op=args.draft_op)
        try:
            if arm == "phasesplit":
                dtok = Chan(mb.ChannelWriter.attach(sid, "dtok"))
                d2drv = Chan(mb.ChannelReader.open(sid, "d2drv"))
                tokens, tp, ho, td, gaps = run_phasesplit(
                    drv2a, b2drv, dtok, d2drv, chunks, args.n_tokens,
                    rb, dec_proc=pb, want_logits=args.send_logits)
                handoff_s[0] = ho
                dtok.produce(np.array([[0]], dtype=np.uint32), end=True)
            elif arm in ("specsplit", "specveto"):
                if arm == "specveto" and not args.veto_file:
                    raise RuntimeError("specveto requires --veto-file")
                veto = (MarginVeto.load(args.veto_file)
                        if arm == "specveto" else None)
                tokens, tp, td, gaps, spec = run_spec_pipeline(
                    drv2a, b2drv, chunks, prompt_ids, args.n_tokens,
                    n_draft=args.n_draft, drafter=drafter,
                    want_gaps=args.send_logits or arm == "specveto",
                    veto=veto, rounds_log=args.veto_log,
                    probe_every=args.veto_probe_every)
            else:
                tokens, tp, td, gaps = run_pipeline(
                    drv2a, b2drv, chunks, args.n_tokens, repat=repat,
                    want_logits=args.send_logits)
        except Exception as e:
            import traceback
            traceback.print_exc()
            report["arms"][arm] = {"error": f"{type(e).__name__}: {e}"}
            dump()
            for p in (pa, pb, pc, pd):
                if p:
                    p.kill()
            continue
        wall = time.perf_counter() - t_start
        drv2a.produce(np.array([[0]], dtype=np.uint32), end=True)
        time.sleep(0.5)
        for p in (pa, pb, pc, pd):
            if p:
                p.terminate()

        wstats = {}
        for tag, pth in [("a", f"/tmp/ls-a-{sid}.json"),
                         ("b", f"/tmp/ls-b-{sid}.json"),
                         ("c", f"/tmp/ls-c-{sid}.json"),
                         (arm, f"/tmp/ls-{arm}-{sid}.json")]:
            try:
                wstats[tag] = json.load(open(pth))
            except OSError:
                pass
        report["arms"][arm] = {
            "tokens": tokens, "prefill_s": round(tp, 3),
            "decode_s": round(td, 3), "wall_s": round(wall, 3),
            "decode_tok_s": round((args.n_tokens - 1) / max(td, 1e-9), 2),
            "n_decode": args.n_tokens, "n_prefill": args.prompt_tokens,
            "prefill_tok_s": round(args.prompt_tokens / max(tp, 1e-9), 1),
            "worker_stats": wstats}
        if arm == "xcompsplit":
            report["arms"][arm]["bengine"] = args.bengine
            report["arms"][arm]["bmodel"] = args.bmodel
        if arm == "cpusplit":
            report["arms"][arm]["bengine"] = args.bengine
            report["arms"][arm]["bmodel"] = args.bmodel
            report["arms"][arm]["cut"] = args.cut
        if spec:
            if args.draft_model:
                spec["draft_model"] = os.path.basename(args.draft_model)
            if drafter and drafter.n_ingest:
                spec["draft_ingest_ms_avg"] = round(
                    drafter.ingest_ms / drafter.n_ingest, 2)
                spec["draft_ingest_ms_total"] = round(drafter.ingest_ms, 1)
            report["arms"][arm]["spec"] = spec
        if repat_s[0] is not None:
            report["arms"][arm]["repat_s"] = repat_s[0]
        if handoff_s[0] is not None:
            report["arms"][arm]["handoff_s"] = round(handoff_s[0], 3)
            report["arms"][arm]["prefill_engine"] = args.pengine
            report["arms"][arm]["decode_engine"] = args.dengine
        if args.send_logits or arm == "specveto":
            report["arms"][arm]["logit_top2_gaps"] = [round(g, 4) for g in gaps]
        if arm == "g13c":
            ref_tokens = tokens
        dump()
        time.sleep(2.0)

    if ref_tokens is not None:
        ref_gaps = report["arms"]["g13c"].get("logit_top2_gaps") or []
        for arm, r in report["arms"].items():
            toks = r.get("tokens")
            r["parity_vs_g13c"] = (toks == ref_tokens)
            if toks is None:
                continue
            gaps = r.get("logit_top2_gaps") or []
            diffs = []
            for i, (a, b) in enumerate(zip(toks, ref_tokens)):
                if a == b:
                    continue
                # gaps[k] measures the step that produced tokens[k+1]
                d = {"pos": i, "got": a, "ref": b}
                if 0 <= i - 1 < len(gaps):
                    d["gap"] = gaps[i - 1]
                if 0 <= i - 1 < len(ref_gaps):
                    d["ref_gap"] = ref_gaps[i - 1]
                diffs.append(d)
            # A flip at a near-tie argmax cascades: every later diff is
            # legitimate divergence on different context. Only the first
            # diff's margin is diagnostic.
            near = bool(diffs) and min(
                diffs[0].get("gap", 9), diffs[0].get("ref_gap", 9)) <= 0.5
            r["parity_detail"] = {
                "verdict": ("exact" if not diffs
                            else "near_tie" if near else "diverged"),
                "n_tokens": len(ref_tokens),
                "n_diff": len(diffs), "diffs": diffs[:16]}

    out = json.dumps(report, indent=2)
    print(out)
    if args.out:
        with open(args.out, "w") as f:
            f.write(out + "\n")


if __name__ == "__main__":
    main()
