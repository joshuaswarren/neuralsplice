"""ls_worker_gpu e2e over the smoke backend — the full worker contract on
any host, no GPU: 2-stage layer split, attn/mlp hop ring, EOS teardown,
SEND_LOGITS. The reference is the same deterministic smoke model run
in-process, so spliced tokens must match bit-for-bit.
"""

import os
import struct
import subprocess
import sys
import time

import pytest

lsp1py = pytest.importorskip("layersplice.lsp1py")
from layersplice import lsp1py as lp  # noqa: E402
from layersplice.engines import smoke  # noqa: E402

pytestmark = pytest.mark.usefixtures("private_shm")

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(os.path.dirname(HERE))
VENV_PY = sys.executable

PROMPT = [3, 5, 7]
STEPS = 4
MODEL_CFG = {"n_layer": 8, "n_embd": 8, "n_vocab": 32, "seed": 4242}
CAP_IN = 8192
CAP_H = 8192


def _wire_rt(st, h, s):
    """Round-trip h through the fp32 wire — the reference must see the
    same materialization the mailboxes impose (smoke computes in fp64)."""
    return st.decode_hidden(st.encode_hidden(h), (1, s, st.n_embd))


def _reference_sequence():
    """In-process replication of the two-stage split: A(0:4) -> fp32 wire
    -> B(4:8) -> argmax. The seam forces fp32; a full-model run would keep
    fp64 intermediates and differ by ~1 ulp."""
    a = smoke.Stage(dict(MODEL_CFG), 0, 4, "all")
    b = smoke.Stage(dict(MODEL_CFG), 4, MODEL_CFG["n_layer"], "all")
    seq = list(PROMPT)
    logits = []
    for step in range(STEPS):
        ids = seq if step == 0 else [seq[-1]]
        h = a.forward(a.embed_tokens(ids))
        h = b.forward(_wire_rt(b, h, len(ids)))
        tok, logits_f16 = b.argmax_last(h)
        seq.append(tok)
        logits.append(logits_f16)
    return seq, logits


def _reference_sequence_hop():
    """In-process replication of the attn/mlp hop ring: per layer, attn
    part -> wire -> mlp part -> wire, argmax on B's last hop."""
    n = MODEL_CFG["n_layer"]
    a = smoke.Stage(dict(MODEL_CFG), 0, n, "attn")
    b = smoke.Stage(dict(MODEL_CFG), 0, n, "mlp")
    seq = list(PROMPT)
    logits = []
    for step in range(STEPS):
        ids = seq if step == 0 else [seq[-1]]
        h = a.embed_tokens(ids)
        for i in range(n):
            h = _wire_rt(b, b.step_component(
                _wire_rt(b, a.step_component(h, i), len(ids)), i), len(ids))
        tok, logits_f16 = b.argmax_last(h)
        seq.append(tok)
        logits.append(logits_f16)
    return seq, logits


def _channel(sid, name, cap, dtype=lp.LSP1_DTYPE_FP32):
    lp.session_dir(sid)
    return lp.Channel.create(lp.channel_path(sid, name), name, cap, dtype, 3)


def _spawn(engine_args, log_path):
    env = dict(os.environ, PYTHONPATH=SRC)
    log = open(log_path, "w")
    return subprocess.Popen(
        [VENV_PY, "-m", "layersplice.ls_worker_gpu"] + engine_args,
        cwd=SRC, env=env, stdout=log, stderr=subprocess.STDOUT)


def _wait_ready(*paths, timeout=60):
    t0 = time.monotonic()
    while not all(os.path.exists(p) for p in paths):
        if time.monotonic() - t0 > timeout:
            raise TimeoutError(f"workers not ready: {paths}")
        time.sleep(0.05)


def _model_json(tmp_path):
    import json
    p = tmp_path / "smoke.json"
    p.write_text(json.dumps(MODEL_CFG))
    return str(p)


def test_two_stage_split_parity(tmp_path):
    sid = "gpu2stg"
    model = _model_json(tmp_path)
    for n, c, d in (("a_in", CAP_IN, lp.LSP1_DTYPE_U32),
                    ("a2b", CAP_H, lp.LSP1_DTYPE_FP32),
                    ("b_out", CAP_H, lp.LSP1_DTYPE_FP32)):
        _channel(sid, n, c, d)

    ra, rb = str(tmp_path / "a.ready"), str(tmp_path / "b.ready")
    pa = _spawn(["--engine", "smoke", "--model", model, "--layers", "0:4",
                 "--first", "--session", sid, "--chan-in", "a_in",
                 "--chan-out", "a2b", "--ready-file", ra], tmp_path / "a.log")
    pb = _spawn(["--engine", "smoke", "--model", model, "--layers", "4:8",
                 "--last", "--session", sid, "--chan-in", "a2b",
                 "--chan-out", "b_out", "--ready-file", rb], tmp_path / "b.log")
    try:
        _wait_ready(ra, rb)
        a_in = lp.Channel.attach(sid, "a_in", 10)
        b_out = lp.Channel.attach(sid, "b_out", 10)
        seq = list(PROMPT)
        logits = []
        for step in range(STEPS):
            new = seq if step == 0 else [seq[-1]]
            a_in.produce(struct.pack("<%dI" % len(new), *new),
                         shape=(1, len(new)), flags=lp.LSP1_SEND_LOGITS)
            data, shape, flags = b_out.consume(30.0)
            seq.append(struct.unpack("<I", data[:4])[0])
            ldata, lshape, _ = b_out.consume(30.0)
            # peek sizes the view by prod(shape)*channel-dtype (fp32);
            # the fp16 payload occupies the first 2*V bytes.
            v = lshape[0] * lshape[1] * lshape[2]
            logits.append(ldata[: 2 * v])
        a_in.produce(struct.pack("<I", 0), shape=(1, 1), end=True)
        b_out.consume(30.0)  # forwarded EOS argmax
        pa.wait(timeout=30)
        pb.wait(timeout=30)
        assert pa.returncode == 0 and pb.returncode == 0
    finally:
        pa.kill(); pb.kill()
    ref_seq, ref_logits = _reference_sequence()
    assert seq == ref_seq
    assert logits == ref_logits


def test_hop_component_ring_parity(tmp_path):
    """attn worker A and mlp worker B, each owning all layers, per-layer
    cursor ping-pong — the ring contract (tok/a2b/b2a/b_out)."""
    sid = "gpuhop"
    model = _model_json(tmp_path)
    for n, c, d in (("tok", CAP_IN, lp.LSP1_DTYPE_U32),
                    ("a2b", CAP_H, lp.LSP1_DTYPE_FP32),
                    ("b2a", CAP_H, lp.LSP1_DTYPE_FP32),
                    ("b_out", CAP_H, lp.LSP1_DTYPE_FP32)):
        _channel(sid, n, c, d)
    n = MODEL_CFG["n_layer"]

    ra, rb = str(tmp_path / "a.ready"), str(tmp_path / "b.ready")
    pa = _spawn(["--engine", "smoke", "--model", model,
                 "--layers", f"0:{n}", "--first", "--hop", "--parts", "attn",
                 "--session", sid, "--chan-in", "b2a", "--chan-out", "a2b",
                 "--chan-tok", "tok", "--ready-file", ra], tmp_path / "a.log")
    pb = _spawn(["--engine", "smoke", "--model", model,
                 "--layers", f"0:{n}", "--last", "--hop", "--parts", "mlp",
                 "--session", sid, "--chan-in", "a2b", "--chan-out", "b2a",
                 "--chan-out2", "b_out", "--ready-file", rb], tmp_path / "b.log")
    try:
        _wait_ready(ra, rb)
        tok_ch = lp.Channel.attach(sid, "tok", 10)
        b_out = lp.Channel.attach(sid, "b_out", 10)
        seq = list(PROMPT)
        logits = []
        for step in range(STEPS):
            new = seq if step == 0 else [seq[-1]]
            tok_ch.produce(struct.pack("<%dI" % len(new), *new),
                           shape=(1, len(new)), flags=lp.LSP1_SEND_LOGITS)
            data, shape, flags = b_out.consume(30.0)
            seq.append(struct.unpack("<I", data[:4])[0])
            # logits must arrive on b_out (out_now), not the b2a ring —
            # Regression: they used to go out_ch and stall the ring.
            ldata, lshape, _ = b_out.consume(30.0)
            v = lshape[0] * lshape[1] * lshape[2]
            logits.append(ldata[: 2 * v])
        tok_ch.produce(struct.pack("<I", 0), shape=(1, 1), end=True)
        pa.wait(timeout=30)
        pb.wait(timeout=30)
        assert pa.returncode == 0 and pb.returncode == 0
    finally:
        pa.kill(); pb.kill()
    ref_seq, ref_logits = _reference_sequence_hop()
    assert seq == ref_seq
    assert logits == ref_logits
