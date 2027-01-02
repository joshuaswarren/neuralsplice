#!/usr/bin/env python3
"""GGUF (MXFP4) -> DF2P v1 pack for the q4_lite Q4Dflash2 loader.

Reads the betelgeuse Qwen4-35B-A3B-DFlash2-MXFP4.gguf, dequantizes MXFP4 via
strata_quants.dequantize, re-quantizes matrices to ggml Q4_0 (same layout as
dflash2_pack.py --q4_0 --q4_0-selector) and emits the DF2P index/tensor file.
"""
import json
import pathlib
import struct
import sys

import numpy as np

TOOLS = pathlib.Path("/home/joshuawarren/scratch/wAX-strata/terminal/tools")
sys.path.insert(0, str(TOOLS))
import gguf_reader            # noqa: E402
import strata_quants          # noqa: E402
import dflash2_pack as DP     # noqa: E402  (quant_q8_0 / quant_q4_0)

GGUF = pathlib.Path("/opt/jarvis-ml/betelgeuse/Qwen4-35B-A3B-DFlash2-MXFP4.gguf")
OUT = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path("/home/joshuawarren/scratch/wAX-hdump/qwen4-dflash2-q4.pack")
Q4 = "--q8" not in sys.argv


def load_gguf_tensor(g, fh, t):
    """-> float32 ndarray shaped [rows=ne1, cols=ne0] (HF [out,in] order)."""
    nbytes = t.expected_bytes()
    if nbytes is None:
        # F32/F16 fallback: bytes = prod(shape) * typesize
        ts = {"F32": 4, "F16": 2, "BF16": 2}[t.type_name]
        nbytes = int(np.prod(t.shape)) * ts
    fh.seek(g.data_start + t.offset)
    raw = np.frombuffer(fh.read(nbytes), dtype=np.uint8)
    if t.type_name in ("F32", "F16", "BF16"):
        w = strata_quants.dequantize(raw, t.type_name)
    else:
        w = strata_quants.dequantize(raw, t.type_name)
    ne = list(reversed(t.shape))          # ggml ne0 fastest -> [ne1, ne0] rows x cols
    return w.reshape(*ne) if len(ne) > 1 else w.reshape(-1)


def main():
    g = gguf_reader.GGUFFile(GGUF)
    by_name = {t.name: t for t in g.tensors}
    tensors = []   # (df2p_name, dtype, rows, cols, bytes)
    blobs = []

    def mat(df2p, gg):
        t = by_name[gg]
        w = load_gguf_tensor(g, fh, t)
        assert w.ndim == 2, (gg, w.shape)
        dtype = "q8_0" if not Q4 else "q4_0"
        data = DP.quant_q8_0(w) if not Q4 else DP.quant_q4_0(w)
        tensors.append((df2p, dtype, w.shape[0], w.shape[1], data))
        blobs.append(data)
        print("mat %-55s %s [%d,%d] -> %s %.1f MB" % (df2p, gg, w.shape[0], w.shape[1], dtype, len(data)/1e6))

    def vec(df2p, gg):
        t = by_name[gg]
        w = load_gguf_tensor(g, fh, t).reshape(-1)
        tensors.append((df2p, "f32", int(w.size), 1, np.ascontiguousarray(w, np.float32).tobytes()))
        blobs.append(tensors[-1][4])
        print("vec %-55s %s [%d]" % (df2p, gg, w.size))

    fh = open(GGUF, "rb")
    mat("fc.weight", "fc.weight")
    vec("hidden_norm.weight", "enc.output_norm.weight")
    vec("norm.weight", "output_norm.weight")
    L = 5
    for l in range(L):
        p = "layers.%d." % l
        q = "blk.%d." % l
        mat(p + "attention_conv.kernel_projection.weight", q + "attn_conv_proj.weight")
        mat(p + "mlp_conv.kernel_projection.weight", q + "ffn_conv_proj.weight")
        mat(p + "self_attn.q_proj.weight", q + "attn_q.weight")
        mat(p + "self_attn.k_proj.weight", q + "attn_k.weight")
        mat(p + "self_attn.v_proj.weight", q + "attn_v.weight")
        mat(p + "self_attn.o_proj.weight", q + "attn_output.weight")
        mat(p + "mlp.gate_proj.weight", q + "ffn_gate.weight")
        mat(p + "mlp.up_proj.weight", q + "ffn_up.weight")
        mat(p + "mlp.down_proj.weight", q + "ffn_down.weight")
        vec(p + "input_layernorm.weight", q + "attn_norm.weight")
        vec(p + "post_attention_layernorm.weight", q + "ffn_norm.weight")
        vec(p + "self_attn.q_norm.weight", q + "attn_q_norm.weight")
        vec(p + "self_attn.k_norm.weight", q + "attn_k_norm.weight")
        vec(p + "attention_conv.base_kernel", q + "attn_conv_base")
        vec(p + "mlp_conv.base_kernel", q + "ffn_conv_base")
    mat("candidate_selector.hidden_projection.weight", "selector_hidden.weight")
    for n in ("predecessor", "successor"):
        t = by_name["selector_%s.weight" % n]
        w = load_gguf_tensor(g, fh, t)
        assert w.shape == (248320, 256), w.shape
        tensors.append(("candidate_selector.%s_codebook" % n, "q4_0", w.shape[0], w.shape[1], DP.quant_q4_0(w)))
        blobs.append(tensors[-1][4])
        print("cb   candidate_selector.%s_codebook [%d,%d] q4_0 %.1f MB" % (n, w.shape[0], w.shape[1], len(tensors[-1][4])/1e6))
    fh.close()

    meta = {
        "hidden": 2048, "layers": L, "heads": 16, "kv_heads": 2, "head_dim": 128, "inter": 6144,
        "window": 2048, "rope_theta": 10000000.0, "eps": 1e-06, "block": 8, "conv_group": 16,
        "conv_kernel": 2, "mask_token": 248077, "rank": 256, "top_k": 16,
        "taps": "20,24,28,32,36", "vocab": 248320,
        "source": "RadixArk/Qwen4-35B-A3B-Dflash2 via betelgeuse MXFP4 GGUF -> q4_0",
        "attention_mode": "causal", "tap_style": "block-input",
    }
    off = 0
    entries = []
    for name, dtype, rows, cols, data in tensors:
        off = (off + 255) & ~255
        entries.append((name, dtype, rows, cols, off, len(data)))
        off += len(data)
    lines = ["cfg %s %s" % (k, str(v).replace(" ", "_")) for k, v in meta.items()]
    for name, dtype, rows, cols, o, nbytes in entries:
        lines.append("t %s %s %d %d %d %d" % (name, dtype, rows, cols, o, nbytes))
    lines.append("end")
    js = ("\n".join(lines) + "\n").encode()
    js += b" " * ((-(len(js) + 12)) % 4096)
    with open(OUT, "wb") as o:
        o.write(b"DF2P" + struct.pack("<II", 1, len(js)) + js)
        base = o.tell()
        for (name, dtype, rows, cols, o2, nbytes), blob in zip(entries, blobs):
            o.seek(base + o2)
            o.write(blob)
    print("wrote %s: %d tensors, %.1f MB" % (OUT, len(entries), (base + off) / 1e6))


if __name__ == "__main__":
    main()
