"""Small NumPy oracles for Ling-3.3-flash; never in the serving path.

CSA follows the released BailingCSAIndexer before runtime FP8 packing. KDA
follows FLA's lower-bound gate and normalized-Q/K delta update. The oracles
check routing/numerics, not CUDA rounding or kernel throughput.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BailingCSAIndexer:
    heads: int = 32
    ratio: int = 4
    topk_tokens: int = 2048
    epsilon: float = 1e-6

    def pool_keys(self, raw_keys, gate_logits, offset_bias, cos, sin, norm_weight, norm_bias):
        """Close complete groups of projected keys within one segment.

        `cos`/`sin` give one value per interleaved RoPE pair at each token.
        Weight pooling is per channel, then LayerNorm (not RMSNorm), then
        interleaved RoPE on the leading lanes at each group's first position.
        """
        n = len(raw_keys) // self.ratio * self.ratio
        width = raw_keys.shape[-1]
        raw = raw_keys[:n].astype(np.float32).reshape(-1, self.ratio, width)
        gates = gate_logits[:n].astype(np.float32).reshape(raw.shape) + offset_bias
        exp = np.exp(gates - gates.max(axis=1, keepdims=True))
        pooled = (raw * (exp / exp.sum(axis=1, keepdims=True))).sum(axis=1)
        centered = pooled - pooled.mean(axis=-1, keepdims=True)
        keys = centered / np.sqrt((centered ** 2).mean(axis=-1, keepdims=True) + self.epsilon)
        keys = keys * norm_weight + norm_bias
        rot = 2 * cos.shape[-1]
        left, right = keys[:, :rot:2].copy(), keys[:, 1:rot:2].copy()
        anchors_cos, anchors_sin = cos[:n:self.ratio], sin[:n:self.ratio]
        keys[:, :rot:2] = left * anchors_cos - right * anchors_sin
        keys[:, 1:rot:2] = left * anchors_sin + right * anchors_cos
        return keys

    def select(self, query, head_weights, pooled_keys, *, segment_start: int, position: int) -> list[int]:
        """Causal token indices for one query after projection and RoPE.

        Index pages are relative to `segment_start` (packing/left padding).
        Only complete visible groups compete; the open group's visible tokens
        are extra. Stable ties make this oracle deterministic, not a GPU tie
        ordering promise. The result is in original token order (a keep mask).
        """
        if query.shape[0] != self.heads or head_weights.shape != (self.heads,):
            raise ValueError("query and weight heads must match the CSA indexer")
        complete, tail = divmod(position - segment_start + 1, self.ratio)
        budget = self.topk_tokens // self.ratio
        if complete <= budget:
            return list(range(segment_start, position + 1))
        dots = query.astype(np.float32) @ pooled_keys[:complete].astype(np.float32).T
        scores = head_weights.astype(np.float32) @ np.maximum(dots, 0)
        groups = sorted(np.argsort(-scores, kind="stable")[:budget].tolist())
        tokens = [segment_start + group * self.ratio + offset for group in groups for offset in range(self.ratio)]
        open_start = segment_start + complete * self.ratio
        return tokens + list(range(open_start, open_start + tail))


def kda_safe_gate(g, a_log, dt_bias, *, lower_bound: float = -5.0):
    """FP32 log-decay: lower_bound * sigmoid(exp(A_log) * (g + dt_bias))."""
    logits = np.exp(np.asarray(a_log, dtype=np.float32))[:, None] * (
        np.asarray(g, dtype=np.float32) + np.asarray(dt_bias, dtype=np.float32).reshape(g.shape[-2:])
    )
    # Separate signs algebraically so the sigmoid does not overflow in saturation.
    exponent = np.exp(-np.abs(logits))
    return np.float32(lower_bound) * np.where(logits >= 0, 1 / (1 + exponent), exponent / (1 + exponent))


def kda_recurrent_chunk(q, k, v, beta, log_decay, state):
    """Reference delta update for already L2-normalized q/k and sigmoid beta.

    Inputs are [T,H,K], [T,H,K], [T,H,V], [T,H], [T,H,K] and [H,K,V].
    A checkpoint can be restored at any exact prefix without retaining old K/V.
    """
    work = state.astype(np.float32, copy=True)
    outputs = []
    for qi, ki, vi, bi, gi in zip(q, k, v, beta, log_decay, strict=True):
        work *= np.exp(gi)[..., None]
        residual = vi - np.einsum("hk,hkv->hv", ki, work)
        work += ki[..., None] * (bi[:, None] * residual)[:, None, :]
        outputs.append(np.einsum("hk,hkv->hv", qi, work) * q.shape[-1] ** -0.5)
    return np.stack(outputs), work
