"""Batch-64 speculative draft-tree pruner for Hailo-10H NPU (`a16_w16`) via hailo-hub.

Scores up to 64 candidate draft branches across heterogeneous drafters
(ngram, MTP, DFlash2, convcache) in a single USB `CMD_INFER` round-trip,
then prunes to top-K highest-yield branches while preserving root/parent
tree connectivity and failing open to the CPU FP32 reference on any hub fault.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from .hailo import DEFAULT_HAILO_TIMEOUT_MS, HailoHubClient, HailoUnavailable

TREE_MAX_BRANCHES = 64
TREE_FEAT_DIM = 64
TREE_HIDDEN_DIM = 32
TREE_PRUNER_SLOT = 'draft_tree_pruner'
TREE_PRUNER_SOURCES = ('ngram', 'mtp', 'dflash2', 'convcache')
_SOURCE_INDEX = {name: i for i, name in enumerate(TREE_PRUNER_SOURCES)}

DFC_TREE_PRUNER_SCRIPT = (
    'model_optimization_flavor(compression_level=0)\n'
    'quantization_param(input_layer1, precision_mode=a16_w16)\n'
    'quantization_param([conv1, conv2], precision_mode=a16_w16)\n'
)


@dataclass(frozen=True)
class CandidateBranch:
    """One candidate node/branch in a speculative draft tree."""

    branch_id: int
    parent_id: int | None = None
    token_id: int = 0
    source: str = 'mtp'
    log_prob: float = -1.0
    depth: int = 0
    prefix_match_len: int = 0
    token_recurrence: float = 0.0
    local_entropy: float = 1.0
    sibling_rank: int = 0
    parent_score: float = 0.0
    length_ratio: float = 1.0
    tokens: tuple[int, ...] = ()


@dataclass(frozen=True)
class TreePrunerWeights:
    """FP32 Conv1x1 weights for the 64 -> 32 -> 1 draft-tree pruner MLP."""

    w1: np.ndarray  # (32, 64, 1, 1)
    b1: np.ndarray  # (32,)
    w2: np.ndarray  # (1, 32, 1, 1)
    b2: np.ndarray  # (1,)

    def as_dict(self) -> dict[str, np.ndarray]:
        return {'w1': self.w1, 'b1': self.b1, 'w2': self.w2, 'b2': self.b2}


@dataclass(frozen=True)
class TreePruneResult:
    """Pruned candidate branches with connectivity preserved and backend telemetry."""

    kept: tuple[CandidateBranch, ...]
    kept_indices: tuple[int, ...]
    scores: np.ndarray
    backend: str
    infer_us: int
    fallback_reason: str | None = None


def _coerce_weights(weights: TreePrunerWeights | Mapping[str, np.ndarray]) -> TreePrunerWeights:
    if isinstance(weights, TreePrunerWeights):
        w1, b1, w2, b2 = weights.w1, weights.b1, weights.w2, weights.b2
    elif isinstance(weights, Mapping):
        try:
            w1 = weights['w1']
            b1 = weights['b1']
            w2 = weights['w2']
            b2 = weights['b2']
        except KeyError as exc:
            raise ValueError(f'missing tree pruner weight tensor: {exc}') from exc
    else:
        raise TypeError(f'expected TreePrunerWeights or mapping, got {type(weights).__name__}')

    w1_a = np.asarray(w1, dtype=np.float32)
    b1_a = np.asarray(b1, dtype=np.float32)
    w2_a = np.asarray(w2, dtype=np.float32)
    b2_a = np.asarray(b2, dtype=np.float32)

    if w1_a.shape == (TREE_HIDDEN_DIM, TREE_FEAT_DIM):
        w1_a = w1_a[:, :, None, None]
    if w2_a.shape == (1, TREE_HIDDEN_DIM):
        w2_a = w2_a[:, :, None, None]

    if w1_a.shape != (TREE_HIDDEN_DIM, TREE_FEAT_DIM, 1, 1):
        raise ValueError(f'w1 shape must be (32, 64, 1, 1), got {w1_a.shape}')
    if b1_a.shape != (TREE_HIDDEN_DIM,):
        raise ValueError(f'b1 shape must be (32,), got {b1_a.shape}')
    if w2_a.shape != (1, TREE_HIDDEN_DIM, 1, 1):
        raise ValueError(f'w2 shape must be (1, 32, 1, 1), got {w2_a.shape}')
    if b2_a.shape != (1,):
        raise ValueError(f'b2 shape must be (1,), got {b2_a.shape}')
    for name, arr in (('w1', w1_a), ('b1', b1_a), ('w2', w2_a), ('b2', b2_a)):
        if not np.isfinite(arr).all():
            raise ValueError(f'{name} must be finite')

    return TreePrunerWeights(
        w1=np.ascontiguousarray(w1_a, dtype=np.float32),
        b1=np.ascontiguousarray(b1_a, dtype=np.float32),
        w2=np.ascontiguousarray(w2_a, dtype=np.float32),
        b2=np.ascontiguousarray(b2_a, dtype=np.float32),
    )


def _check_finite(val: float, name: str) -> float:
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f'{name} must be finite, got {val!r}')
    return f


def featurize_candidate_branches(
    branches: Sequence[CandidateBranch],
    *,
    context_entropy: float = 1.0,
    accept_ema: float = 0.5,
) -> np.ndarray:
    """Build strictly causal `(N, 64)` float32 features for candidate draft branches."""
    ctx_ent = _check_finite(context_entropy, 'context_entropy')
    acc_ema = float(np.clip(_check_finite(accept_ema, 'accept_ema'), 0.0, 1.0))

    n = len(branches)
    if n == 0:
        return np.zeros((0, TREE_FEAT_DIM), dtype=np.float32)

    feats = np.zeros((n, TREE_FEAT_DIM), dtype=np.float32)
    log_probs = np.empty(n, dtype=np.float32)
    parent_scores = np.empty(n, dtype=np.float32)
    local_ents = np.empty(n, dtype=np.float32)
    depths = np.empty(n, dtype=np.float32)

    sib_counts: dict[int | None, int] = {}
    child_counts: dict[int, int] = {}
    for b in branches:
        sib_counts[b.parent_id] = sib_counts.get(b.parent_id, 0) + 1
        if b.parent_id is not None:
            child_counts[b.parent_id] = child_counts.get(b.parent_id, 0) + 1

    for i, b in enumerate(branches):
        lp = _check_finite(b.log_prob, 'log_prob')
        ps = _check_finite(b.parent_score, 'parent_score')
        le = max(0.0, _check_finite(b.local_entropy, 'local_entropy'))
        rec = max(0.0, _check_finite(b.token_recurrence, 'token_recurrence'))
        lr = max(0.0, _check_finite(b.length_ratio, 'length_ratio'))
        depth = int(b.depth)
        prefix_len = int(b.prefix_match_len)
        sib_rank = int(b.sibling_rank)
        if depth < 0 or prefix_len < 0 or sib_rank < 0:
            raise ValueError('depth, prefix_match_len, and sibling_rank must be >= 0')

        log_probs[i] = lp
        parent_scores[i] = ps
        local_ents[i] = le
        depths[i] = float(depth)

        # [0..3]: source one-hot (ngram / mtp / dflash2 / convcache).
        src_idx = _SOURCE_INDEX.get(b.source.lower())
        if src_idx is not None:
            feats[i, src_idx] = 1.0

        lp_clip = max(-16.0, min(0.0, lp))
        prob = math.exp(lp_clip)
        inv_depth = 1.0 / (1.0 + depth)
        inv_ent = 1.0 / (1.0 + le)
        inv_rank = 1.0 / (1.0 + sib_rank)

        # [4..18]: primary per-branch drafter signals.
        feats[i, 4] = lp_clip / 4.0
        feats[i, 5] = prob
        feats[i, 6] = min(2.0, depth / 16.0)
        feats[i, 7] = inv_depth
        feats[i, 8] = 1.0 if b.parent_id is None else 0.0
        feats[i, 9] = min(2.0, prefix_len / 16.0)
        feats[i, 10] = min(2.0, math.log1p(prefix_len) / 4.0)
        feats[i, 11] = min(2.0, rec / 8.0)
        feats[i, 12] = min(2.0, math.log1p(rec) / 3.0)
        feats[i, 13] = min(2.0, le / 8.0)
        feats[i, 14] = inv_ent
        feats[i, 15] = min(2.0, sib_rank / 8.0)
        feats[i, 16] = inv_rank
        feats[i, 17] = max(-4.0, min(4.0, ps / 4.0))
        feats[i, 18] = min(2.0, lr / 2.0)

        # [19..29]: context coupling and expected-yield interactions.
        feats[i, 19] = min(2.0, max(0.0, ctx_ent) / 8.0)
        feats[i, 20] = acc_ema
        feats[i, 21] = max(-2.0, min(2.0, (le - ctx_ent) / 8.0))
        feats[i, 22] = prob * acc_ema
        feats[i, 23] = prob * (acc_ema ** min(depth, 16))
        feats[i, 24] = max(-4.0, min(4.0, (lp_clip - ps) / 4.0))
        feats[i, 25] = (lp_clip * inv_depth) / 4.0
        feats[i, 26] = min(4.0, prefix_len * inv_depth)
        feats[i, 27] = min(4.0, rec * inv_ent)
        feats[i, 28] = prob * inv_rank
        feats[i, 29] = min(2.0, lr * acc_ema)

        # [30..41]: source-conditioned interactions.
        if src_idx is not None:
            feats[i, 30 + src_idx] = acc_ema
            feats[i, 34 + src_idx] = prob
            feats[i, 38 + src_idx] = inv_ent

        # [46..47]: causal proposal-tree fanout structure.
        feats[i, 46] = min(2.0, sib_counts[b.parent_id] / 8.0)
        feats[i, 47] = min(2.0, child_counts.get(b.branch_id, 0) / 8.0)

        # [48..62]: bounded deterministic token/depth harmonic embedding.
        tok_phase = float((int(b.token_id) * 2654435761) & 0xFFFF) / 65536.0 * (2.0 * math.pi)
        for k in range(15):
            angle = tok_phase * (1.0 + 0.5 * (k // 2)) + 0.35 * depth + 0.25 * k
            feats[i, 48 + k] = math.sin(angle) if (k % 2 == 0) else math.cos(angle)
        feats[i, 63] = 1.0

    # [42..45]: batch-relative causal statistics across the candidate pool.
    lp_std = float(np.std(log_probs)) + 1e-3
    ps_std = float(np.std(parent_scores)) + 1e-3
    le_std = float(np.std(local_ents)) + 1e-3
    max_depth = max(float(depths.max()), 1.0)
    feats[:, 42] = np.clip((log_probs - float(log_probs.mean())) / lp_std, -3.0, 3.0) / 3.0
    feats[:, 43] = np.clip((parent_scores - float(parent_scores.mean())) / ps_std, -3.0, 3.0) / 3.0
    feats[:, 44] = np.clip((local_ents - float(local_ents.mean())) / le_std, -3.0, 3.0) / 3.0
    feats[:, 45] = depths / max_depth
    return feats


def tree_pruner_mlp_forward(
    x: np.ndarray,
    weights: TreePrunerWeights | Mapping[str, np.ndarray],
) -> np.ndarray:
    """Pure NumPy FP32 reference for the 64 -> 32 -> 1 Conv1x1 + ReLU + Conv1x1 MLP.

    Accepts:
      - `(N, 64)` feature matrix -> returns `(N,)` float32 scores
      - `(B, 64, 1, 64)` NHWC tensor -> returns `(B, 64, 1, 1)` float32 tensor
      - `(B, 64, 64, 1)` NCHW tensor -> returns `(B, 1, 64, 1)` float32 tensor
    """
    w = _coerce_weights(weights)
    arr = np.asarray(x, dtype=np.float32)
    w1 = w.w1[:, :, 0, 0]  # (32, 64)
    w2 = w.w2[:, :, 0, 0]  # (1, 32)

    if arr.ndim == 2 and arr.shape[1] == TREE_FEAT_DIM:
        h = np.maximum(arr @ w1.T + w.b1, 0.0)
        return (h @ w2.T + w.b2).reshape(-1).astype(np.float32)

    if arr.ndim == 4 and arr.shape[1:] == (TREE_MAX_BRANCHES, 1, TREE_FEAT_DIM):
        # NHWC: (B, 64, 1, 64) -> (B, 64, 1, 1)
        flat = arr.reshape(-1, TREE_FEAT_DIM)
        h = np.maximum(flat @ w1.T + w.b1, 0.0)
        y = h @ w2.T + w.b2
        return y.reshape(arr.shape[0], TREE_MAX_BRANCHES, 1, 1).astype(np.float32)

    if arr.ndim == 4 and arr.shape[1:] == (TREE_FEAT_DIM, TREE_MAX_BRANCHES, 1):
        # NCHW: (B, 64, 64, 1) -> (B, 1, 64, 1)
        nhwc = np.transpose(arr, (0, 2, 3, 1))
        y_nhwc = tree_pruner_mlp_forward(nhwc, w)
        return np.transpose(y_nhwc, (0, 3, 1, 2)).astype(np.float32)

    raise ValueError(
        f'expected shape (N, {TREE_FEAT_DIM}), (B, {TREE_MAX_BRANCHES}, 1, {TREE_FEAT_DIM}), '
        f'or (B, {TREE_FEAT_DIM}, {TREE_MAX_BRANCHES}, 1), got {arr.shape}'
    )


def _synthetic_tree_batch(rng: np.random.Generator) -> tuple[list[CandidateBranch], float, float]:
    ctx_ent = float(rng.uniform(0.15, 4.5))
    acc_ema = float(rng.uniform(0.15, 0.95))
    branches: list[CandidateBranch] = []
    n_roots = int(rng.integers(2, 7))
    parent_scores: dict[int, float] = {}
    depths: dict[int, int] = {}
    sib_counter: dict[int | None, int] = {}

    for bid in range(TREE_MAX_BRANCHES):
        if bid < n_roots:
            parent_id = None
            depth = 0
            p_score = 0.0
        else:
            parent_id = int(rng.integers(0, bid))
            depth = min(12, depths[parent_id] + 1)
            p_score = parent_scores[parent_id]
        sib_rank = sib_counter.get(parent_id, 0)
        sib_counter[parent_id] = sib_rank + 1
        source = TREE_PRUNER_SOURCES[int(rng.integers(0, len(TREE_PRUNER_SOURCES)))]
        log_prob = float(-rng.exponential(0.8 + 0.15 * depth + 0.2 * sib_rank))
        log_prob = max(-12.0, log_prob)
        prefix_len = int(rng.poisson(4.0 if source in ('ngram', 'convcache') else 1.2))
        recurrence = float(rng.exponential(2.5 if source in ('ngram', 'convcache') else 0.7))
        local_ent = float(np.clip(ctx_ent + rng.normal(0.0, 0.6), 0.05, 6.0))
        length_ratio = float(np.clip((depth + 1) / float(rng.integers(4, 12)), 0.1, 2.5))
        cum_score = max(-14.0, p_score + log_prob)
        parent_scores[bid] = cum_score
        depths[bid] = depth
        branches.append(
            CandidateBranch(
                branch_id=bid,
                parent_id=parent_id,
                token_id=int(rng.integers(0, 65536)),
                source=source,
                log_prob=log_prob,
                depth=depth,
                prefix_match_len=prefix_len,
                token_recurrence=recurrence,
                local_entropy=local_ent,
                sibling_rank=sib_rank,
                parent_score=p_score,
                length_ratio=length_ratio,
            )
        )
    return branches, ctx_ent, acc_ema


def build_tree_pruner_weights_and_calib(
    *,
    n_samples: int = 1024,
    seed: int = 20261231,
) -> tuple[TreePrunerWeights, np.ndarray]:
    """Generate deterministic `(n_samples, 64, 1, 64)` NHWC calibration set and fitted MLP weights."""
    if n_samples < 1:
        raise ValueError('n_samples must be >= 1')
    rng = np.random.default_rng(seed)
    batches = np.empty((n_samples, TREE_MAX_BRANCHES, 1, TREE_FEAT_DIM), dtype=np.float32)
    for i in range(n_samples):
        branches, ctx_ent, acc_ema = _synthetic_tree_batch(rng)
        batches[i, :, 0, :] = featurize_candidate_branches(
            branches, context_entropy=ctx_ent, accept_ema=acc_ema,
        )

    fit_count = min(n_samples, 256)
    flat_x = batches[:fit_count].reshape(-1, TREE_FEAT_DIM)
    # Yield target: high acceptance probability, discounted depth yield, prefix/recurrence
    # support, sharp local entropy, strong parent score, low sibling rank, source alignment.
    target = (
        1.25 * flat_x[:, 5]      # draft probability
        + 0.70 * flat_x[:, 4]    # normalized log_prob
        + 0.85 * flat_x[:, 23]   # depth-discounted expected acceptance
        + 0.55 * flat_x[:, 17]   # parent score
        + 0.45 * flat_x[:, 10]   # log prefix match length
        + 0.35 * flat_x[:, 12]   # log token recurrence
        + 0.40 * flat_x[:, 14]   # inverse local entropy
        + 0.35 * flat_x[:, 16]   # inverse sibling rank
        + 0.25 * flat_x[:, 28]   # rank-weighted probability
        + 0.20 * flat_x[:, 29]   # expected yield length
        + 0.30 * flat_x[:, 42]   # batch-relative log-prob advantage
        + 0.15 * flat_x[:, 36]   # dflash2 * prob
        + 0.15 * flat_x[:, 37]   # convcache * prob
        - 0.35 * flat_x[:, 6]    # depth penalty
        - 0.25 * flat_x[:, 13]   # high local entropy penalty
        - 0.20 * flat_x[:, 15]   # sibling rank penalty
    ).astype(np.float32)

    # First layer random projection with positive bias for well-conditioned ReLU coverage,
    # second layer closed-form ridge readout for tight dynamic range under a16_w16 quantization.
    # Use a separate deterministic RNG so weights are bit-identical for any n_samples >= 256.
    w_rng = np.random.default_rng(seed + 1)
    w1 = w_rng.normal(0.0, 0.18, (TREE_HIDDEN_DIM, TREE_FEAT_DIM)).astype(np.float32)
    b1 = np.full(TREE_HIDDEN_DIM, 0.15, dtype=np.float32)
    h1 = np.maximum(flat_x @ w1.T + b1, 0.0)
    aug = np.concatenate([h1, np.ones((len(h1), 1), dtype=np.float32)], axis=1)
    gram = aug.T @ aug + 2.0 * np.eye(aug.shape[1], dtype=np.float32)
    sol = np.linalg.solve(gram, aug.T @ target).astype(np.float32)
    w2 = sol[:TREE_HIDDEN_DIM].reshape(1, TREE_HIDDEN_DIM)
    b2 = sol[TREE_HIDDEN_DIM:TREE_HIDDEN_DIM + 1].reshape(1)

    weights = TreePrunerWeights(
        w1=np.ascontiguousarray(w1[:, :, None, None], dtype=np.float32),
        b1=np.ascontiguousarray(b1, dtype=np.float32),
        w2=np.ascontiguousarray(w2[:, :, None, None], dtype=np.float32),
        b2=np.ascontiguousarray(b2, dtype=np.float32),
    )
    return weights, batches


@lru_cache(maxsize=1)
def default_tree_pruner_weights() -> TreePrunerWeights:
    """Deterministic cached FP32 weights for `draft_tree_pruner` (matches 1024-sample compile)."""
    weights, _ = build_tree_pruner_weights_and_calib(n_samples=256, seed=20261231)
    return weights


def export_tree_pruner_onnx(
    path: str | Path,
    weights: TreePrunerWeights | Mapping[str, np.ndarray],
    *,
    atol: float = 1e-4,
) -> dict[str, Any]:
    """Export 64 -> 32 -> 1 Conv1x1 MLP ONNX (opset 13, ir_version=8) and verify FP32 parity."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    w = _coerce_weights(weights)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    in_edge = helper.make_tensor_value_info(
        'branches', TensorProto.FLOAT, [1, TREE_FEAT_DIM, TREE_MAX_BRANCHES, 1],
    )
    out_edge = helper.make_tensor_value_info(
        'branch_scores', TensorProto.FLOAT, [1, 1, TREE_MAX_BRANCHES, 1],
    )
    inits = [numpy_helper.from_array(arr, name) for name, arr in w.as_dict().items()]
    nodes = [
        helper.make_node('Conv', ['branches', 'w1', 'b1'], ['c1'], name='conv1', kernel_shape=[1, 1]),
        helper.make_node('Relu', ['c1'], ['r1'], name='relu1'),
        helper.make_node('Conv', ['r1', 'w2', 'b2'], ['branch_scores'], name='conv2', kernel_shape=[1, 1]),
    ]
    graph = helper.make_graph(nodes, TREE_PRUNER_SLOT, [in_edge], [out_edge], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)], ir_version=8)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, os.fspath(out_path))

    # Verify ONNX graph matches pure NumPy FP32 reference via onnxruntime (or ReferenceEvaluator).
    rng = np.random.default_rng(7)
    sample_nchw = rng.normal(0.0, 0.5, (1, TREE_FEAT_DIM, TREE_MAX_BRANCHES, 1)).astype(np.float32)
    expected = tree_pruner_mlp_forward(sample_nchw, w)

    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(os.fspath(out_path), providers=['CPUExecutionProvider'])
        actual = np.asarray(sess.run(None, {'branches': sample_nchw})[0], dtype=np.float32)
        evaluator = f'onnxruntime-{ort.__version__}'
    except ImportError:
        from onnx.reference import ReferenceEvaluator

        ref_eval = ReferenceEvaluator(os.fspath(out_path))
        actual = np.asarray(ref_eval.run(None, {'branches': sample_nchw})[0], dtype=np.float32)
        evaluator = 'onnx-reference'

    diff = np.abs(actual - expected)
    max_err = float(diff.max())
    mean_err = float(diff.mean())
    passed = bool(np.isfinite(actual).all() and actual.shape == expected.shape and max_err <= atol)
    if not passed:
        raise ValueError(
            f'ONNX parity failed for {out_path.name}: max_err={max_err:.6g} > {atol} '
            f'shape={actual.shape} vs {expected.shape}'
        )
    return {
        'onnx_path': os.fspath(out_path),
        'onnx_sha256': sha256(out_path.read_bytes()).hexdigest(),
        'opset': 13,
        'ir_version': 8,
        'evaluator': evaluator,
        'max_abs_err': max_err,
        'mean_abs_err': mean_err,
        'passed': passed,
    }


def compile_tree_pruner_hef(
    onnx_path: str | Path,
    calib: np.ndarray | str | Path,
    out_hef: str | Path,
) -> dict[str, Any]:
    """Compile `draft_tree_pruner` ONNX to a Hailo-10H `a16_w16` HEF via Hailo DFC."""
    from hailo_sdk_client import ClientRunner

    onnx_file = Path(onnx_path)
    if not onnx_file.is_file():
        raise FileNotFoundError(f'ONNX file not found: {onnx_file}')

    calib_arr = np.load(calib) if isinstance(calib, (str, Path)) else np.asarray(calib)
    calib_arr = np.asarray(calib_arr, dtype=np.float32)
    if calib_arr.ndim == 3 and calib_arr.shape[1:] == (TREE_MAX_BRANCHES, TREE_FEAT_DIM):
        calib_arr = calib_arr[:, :, None, :]
    if calib_arr.ndim != 4 or calib_arr.shape[1:] != (TREE_MAX_BRANCHES, 1, TREE_FEAT_DIM) or len(calib_arr) == 0:
        raise ValueError(
            f'calib must have shape (N, {TREE_MAX_BRANCHES}, 1, {TREE_FEAT_DIM}) with N > 0, '
            f'got {calib_arr.shape}'
        )
    if not np.isfinite(calib_arr).all():
        raise ValueError('calib must be finite')

    calib_size = int(len(calib_arr))
    batch_size = min(64, calib_size)
    script = (
        f'model_optimization_config(calibration, batch_size={batch_size}, calibset_size={calib_size})\n'
        + DFC_TREE_PRUNER_SCRIPT
    )
    runner = ClientRunner(hw_arch='hailo10h')
    runner.translate_onnx_model(os.fspath(onnx_file), TREE_PRUNER_SLOT)
    runner.load_model_script(script)
    runner.optimize(np.ascontiguousarray(calib_arr, dtype=np.float32))
    hef = runner.compile()

    out_path = Path(out_hef)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(hef)
    return {
        'hef_path': os.fspath(out_path),
        'hef_bytes': len(hef),
        'hef_sha256': sha256(hef).hexdigest(),
        'hw_arch': 'hailo10h',
        'precision_mode': 'a16_w16',
        'calib_samples': int(len(calib_arr)),
    }


def select_pruned_branches(
    branches: Sequence[CandidateBranch],
    scores: np.ndarray,
    *,
    keep_k: int = 8,
) -> tuple[tuple[CandidateBranch, ...], tuple[int, ...]]:
    """Select up to `keep_k` highest-yield branches with full root/parent closure.

    Guarantees:
      1. `len(kept) <= keep_k`.
      2. If any branch `b` is kept and its `parent_id` exists in `branches`,
         its parent (and full ancestor chain) is also kept.
      3. Deterministic tie-breaking via `(-score, depth, branch_id, index)`.
      4. Output is ordered topologically so every parent precedes its children.
    """
    if keep_k < 0:
        raise ValueError(f'keep_k must be >= 0, got {keep_k}')
    n = len(branches)
    score_arr = np.asarray(scores, dtype=np.float32).reshape(-1)
    if len(score_arr) != n:
        raise ValueError(f'scores length ({len(score_arr)}) != branches length ({n})')
    if n > 0 and not np.isfinite(score_arr).all():
        raise ValueError('scores must be finite')
    if n == 0 or keep_k == 0:
        return (), ()

    id_to_idx: dict[int, int] = {}
    for idx, b in enumerate(branches):
        if b.branch_id in id_to_idx:
            raise ValueError(f'duplicate branch_id in candidate tree: {b.branch_id}')
        id_to_idx[b.branch_id] = idx

    # Precompute root-to-node ancestor index chains and guard against cyclic parent links.
    chains: list[list[int]] = []
    for idx in range(n):
        chain: list[int] = []
        seen: set[int] = set()
        cur: int | None = idx
        while cur is not None:
            if cur in seen:
                raise ValueError(f'cyclic parent_id chain involving branch_id={branches[cur].branch_id}')
            seen.add(cur)
            chain.append(cur)
            pid = branches[cur].parent_id
            cur = id_to_idx.get(pid) if pid is not None else None
        chain.reverse()
        chains.append(chain)

    def _priority(idx: int) -> tuple[float, int, int, int]:
        b = branches[idx]
        return (-float(score_arr[idx]), int(b.depth), int(b.branch_id), idx)

    if keep_k >= n:
        selected = set(range(n))
    else:
        selected = set()
        for idx in sorted(range(n), key=_priority):
            missing = [anc for anc in chains[idx] if anc not in selected]
            if len(selected) + len(missing) <= keep_k:
                selected.update(missing)
                if len(selected) == keep_k:
                    break

    # Topological output order: ancestor depth first, then deterministic score priority.
    ordered_indices = tuple(
        sorted(selected, key=lambda idx: (len(chains[idx]), _priority(idx)))
    )
    kept = tuple(branches[idx] for idx in ordered_indices)
    return kept, ordered_indices


class NpuDraftTreePruner:
    """Batch-64 speculative draft-tree pruner backed by Hailo-10H via `hailo-hub`."""

    def __init__(
        self,
        *,
        sock_path: str | Path | None = None,
        slot: str = TREE_PRUNER_SLOT,
        timeout_ms: int = DEFAULT_HAILO_TIMEOUT_MS,
        keep_k: int = 8,
        weights: TreePrunerWeights | Mapping[str, np.ndarray] | None = None,
        client: HailoHubClient | None = None,
        fail_open: bool = True,
    ) -> None:
        if keep_k < 0:
            raise ValueError(f'keep_k must be >= 0, got {keep_k}')
        self.slot = slot
        self.timeout_ms = int(timeout_ms)
        self.keep_k = int(keep_k)
        self.fail_open = bool(fail_open)
        self.weights = _coerce_weights(weights) if weights is not None else default_tree_pruner_weights()
        self.client = client if client is not None else HailoHubClient(sock_path, timeout_ms=self.timeout_ms)
        self.hub_calls = 0
        self.cpu_fallback_calls = 0
        self.last_backend: str = 'idle'
        self.last_infer_us: int = 0
        self.last_fallback_reason: str | None = None
        self.last_scores: np.ndarray | None = None

    def _score_via_hub(self, feats: np.ndarray) -> tuple[np.ndarray, int]:
        n = len(feats)
        out = np.empty(n, dtype=np.float32)
        total_us = 0
        expected_bytes = TREE_MAX_BRANCHES * 4
        buf = np.zeros((1, TREE_MAX_BRANCHES, 1, TREE_FEAT_DIM), dtype='<f4')

        for start in range(0, n, TREE_MAX_BRANCHES):
            chunk = feats[start:start + TREE_MAX_BRANCHES]
            count = len(chunk)
            buf.fill(0.0)
            buf[0, :count, 0, :] = chunk
            raw, infer_us = self.client.hub_infer(self.slot, buf, timeout_ms=self.timeout_ms)
            if len(raw) != expected_bytes:
                raise ValueError(
                    f'unexpected {self.slot} output bytes: got {len(raw)}, expected {expected_bytes}'
                )
            scores = np.frombuffer(raw, dtype='<f4').reshape(TREE_MAX_BRANCHES)[:count]
            if not np.isfinite(scores).all():
                raise ValueError(f'non-finite scores from hailo-hub slot {self.slot!r}')
            out[start:start + count] = scores
            total_us += int(infer_us)
        return out, total_us

    def score_branches(
        self,
        branches: Sequence[CandidateBranch],
        *,
        context_entropy: float = 1.0,
        accept_ema: float = 0.5,
    ) -> tuple[np.ndarray, str, int, str | None]:
        """Score candidate branches in one batch-64 USB call, failing open to CPU FP32."""
        feats = featurize_candidate_branches(
            branches, context_entropy=context_entropy, accept_ema=accept_ema,
        )
        if len(feats) == 0:
            empty = np.empty((0,), dtype=np.float32)
            self.last_backend = 'empty'
            self.last_infer_us = 0
            self.last_fallback_reason = None
            self.last_scores = empty
            return empty, 'empty', 0, None

        try:
            scores, infer_us = self._score_via_hub(feats)
            self.hub_calls += 1
            self.last_backend = 'hailo-hub'
            self.last_infer_us = infer_us
            self.last_fallback_reason = None
            self.last_scores = scores
            return scores, 'hailo-hub', infer_us, None
        except (HailoUnavailable, TimeoutError, RuntimeError, OSError, ValueError) as exc:
            if not self.fail_open:
                raise
            reason = f'hailo-hub fallback: {exc}'
            scores = tree_pruner_mlp_forward(feats, self.weights)
            self.cpu_fallback_calls += 1
            self.last_backend = 'cpu'
            self.last_infer_us = 0
            self.last_fallback_reason = reason
            self.last_scores = scores
            return scores, 'cpu', 0, reason

    def prune(
        self,
        branches: Sequence[CandidateBranch],
        *,
        keep_k: int | None = None,
        context_entropy: float = 1.0,
        accept_ema: float = 0.5,
    ) -> TreePruneResult:
        """Score and prune candidate branches to top-K while preserving tree connectivity."""
        budget = self.keep_k if keep_k is None else int(keep_k)
        scores, backend, infer_us, reason = self.score_branches(
            branches, context_entropy=context_entropy, accept_ema=accept_ema,
        )
        kept, kept_indices = select_pruned_branches(branches, scores, keep_k=budget)
        return TreePruneResult(
            kept=kept,
            kept_indices=kept_indices,
            scores=scores,
            backend=backend,
            infer_us=infer_us,
            fallback_reason=reason,
        )
