"""Single-stream, unpadded Qwen3.5 verification. Share affine Q4 weights, never attention reductions."""

from functools import cache
from pathlib import Path

import mlx.core as mx
from mlx.nn import silu
from mlx_lm.models.activations import swiglu
from mlx_lm.models.base import scaled_dot_product_attention
from mlx_lm.models.gated_delta import gated_delta_update

try:
    from mlx_lm.models.gated_delta import normalize_qk
except ImportError:  # mlx-lm before 0.32, which also applied eps differently
    def normalize_qk(q, k, *, inv_scale, eps):
        return inv_scale**2 * mx.fast.rms_norm(q, None, eps), inv_scale * mx.fast.rms_norm(k, None, eps)


@cache
def _metal_rows():
    return mx.fast.metal_kernel(
        name='splice_affine_rows', input_names=['x', 'w', 's', 'b'], output_names=['out'],
        source=Path(__file__).with_name('rows.metal').read_text(), compile_options={'math_mode': 'safe'},
    )


def row_entropies(logits):
    """Softmax entropy of each row in nats. Submit it with the argmax: the verify then pays no second round trip."""
    logits = logits.astype(mx.float32)
    logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    p = mx.exp(logp)
    return -mx.where(p > 0, p * logp, 0).sum(axis=-1)


def project(layer, x):
    batch, rows, width = x.shape
    n, packed = layer.weight.shape
    if (batch != 1 or width % 512 or n % 8 or width != packed * 8 or n * width >= 2**32
            or layer.mode != 'affine' or layer.group_size != 64 or layer.bits != 4
            or layer.get('bias') is not None or x.dtype != layer.scales.dtype):
        raise ValueError('expected aligned affine Q4 group-64 projections without an output bias')
    if not mx.metal.is_available():
        # omarchy-mlx selects the G17C word-subgroup batch kernel here. Gate its output as well.
        return mx.quantized_matmul(x, layer.weight, layer.scales, layer.biases, group_size=64, bits=4)
    return _metal_rows()(
        inputs=[x, layer.weight, layer.scales, layer.biases],
        template=[('R', rows), ('K', width), ('N', n), ('O', 4), ('T', x.dtype)],
        grid=(32, n // 4, 1), threadgroup=(32, 2, 1), output_shapes=[(1, rows, n)], output_dtypes=[x.dtype],
    )[0]


def _delta(a, x, state, checkpoints):
    rows = x.shape[1]
    conv = mx.concatenate([state[0], project(a.in_proj_qkv, x)], axis=1)
    z = project(a.in_proj_z, x).reshape(1, rows, a.num_v_heads, a.head_v_dim)
    alpha, beta = project(a.in_proj_a, x), project(a.in_proj_b, x)
    q, k, v = mx.split(silu(a.conv1d(conv)), [a.key_dim, 2 * a.key_dim], axis=-1)
    q, k = normalize_qk(q.reshape(1, rows, a.num_k_heads, a.head_k_dim),
                        k.reshape(1, rows, a.num_k_heads, a.head_k_dim), inv_scale=a.head_k_dim**-0.5, eps=1e-6)
    v = v.reshape(1, rows, a.num_v_heads, a.head_v_dim)
    outputs = []
    for i, checkpoint in enumerate(checkpoints):
        row = slice(i, i + 1)
        y, recurrent = gated_delta_update(q[:, row], k[:, row], v[:, row], alpha[:, row], beta[:, row],
                                          a.A_log, a.dt_bias, state[1], use_kernel=True)
        state[0] = mx.contiguous(conv[:, i + 1:i + a.conv_kernel_size])
        state[1] = recurrent
        checkpoint.append(state.cache.copy())
        outputs.append(y)
    state.advance(rows)
    return project(a.out_proj, a.norm(mx.concatenate(outputs, axis=1), z).reshape(1, rows, -1))


def _attention(a, x, state):
    rows = x.shape[1]
    q, gate = mx.split(project(a.q_proj, x).reshape(1, rows, a.num_attention_heads, -1), 2, axis=-1)
    shape = (1, rows, a.num_key_value_heads, -1)
    q = a.q_norm(q).transpose(0, 2, 1, 3)
    k = a.k_norm(project(a.k_proj, x).reshape(shape)).transpose(0, 2, 1, 3)
    v = project(a.v_proj, x).reshape(shape).transpose(0, 2, 1, 3)
    outputs = []
    for i in range(rows):
        row = slice(i, i + 1)
        query = a.rope(q[:, :, row], offset=state.offset)
        key = a.rope(k[:, :, row], offset=state.offset)
        keys, values = state.update_and_fetch(key, v[:, :, row])
        y = scaled_dot_product_attention(query, keys, values, cache=state, scale=a.scale, mask=None)
        outputs.append(y.reshape(1, 1, -1))
    return project(a.o_proj, mx.concatenate(outputs, axis=1) * mx.sigmoid(gate.reshape(1, rows, -1)))


def exact_rows(model, ids, cache):
    """Return all logits and the recurrent states immediately after each input, including the anchor."""
    lm = model.language_model
    net = lm.model
    if lm.args.num_experts or not 2 <= len(ids) <= 8 or lm.training:
        raise ValueError('requires an inference-mode dense Qwen3.5 model and two to eight rows')
    checkpoints = [[] for _ in ids]
    x = net.embed_tokens(mx.array([ids], dtype=mx.uint32))
    for layer, state in zip(net.layers, cache, strict=True):
        h = layer.input_layernorm(x)
        if layer.is_linear:
            if state.left_padding is not None or state.lengths is not None or state[0] is None:
                raise ValueError('requires one unpadded stream with a prefilled cache')
            x = x + _delta(layer.linear_attn, h, state, checkpoints)
        else:
            x = x + _attention(layer.self_attn, h, state)
        h = layer.post_attention_layernorm(x)
        mlp = layer.mlp
        x = x + project(mlp.down_proj, swiglu(project(mlp.gate_proj, h), project(mlp.up_proj, h)))
    head = net.embed_tokens if lm.args.tie_word_embeddings else lm.lm_head
    return project(head, net.norm(x)), checkpoints
