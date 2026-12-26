"""Facts of a DSpark drafter, read from GGUF headers. llama.cpp runs the drafter itself (`draft-dspark`).

A DSpark drafter (arXiv:2607.05147) reads the target's hidden state after a few of its layers, proposes a block of
tokens in one pass, and corrects each token for the one before it with a small Markov head.

Which layers it reads ("taps") was decided when it was trained, so it is read from the file and never assumed. On
hybrid targets, which have full attention in only some layers, the published drafters differ:
Ling-3.3-flash-dspark reads the last three full-attention layers, MiniCPM-V-4.7-1B-DSpark the first five, and
LFM2.5-1.2B-Instruct-DSpark four full-attention layers and one convolution.
"""

from __future__ import annotations


def draft_len(meta: dict) -> int:
    """The most tokens the drafter proposes in one pass; 0 when the header does not say.

    The block holds one slot for the token before the draft unless the drafter samples from that slot too."""
    arch = meta.get("general.architecture", "")
    block = meta.get(f"{arch}.block_size", 0)
    if type(block) is not int or block < 1:
        return 0
    return block if meta.get(f"{arch}.sample_from_anchor", True) else block - 1


def taps(meta: dict) -> list[int]:
    """The target layers (from 0) whose output the drafter reads. GGUF counts the layers executed before a tap."""
    return [n - 1 for n in meta.get(f"{meta.get('general.architecture', '')}.target_layers", [])]


def full_attention_layers(meta: dict) -> list[int]:
    """The layers (from 0) of a target that hold a K/V cache; the rest are recurrent or convolutions."""
    arch = meta["general.architecture"]
    layers = range(meta[f"{arch}.block_count"])
    recurrent = meta.get(f"{arch}.attention.recurrent_layers")
    if isinstance(recurrent, list):
        return [i for i in layers if not recurrent[i]]
    heads = meta.get(f"{arch}.attention.head_count_kv")
    if isinstance(heads, list):
        return [i for i in layers if heads[i]]
    every = meta.get(f"{arch}.full_attention_interval", 1)
    return [i for i in layers if (i + 1) % every == 0]


def tap_layout(tapped: list[int], full: list[int]) -> str:
    """How the taps sit on the target's full-attention layers, in words for a receipt."""
    if tapped and tapped == full[-len(tapped):]:
        return f"the last {len(tapped)} full-attention layers"
    return f"{len(set(tapped) & set(full))} of {len(tapped)} on full-attention layers"
