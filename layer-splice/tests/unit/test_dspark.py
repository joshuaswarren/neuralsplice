"""The headers below are those of the published GGUF files; Ling's lists are from its config.json (it has no GGUF)."""

import pytest

from layersplice import dspark

LFM_DRAFT = {"general.architecture": "dflash", "dflash.block_size": 9, "dflash.target_layers": [3, 6, 9, 12, 15]}
LFM = {"general.architecture": "lfm2", "lfm2.block_count": 16,
       "lfm2.attention.head_count_kv": [0, 0, 8, 0, 0, 8, 0, 0, 8, 0, 8, 0, 8, 0, 8, 0]}
MINICPM_DRAFT = {"general.architecture": "dflash", "dflash.block_size": 15, "dflash.sample_from_anchor": True,
                 "dflash.target_layers": [4, 8, 12, 16, 20]}
MINICPM = {"general.architecture": "qwen35", "qwen35.block_count": 24, "qwen35.attention.head_count_kv": 2,
           "qwen35.attention.recurrent_layers": [True, True, True, False] * 6, "qwen35.full_attention_interval": 4}
LING_TAPS = [55, 63, 71]
LING_FULL = [i for i, group in enumerate(([1] * 7 + [0]) * 9) if group == 0]


@pytest.mark.parametrize("meta, tokens", [
    (LFM_DRAFT, 9), (MINICPM_DRAFT, 15), ({**MINICPM_DRAFT, "dflash.sample_from_anchor": False}, 14),
    ({"general.architecture": "dflash"}, 0), ({}, 0),
])
def test_draft_length_is_the_drafters_own_block(meta, tokens):
    assert dspark.draft_len(meta) == tokens


@pytest.mark.parametrize("draft, target, tapped, full, layout", [
    (LFM_DRAFT, LFM, [2, 5, 8, 11, 14], [2, 5, 8, 10, 12, 14], "4 of 5 on full-attention layers"),
    (MINICPM_DRAFT, MINICPM, [3, 7, 11, 15, 19], [3, 7, 11, 15, 19, 23], "5 of 5 on full-attention layers"),
])
def test_published_hybrid_drafters_tap_where_their_headers_say(draft, target, tapped, full, layout):
    assert dspark.taps(draft) == tapped
    assert dspark.full_attention_layers(target) == full
    assert dspark.tap_layout(tapped, full) == layout


def test_ling_taps_the_last_three_full_attention_layers():
    assert LING_FULL == [7, 15, 23, 31, 39, 47, 55, 63, 71]
    assert dspark.tap_layout(LING_TAPS, LING_FULL) == "the last 3 full-attention layers"


def test_a_target_without_a_layout_has_full_attention_everywhere():
    assert dspark.full_attention_layers({"general.architecture": "llama", "llama.block_count": 3}) == [0, 1, 2]
    interval = {"general.architecture": "qwen4exp", "qwen4exp.block_count": 8, "qwen4exp.full_attention_interval": 4}
    assert dspark.full_attention_layers(interval) == [3, 7]
