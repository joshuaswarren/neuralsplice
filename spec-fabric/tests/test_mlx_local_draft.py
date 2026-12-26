"""MlxLocalDraft: in-process greedy mlx draft engine."""

import sys
import types
import unittest
from unittest import mock

from specfabric import adapters
from specfabric.adapters import MlxLocalDraft, mlx_probe_tokens
from specfabric.protocol import ProtocolError


def _install_fake_mlx(sys_modules, plan):
    """plan maps step index -> argmax token id."""
    mlx = types.ModuleType("mlx")
    core = types.ModuleType("mlx.core")

    class Row:
        def __init__(self, token):
            self._token = token

    class Logits:
        def __init__(self, token):
            self._token = token

        def __getitem__(self, idx):
            return Row(self._token)

    class Arr:
        def __init__(self, token):
            self._token = token

        def __getitem__(self, idx):
            return Logits(self._token)

    class DevRow:
        """An on-device token row: the draft loop feeds it without a host pull."""

        def __init__(self, token):
            self._token = token

    class StackOut:
        def __init__(self, values):
            self._values = values

        def tolist(self):
            state["pulls"] += 1
            return self._values

    class Scalar:
        def __init__(self, value):
            self._value = value

        def reshape(self, *shape):
            return DevRow(self._value)

        def astype(self, dtype):
            return self

        def item(self):
            state["pulls"] += 1
            return self._value

    state = {"step": 0, "fed_rows": [], "pulls": 0, "model_rows": []}

    def fake_argmax(row):
        return Scalar(row._token)

    def fake_array(rows):
        state["fed_rows"].extend(rows)
        return Arr(plan[0])

    core.array = mock.Mock(side_effect=fake_array)
    core.argmax = fake_argmax
    core.stack = lambda seq: StackOut([a._value for a in seq])
    core.int32 = "int32"
    mlx.core = core

    def next_token(rows, cache=None):
        state["model_rows"].append(rows)
        token = plan[min(state["step"], len(plan) - 1)]
        state["step"] += 1
        return Arr(token)

    fake_model = mock.Mock(side_effect=next_token)
    state["model"] = fake_model

    mlx_lm = types.ModuleType("mlx_lm")
    mlx_lm.load = mock.Mock(return_value=(fake_model, "TOK"))
    models_mod = types.ModuleType("mlx_lm.models")
    cache_mod = types.ModuleType("mlx_lm.models.cache")
    cache_mod.make_prompt_cache = mock.Mock(return_value=[
        mock.Mock(is_trimmable=lambda: True, trim=mock.Mock())])
    models_mod.cache = cache_mod
    mlx_lm.models = models_mod
    tok_utils = types.ModuleType("mlx_lm.tokenizer_utils")
    fake_tok = mock.Mock()
    fake_tok.encode = mock.Mock(return_value=[1, 2, 3])
    tok_utils.load = mock.Mock(return_value=fake_tok)
    mlx_lm.tokenizer_utils = tok_utils
    fake_tok._state = state

    sys_modules.update({
        "mlx": mlx, "mlx.core": core, "mlx_lm": mlx_lm,
        "mlx_lm.models": models_mod, "mlx_lm.models.cache": cache_mod,
        "mlx_lm.tokenizer_utils": tok_utils,
    })
    return fake_tok


class TestMlxLocalDraft(unittest.TestCase):
    def setUp(self):
        adapters._MLX_MODELS.clear()
        self._modules = {}
        # plan[0] is consumed by the one-shot context feed in _ensure; the
        # rest are the per-step argmax tokens.
        self.fake_tok = _install_fake_mlx(self._modules, plan=[99, 7, 3, 5])

    def test_greedy_propose_is_unsampled_and_stable(self):
        with mock.patch.dict(sys.modules, self._modules):
            draft = MlxLocalDraft("/m/draft", 1000, 42, depth=3)
            step = draft.propose([9, 8, 7], depth=3, step_id=1)
            self.assertEqual(step.tokens, (7, 3, 5))
            self.assertIsNone(step.selected_logprobs)
            self.assertIsNone(step.topk)
            self.assertFalse(step.is_sampled)  # delta contract
            self.assertEqual(step.vocab.vocab_size, 1000)
            self.assertEqual(step.vocab.fingerprint, 42)

    def test_depth_is_capped_by_engine_depth(self):
        with mock.patch.dict(sys.modules, self._modules):
            draft = MlxLocalDraft("/m/draft", 1000, 42, depth=2)
            step = draft.propose([1], depth=6, step_id=2)
            self.assertEqual(len(step.tokens), 2)

    def test_last_context_token_is_fed_exactly_once(self):
        with mock.patch.dict(sys.modules, self._modules):
            draft = MlxLocalDraft("/m/draft", 1000, 42, depth=2)
            draft.propose([9, 8, 7], depth=2, step_id=1)
            # cache covers context[:-1]; the loop then forwards context[-1]
            # and each drafted token. The old want=len(context) bug fed the
            # tail token twice: [9,8,7] in _ensure then 7 again in the loop.
            # Host-side array calls see only the context feed and the first
            # draft row; later rows stay on-device.
            self.assertEqual(self.fake_tok._state["fed_rows"], [[9, 8], [7]])
            self.assertEqual(draft._fed, [9, 8, 7, 7])
            self.assertEqual(len(self.fake_tok._state["model_rows"]), 3)

    def test_draft_loop_makes_one_host_pull_for_all_tokens(self):
        with mock.patch.dict(sys.modules, self._modules):
            draft = MlxLocalDraft("/m/draft", 1000, 42, depth=4)
            draft.propose([9, 8, 7], depth=4, step_id=1)
            # k forwards used to cost k .item() drains; the on-device feed
            # leaves one stack().tolist() for the whole emitted step.
            self.assertEqual(self.fake_tok._state["pulls"], 1)

    def test_divergent_context_trims_back(self):
        with mock.patch.dict(sys.modules, self._modules):
            draft = MlxLocalDraft("/m/draft", 1000, 42, depth=2)
            draft.propose([1, 2], depth=2, step_id=1)
            accepted = len(draft._fed)
            # verify rejected both drafted tokens: the ledger must rewind to
            # the accepted context, then extend by the new optimistic tokens.
            draft.propose([1], depth=2, step_id=2)
            self.assertLess(len(draft._fed), accepted + 2)
            self.assertEqual(draft._fed[0], 1)

    def test_kv_cap_rejects_oversized_context(self):
        with mock.patch.dict(sys.modules, self._modules):
            draft = MlxLocalDraft("/m/draft", 1000, 42, depth=2, max_kv=4)
            with self.assertRaises(ProtocolError):
                draft.propose([1, 2, 3, 4, 5], depth=2, step_id=1)

    def test_probe_tokens_use_tokenizer_only(self):
        with mock.patch.dict(sys.modules, self._modules):
            self.assertEqual(mlx_probe_tokens("/any/model", "x"), [1, 2, 3])
            self.fake_tok.encode.assert_called_with("x")


if __name__ == "__main__":
    unittest.main()
