"""dogfood.py pure-helper pins: request building, margin stats, text extraction.

dogfood is the door's own parity smoke: baseline vs splice text, with the
top-2 margin statistics telling a measured near-tie from a clean
divergence. The network plumbing is untestable without a door; these
three pure functions decide everything the report can claim, so their
contracts are pinned here:

- _body: chat items route to chat completions (messages or legacy chat
  key), everything else to completions with a default empty prompt;
  temperature is pinned to 0 (greedy both legs), and the parity leg adds
  parity+logprobs so margins exist at all;
- _margins: per-token top-2 gaps rounded to 4 decimals, None when no
  token carries two logprobs, median/min/thinnest-index/near-tie-rate
  (the 0.1 threshold) on a hand-computed case;
- _text_of: message.content first, choice.text fallback, empty payload
  gives an empty string.
"""

import importlib.util
import sys
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / "tools"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


dogfood = _load("dogfood")


class BodyBuilding(unittest.TestCase):
    def test_chat_item_routes_to_chat_completions(self):
        endpoint, body = dogfood._body(
            {"messages": [{"role": "user", "content": "hi"}]}, "m1")
        self.assertEqual(endpoint, "/v1/chat/completions")
        self.assertEqual(body["messages"], [{"role": "user", "content": "hi"}])
        self.assertEqual(body["temperature"], 0)
        self.assertEqual(body["max_tokens"], 128)

    def test_legacy_chat_key_is_honored(self):
        endpoint, body = dogfood._body({"chat": [{"role": "user", "content": "x"}]}, "m")
        self.assertEqual(endpoint, "/v1/chat/completions")
        self.assertEqual(body["messages"], [{"role": "user", "content": "x"}])

    def test_plain_prompt_routes_to_completions_with_defaults(self):
        endpoint, body = dogfood._body({"prompt": "abc"}, "m")
        self.assertEqual(endpoint, "/v1/completions")
        self.assertEqual(body["prompt"], "abc")

    def test_missing_prompt_becomes_empty_string(self):
        _, body = dogfood._body({}, "m")
        self.assertEqual(body["prompt"], "")

    def test_parity_leg_adds_logprobs(self):
        _, plain = dogfood._body({"prompt": "x"}, "m")
        _, parity = dogfood._body({"prompt": "x"}, "m", parity=True)
        self.assertNotIn("logprobs", plain)
        self.assertTrue(parity["logprobs"])
        self.assertTrue(parity["parity"])

    def test_max_tokens_passthrough(self):
        _, body = dogfood._body({"prompt": "x", "max_tokens": 7}, "m")
        self.assertEqual(body["max_tokens"], 7)


class MarginStats(unittest.TestCase):
    def _payload(self, per_token):
        return {"choices": [{"logprobs": {"content": [
            {"top_logprobs": [{"logprob": a}, {"logprob": b}]}
            for a, b in per_token]}}]}

    def test_hand_computed_case(self):
        out = dogfood._margins(self._payload([(3.0, 2.5), (1.0, 0.95),
                                              (2.0, 0.0)]))
        self.assertEqual(out["n_scored"], 3)
        self.assertEqual(out["median_margin"], 0.5)
        self.assertEqual(out["min_margin"], 0.05)
        self.assertEqual(out["min_margin_token"], 1)   # thinnest race
        self.assertEqual(out["near_tie_rate"], 0.333)  # only 0.05 < 0.1

    def test_no_two_top_logprobs_gives_none(self):
        payload = {"choices": [{"logprobs": {"content": [
            {"top_logprobs": [{"logprob": 1.0}]}]}}]}
        self.assertIsNone(dogfood._margins(payload))

    def test_missing_logprobs_gives_none(self):
        self.assertIsNone(dogfood._margins({"choices": [{"message": {}}]}))


class TextExtraction(unittest.TestCase):
    def test_message_content_wins(self):
        self.assertEqual(
            dogfood._text_of({"choices": [{"message": {"content": "hi"}}]}),
            "hi")

    def test_completion_text_fallback(self):
        self.assertEqual(
            dogfood._text_of({"choices": [{"text": "abc"}]}), "abc")

    def test_empty_choices_give_empty_string(self):
        self.assertEqual(dogfood._text_of({}), "")
        self.assertEqual(dogfood._text_of({"choices": []}), "")


if __name__ == "__main__":
    unittest.main()
