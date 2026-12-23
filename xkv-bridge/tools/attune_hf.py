"""Measure xkv.attune against a full prefill on a real model, with controls. CPU or GPU, one JSON line per case and arm.

A sender solves a GSM8K problem. A receiver with another system prompt gets the solution as spliced KV and must
reply with the final number. Each arm is compared with the same receiver after a full prefill:
  kl, top1: next-token distribution over a fixed 64-token continuation (the reference solution);
  answer:   the greedy reply. `gold` tells whether it is right, `same` whether it equals the full-prefill reply.
No timing is taken.

  python tools/attune_hf.py --model Qwen/Qwen2.5-0.5B-Instruct --data test.jsonl --n 60 --out run.jsonl
  python tools/attune_hf.py --summary run.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict

import numpy as np

from xkv import attune

# arm: (recompute share, retain share, probe, recompute choice, retention choice)
ARMS = {
    "reuse": (0.0, 1.0, "last", "score", "score"),
    "default": (0.1, 1.0, "last", "score", "score"),
    "default_first_probe": (0.1, 1.0, "first", "score", "score"),
    "random_recompute": (0.1, 1.0, "last", "random", "score"),
    "keep50": (0.1, 0.5, "last", "score", "score"),
    "keep50_first_probe": (0.1, 0.5, "first", "score", "score"),
    "keep50_random": (0.1, 0.5, "last", "score", "random"),
    "recompute_all": (1.0, 1.0, "last", "score", "score"),
}
LAYOUTS = ("question_first", "question_last")


def number(text: str) -> str | None:
    found = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return found[-1].replace(",", "").rstrip(".") if found else None


class Runner:
    def __init__(self, name: str):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

        self.torch, self.Cache = torch, DynamicCache
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32, attn_implementation="eager").eval()
        self.inv_freq = self.model.model.rotary_emb.inv_freq.double().numpy()

    def ids(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False).input_ids

    def forward(self, ids, positions, kv, mask=None, attention=False, keep=1):
        """kv: per layer (K, V) [H, N, D]. Returns (last `keep` rows of logits, kv with the new entries, attention)."""
        torch, cache = self.torch, self.Cache()
        for i, (k, v) in enumerate(kv):
            cache.update(k[None], v[None], i)
        n, t = (kv[0][0].shape[1] if kv else 0), len(ids)
        if mask is None:
            mask = torch.cat((torch.ones(t, n, dtype=bool), torch.ones(t, t, dtype=bool).tril()), 1)
        bias = torch.zeros(mask.shape).masked_fill(~mask, torch.finfo(torch.float32).min)
        out = self.model(torch.tensor([ids]), attention_mask=bias[None, None], position_ids=torch.tensor([positions]),
                         past_key_values=cache, use_cache=True, output_attentions=attention, logits_to_keep=keep)
        kv = [(layer.keys[0], layer.values[0]) for layer in out.past_key_values.layers]
        return out.logits[0], kv, out.attentions

    def greedy(self, logits, kv, position, limit):
        out, stop = [], {self.tok.eos_token_id, self.tok.convert_tokens_to_ids("<|im_end|>")}
        token = int(logits[-1].argmax())
        while token not in stop and len(out) < limit:
            out.append(token)
            logits, kv, _ = self.forward([token], [position], kv)
            position, token = position + 1, int(logits[-1].argmax())
        return out

    def select(self, scores, arm, rng):
        recompute, retain, _, how_recompute, how_retain = ARMS[arm]
        rec, ret = scores
        if how_recompute == "random":
            rec = rng.random(len(rec))
        if how_retain == "random":
            ret = rng.random(len(ret))
        return attune.plan(rec, ret, recompute=recompute, retain=retain)

    def handoff(self, head, sent, message, suffix, arm, rng, probes):
        """Suffix logits and KV after the splice described by `arm`."""
        torch = self.torch
        c, m, t = head[0][0].shape[1], len(message), len(suffix)

        def join(spliced, keep):
            return [(torch.cat((hk, k[:, keep]), 1), torch.cat((hv, v[:, keep]), 1))
                    for (hk, hv), (k, v) in zip(head, spliced, strict=True)]

        everything = torch.arange(m)
        if not probes:
            positions = list(range(c + m, c + m + t))
            _, kv, attention = self.forward(suffix, positions, join(sent, everything), attention=True)
            for name, row in (("first", 0), ("last", t - 1)):
                end = c + m + row + 1
                seen = ((a[0, :, row, :end].numpy(), v[:, :end].numpy())
                        for a, (_, v) in zip(attention, kv, strict=True))
                probes[name] = attune.score(seen, np.arange(c, c + m))
        plan = self.select(probes[ARMS[arm][2]], arm, rng)
        if plan.recompute:
            r = torch.tensor(plan.recompute)
            stale = torch.ones(m, dtype=bool)
            stale[r] = False
            mask = torch.cat((torch.ones(len(r), c, dtype=bool), stale & (everything < r[:, None]),
                              torch.ones(len(r), len(r), dtype=bool).tril()), 1)
            _, kv, _ = self.forward([message[i] for i in plan.recompute], [c + i for i in plan.recompute],
                                    join(sent, everything), mask)
            sent = [(k.clone(), v.clone()) for k, v in sent]
            for (k, v), (fk, fv) in zip(sent, kv, strict=True):
                k[:, r], v[:, r] = fk[:, c + m:], fv[:, c + m:]
        logits, kv, _ = self.forward(suffix, list(range(c + m, c + m + t)), join(sent, torch.tensor(plan.retain)))
        return logits, kv

    def case(self, index, problem, limit):
        torch, question, rng = self.torch, problem["question"], np.random.default_rng(index)
        gold, solution = number(problem["answer"]), self.ids(problem["answer"])[:64]
        sender = self.ids("<|im_start|>system\nYou solve math problems step by step.<|im_end|>\n<|im_start|>user\n"
                          f"{question}<|im_end|>\n<|im_start|>assistant\n")
        logits, kv, _ = self.forward(sender, list(range(len(sender))), [])
        message = self.greedy(logits, kv, len(sender), limit)
        _, kv, _ = self.forward(sender + message, list(range(len(sender) + len(message))), [])
        ask = "Reply with only the final answer as a number."
        opening = ("<|im_start|>system\nYou check the work of other agents and report the result.<|im_end|>\n"
                   "<|im_start|>user\n")
        close = "<|im_end|>\n<|im_start|>assistant\n"
        for layout in LAYOUTS:
            if layout == "question_first":
                head, suffix = f"{opening}Problem: {question}\n{ask}\n\nSolution from another agent:\n", close
            else:
                head, suffix = f"{opening}Solution from another agent:\n", f"\n\nProblem: {question}\n{ask}{close}"
            head, suffix = self.ids(head), self.ids(suffix)
            end = len(head) + len(message) + len(suffix)
            prompt = head + message + suffix
            dense, dense_kv, _ = self.forward(prompt, list(range(end)), [])
            _, head_kv, _ = self.forward(head, list(range(len(head))), [])
            delta = len(head) - len(sender)
            moved = [(torch.from_numpy(attune.relocate(k[:, len(sender):].numpy(), delta, self.inv_freq, "split_half")),
                      v[:, len(sender):]) for k, v in kv]

            def measure(logits, kv, end=end):
                forced, _, _ = self.forward(solution, list(range(end, end + len(solution))), kv, keep=len(solution))
                text = self.tok.decode(self.greedy(logits, kv, end, 16))
                return torch.cat((logits[-1:], forced[:-1])).double().log_softmax(-1), number(text)

            truth, reply = measure(dense, dense_kv)
            base = {"case": index, "layout": layout, "message": len(message)}
            yield {**base, "arm": "full_prefill", "kl": 0.0, "top1": 1.0, "gold": reply == gold, "same": True}
            probes: dict = {}
            for arm in ARMS:
                got, answer = measure(*self.handoff(head_kv, moved, message, suffix, arm, rng, probes))
                yield {**base, "arm": arm, "kl": float((truth.exp() * (truth - got)).sum(-1).mean()),
                       "top1": float((truth.argmax(-1) == got.argmax(-1)).double().mean()),
                       "gold": answer == gold, "same": answer == reply}


def summary(path: str) -> None:
    rows = defaultdict(dict)
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            rows[r["layout"], r["arm"]][r["case"]] = r
    print(f"{'layout':15} {'arm':20} {'n':>4} {'mean KL':>9} {'top-1':>7} {'correct':>8} {'same reply':>10}")
    for (layout, arm), got in rows.items():
        kl, top1, gold, same = (np.mean([r[k] for r in got.values()]) for k in ("kl", "top1", "gold", "same"))
        print(f"{layout:15} {arm:20} {len(got):4} {kl:9.5f} {top1:7.1%} {gold:8.1%} {same:10.1%}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--summary")
    p.add_argument("--model")
    p.add_argument("--data")
    p.add_argument("--n", type=int, default=60)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--limit", type=int, default=320, help="longest sender message, in tokens")
    p.add_argument("--out")
    args = p.parse_args()
    if args.summary:
        return summary(args.summary)
    if not (args.model and args.data and args.out):
        p.error("--model, --data and --out are required")
    runner = Runner(args.model)
    with open(args.data) as f:
        problems = [json.loads(line) for line in f][args.start : args.start + args.n]
    with runner.torch.inference_mode(), open(args.out, "a") as out:
        for i, problem in enumerate(problems, args.start):
            for row in runner.case(i, problem, args.limit):
                out.write(json.dumps(row) + "\n")
                out.flush()


if __name__ == "__main__":
    main()
