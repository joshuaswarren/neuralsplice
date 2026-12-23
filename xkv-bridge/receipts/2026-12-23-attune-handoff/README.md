# Receiver-aware KV handoff against a full prefill, on a real model

`tools/attune_hf.py`, Qwen/Qwen2.5-0.5B-Instruct, float32 on CPU, torch 2.16.0, transformers 5.27.1.
GSM8K test problems 3 to 62. Problems 0 to 2 were a pilot and are not included. No timing was taken.

A sender solves a problem. A receiver with another system prompt gets the solution as relocated KV
(65 to 320 tokens) and must reply with the final number. Each arm is compared with the same receiver
after a full prefill. The questions and the tests for them were written down before the run.

## Results

Mean KL and top-1 agreement cover the next-token distribution over a fixed 64-token continuation.
"Changed" counts replies whose number differs from the full prefill's. "Right" is out of 60.

| Arm | Question before the message: KL / top-1 / changed / right | Question after it: KL / top-1 / changed / right |
|---|---|---|
| full prefill | 0 / 100% / 0 / 23 | 0 / 100% / 0 / 19 |
| recompute all | 0 / 100% / 0 / 23 | 0 / 100% / 0 / 19 |
| plain reuse | 0.0054 / 98.0% / 4 / 23 | 0.0170 / 95.8% / 27 / 9 |
| **recompute 10%** | **0.0009 / 99.3% / 1 / 23** | **0.0119 / 96.5% / 19 / 15** |
| recompute a random 10% | 0.0048 / 98.1% / 4 / 23 | 0.0159 / 96.1% / 28 / 9 |
| recompute 10%, keep 50% | 0.0310 / 95.1% / 1 / 23 | 0.0474 / 93.5% / 45 / 7 |
| recompute 10%, keep a random 50% | 0.0277 / 95.7% / 6 / 22 | 0.0360 / 94.3% / 42 / 8 |

## The four questions

Median paired KL difference with a 95% bootstrap interval. `analyse.py run.jsonl` prints them.

1. **Is the splice right? Yes.** Recomputing the whole message matches the full prefill in all 120 comparisons
   (largest KL 9e-12).
2. **Does the recompute score pick useful tokens? Yes, in both layouts.** Against a random 10%: -0.0033 [-0.0039, -0.0024]
   with the question first, -0.0038 [-0.0051, -0.0024] with it last.
3. **Does the retention score pick useful tokens? No.** Against a random 50%: +0.0023 [-0.0011, +0.0051] with the question
   first, which shows no difference, and +0.0078 [+0.0049, +0.0123] with it last, which is worse than chance.
4. **Is the last prompt token a better probe than the first token after the message? Not in general.** With the question
   last the first token was slightly better for recompute, +0.0002 [+0.0001, +0.0004]. With the question first the last
   token was slightly better, -0.0001 [-0.0001, -0.0000]. Both gaps are far smaller than the gain from recomputing.

## What this does not show

One 0.5B model that gets about a third of these problems right, one task, short messages and short greedy replies.
18 of the 60 messages were cut at the 320-token limit. With the question first, even plain reuse lost no right
answer, so that layout is an easy test of accuracy; its KL still separates the arms.
The paper used 8B and 7B models and messages up to 12,288 tokens, where the retention score may do better. The
continuation is the reference solution, not text the receiver would write. The drop from 19 to 15 right answers
is 6 lost and 2 gained, too few to put a firm number on the loss.

`run.jsonl` holds every case. The module's docstring changed after the run; its code did not.
