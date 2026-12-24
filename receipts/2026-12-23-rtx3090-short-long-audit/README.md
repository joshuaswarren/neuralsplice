# RTX 3090 retest of 2026-12-23: short and long prompt audit

Source: the [retest report](https://gist.github.com/wjarka/2b59912554fb0513dc6a6a2a01677413) of upstream `a0e06561`.
**Nothing in this folder was measured on an RTX 3090 by this audit.** The fixes here have host tests only.

| Reported failure | Cause | Where |
|---|---|---|
| Q4 managed, short prompts: 7 and 9 of 24 match plain | A draft prepared at the prefill is adopted after undrafted rounds | #333 |
| Managed native, 240K: HTTP 504 after 304 s | A fixed 300 s limit that also counts reading the prompt | #334 |
| Default native, 240K: 6 of 9 match plain | `ngram-simple` admitted on a 128-token trial | #334 |
| Native tool calls and reasoning: 2 of 8 pass | Chat parsing | #335 |
| Native explicit root, 8K: 0 of 2 match | Root-seeded prompts are cut into different batches | this branch; **not yet run on hardware** |
| Q4 explicit root, 240K: 1 of 2 match | **Unresolved** | below; carried-round check **not yet run on hardware** |
| Memory-pressure guard stopped the native run | Not traced. The guard belongs to the tester's harness | open |

Found on our own RTX 3090, not in the report: with another process holding 736 MiB, IQ4_XS at 262,144 tokens was still
planned at 99 layers, and `llama-server` ran out of memory on its 1,071 MiB compute buffer. The layer budget used the
card's total memory. It now subtracts what is in use.

## Native explicit root

`ls-worker-llamacpp` cuts a recurrent model's prompt where llama-server does, because batch shape changes greedy IDs.
A root arrives as its own record, and the worker cut it as if the prompt ended there. It then read the rest in one batch.

| 8,192-token prompt, 4,096-token root | Batch ends |
|---|---|
| Ordinary | 2048, 4096, 6144, 7676, 8188, 8192 |
| Rooted, before | 2048, 3580, 4092, 4096, 8192 |
| Rooted, now | 2048, 4096, 6144, 7676, 8188, 8192 |

This holds when the root is a multiple of 2,048 and more than 516 tokens follow it. Any other root still adds one cut.
That the cuts caused the reported mismatch is inferred from the code, and still needs the run on hardware.

## Q4 explicit root: unresolved

The report's rooted 240K request starts `` ```python\n\ndef `` where plain decode starts `` ```python\ndef ``: one extra
newline, at token 3.

**Our rerun is inconclusive.** On our RTX 3090 the same request shape (`root_prefix` 241664, `root_epoch` 1) matched
ordinary plain output on three workers: plain, managed with #333, and managed without it. Each run seeded and saved the
root (`root_status` 0, `snapped` true). The miss was not reproduced, so #333 gets no credit for it. Limits of that run:

- The history was synthetic, not the tester's.
- The number of undrafted rounds carried into the root request was not logged.
- No restore was tested.

**Leading theory: carried undrafted rounds.** A request can start with up to four, left over from the previous one. In
#333's host harness, which runs the shipped runner source, output first differs at token `carry + 1`:

| Undrafted rounds carried in | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| First differing token, without #333 | none | 2 | 3 | 4 | 5 |
| First differing token, with #333 | none | none | none | none | none |

Seeding a root first gives the same table.

- A carry of 2 gives token 3, the reported position. The stale draft would put `` ``` `` where the newline belongs, so
  the model would see `` ```python``` ``. A newline is a plausible next token, with no visible replay.
- On our card, all 18 short misses without #333 first differ at token 5, a carry of 4.
- *Inference, not a measurement:* the worker without #333 matched all 192 tokens of the rooted request, so its carry was
  probably 0. That run then never tested this theory, and does not count against it.

The position alone proves nothing: the native root case also first differs at token 3, and that worker has no such draft.

## Not yet run on hardware

Both checks are waiting for time on an RTX 3090. On a shared machine, pass `ls-worker-llamacpp` an explicit `--threads`:
with some layers on the CPU it otherwise starts one thread per core. Afterwards, release the model files from the file
cache.

1. **Native root: not yet run.** 8K with a 4,096 root and 240K with a 241,664 root, seeded and restored, against ordinary requests on
   the same worker. Compare raw token IDs, before and after this branch.
2. **Q4 carried rounds: not yet run.** On the worker without #333, send a request that leaves a carry of 2, then the rooted request.
   Log the round widths of every request. #333's `panel.py` does neither. Repeat for carries 0 to 4, with and without a
   root, then with #333. The theory holds if a carry of 2 first differs at token 3 with and without the root, and 0 matches.
