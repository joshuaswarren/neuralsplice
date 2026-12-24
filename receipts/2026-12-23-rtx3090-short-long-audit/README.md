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

## The native fixes on an RTX 3090

Run by the #334 lane on our card in the night of 2026-12-23, IQ4_XS at 262,144 tokens; read here from its logs.
No arm sent an explicit root, so this does not test the batching fix below.

| Arm | Tree | 240K | Short | HTTP 504 |
|---|---|---|---|---|
| Default; it chose plain llama-server | `fb16e472e` | 9 of 9 | 24 of 24 | 0 |
| Our worker, no drafter | `fb16e472e` | 9 of 9 | 24 of 24 | 0 |
| Our worker, DFlash2 | `fb16e472e` | 9 of 9 | 24 of 24 | 0 |
| llama-server with `ngram-simple` | old | **6 of 9** | not run | 0 |
| Our worker, DFlash2 | old | **0 of 1** | not run | **1, after 321 s** |

The two old arms reproduce the tester's 6 of 9 and 504. **Still open, with that lane:** on `fb16e472e` with an injected
staging failure, our worker answered the first 240K request and the connection was reset on the second.

## Native explicit root

`ls-worker-llamacpp` cuts a recurrent model's prompt where llama-server does, because batch shape changes greedy IDs.
A root arrives as its own record, and the worker cut it as if the prompt ended there. It then read the rest in one batch.

| 8,192-token prompt, 4,096-token root | Batch ends |
|---|---|
| Ordinary | 2048, 4096, 6144, 7676, 8188, 8192 |
| Rooted, before | 2048, 3580, 4092, 4096, 8192 |
| Rooted, now | 2048, 4096, 6144, 7676, 8188, 8192 |

**This covers the first of the two reported misses, and perhaps not the second.** The second was an 8,335-token follow-up
that restored the root (`prompt_n` 4239), compared with an ordinary follow-up that had resumed from the cache. Those two
are cut differently, with or without this branch:

| 8,352-token follow-up to the prompt above | Batch ends |
|---|---|
| Ordinary, resumed from the cache | 2048, 4096, 6144, 7676, 8188, 8192, 8348, 8352 |
| Ordinary, read fresh | 2048, 4096, 6144, 7836, 8348, 8352 |
| Rooted, now | 2048, 4096, 6144, 7836, 8348, 8352 |

The cache resumes where the last prompt ended, as llama-server's does. So an ordinary follow-up can itself have two
answers at temperature 0, depending on what was cached. Whether it does has not been measured. The fair reference for a
rooted follow-up is a fresh read. Making all three agree would mean resuming only at cuts a fresh read would also make,
which would no longer match a plain llama-server that reuses its cache. That is not changed here.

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

**A second run on the proof tree `fb16e472e` also matched**, on the night of 2026-12-23. The #333 lane ran it on our
RTX 3090 with the worker that has #333 (`worker-proof`, sha256 starting `a39e2782`), and the counts were recomputed here
from its raw token IDs:

| Arm | Short | 240K | Rooted 240K |
|---|---|---|---|
| plain-A1 | reference | reference | matches |
| managed-B1 | 24 of 24 | 9 of 9 | matches |
| managed-B2 | 24 of 24 | 9 of 9 | matches |
| plain-A2 | 24 of 24 | 9 of 9 | matches |

It shows no regression from #334, #342, #335 or #337 on this path. It does not explain the reported miss: there was no arm
without #333, carried rounds were again not logged, the history was synthetic, and the root was seeded but never restored.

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

## What was looked at

| Area | Result |
|---|---|
| Cache and slot reuse | Native: the follow-up limit above. Q4: reused 240K prompts matched plain on our card (#333's panel) |
| Batch size | Rooted prompts were cut differently: this branch |
| Draft length | Q4 drafts after undrafted rounds: #333. `ngram-simple` admission: #334 |
| Stop tokens | No difference found, by reading only. The worker marks the first end token in a reply and the door stops there, whatever the prompt length |
| `--n-gpu-layers` | The budget ignored memory in use: this branch, and #343 for a full card |
| HTTP 504 | The door's limit: #334. The limits in front of it: #338 |
| Memory pressure | Nothing in this repository reads it. The abort came from the tester's own guard, and its cause was not traced |

## Not yet run on hardware

These checks are waiting for time on an RTX 3090. On a shared machine, pass `ls-worker-llamacpp` an explicit `--threads`:
with some layers on the CPU it otherwise starts one thread per core. Afterwards, release the model files from the file
cache.

**What the runs planned for the night of 2026-12-23 cover:** #337 at `12db3f380`, built from the proof tree `fb16e472e`
(main `009eced18` with #334, #342, #335 and #337). They do not cover #343, which was merged into #337 later and acts only
when the card has no memory left.

**Files for the Q4 check**, hashed by the #333 lane on 2026-12-23:

| File | sha256 starts | Checked against |
|---|---|---|
| `Qwen4-35B-A3B-Compact.strata` | `57bd0ebb` | the hash published on Hugging Face |
| `Qwen4-35B-A3B-PLE-Q8_0.gguf` | `d40e5a44` | the hash published on Hugging Face |
| `qwen4-dflash2-q8-clean.pack` | `11d6984d` | only that lane's own reading at noon, before the disk filled; no published hash known |
| `tokenizer.json` | `a5cd9732` | the same |

1. **Q4 carried rounds: not yet run.** On the worker without #333, send a request that leaves a carry of 2, then the
   rooted request. Repeat for carries 0 to 4, with and without a root, then with #333. The theory holds if a carry of 2
   first differs at token 3 with and without the root, and 0 matches. #333's `panel.py` cannot set the carry and does not
   log round widths. `carry.py` does both, with a splice-core built with `reflex-log.patch`, a logging change for that
   test build only.
2. **Native root at 8K: not yet run.** A 4,096 root, seeded and restored, against fresh ordinary reads on the same worker,
   with the cached follow-up reported beside them.
   Compare raw token IDs, before and after this branch: `ba974dc7` is the proof tree without #337, `fb16e472e` with it.
   `native_root.py` runs this.
3. **Native root at 240K: not yet run.** The same with a 241,664 root. It needs #334 first, or the prompt may run into the
   door's 300 s limit.
