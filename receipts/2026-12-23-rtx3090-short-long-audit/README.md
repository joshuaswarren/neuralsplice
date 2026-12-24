# RTX 3090 retest of 2026-12-23: short and long prompt audit

Source: the [retest report](https://gist.github.com/wjarka/2b59912554fb0513dc6a6a2a01677413) of upstream `a0e06561`.
The rooted-prompt fix and the Q4 carried-round check ran on our RTX 3090 on 2026-12-24. Raw results: `native-*.json` and
`q4-*.json`. The layer budget has host tests only.

| Reported failure | Cause | Where |
|---|---|---|
| Q4 managed, short prompts: 7 and 9 of 24 match plain | A draft prepared at the prefill is adopted after undrafted rounds | #333 |
| Managed native, 240K: HTTP 504 after 304 s | A fixed 300 s limit that also counts reading the prompt | #334 |
| Default native, 240K: 6 of 9 match plain | `ngram-simple` admitted on a 128-token trial | #334 |
| Native tool calls and reasoning: 2 of 8 pass | Chat parsing | #335 |
| Native explicit root, 8K: 0 of 2 match | First miss: root-seeded prompts are cut into different batches. Second: probably the reference, which resumed from the cache | this branch fixes the first |
| Q4 explicit root, 240K: 1 of 2 match | **Unresolved** | below |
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

**Measured on our RTX 3090**, IQ4_XS at 262,144 tokens, first token that differs from a fresh read of the same prompt. Each
row was sent twice, with a new root each time, and gave the same result both times.

| Request | Without this branch (`ba974dc7`) | With it (`fb16e472e`) |
|---|---|---|
| 8,192-token prompt, seeds the root | **13** | matches |
| 8,224-token follow-up, restores the root | matches | matches |
| 8,224-token follow-up, ordinary, resumed from the cache | **7** | **7** |

- The fix is what makes the first row match. The two builds differ only by this branch, and their ordinary answers are
  identical.
- The follow-up answer is only 8 tokens long, so its two matches are weak evidence.
- The report's first miss was at token 3, on another history. Ours is the same kind of miss, not the same one.

**An ordinary follow-up has two answers at temperature 0, depending on the cache.** Read fresh, ours answered `AMBER-4417`.
Resumed from the cache, it answered `AMBER-4417, COBALT-9021, VERMILION-5563`. The cache resumes where the last prompt
ended, as llama-server's does, and that changes the cuts:

| 8,224-token follow-up to the prompt above | Batch ends |
|---|---|
| Ordinary, resumed from the cache | 2048, 4096, 6144, 7676, 8188, 8192, 8220, 8224 |
| Ordinary, read fresh | 2048, 4096, 6144, 7708, 8220, 8224 |
| Rooted, now | 2048, 4096, 6144, 7708, 8220, 8224 |

**This probably explains the report's second miss**, which this branch does not change. It was a follow-up that restored
the root (`prompt_n` 4239), compared with an ordinary follow-up that had resumed from the cache. A rooted follow-up should
be compared with a fresh read. Making all three agree would mean resuming only at cuts a fresh read would also make, which
would no longer match a plain llama-server that reuses its cache.

The fix holds when the root is a multiple of 2,048 and more than 516 tokens follow it. Any other root still adds one cut.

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

**Carried undrafted rounds: a real bug, but it does not look like this miss.** A request can start with up to four, left
over from the previous one. Measured on our RTX 3090 with an 8,192-token prompt, first token that differs from plain:

| Undrafted rounds carried in | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Without #333, with and without a root | none | 2 | 3 | 4 | 5 |
| With #333, with and without a root | none | none | none | none | none |

This is what #333's host harness predicts, `carry + 1`, and it proves that fix on hardware. A root makes no difference.

- **For:** a carry of 2 gives token 3, the reported position.
- **Against:** the text is wrong. At a carry of 2 our worker wrote `` ```python\npython\nimport re ``, repeating a token it
  had already written, and it repeated one at every carry from 1 to 4. The report shows an extra newline and no repeat.
- The position alone proves nothing: the native root case also first differs at token 3, and that worker has no such draft.

So the reported miss is still unexplained, and #333 still gets no credit for it. Limits: our prompt was 8,192 tokens and
synthetic, not the tester's 240K history.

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

## What the runs cover

They used the proof tree `fb16e472e`: main `009eced18` with #334, #342, #335 and #337 at `12db3f380`. After the rebase onto
`e8d4633a` the native code of #337 is identical to it. They do not cover #343 or the single `nvidia-smi` query, which came
later and only change the layer budget.

`carry.py` and `native_root.py` ran the checks. `carry.py` needs a splice-core built with `reflex-log.diff`, a logging
change for that test build only. To repeat them:

- Read the model files into memory first. From a cold disk our 30 GB model took over 5 minutes, and the launcher gives up
  on a worker after 120 s. The first try without #337 failed that way and was run again.
- On a shared machine, give the native worker a `--threads` value, and release the model files from the file cache afterwards.

**Files for the Q4 check**, hashed by the #333 lane on 2026-12-23:

| File | sha256 starts | Checked against |
|---|---|---|
| `Qwen4-35B-A3B-Compact.strata` | `57bd0ebb` | the hash published on Hugging Face |
| `Qwen4-35B-A3B-PLE-Q8_0.gguf` | `d40e5a44` | the hash published on Hugging Face |
| `qwen4-dflash2-q8-clean.pack` | `11d6984d` | only that lane's own reading at noon, before the disk filled; no published hash known |
| `tokenizer.json` | `a5cd9732` | the same |

## Not yet run on hardware

**Native root at 240K.** The same check with a 241,664-token root, now that #334 is merged.
