# RTX 3090 native default start: zero-flag context isolation receipt

Isolation of [issue #663](https://github.com/joshuaswarren/neuralsplice/issues/663):
*Default native: three starts and coding follow-up parity — FAIL / incomplete*
(retested commit `b7d047b624281971c2bc7dd6629eb21ea2e9bc8f`, report revision
[889b0affdff3](https://gist.github.com/wjarka/2b59912554fb0513dc6a6a2a01677413/889b0affdff3cd031129028f626c735fc268eb69)).

This is the isolation receipt, not the closure retest: it names the exact
commit and code change. It does not close the issue.

## The reproducer

`tools/repro_rtx3090_native_default.py`, two modes:

- **plan** — no GPU and no model files needed. Rebuilds the retested
  artifact's metadata as a header-only GGUF (qwen4exp, IQ4_XS file_type 30,
  41 blocks, nextn_predict_layers 1, recurrent mask, 1 MiB trained context)
  sized at the reported 32,036,540,704 bytes, presents the planner the
  retest card's shape (24 GiB VRAM, nothing else loaded) and runs the
  launcher's own `--dry-run` exactly as zero flags plan it. Exits 1 while
  the zero-flag default start cannot size a context for the 240K class;
  exits 0 once a default start serves the 240K class again.
- **live** — on the RTX 3090, with the real GGUF:

  ```sh
  python3 tools/repro_rtx3090_native_default.py live \
      --model /path/Qwen4-35B-A3B-IQ4_XS.gguf --starts 3 \
      --out repro-live.json
  ```

  Zero-flag starts exactly as `splice up` plans them, then one completion
  whose prompt exceeds any context the plan could name. A start answering
  HTTP 400 `exceed_context_size_error` with `n_ctx=8192` reproduces the
  issue. `--starts 3` replays the retest's three starts. This container had
  no RTX 3090 and no GGUF, so the live leg is the leg Wiktor runs on the
  card; the plan leg below already proves the failure's mechanism because
  the failure is in the plan, not in any kernel.

## Results (plan mode, schema `rtx3090-native-default/1`)

| Tree | Exit | Planned context | Default-start handoff | File |
|---|---:|---:|---|---|
| `45d9f36a` (`b7d047b6^`) | 1 | 8192 | admission race: the door may win | `plan-before-45d9f36a.json` |
| `b7d047b6` (retested) | 1 | 8192 | deterministic plain llama-server (`fixed_native`) | `plan-b7d047b6.json` |
| `f1beaf1a` (this branch) | 1 | 8192 | deterministic plain llama-server (`fixed_native`) | `plan-head-f1beaf1a.json` |

The plan is what the retest hit: `--ctx-size 8192`, q8_0 auto KV, and
`fixed_native` set, so each of the three zero-flag starts execs plain
llama-server at 8192 and the 245,760-token history is refused before any
coding completion can run — matching the report's `exceed_context_size_error`,
`n_ctx=8192` exactly.

## The exact commit and code change

**`b7d047b624281971c2bc7dd6629eb21ea2e9bc8f` — "Stabilize recurrent GGUF
launches and budget cold Compact startup" (#569) — is the commit that broke
the default native path's parity for the coding follow-up.** Two of its
changes compose into the failure:

1. `auto_router.profile_gguf` now classifies a qwen4exp GGUF carrying an
   `attention.recurrent_layers` mask as `recurrent_state` (previously only
   `ssm.`/`wkv.`/`shortconv.` keys counted).
2. `splice_cli` gained the `fixed_native` deterministic plain handoff: for a
   recurrent IQ4_XS GGUF, a zero-flag start execs the plain llama-server
   command directly instead of running the door admission race —
   `layer-splice/layersplice/splice_cli.py:2138` at `f1beaf1a`, `:2082` at
   `b7d047b6` (the commit message itself: "Prefer the plain reference over a
   timing race for recurrent IQ4_XS and 240K-class chat").

That plain command inherits `args.n_ctx = default_context(p) = 8192`
(`auto_router.py:1058` at `b7d047b6`) because the zero-flag IQ4_XS context
step skips this model — `layer-splice/layersplice/splice_cli.py:2100-2101`
at `f1beaf1a`:

```python
has_draft = managed or candidates or draft or (embedded_mtp and not nano)
if zero_flag_ctx and (vram_bytes or unified) and not has_draft:
    args.n_ctx = _gguf_context(p, r, args, kv_meta, unified)
```

`embedded_mtp` is True for the retested artifact (qwen4exp with
`nextn_predict_layers=1`), so the longest-context-that-fits step never runs
for exactly the model class that needs it. Before `b7d047b6` the default
start could still reach the managed door through the admission race — the
arm the retest drove with explicit `--n-ctx 262144` and that completed the
coding follow-up (12-25 report: managed pick 6/9 with token drift, direct
pick 9/9). `b7d047b6` removed that reachability and left only an 8192
plain server, turning the 12-25 token-drift failure into the 12-27
"no coding completions at all" failure.

## What is not the cause

- **The embedded-MTP exclusion in the context step is old** (5a0f38d7,
  #322) and unchanged at both commits — it is the standing condition, not
  the trigger. It is why zero flags alone can never promote this model's
  context: even the exclusion aside, the budget is a full-offload budget,
  and the report's own diagnostic notes a nominal 24 GiB full-offload budget
  floors at 8192 for these 32 GiB weights.
- **Nothing in the GPU or kernels is involved.** `Q4-*` and `Native-B1`
  managed arms pass their panels on the same card in the same report; the
  failure reproduces entirely inside the launcher's planner.
- The 12-25 report's default-native arms were *not* zero-flag: the
  NativeDefault launch log shows `--ctx-size 262144`, which the zero-flag
  gate cannot produce for this model. The 12-27 report is the first run of
  true zero-flag starts, and `b7d047b6` is the commit its handoff change
  made deterministic — both were new in that window; the repo-side change
  is `b7d047b6`.

## Fix direction (isolation only, not fixed here)

The recurrent plain handoff must not strand the zero-flag start at the
8192 default: either the plain handoff carries a context sized for the
240K class (with the partial-offload layer budget sized for that context,
as the explicit `--n-ctx 262144` arms already demonstrate on the same
card), or the zero-flag start keeps the door arm that can serve that
context. `tools/test_repro_rtx3090_native_default.py` pins the reproducer's
contract either way; the fix updates `plan` mode to exit 0.

## Files

- `plan-before-45d9f36a.json/.stderr` — parent of the breaking commit
- `plan-b7d047b6.json/.stderr` — the retested commit
- `plan-head-f1beaf1a.json/.stderr` — the branch this isolation ran on
- `../../tools/repro_rtx3090_native_default.py` — the reproducer
- `../../tools/test_repro_rtx3090_native_default.py` — its pytest contract
  (3 passed in 0.50s, this tree)
