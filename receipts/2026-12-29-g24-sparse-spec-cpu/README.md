# G24: sparse KV reuse + DFlash2 in one NeuralSplice decode path, hosted CPU

[CI run 52677186447](https://github.com/joshuaswarren/neuralsplice/actions/runs/52677186447), 2026-12-29/30, on hosted
`ubuntu-24.04` runners (4 vCPU, 16 GB), one job per family and mode. `benchmarks/aba_sparse_spec.py` drives the door's own
combined path (`door.zig runPipelineHooked`: `LSP1_ROOT_RESTORE`, then only the suffix into the managed spec pipeline)
against a stock stateless `llama-server`. **Two of three families pass the whole gate; the third, lfm3, does not, so the
"three model families" criterion of G24 is not met by this receipt.**

| Mode | Qwen3-1.7B Q8_0 | gemma-4-E2B-it Q4_0 | LFM3-1.7B Q8_0 |
|---|---|---|---|
| combined: lease + DFlash2, speedup, 95% CI | **PASS** 4.12x [4.10, 4.14] | **PASS** 2.90x [2.85, 2.93] | FAIL 4.05x [3.96, 4.13] |
| combined: door ids = stateless ids | 16/16 | 16/16 | 4/16 |
| combined: drafts accepted / offered | 61/96 | 54/122 | 105/136 |
| combined: root restored on every timed request | 16/16 | 16/16 | 16/16 |
| combined: decode-only, door / stateless | 0.95x | 0.92x | 0.91x |
| lease-only (#583's harness, no drafter) | **PASS** 4.26x, 16/16 | **PASS** 2.96x, 16/16 | FAIL 4.45x, 0/16 |

Speed is workload tokens (prompt + generated) per request-second on a 4-thread CPU with the drafter on the same four
cores. It says nothing about a GPU. Every JSON file here is the run's own `report.json`, unedited; `run.json` names the
run, the corpus and the worker environment.

## Setup

- llama.cpp `fb8774a79f7138415cb6d48d5fc85c632bfcdc0f`. Arm A is `llama-server` built from a clean tree; arm B's
  `ls-worker-llamacpp` from a second tree at the same commit with `layer-splice/native/llama-ls-partial.patch` and
  `llama-common`. Both built `-DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON`, `-j4`.
  `splice-core` from this PR (zig 0.17.1, `-Doptimize=ReleaseFast`), `liblsp1` from `make -C layer-splice/native`.
- Door: `splice-core serve --managed-decode --spec-k 2 --detokenize-url <stock>/detokenize`, session root lease on
  every request. Worker: `--layers 0:-1 --first --last --n-ctx 8192 --n-gpu-layers 0 --threads 4 --draft-spec
  draft-dflash2 --draft-model <drafter>`, with `LS_VERIFY_LIMIT=1 LS_ECON_OFF=1` (why, below). `lease-only` is the same
  door without `--managed-decode` and the same worker without the drafter.
- Workload: `docs/BENCHMARKS.md` as the corpus (`sha256 6c8d1d52...e5e9e4`): the shared prefix is its first
  `--prefix-len` tokens, each request continues it with the next 256 tokens of the file, greedy, 64 generated tokens.
  4 requests, 2 superblocks of A,B,B,A = 16 paired requests per family, one warm-up per arm (B's seeds the root).
  Control arm C = the stock server with `cache_prompt=true` on one slot, once per request, never timed.
  Prefix 2048 for the two 1.7B Q8_0 targets (a 4-thread CPU evaluates them at 44 tok/s), 4096 for gemma4.

| Family | Target | DFlash2 drafter (`general.architecture dflash`, `selector_hidden.weight`, no `markov_w1`) |
|---|---|---|
| qwen3 | `Qwen/Qwen3-1.7B-GGUF@90862c4b` `Qwen3-1.7B-Q8_0.gguf` `061b54da...90cb1a` | `oneiron-dev/Qwen3-1.7B-DFlash2-GGUF@318bfc12` `qwen3-17b-dflash2-Q8_0.gguf` `43552256...588c86` (block 8, taps 2,10,18,26) |
| gemma4 | `ggml-org/gemma-4-E2B-it-GGUF@2a8538c2` `gemma-4-E2B-it-Q4_0.gguf` `8e30dff3...e6a52` | `oneiron-dev/gemma-4-E2B-it-DFlash2-GGUF@bf9c6de0` `gemma-4-e2b-it-dflash2-Q8_0.gguf` `6fee6aed...0fd6e6b` (block 8, taps 3,13,23,33) |
| lfm3 | `LiquidAI/LFM3-1.7B-GGUF@cd0c74c5` `LFM3-1.7B-Q8_0.gguf` `8f6b2418...af20b6` | `LiquidAI/LFM3-1.7B-DFlash2-GGUF@d061c25f` `LFM3-1.7B-DFlash2-Q8_0.gguf` `0de5d363...505c0` (block 16, taps 3,7,11,19,23) |

The sha256 columns are the full content hashes in the workflow; the harness re-reads each drafter's header and records
its own sha256 in `report.json`.

## Reading

**The speed is the prefix's.** On every family the door restores the leased root on all 16 timed requests (`prompt_n`
4096 over 16 requests: only the 256-token tail is evaluated), drafts on every request and returns the stateless
server's ids where it is exact. The >= 2x is the prefill it did not redo. The decode split says the rest: with the
drafter sharing the four cores, managed decode runs at 0.91x to 0.95x of the stock server's `predicted_ms`, with
44% to 77% of drafts accepted. DFlash2 lands; a 4-thread CPU cannot pay for its forward pass. The RTX 3090 receipt
([Qwen4 DFlash2](../2026-12-16-rtx3090-qwen4-dflash2-managed/README.md)) is the GPU-side number, 1.06x at K=2.

**Token-exact on two families, against two references.** On qwen3 and gemma4 the door's ids equal the stateless
server's on 16/16 pairs, equal the stock server's own prompt-cache answers on 16/16, and that cache equals the stateless
pass on 16/16. The stateless arm repeats itself across both superblocks on every request (4/4). Both runs also passed
#583's `aba_kv_reuse` with no drafter attached, its first live runs: 4.26x and 2.96x at 16/16.

**Not exact on lfm3, with or without the drafter.** `lease-only` on LFM3-1.7B differs on 16/16 pairs with no drafter
in the process: the root-lease path itself is not token-exact on this hybrid (`snap_state`) target, so the combined
run cannot be. The control places the sensitivity in llama.cpp too: the stock server's own cache equals its stateless
pass on 8/16 pairs there (`cache_n` 1788 of 2048: it keeps a margin behind the reuse point), and the first difference
sits at index 34 of request 0. This is a worker gap on a hybrid target, not a G24 harness finding; the
`lease-only (lfm3)` job keeps the reproducer in CI. A third exact family, or a fix to the hybrid lease, is what G24
still needs.

## What the earlier runs showed

- **A 3-row VERIFY pass is not exact on every CPU target.** Runs
  [52656198707](https://github.com/joshuaswarren/neuralsplice/actions/runs/52656198707) and
  [52664518945](https://github.com/joshuaswarren/neuralsplice/actions/runs/52664518945) ran gemma4 at the CPU start width
  of 3 (`prior-runs/`): 14/16 and 12/16, every difference of the second run on one request at the same index (10), while the stock cache
  matched the stateless pass on 16/16. `LS_VERIFY_LIMIT=1` (added in this PR) makes the worker verify one row per pass,
  as plain greedy decode runs them, and gemma4 is 16/16 in every run since.
- **The worker's economics gate turns a losing drafter off.** On these CPUs it switched drafting off after 62 managed
  rounds on qwen3 and 575 on lfm3 (`managed economics off`), which is right in service and hides the combined path a
  G24 run has to show, so the combined mode sets `LS_ECON_OFF`. The gate is not evaluated by this receipt.
- **Word salad does not test a drafter.** On #583's random-word workload gemma4's drafter offered 64 drafts and landed
  none (run 52672308452, 1.69x at a 2048 prefix); over `docs/BENCHMARKS.md` it lands 44% and the family passes.
- **Pins.** The first run's three fetches failed `sha256sum`: the pins were the CDN's ETag, which on these files is the
  Xet hash. The workflow now pins the resolve URL's `X-Linked-Etag`, the content hash.
- **Hosted jobs ended at about 46 minutes, twice, by the account** (runs 52656198707 and 52664518945: "The run was
  canceled by @joshuaswarren"), before their qwen3 jobs finished. The jobs now restore and save their build cache
  whatever the harness says, and run 2048-token prefixes where the prompt evaluates at 44 tok/s.

## Reproduce

```sh
gh workflow run sparse-spec-bench.yaml            # six jobs: combined and lease-only for qwen3, lfm3, gemma4
# or, against a running stock server (:8080), DFlash2 door (:18092) and its worker:
python -m benchmarks.aba_sparse_spec --prefix-len 4096 --gen 64 --requests 4 --superblocks 2 \
  --corpus docs/BENCHMARKS.md --draft qwen3-17b-dflash2-Q8_0.gguf --target Qwen3-1.7B-Q8_0.gguf \
  --baseline http://127.0.0.1:8080 --splice http://127.0.0.1:18092 --out report.json
python -m benchmarks.aba_kv_reuse --prefix-len 4096 --requests 4 --superblocks 2 \
  --baseline http://127.0.0.1:8080 --splice http://127.0.0.1:18092 --out lease-only.json
RUN=<id> tools/collect_g24_receipt.sh <dir with the six sparse-spec-bench-* artifacts>
```

`tools/render_sparse_spec.py combined/*/report.json` prints the table above from the files.
