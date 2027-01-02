# RTX 3090 clean-main retest: status record for #672 (INCOMPLETE — not closure evidence)

2027-01-02 · G33 lane record for #672
Addresses #672

## Status: OPEN — closure criteria not yet met

This record documents what ran on the RTX 3090 (`jarvis-ml`, VM 900 on
`jarvis`, sm_86) against clean `origin/main`
`3d3795959dc70b392554df9dfc06c4fd380675e5` (includes the #665 fix, squash
`6b930d46`), what passed, what blocked, and what remains before #672 can
close per `docs/rtx3090-retest.md` § "Closing a retest". Exit codes are read
literally: a pass requires 0; nothing below is waved into a pass.

## Verified on-card at `3d379595` (all artifacts hashed below)

| check | result | evidence |
|---|---|---|
| Reported case, targeted live reproducer (`repro_rtx3090_native_default.py live --starts 3 --request-words 12000`, schema `rtx3090-native-default/1`) | **PASS, rc=0** (`reproduced: false`) | `repro-native-default-live.json`, sha256 `a4dc749c…771c5`: `planned_context=262144`, `native_reference_context=262144`, `handoff=deterministic plain llama-server (fixed_native)`, 3/3 starts HTTP 200, `rejected_context=false`. At `b7d047b6` the same starts refuse the 240K class at n_ctx 8192 (`exceed_context_size_error`). |
| Planner-level regression test (`layer-splice/tests/unit/test_native_default_zero_ctx.py`) | **PASS** | 1 passed (0.46s) on the closure lane; fails at `b7d047b62428`. |
| `Q4-A1` (Strata plain reference) | **PASS** 33/33 requests, 0 warnings | `matrix/Q4-A1/result.json`, sha256 `873df07a…2db90b04`, build `3d379595… splice-core 263d925e01ed`. |
| `Q4-B1` (Strata managed, rebuilt DF2P drafter pack) | **PASS** — token-exact vs `Q4-A1` (9/9 long, 24/24 short, 3/3 streams), real drafts (`spec: offered=3426, accepted=806, accept_rate=0.2353`), 0 warnings | `matrix-main/Q4-B1/result.json`, sha256 `050f2af0…79bfac2a`; `verify_rtx3090_matrix.py check` pair lines reproduced in `check` runs. |
| `Native-A1` (plain llama-server reference, IQ4_XS 245,760-token prompts) | **arm answered** 9/9 long + 3/3 streams, planned `--ctx-size 262144`, layers=25 | `matrix-main/Native-A1/result.json`, sha256 `d0ab818c…0971dd42`. Its server log carries the 34 unconditional benign `llama.cpp` `fb8774a7` startup `W` lines (PR #685 + the follow-up commit on this branch filter them; every other `W`/`E`/`warning` still fails). |
| Four-leg Strata gate (`verify_strata_3090.py`), pass 4 | 3/4 legs `ok`; `short_panel` FAIL — **harness defect, not served-path** | `identity_alias` ok, `chat_transport` ok, `long_cache` ok (8/8 hits, 237,568 reused, 0 zero-reuse, 64.7s cold prefill); `short_panel` diverged 24/24 because the gate's direct plain worker ran `kv_format=fp16` while the served default auto-enables int8 KV (#308). Fixed properly in PR #685 (matched INT8 KV + automatic `--kv fp16` pass against all 12 `PR198_FNV64` hashes), extended on this branch. |

## Not yet run / not yet passing — why #672 stays open

1. **Matrix arms `Native-B1`, `DFlash2-A1`, `DFlash2-B1` have no passing
   `result.json` yet.** The pass that was running them (`rerun6`, launched
   09:31Z / 03:31 CST after the VM's scheduled 02:32 CST cold restart) was
   stopped deliberately at 11:01Z / 05:01 CST: post-reboot the launcher
   planned `Native-B1` with `--n-gpu-layers 26` while the already-recorded
   `Native-A1` reference carries `layers=25`, and `check` requires a managed
   arm's GPU-layer count to equal its reference's. A clean pass needs the
   native pair (and the two DFlash2 arms) planned under one card state so
   reference and managed layers agree — i.e., a fresh six-arm pass (or
   Native-A1 + Native-B1 + DFlash2-A1 + DFlash2-B1 together in one run) with
   the PR #685 harness fixes applied.
2. **Harness fixes are not merged yet.** PR #685
   (`fix/rtx3090-verifier-benign-warnings-and-kv-parity`) carries the benign
   `fb8774a7` startup-warning filter and the Strata gate KV-parity fix; its
   CI is green except the repo-wide `no-open-retest` gate (red by design
   while #672 is open). The commit on this branch adds the remaining two
   benign startup lines observed verbatim in the live `Native-A1` log
   (`W resolve_fused_ops: … (usually due to missing support)` /
   `W resolve_fused_ops: fused top-k mask not supported, set to disabled`,
   and `W srv init: chat template supports preserving reasoning, it is
   enabled by default …`) — 34 lines total, verified: with all five
   patterns, `check` passes `Native-A1` with 0 warnings while every real
   warning still fails (`54 passed` in `tools/test_verify_rtx3090_matrix.py`,
   `36 passed` in `tools/test_verify_strata_3090.py`).
3. **The updated four-leg gate has not yet been executed to exit 0 on the
   card.** Pass 4 proved the mechanism (3/4 legs ok; `short_panel` fp16-vs-int8
   mismatch) and the fixed tool is staged in the card overlay, but the
   finalize pass that would run it was cancelled with `rerun6` before
   executing.

## Build SHAs (the clean build everything above ran against)

| artefact | SHA / version |
|---|---|
| repo commit (`ns-main-retest-20270102`, clean tree, verified before every pass) | `3d3795959dc70b392554df9dfc06c4fd380675e5` |
| `ls-worker-strata-q4` | `896957cdab2515f99ae26dddb0670e1ff327696657556f31bfb516c591618fd7` |
| `splice-core` (zig 0.17.1, ReleaseFast) | `263d925e01ed3485f14cb685d62a32e91b1c9df0448c1de996a8b4ce670228dc` |
| `llama-server` (native arms) | `1.1.1-dev build 13001 commit fb8774a79` (pinned rev `fb8774a79f7138415cb6d48d5fc85c632bfcdc0f`) |
| layersplice / composer | `1.0.0` / `1.1.0` (editable installs of that tree) |
| python | `3.12.3` |
| Qwen4-35B-A3B-Compact.strata | `57bd0ebba1813cbbc0677803fe63ea35a09bb6131273da765a8a2dde979a4829` |
| Qwen4-35B-A3B-PLE-Q4.gguf | `2d98fe1c307fa80497dfc5e10ac47afddee0154a210f420431fe51831cda2c60` |
| Qwen4-35B-A3B-UD-IQ4_XS part 1 | `9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832` |
| Qwen4-35B-A3B-UD-IQ4_XS part 2 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| dflash2-Qwen4-35B-A3B-Q8_0.gguf (raw GGUF, not a valid drafter) | `1e439e77bc50babc765e0797434f5b30856005e05d64ad2ce21759bc5409704a` |
| qwen4-dflash2-q8-clean.pack (DF2P v1 drafter, rebuilt + validated) | `111b1884ed6c637b974017bfae914b11a22120f45a9bbe794790deacd5594193` |
| tokenizer.json (`.../sushi-native-ruler-1f540129/pack/tokenizer.json`) | `0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3` |
| gate prompts (`receipts/2026-12-17-gb10-strata-mtp-panel/strata-prompts.txt`) | `2f3d2021cd135861a8e6101ecd05866c7f0fa1fbf566e80352a8962f1879bd7c` |

## Incident timeline on the card (why the passes restarted)

1. **Attempt 1 (00:52–01:39Z):** `Q4-A1` passed; `Q4-B1`/`DFlash2-B1` failed
   closed on a staging error (raw GGUF passed as drafter; the worker needs a
   DF2P v1 pack). A second lane converged on #672 and stopped the matrix
   unit from outside mid-`Native-A1`. See `COORDINATION-G33.md`.
2. **Drafter fix:** pack rebuilt from the betelgeuse MXFP4 GGUF
   (`dflash2_gguf_pack.py --q8`, committed here), structurally validated,
   and proven live (`DFlash2 drafter on (q4lite) … fmt=Q8_0 … tree_n=8`,
   `Q4-B1` accepted 806/3426 drafts at token-exact parity).
3. **Sabotage + layout fix (01:40–02:17Z):** the second lane's
   `jarvis_ml_option1_runner.py` unconditionally `rmtree`d the shared
   `matrix/Q4-B1` folder while arms were live (twice) and shared the card
   with its repro server. Fixed by moving arm folders to a private
   `matrix-main/` with `matrix/` as a symlink view (an unguarded rmtree on a
   symlink now fails its own script instead of destroying a live run), plus
   fixing this lane's own `LLAMA_BIN` PATH omission that had emptied native
   planner candidates.
4. **Gate finding (02:19–02:27Z):** 3/4 legs ok; `short_panel` fp16-plain vs
   int8-served mismatch → PR #685 + the branch commit.
5. **Scheduled VM poweroff + wedged backup (08:31–09:31Z / 02:31–03:31 CST):**
   VM 900 powered off in its scheduled overnight window; the cold-restart
   unit was blocked by a wedged CT 232 (`langfuse`) vzdump (PBS reader stuck
   ~5h at identical byte counts, zero I/O). Stopped the wedged task via
   Proxmox's stop endpoint (lock released, snapshot cleaned); the owner's
   cold-restart unit then booted VM 900 cleanly and services recovered.
   `Q4-A1`, `Q4-B1`, `Native-A1` results survived on disk.
6. **Post-reboot pass (`rerun6`, 09:31–11:03Z):** planned `Native-B1` at 26
   GPU layers vs the pre-reboot `Native-A1` reference's 25 — a layer-count
   mismatch `check` cannot accept. Stopped cleanly (SIGTERM → restore →
   `8091=200`, `18092=200`, `remnic` + `remnic-worker` active), card left
   quiet, all lane processes exited.

## What closes #672 from here

1. Merge the harness fixes (PR #685 + the branch commit extending the
   benign-startup filter to all 34 observed lines).
2. One uninterrupted card pass with a consistent card state: all six arms
   (or the four remaining arms planned together so `Native-B1.layers ==
   Native-A1.layers` and `DFlash2-B1.layers == DFlash2-A1.layers`),
   `verify_rtx3090_matrix.py check` exit 0, and the updated
   `verify_strata_3090.py` exit 0 (matched INT8 KV + automatic FP16 PR198
   pass). Reference duration on this host: native-reference arms ~3–3.5h
   each (245K partial-offload CPU decode ~0.16–0.2 tok/s), managed/drafted
   arms ~2h, gate ~30–40 min — roughly an overnight run (~10–14h total from
   a quiet card; schedule outside the 02:30 CST cold-restart window or
   disable that window for the run).
3. Replace this status record with the passing receipt (or land the passing
   receipt beside it), post the closing comment linking fix #665 + receipt +
   matrix folder, and close #672. The `rtx-3090-retest` open-work gate goes
   green when #672 closes.

## Where the raw run lives

`jarvis-ml:~/scratch/rtx3090-retest-20270102/` — `matrix/` (shared view),
`matrix-main/` (`Q4-B1`, `Native-A1` green; partial dirs moved aside),
`receipt-snapshot-20270102T022544Z/` (pass-4 gate logs + junit),
`repro-native-default-live.json`, `rerun6-summary.json`. Production
restored and verified 11:03Z / 05:03 CST: `qwen38-server`, `remnic`,
`remnic-worker` all `active`, `:8091/health` and `:18092/v1/models` HTTP 200.
