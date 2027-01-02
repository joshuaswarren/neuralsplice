# RTX 3090 retest: closure criteria and SLA

[Documentation home](README.md) · See also [Benchmarking and parity](benchmarking-and-parity.md), [Troubleshooting](troubleshooting.md)

The RTX 3090 24 GB card is where served-path regressions get retested. The 2026-12-23
external retest report named parity misses on the served paths: triage filed #333,
#334 and #335 that day, and the follow-up audit split the rest into #342 and #343 —
each closed by a merged fix **and** a clean retest, with the raw run committed under
`receipts/`. This
page fixes that workflow: the exact retest command, what counts as a clean pass, and
what must happen when a retest fails. Nothing here re-baselines a failure: a retest
is closed by evidence, never by argument.

## The exact retest command

Build the managed path first ([Serve your own model](standing-service.md#serve-your-own-model)),
in a repo venv (`pip install -e ./composer -e ./layer-splice`). The closure retest is
the regression matrix, which runs every served path against its own plain reference:

```sh
python tools/verify_rtx3090_matrix.py run \
    --out /path/matrix-<date> \
    --strata /path/Qwen4-35B-A3B-Compact.strata \
    --gguf /path/IQ4_XS.gguf \
    --dflash2 /path/DRAFT.gguf \
    --tokenizer /path/tokenizer.json \
    --worker-bin layer-splice/native/ls-worker-strata-q4 \
    --splice-core layer-splice/native/splice-core/zig-out/bin/splice-core

python tools/verify_rtx3090_matrix.py check /path/matrix-<date>
```

`run` needs the card. It takes `--lock` itself (default `/tmp/opus-ns-3090.lock`) and
does not start while another process uses the GPU. It writes one folder per arm and
never overwrites one, so arms can be run in several sessions. `check` needs no GPU.

`--dflash2` names the drafter the **GGUF** arms load: a `GGUF` file, not the `DF2P`
pack the strata-q4 worker takes. The managed llama.cpp worker loads `--draft-model`
through llama.cpp, so a pack fails at startup with `invalid magic characters:
'DF2P', expected 'GGUF'`, and the arm answers nothing. Both managed arms read the
245,760-token prompts through the door, which fails a buffered request that outlives
`--timeout` (default 300 s) — shorter than that prefill. `run` therefore passes a
one-hour budget, and a hand-run `splice up` needs `--timeout 3600` for the same
prompts.

The same arms wait for a cold 19 GB IQ4_XS load, which outlives the 120 s worker-ready
default and then fails as `stage0 never became ready` with the model still loading.
`run` passes `--ready-wait 900` to `splice up`, and `--respawn-wait 900` to the door
it starts directly, which spawns stage0 itself.

The six arms:

| Arm | What runs | Requirement |
|---|---|---|
| `Q4-A1` | strata worker, `--no-draft` | reference |
| `Q4-B1` | `splice up PACK.strata` | 9 long + 24 short requests match `Q4-A1`, drafts accepted |
| `Native-A1` | llama-server without speculation | reference |
| `Native-B1` | `splice up IQ4_XS.gguf` | 9 long requests match `Native-A1` |
| `DFlash2-A1` | managed worker without a drafter | reference |
| `DFlash2-B1` | `splice up IQ4_XS.gguf --draft-model` | 9 long requests match `DFlash2-A1`, drafts accepted |

A long request has 245,760 prompt tokens or more. A match is the same token IDs,
text and finish reason. Every arm also streams the three long prompts once, which
must give its own buffered text.

When the report targets the managed door itself, also run the launch gate, which
adds the legs the Dec-19 e2e proof missed:

```sh
flock /tmp/opus-ns-3090.lock .venv/bin/python tools/verify_strata_3090.py \
    --repo . \
    --model /path/Qwen4-35B-A3B-Compact.strata \
    --prompts /path/prompts12.txt \
    --splice-core layer-splice/native/splice-core/zig-out/bin/splice-core \
    --worker-bin layer-splice/native/ls-worker-strata-q4 \
    --tokenizer /path/tokenizer.json \
    --out /path/strata-3090-gate
```

It runs four legs — `identity_alias`, `chat_transport`, `short_panel`, `long_cache`.
Every leg fails closed: a missing input, a skipped test or a refusal counts as a
gate miss, never a pass.

For bisecting a single reported prompt, `receipts/2026-12-23-rtx3090-q4-short-panel/panel.py`
runs one arm at a time; it is the diagnostic tool, not the closure retest.

## What a clean pass is

A retest closes only on **zero failures on main**: both commands exit 0, run against
one clean build of `main`.

Concretely, all of the following hold:

1. **One clean main build.** One repo commit with no local patches and no uncommitted
   changes; worker and splice-core built from that tree; the matrix reports all arms
   from that one build. Nothing opt-in is set: the tools strip the known opt-in
   environment variables, and the operator adds none.
2. **`check` exits 0.** All six arms are present, and per arm: every managed request
   matches its plain reference exactly (token IDs, text bytes, finish reason), the
   three streamed long prompts match their own buffered text, managed arms show real
   draft acceptance (`mode=managed-decode`, `0 < accepted <= offered`), and the
   reference arms drafted 0 tokens.
3. **Zero warnings.** The server logs were read and no warning line was found,
   except the five unconditional benign startup `W` lines emitted by pinned
   `llama.cpp` (`fb8774a7`) on local loopback partial-offload runs that
   `verify_rtx3090_matrix.py check` filters itself (`W srv server_setup:
   security: no API key is set and CORS allows all origins`, `W model has
   unused tensor blk.40.* -- ignoring`, `W resolve_fused_ops: layer N is
   assigned to device CPU but fused top-k mask is assigned to device
   CUDA<n>[ (usually due to missing support)|, disabling fused top-k mask]`,
   `W resolve_fused_ops: fused top-k mask not supported, set to disabled`, and
   `W srv init: chat template supports preserving reasoning, it is enabled by
   default`). Every other `W`
   or `E` line, `"warning"`, or `[splice]` fallback fails the check. A clean
   pass uses no `--allow-warning` patterns; if one is unavoidable, the
   receipt names the pattern and why, and the pass is not called clean.
4. **The gate exits 0** (when run). All four legs `ok`: `identity_alias` detects the
   Strata family and aliases resolve; `chat_transport` scores `tests>0, skipped==0,
   failures==0, errors==0` from junitxml — a stale binary that makes the file skip
   is a miss, not a pass; `short_panel` verifies exact plain-vs-managed raw-ID
   parity and real draft acceptance under the matched KV precision, **and**
   matches all 12 **FP16 KV** `strata-q4-lite` reference hashes (`PR198_FNV64`) —
   in a single pass when running `--kv fp16` (or when `splice up` selects FP16),
   or via an automatic `--kv fp16` managed reference pass after the default INT8
   KV run (as on RTX 3090 24 GB at 262,144 context); `long_cache` reports
   `reused>0` on every expected cache hit plus fresh-request token parity
   (`reused==0` on an expected hit is the exact miss Wiktor's launch-blocking
   report hit 44 times).
5. **Exit codes are read literally.** `0` passed, `1` failed, `3` not started.
   Exit 3 and a partial `--arms` run are bisecting states: they are reported, never
   counted as a run, and never close anything.

One differing token, one skipped leg, or one unallowed warning line on `main` is a
failure. There is no partial pass.

## SLA: filing issues for regressions

A failure that reproduces on a clean main build is a regression. The workflow:

| Step | Deadline | Evidence |
|---|---|---|
| Reproduce on clean main | before filing | matrix or gate output folder, build SHAs |
| **File the issue** | **within 24 h; CI files a P0 tracker on the next six-hour run** | [Escalation](#escalation-ci-opens-the-tracker-and-assigns-p0) |
| Root-cause and fix PR | references the issue; the merge does not close it | PR link |
| Retest on main after the merge | clean pass before closing | receipt committed |
| Close the issue | only then | closing comment links the receipt |

The 24 h filing deadline is the observed practice from the 2026-12-23 report: the
gist landed that day, and #333 was filed at 18:35Z, #334 at 19:06Z and #335 at
19:41Z — within hours — with #342 and #343 at 00:22Z once the audit had split the
remaining misses out. Codified: an issue goes up the same day the failure
reproduces, and never later than 24 h after. CI files the tracker itself when
the external report's verdict is FAIL, so the deadline does not depend on
someone noticing the gist. The reproduction evidence below is still added to
that issue once a clean main build has been run.

The issue must contain, so the next retest does not start from scratch:

- the exact retest command and the build SHAs (repo commit, worker, splice-core),
- the matrix or gate output folder (or its `result.json` / `strata-3090-gate.json`),
- the first divergent token index and the prompt,
- the `/v1/splice/stats` payload,
- the server-log lines around the first warning or divergence.

A report that does not reproduce gets the same treatment, not silence: file the
issue, run the matrix on it, and close it with a no-repro receipt that names the
report, the build SHAs and the arms run. Both outcomes answer the report.

## Escalation: CI opens the tracker and assigns P0

`.github/workflows/rtx-3090-retest-escalate.yaml` is the filing step. It runs
every six hours (00:07, 06:07, 12:07, 18:07 UTC), on manual dispatch, and on a
push to `main` that touches the workflow, `tools/ci_rtx3090_escalate.py` or
this page. The open-work gate cannot see a failure that exists only in the
external report.

The report is Wiktor's gist
[`2b59912554fb0513dc6a6a2a01677413`](https://gist.github.com/wjarka/2b59912554fb0513dc6a6a2a01677413),
file `neuralsplice-256k-report.md`. The job reads the latest revision. A
failure in the summary (including `FAIL / incomplete`) is a detected
regression. A failure that appears only in a quote, a fenced log or an
appendix is not. A truncated file, an unexpected owner, or a verdict the job
does not recognize fails closed (exit 2) and files nothing.

When that revision is a FAIL and no open issue already tracks it, the job
opens one issue:

- title `[P0] RTX 3090 external retest regression (<revision>) at <commit>:
  <failing case>`
- labels `rtx-3090-retest`, `priority:P0`, `bug`
- body generated by the job, containing the line `Regression-Id: <permalink>`,
  `Priority: P0`, one `Failing case: <name>` line per failing check from the
  report's summary sections, `Retested commit: <40-hex>` (the commit the
  report tested: `git rev-parse HEAD` in the report, or its exact-upstream
  `tree/<sha>` link), and `Detected at: <main SHA>` (the main HEAD of the
  run that opened the issue)

`priority:P0` is the priority assignment. It means an external served-path
regression: it outranks an ordinary bug, the fix pull request references the
issue, and the issue stays open — the open-work gate stays red — until the
closure criteria below are met. The label is created if it does not exist.
An open `rtx-3090-retest` issue that lacks `priority:P0` gets the label added,
including one filed by hand. A second run for the same revision does not open
a second issue. A hand-filed issue avoids a duplicate by carrying the
`rtx-3090-retest` label and the revision permalink, or the exact
`Regression-Id:` line.

A fix pull request is not the tracker. The merge does not close the retest,
so a pull request that mentions the permalink does not suppress the issue.
PASS and PENDING open nothing. The issue body does not copy the external
Markdown: the only external text it carries is the failing case labels,
sanitized (markdown-active characters and link schemes stripped, length
capped). Manual dispatch can set `dry_run` to print the action and write
nothing; the schedule cannot.

The gist is read anonymously, with one retry after a backoff when GitHub
rate-limits the read. Two HTTP 403s shaped this: the 2027-01-01T03:22Z run
read the gist anonymously and hit the shared self-hosted runner's egress-IP
burst limit while the token-authenticated gate on the same runner succeeded;
the 2027-01-01T04:15Z runs then showed the other side — the Actions
`GITHUB_TOKEN` is an installation token and the gists API answers it with
403, so the token goes only on the `/repos/` calls. A FAIL report that
names no 40-hex commit it tested fails closed (exit 2) and files nothing:
the tracker opens with the failing case name and the commit hash, or it
does not open.

Filing on the next scheduled run is inside the 24 h deadline when the job is
up. If the job cannot reach GitHub it exits 2 and files nothing, and the
human deadline still stands.

## Closing a retest

An issue is closed when all of these exist:

1. the fix is merged to `main`,
2. the retest (§ The exact retest command) passes clean on `main` — zero failures,
   as defined above, after the merge,
3. a receipt is committed under `receipts/YYYY-MM-DD-rtx3090-<name>/` whose README
   names the arms, the build SHAs (worker and model hashes included) and the result,
   following the model of
   [`receipts/2026-12-23-rtx3090-q4-short-panel`](../receipts/2026-12-23-rtx3090-q4-short-panel/README.md)
   and [`receipts/2026-12-23-rtx3090-short-long-audit`](../receipts/2026-12-23-rtx3090-short-long-audit/README.md),
4. the closing comment links the receipt and the matrix folder.

An unresolved failure stays open with its receipt attached and is re-run at the next
retest — it is never closed as "cannot reproduce" without the no-repro receipt, and
never re-triaged from scratch. Where a fix changes a claim the repo advertises, the
receipt also lands in the capability ledger the CI gate checks
(`layer-splice/tools/validate_capabilities.py`).

## What this page does not cover

- Throughput numbers and their controls: [BENCHMARKS.md](BENCHMARKS.md).
- The managed-path build itself: [standing service](standing-service.md).
- Parity debugging when a single route misbehaves outside a retest:
  [Troubleshooting](troubleshooting.md#tokens-differ-from-the-plain-engine).
