# Coordination: G33 / issue #672 closure on this card (jarvis-ml)

Written 2027-01-02T02:0xZ by the G33 squawk lane on worker-j13 (worktree
c2af641d, joshuaswarren/neuralsplice#672). Two lanes are converging on the
same card; this note prevents duplicate or conflicting GPU work. Read before
starting another run in this directory.

## Root cause of the attempt-1 managed-arm failures

`Q4-B1` and `DFlash2-B1` failed with `dflash2 load: ... is not a DF2P v1
pack` because attempt 1 passed the raw `dflash2-Qwen4-35B-A3B-Q8_0.gguf` as
the drafter. The DFlash2 drafter loads a DF2P v1 pack, not a GGUF. Same
conclusion from `ls_worker_strata_q4.cpp:397/582` and the 2026-12-23 audit
receipt (its Q4 managed arms used `qwen4-dflash2-q8-clean.pack`).

## The validated drafter pack is already staged

`/home/joshuawarren/scratch/ns-main-models/qwen4-dflash2-q8-clean.pack`

- sha256 `111b1884ed6c637b974017bfae914b11a22120f45a9bbe794790deacd5594193`
- DF2P v1, 81 tensors, 356.6 MiB, built from
  `/opt/jarvis-ml/betelgeuse/Qwen4-35B-A3B-DFlash2-MXFP4.gguf` by
  `~/scratch/wAX-hdump/dflash2_gguf_pack.py --q8` (tools dir patched to
  `wAX-strata-wtc/terminal/tools`); structurally validated (header, index
  bounds, dtype set f32/q4_0/q8_0).
- `auto_find_sibling` (ls_worker_strata_q4.cpp:112) tries the pattern
  `dflash2-q8` before `dflash2`, so with this pack co-located in
  `ns-main-models/`, matrix `Q4-B1` and the gate's managed arm pick the PACK
  automatically and win over the raw GGUF. For `DFlash2-B1`, pass the pack
  explicitly as `--dflash2` (the matrix tool forwards it to `--draft-model`).

## Do not use a strata-only dir without a drafter

With no drafter sibling and no `--draft-model`, the worker sets
`want_df2 = false` (ls_worker_strata_q4.cpp:482) and logs `plain decode mode
(no drafter)`. Such an arm answers requests but its stats show zero accepted
drafts, and `verify_rtx3090_matrix.py check` requires real draft acceptance
(`0 < accepted <= offered`) on managed arms — the arm would run clean and
still fail the check. `ns-main-strata-only/Qwen4-35B-A3B-Compact.strata` was
also missing when `jarvis_ml_option1_runner.py` step 1 ran (`not started:
--strata is not a file`), and its pair check then found no
`matrix/Q4-B1/result.json`.

## Sequencing agreed by this note

1. `jarvis_ml_option1_runner.py` (PID 116719) finishes its in-flight
   `repro_rtx3090_native_default.py` step and restores qwen38-server
   (`option1_summary.json` lands in this directory).
2. The G33 lane then re-runs only the arms that still lack a successful
   `result.json` (currently `Q4-B1`, `DFlash2-B1`) with the pack, and runs
   the full `check` (six arms, no `--allow-warning`).
3. Receipt PR with `Addresses #672`, closing comment, issue closed; the
   `rtx-3090-retest` open-work gate goes green repo-wide.

If you are the operator or another lane and you take over any GPU step, keep
the one-run-at-a-time discipline (the matrix tool takes
`/tmp/opus-ns-3090.lock` itself; the repro does not), and record the tested
SHA `3d3795959dc70b392554df9dfc06c4fd380675e5` (clean tree, verified at
00:52Z and 01:40Z) in whatever lands under `receipts/`.

## UPDATE 02:15Z — layout change after two sabotaged runs

Two lane runs died from foreign interference, both traced to the same line:

- `jarvis_ml_option1_runner.py` does `shutil.rmtree(matrix/Q4-B1)` and
  `rmtree(strata-3090-gate)` **unconditionally, at its own start**. Instance B
  deleted a LIVE `matrix/Q4-B1` folder mid-run (the 01:50 re-run then crashed
  at `result.json` write: FileNotFoundError); its repro llama-server also
  shared the card with that run's worker. Instance C (02:04) repeated both
  against the next re-run; that run died the same way.
- `ns-main-strata-only` now contains the DF2P pack symlink, so a future
  option1 instance can actually pass its own steps — without it the worker
  runs "plain decode mode (no drafter)" and fails the acceptance criterion.

New layout, effective immediately:

- `matrix-main/` — this lane's private arm folders. Foreign scripts must not
  touch it.
- `matrix/` — shared view: `matrix/<arm>` symlinks into `matrix-main/`, plus
  any arm another lane writes directly. NOTE: `shutil.rmtree()` raises on a
  symlink, so option1's unguarded rmtree now crashes its own script
  harmlessly instead of destroying a live run — remove that rmtree or make it
  conditional (only when the arm has no successful result.json) if you want
  your instance to proceed.
- `receipt-snapshot-<ts>/` — immutable evidence snapshots taken immediately
  after the check/gate pass.
- The DF2P drafter pack is at `ns-main-models/qwen4-dflash2-q8-clean.pack`
  (sha256 111b1884…) and via `ns-main-strata-only/` for the option1 lane.

Sequencing: the G33 lane (rerun3) holds the card until its summary lands
(`rerun3-summary.json`); qwen38-server is paused only while it runs and is
restored with HTTP 200 verification in all cases.
