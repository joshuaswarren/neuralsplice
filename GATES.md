# Gates: bare GB10 integration

OWNS: native/bare-worker/**, layer-splice/tests/test_bare_gb10_live.py, receipts/bare/**

Scope: implement every bare blueprint requirement with exact raw-ID parity and private-only artifacts. Upstream (thefullctx/bare-engine) is read-only: no push, no PR, no public NeuralSplice mention.

Protocol contracts (record dispatch, reply flag masking, EOG packing, EXPORT_KV ordering, pending resolution) live in `native/bare-worker/src/protocol.rs` and are unit-tested on every host through the scripted engine — the CUDA bin only implements the trait.

- [ ] G0: this ledger states outcomes that can fail
  CHECK: node <unlazy>/scripts/gate-lint.mjs GATES.md  # the fleet skill path
  EXPECT: LINT OK
  EVIDENCE: LINT OK (2026-12-14, x86 host, head rework after the cross-family review)

- [ ] G1: the ABI selftest and the host-independent tests pass on any Linux host (no CUDA): bindings against the real liblsp1 archive, the wire codec (round trip, FP8 refusal, truncation, magic/format, trailing bytes, ringless), EOG packing, session paths, and the protocol contracts (EXPORT rides after the token op with pending resolved first; EXPORT without --chan-kv refuses; EOG reply masks request upper bits; COMMIT emits nothing and RESET clears; a 9-row verify returns 9 rows, never clipped)
  CHECK: bash -lc 'cd layer-splice/native/bare-worker && cargo test && cargo run --bin bare-worker-abi'
  EXPECT: 11 tests pass and BARE_ABI_OK
  EVIDENCE: 11 passed; 0 failed (cargo test, x86) and BARE_ABI_OK (2026-12-14); cargo fmt --all -- --check clean
  EVIDENCE: re-verified on this host — 11 passed; 0 failed and BARE_ABI_OK (2026-12-29, x86, head 9c2b2602)

- [ ] G2: the wire cross-language contract holds: the Python gate parses the Rust worker's --wire-dump bytes field for field (fingerprints, settings, taps, pos, tokens, 8 canonical tensor sets in order, drafter ring, full consumption with no trailing bytes)
  CHECK: python3 -m pytest -q layer-splice/tests/test_bare_gb10_live.py -k "wire_dump or abi_selftest"
  EXPECT: 2 passed
  EVIDENCE: 2 passed, 4 skipped (live env absent on the x86 host) (2026-12-14)
  EVIDENCE: re-verified on this host — 2 passed, 4 deselected by the -k filter (2026-12-29, x86, head 9c2b2602)

- [ ] G3: the live worker compiles on the GB10 host with the pinned bare-model (BARE_SRC @ 357802b, worktree-safe rev-parse pin check) and refuses a non-device-resident engine
  CHECK: on the GB10 host, in the repo checkout: BARE_SRC=<host bare-engine checkout> \
  ./layer-splice/native/bare-worker/configure.sh && \
  cargo build --release --features live --bin bare-worker  # printf BARE_BUILD_OK
  EXPECT: BARE_BUILD_OK
  EVIDENCE: pending the Spark (the pinned checkout's bare-cuda build script needs the CUDA toolchain; x86 cannot compile-check the live bin)

- [ ] G4: live parity on the leased GB10 — untouched CUDA serial greedy vs the mailbox protocol vs the 7/8/9-row verify blocks vs adapter-mismatch refusal vs discarded-pending isolation, raw IDs identical or refuse
  CHECK: BARE_SRC="${BARE_SRC:?}" MODEL="${MODEL:?}" DFLASH="${DFLASH:?}" python3 -m pytest -q -x layer-splice/tests/test_bare_gb10_live.py
  EXPECT: all live tests pass (missing inputs fail)
  EVIDENCE: pending the Spark lease (all six live tests fail on missing inputs by design; wiring is complete)
