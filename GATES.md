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

- [x] G2: the wire cross-language contract holds: the Python gate parses the Rust worker's --wire-dump bytes field for field (fingerprints, settings, taps, pos, tokens, 8 canonical tensor sets in order, drafter ring, full consumption with no trailing bytes)
  CHECK: python3 -m pytest -q layer-splice/tests/test_bare_gb10_live.py -k "wire_dump or abi_selftest"
  EXPECT: 2 passed
  EVIDENCE: automatic-evidence=v1; definition-sha256=2016aa781b16e5b27c4dac76a8353685dcbc9a3be51faefa2b8f634b1a3484e7; exit=0; EXPECT=matched; output-sha256=fb935fc082775ec69a190057dfe14555e5777d55c0b4c5d35cd07c8ebfaf9029; output-bytes=112; shell=/bin/sh; cwd=/home/joshuawarren/src/neuralsplice/.ai/squawk/worktrees/ef453043-05ab-4d28-92a6-1314b1e5fc3c; path=6999b461b579/11 entries

- [ ] G3: the live worker compiles on the GB10 host with the pinned bare-model (BARE_SRC @ 357802b, worktree-safe rev-parse pin check) and refuses a non-device-resident engine
  CHECK: on the GB10 host, in the repo checkout: BARE_SRC=<host bare-engine checkout> \
  ./layer-splice/native/bare-worker/configure.sh && \
  cargo build --release --features live --bin bare-worker  # printf BARE_BUILD_OK
  EXPECT: BARE_BUILD_OK
  EVIDENCE: BARE_BUILD_OK on the GB10 host against 357802b (2026-12-29), after fixing E0609 in live.rs: adapter_fingerprint() is a [u8; 16] at the pin. live.rs rejects an engine that is not device-resident; that refusal was not run

- [ ] G4: live parity on the leased GB10 — untouched CUDA serial greedy vs the mailbox protocol vs the 7/8/9-row verify blocks vs adapter-mismatch refusal vs discarded-pending isolation, raw IDs identical or refuse
  CHECK: BARE_SRC="${BARE_SRC:?}" MODEL="${MODEL:?}" DFLASH="${DFLASH:?}" python3 -m pytest -q -x layer-splice/tests/test_bare_gb10_live.py
  EXPECT: all live tests pass (missing inputs fail)
  EVIDENCE: pending the Spark lease (all six live tests fail on missing inputs by design; wiring is complete)
