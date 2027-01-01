#!/usr/bin/env python3
"""Stop on source drift. Review the model before updating any digest."""
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PINS = {
    # XkvWire.recognize models descriptors without `loop` and `index`: K and V planes from one start
    # token on. Those two fields add per-layer starts and a third plane, each still exact by
    # Chunks.exact_plane, but the recognizer does not model them (tests/unit/test_loop_cache.py does).
    # The `alloc` parameters on _slot/_copy_prefix change only where the destination arrays come from
    # (a page pool's recycled pages instead of fresh mmaps); shapes, dtypes, tiling and coverage are
    # unchanged, so buffer provenance stays below the modeled abstraction.
    # The writer now emits the same CHUNK header and packed bytes from views. The buffered
    # reader checks the same complete payload before copying it; the frame/coverage rules
    # of XkvWire.recognize are unchanged.
    # Coalescing contiguous heads changes buffer boundaries, not the payload bytes or CRC seen by stepFrame.
    "xkv-bridge/xkv/wire.py": "9fbb29f1e7404475825ed7af0fee17bcb992ae4cf1909b6af0c1d774098edf52",
    "layer-splice/layersplice/spec_verify_batch.py": "77269b06a0eb7c80a4e5ea39a41f5e419de454b740d17b76788976fe0b0db7ff",
    # The models cover commits, rollback and sampling. The request deadline (Lease) is not modelled: it decides
    # how long a wait may last, never which tokens are committed.
    # resetForSeed() adds the prompt length to the reset before a root seed. The models start after a reset.
    # ngram/history/prompt suffix proposals moved verbatim into suffix_lookup.zig and now return
    # borrowed slices of the same tokens (findLast is bit-identical, pinned by referenceNgram parity
    # tests). Which tokens a draft proposes is unchanged; borrow discipline (sendVerify copies,
    # draft_len snapshots before emitBatch) is a memory concern below the VERIFY/COMMIT model.
    "layer-splice/native/splice-core/src/driver.zig": "a407c1d21a2b05011409bb357b0741e15fa7779f8dfd40ff3acacda139f30ecd",
    "layer-splice/native/ls_q4_rejection.h": "1526bc5ff1accede9b7be9154f4cd58c80172f6245aa97564779d2e19a4f00c0",
    # The fp16 record conversion now writes eight lanes at a time; the AVX2 path reproduces the
    # scalar integer round-to-even bit-for-bit (test_strata_q4_worker t_f16_rows sweeps every
    # exponent under both signs plus rounding, subnormal and NaN/Inf boundaries for row lengths
    # 0-17). No model covers logit values, and VERIFY compares token IDs.
    "layer-splice/native/ls_q4_sample_window.h": "578e458cec9838cb91bfcd1711ab929b248cced8531e0c0f74abba3a03430e0f",
    "layer-splice/layersplice/ls_bench.py": "fd1a0562ceb44024659d00ab0418a2c5f55e411a4e3d850b1b2401eec74522f4",
    # lsp1_progress() in the prompt loop bumps a counter the models do not have; no row or commit depends on it.
    # Prompt batch cuts (prompt_cuts.h) decide how a prompt is split, never which rows it has. A replay repeats them.
    # Prefill reuse stops at a matching batch cut within the proven token prefix. Replaying from
    # that cut still ingests the same prompt rows in order; it does not change the VERIFY/COMMIT model.
    "layer-splice/native/prompt_cuts.h": "a618d8d7474dc669913e5ee6cd5ae20f29f9632dd1f97abecf0a286575df5414",
    # The startup calibration's submit batching (scalar continuation row) is likewise below the
    # modeled abstraction — the models bind verdicts and commits, not submit-row shapes.
    # Compact retry publishes one settled submit to the drafter; the target's verdict and trim are unchanged.
    # NaN and Inf logits keep their value in the fp16 record. No model covers logit values, and VERIFY compares token IDs.
    # Reporting progress during COMMIT replay affects the lease, not the committed rows.
    # The SandRunes ABI probe and width-one OECP server exit before the LSP1
    # submit loop. Neither changes Ring's pending rows, replay, or commit.
    # LS_VERIFY_LIMIT caps the VERIFY width after every calibration: it changes how many rows one
    # VERIFY submit carries (1 = the serial control, as plain greedy decode runs them), never the
    # verdicts, trims or commits the models bind. The CPU start width of 3 is not exact on every
    # target (receipts/2026-12-29-g24-sparse-spec-cpu, gemma-4-E2B-it Q4_0: one answer at index 10).
    # CPU comparison flags select the attention implementation and which prefill
    # logits are projected, and force the compact SWA cache a stock llama-server
    # runs (the library default is a full-size one, whose untrimmed cells pad the
    # SWA attention's KV length differently from stock's trimmed cache). The
    # state restores (root, LCP, commit trim) clear the cache first so the
    # restored cells land at the pool indices a fresh prefill would use. VERIFY
    # still requests every row and uses the same COMMIT.
    # Update (G24 lease-exact layouts): with the exact-KV state flag the root
    # and COMMIT images carry their cell ranges + ring head and a restore
    # replays them, so the restored seq sits at the same physical cells a
    # continuous prefill held (lfm3 lease 12/16 -> 16/16, combined 8/16 ->
    # 16/16 on CI run 53151290743). Root and LCP images stay HOST (an
    # ON_DEVICE image is invalidated by the next snapshot, and a device
    # restore re-reads the live state, not the image — that mismatch flipped
    # 4/16 gemma4 pairs on the same run); only the COMMIT-window snapshot
    # follows ON_DEVICE.
    # Update again (G24, exact-KV is opt-in per worker process): LS_SNAP_EXACT_KV
    # selects the host-only exact-layout path for every snapshot; unset (as in
    # every other lane) keeps the byte-identical pre-G24 behavior.
    "layer-splice/native/ls_worker_llamacpp.cpp": "88a74d1f1308a6847db475945b91b2ab6c19e8b7365311461d13a7a8974f0194",
    "layer-splice/native/econ_gate.h": "110368b4f8a1e77c75cfc7203e6e301395e52e8175727bf586d4d836a1b9d4a2",
    "layer-splice/native/cuda_verify.h": "65eedea495154a07c1f62859b17287eb62b3588c00b8a12ee10030fb196fabcc",
    # The startup calibration's submit batching (scalar continuation row) is likewise below the
    # modeled abstraction — the models bind verdicts and commits, not submit-row shapes.
    # Compact retry publishes one settled submit to the drafter; the target's verdict and trim are unchanged.
    # The models reason about token-level verdicts (Accepts/stepCommit/dedup); row
    # splitting inside the admission probe's submits is below their abstraction.
    "layer-splice/native/verify_rows.h": "dffa7fbc8447298643f5d416fcf7def7afb1eec6a25c35ccaafb3378a65467e9",
    "layer-splice/native/llama-cuda-verify.patch": "7587b28f83b4c1d859b845979dee6988abbc1eca93c8e81d4d27a2d9b4b771ce",
}

if __name__ == "__main__":
    stale = [name for name, digest in PINS.items()
             if sha256((ROOT / name).read_bytes()).hexdigest() != digest]
    if stale:
        raise SystemExit("Lean model needs review: " + ", ".join(stale))
    print(f"{len(PINS)} source pins match")
