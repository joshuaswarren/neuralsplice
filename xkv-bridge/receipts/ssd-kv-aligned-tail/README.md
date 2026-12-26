# XKV aligned-tail spill and restore (#18128)

Baseline: `bc10576eb7c559b1729977a24344a6f66f1fad01`. Only `xkv/ssd_kv.py` differs between arms. Allocation still uses whole logical pages; transfers and staging stop at the 4 KiB-aligned payload length. The unused page suffix is never read back or used for another record.

## Matched measurements

`worker-j2` (AMD EPYC 7443P), guest ext4 on `/dev/mapper/pve-vm--374--disk--0`, CPUs 16–17, Python 3.14.7, NumPy 2.5.5. Both arms used `O_DIRECT`, the same seeded 28-layer BF16 K/V (2 KV heads, 128-dim), default 1 MiB logical pages, and two layers of read-ahead. Each sample used a new unlinked file; timing includes `PrefixSpill.spill` or prefetch plus layer reconstruction, not setup, parity checks or cleanup. No extra `fsync` was added to this intentionally non-durable tier.

[ABBA session 1](abba.json), [ABBA session 2](abba-repeat.json), [reversed BAAB session](abba-reversed.json): one warm-up per arm and seven quartets per shape per session. Times below are pooled medians in ms. Speedups are medians of the 21 within-quartet ratios (sum of the two A times divided by sum of the two B times), not ratios of pooled medians. I/O bytes count the requests issued to the guest filesystem, not physical device traffic.

| Prefix tokens | I/O per spill or restore (MiB) | Spill A → B (ms) | Spill paired | Restore A → B (ms) | Restore paired |
|---:|---:|---:|---:|---:|---:|
| 128 | 28 → 3.5 | 238.84 → 41.48 | 5.70× | 85.87 → 31.10 | 2.74× |
| 512 | 28 → 14 | 155.12 → 91.10 | 2.09× | 119.68 → 67.52 | 1.50× |
| 1,536 | 56 → 42 | 306.85 → 310.97 | 1.23× | 158.89 → 143.87 | 1.22× |
| 2,048 (whole-page control) | 56 → 56 | 329.04 → 266.42 | 1.36× | 178.95 → 139.98 | 1.40× |

The 128-token row won 20/21 quartets for each phase, and the 512-token row won 17/21 spill and 18/21 restore. The shared host was noisy: the 1,536-token restore was slower in session 1, and the page-aligned control (no bytes saved) moved in both directions across sessions. Do not attribute that control's timing movement to the patch or claim a latency gain for large or already aligned layers. This measures actual storage-tier operations on synthetic KV, not model serving, wall-clock TTFT, or tokens/s.

## Parity

All 336 timed samples restored identical KV words, encoding/shape/dtype and prefix IDs. `python -m pytest -q xkv-bridge/tests/unit`: **803 passed, 8 skipped**. The XKV loopback tests check exact token IDs and byte-identical assembled KV against a full handoff at 16K, 32K and 64K; these use the positional test engine, not a live model. Storage tests cover fragmented reuse, zeroed alignment padding, disk floor, corrupt layers and rollback.

## Reproduce

```sh
git worktree add --detach ../ns-before-tail bc10576eb7c559b1729977a24344a6f66f1fad01
taskset -c 16,17 python xkv-bridge/tools/bench_ssd_kv_tail_abba.py /tmp \
    ../ns-before-tail/xkv-bridge/xkv/ssd_kv.py
# Repeat, then add --candidate-first for the reverse arm order.
```

Use a directory that accepts `O_DIRECT` and substitute an available CPU pair. The harness fails rather than silently switching to buffered I/O.
