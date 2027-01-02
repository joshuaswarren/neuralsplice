# Strata Q4 batch slots on DGX Spark GB10 (SM121)

`ls-worker-strata-q4 --slots N` against the same prompts run alone at `--slots 1`:
Qwen4-35B-A3B Compact, greedy, no drafter, 16384 context, fp16 KV.

| Slots | Slot runs identical | Planted KV mix-up | Decode, all slots | GPU memory |
| ---: | ---: | --- | ---: | ---: |
| 1 | 2/2 | | 63.82 tok/s | 13,999 MiB (13.67 GiB) |
| 2 | 4/4 | caught | | 14,485 MiB (14.15 GiB) |
| 4 | 8/8 | caught | | 15,352 MiB (14.99 GiB) |
| 8 | 16/16 | caught | 86.02 tok/s | 17,077 MiB (16.68 GiB) |

`parity.json` is the output of `layer-splice/tests/bench_strata_q4_slots.py`. Prompts are
23 to 2100 tokens, 128 tokens are generated, and every slot is used twice. Its
`decode_tok_s` was taken while another server used the GPU. The rates above are
from `decode-rate.json`, measured only in that server's idle gaps.
