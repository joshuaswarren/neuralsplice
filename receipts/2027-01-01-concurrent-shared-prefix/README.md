# Concurrent shared-prefix benchmark

`receipt.json` was produced by the one benchmark command added alongside this
receipt:

```sh
python3 tools/bench_concurrent_agents.py \
  --url http://127.0.0.1:19940 \
  --slots 1,4,8,16 \
  --prefix-tokens 64 --max-tokens 4 --warmup 1 \
  --output receipts/2027-01-01-concurrent-shared-prefix/receipt.json
```

It drives one OpenAI-compatible `/v1/completions` server with 1, 4, 8 and 16
concurrent agents and measures, per slot count and per prefix mode, the five
numbers the goal asks for: aggregate tokens/s, p95 time to first token,
prefix-cache hit rate, peak GPU temperature and peak GPU power. The two modes
send the same prompts; *shared* caches the common prefix, *unshared* forces a
full per-request prefill (`cache_prompt: false`). Greedy decoding
(`temperature: 0`) must therefore decode the same tokens in both modes, and
`receipt.json` records that parity gate per slot count.

## This run (offload-build, no GPU)

This particular receipt is a **self-test run of the command** on the
CPU-only llama.cpp server available in the CI sandbox
(`llama-server b13806`, `--kv-unified --parallel 16`, a Qwen2.5-0.5B-Instruct
Q4_K_M GGUF on CPU). It exists to prove the command, the receipt schema, the
parity gate and the negative controls all work end to end, and to pin the
exact schema `tools/test_bench_concurrent_agents.py` validates against.

Because no GPU is reachable in the sandbox, the `gpu` block records
`available: false` and the per-cell `peak_gpu_temperature_c` and
`peak_gpu_power_w` fields are `null`. A real consumer-GPU number requires
running the same command against a server started on a machine where
`nvidia-smi` reports a GPU:

```sh
llama-server -m MODEL.gguf --parallel 16 --kv-unified -ngl 99   # or: splice up MODEL.gguf
python3 tools/bench_concurrent_agents.py --url http://127.0.0.1:18092 \
  --output receipts/<date>-concurrent-shared-prefix/receipt.json
```

The command samples `nvidia-smi --query-gpu=temperature.gpu,power.draw` over
each batch window and records the peaks per cell, so a GPU receipt fills the
two `peak_gpu_*` fields without any schema change.

Hit rate in `receipt.json` is `cached prompt tokens / total prompt tokens`
per cell, read from each response's `timings.cache_n` (or the OpenAI
`usage.prompt_tokens_details.cached_tokens`). The shared arm warms the prefix
once, so its hit rate is positive at every slot count; the unshared arm is a
cold full prefill and records zero. Both are required by the negative control
in `tools/test_bench_concurrent_agents.py`.