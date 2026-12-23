# GLM-5.4 in NeuralSplice

[GLM-5.4](https://huggingface.co/zai-org/GLM-5.4) (`glm_loop`) is a 754B mixture-of-experts model with a
1M-token context. Its 78 layers form a loop: 26 prelude layers, 28 layers that run twice, 24 coda layers. One
token passes 106 layers. Everything here is sized from the published configs; no weights are needed.

## Where it runs

| Weights | Size | Engine | Needs |
|---|---:|---|---|
| [zai-org/GLM-5.4](https://huggingface.co/zai-org/GLM-5.4), MXFP8 | 780 GB | vLLM, `vllm/vllm-openai:glm54` | Blackwell GPUs with 936 GB in total, such as four GB300 |
| the same | 780 GB | vLLM, `vllm/vllm-openai-rocm:glm54` | eight MI350X |
| [RadixArk/GLM-5.4-NVFP4](https://huggingface.co/RadixArk/GLM-5.4-NVFP4) | 466 GB | SGLang, `lmsysorg/sglang:glm-5.4` | Blackwell GPUs that hold the weights and the KV cache |
| GGUF | | llama.cpp with [#35707](https://github.com/ggml-org/llama.cpp/pull/35707) | a file converted from the BF16 weights |

`splice engines recommend --model-family glm_loop` lists the engines that fit this machine, or says how much GPU
memory is missing. It names container images because the released vLLM and SGLang packages do not load the model.

## What NeuralSplice knows about it

- **Layers.** Profiles count 106 executed layers over 78 stored ones. A split never lands inside the loop: both
  passes of a layer share weights, so they stay on one machine.
- **KV cache.** Every layer caches a 512-wide latent and a 64-wide rotary key for each token. The second pass
  reads the first pass's cache and keeps only its own last 128 tokens. The 21 layers that select tokens for sparse
  attention also cache a 128-wide key. That is 93 GiB for one 1M-token sequence in 16-bit.
- **Handoff.** An XKV stream for this model carries all three parts: the latent cache, the second pass's window and
  the selection keys. The receiver needs all of them for its next token to match. [SPEC.md](../xkv-bridge/SPEC.md)
  has the format. No engine adapter reads this cache, so a prefill node refuses the model.

## Drafting with DFlash2

[Inferact/GLM-5.4-DFlash2](https://huggingface.co/Inferact/GLM-5.4-DFlash2) proposes seven tokens per round.
`splice init --model zai-org/GLM-5.4` finds it and prints the flag for vLLM:

```sh
vllm serve zai-org/GLM-5.4 --tensor-parallel-size 4 \
  --speculative-config '{"method": "dflash", "model": "Inferact/GLM-5.4-DFlash2", "num_speculative_tokens": 7}'
```

vLLM tracks this drafter's support in [#77269](https://github.com/vllm-project/vllm/issues/77269). The drafter
reads the model after 82, 88, 94, 100 and 106 executed layers. The matcher for GGUF drafters counts the same way,
and keeps GLM-5.4 drafters apart from those for earlier GLM-5 models.
