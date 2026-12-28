# Troubleshooting

[Documentation home](README.md) · Previous: [Benchmarking and parity](benchmarking-and-parity.md)

Start here when something does not answer. Each check names the command and what a healthy result looks like.

## The door is not ready

```sh
splice doctor
curl -fsS http://127.0.0.1:18092/v1/splice/ready
```

`splice doctor` exits 1 when the door is not ready and says which probe failed. Common causes: no engine is installed yet (run `splice init`: it names the engine pair for this hardware and what is missing), no engine is running for `splice up` to discover (start one and check its `/v1/models`), the door's port is taken by something else, or the managed path lost its startup trial and a native server took the port — pass `--splice-only` to keep the door and its counters regardless.

## The engine is not discovered

```sh
splice engines recommend
curl -fsS http://127.0.0.1:18092/v1/models
```

`splice up` only fronts engines running on the same machine with an OpenAI-compatible endpoint. Confirm the engine's own port answers first. NeuralSplice loads a model itself only for managed decode, and only a model that one of those engines already serves or that you named.

## Drafts are not offered

```sh
curl -fsS http://127.0.0.1:18092/v1/splice/stats
```

`spec.offered` counts draft tokens offered to the target model. If it stays at zero: no compatible drafter was found for the model (check `splice engines recommend`), managed decode is not active (`splice up` prints `managed decode not started:` and the reason; `splice up MODEL.gguf` asks for it outright), the metacontroller chose K=0 on every round, or the requests asked for sampling — look at `spec.accepted`, `sampled.requests` and the conductor counters in the same stats payload. Drafting never changes output: every proposal is verified by the target model before it is committed.

A request with `temperature` above 0 is sampled (with its `top_p` and `seed`) from the target model's own logits, one token per step, and offers no drafts; `sampled.requests` counts them. `temperature` 0 is greedy decode with drafting, whatever `top_p` says.

## Tokens differ from the plain engine

That is a parity failure and should be treated as a bug, not a tuning issue:

1. Confirm both sides ran the same model ID, temperature 0, and the same prompt.
2. Compare token IDs (`return_tokens`), not just text.
3. Check the parity counters in `/v1/splice/stats`: `tie_flip` counts verified greedy tie flips (margin under 0.25 logits) where two backends choose between effectively equal logits — reported, never hidden.
4. If a real difference remains, file an issue with the model, quant, both token streams and the receipt of the run. The parity gate in [Benchmarking and parity](benchmarking-and-parity.md) is what stands between a route and serving traffic. If the report is an RTX 3090 retest, its closure workflow — the exact command, what a clean pass is, and the filing SLA — is [RTX 3090 retest](rtx3090-retest.md).

## A split or bridge route is not used

The planner routes to a single engine whenever that is faster, and refuses pairs it has not verified. See [xkv-bridge long context](xkv-bridge-long-context.md) for the supported-pair rules and [Engine compatibility matrix](engine-compatibility.md) for which engines have adapters.

## Report a problem

Include the model ID and quant, both token streams, and the output of:

```sh
splice doctor
curl -fsS http://127.0.0.1:18092/v1/splice/stats
```
