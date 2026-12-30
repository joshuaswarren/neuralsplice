# Recipe: M5 Max <-> 14-inch M2 Max (Thunderbolt 4 + 10GbE) + RX 9070 eGPU Fleet Mesh

How to wire a primary **Apple M5 Max** host to a **14-inch Apple M2 Max** peer
carrying an **AMD Radeon RX 9070 eGPU (`1002:7550`, RDNA4, 16 GiB VRAM)** over
a direct **Thunderbolt 4 (`thunderbolt_net`)** link with **10GbE LAN**
failover, behind one NeuralSplice OpenAI-compatible front door (`:18092`).

Nothing needs to be uncabled when the M2 Max and its RX 9070 eGPU stay parked
on the Thunderbolt 4 link:

- **Solo interactive chat** stays local on M5 Max (`loopback`).
- **Concurrent chats** spill over Thunderbolt 4 to M2 Max unified memory (and
  optionally RX 9070 eGPU) before M5 Max hits its KV-cache or concurrency cliff.
- **Background/batch priority** (`X-Darkhorse-Priority: background` / `p2` /
  `p3`) steers to healthy M2/RX 9070 endpoints whenever M5 Max is busy.
- **Oversized peer models** (served on M2 Max's 96 GiB unified pool) route
  directly to M2 Max without loading a copy on M5 Max.
- **Speculative drafter offloading** selects the RX 9070 eGPU drafter (or M2
  unified fallback) when OECP-1.0 `vocab_fingerprint`, link RTT/bandwidth, and
  `SpecFabric` break-even checks pass — and delegates cleanly when the target
  advertises `native_speculation` (zero double-speculation).
- **Graceful unplug failover**: unplugging the Thunderbolt 4 cable fails over
  pre-first-byte to `lan-10gbe`; unplugging or powering off the M2 Max falls
  back seamlessly to local M5 Max serving; unplugging only the RX 9070 eGPU
  opens only the eGPU endpoint circuit without knocking M2 Max off TB4.

## Topology

```text
clients  --->  http://127.0.0.1:18092/v1   (`splice mesh serve` / `splice serve`)
                       |
                       +--- loopback (0.05 ms) ---> m5max (M5 Max, 128 GiB)
                       |                              m5-primary :18082
                       |
                       +--- tb4-direct (prio 10, thunderbolt0) ---+
                       |                                          v
                       +--- lan-10gbe  (prio 20, failover) ----> m2max (M2 Max, 96 GiB)
                                                                   m2-unified       :18082 (spillover + oversized)
                                                                   m2-rx9070-chat   :18084 (optional eGPU chat)
                                                                   m2-rx9070-draft  :18085 (RX 9070 drafter)
```

> Note on Linux `thunderbolt_net` asymmetry: `MeshLink.effective_Bps` prices
> `min(up_Bps, down_Bps)` so single-core Linux TB4 NAPI RX ceilings (~6.5-8.8
> Gb/s inbound vs ~17 Gb/s outbound) are represented conservatively in routing
> and `SpecFabric` link-cost calculations.

## 1. Generate the topology config

Replace `m2-tb4.example` and `m2-lan.example` with the peer's Thunderbolt
and Ethernet addresses. Use `--m2-10gbe-host ""` for Thunderbolt only.

```sh
splice mesh init \
  --m5-host 127.0.0.1 --m5-port 18082 \
  --m2-tb4-host m2-tb4.example \
  --m2-10gbe-host m2-lan.example \
  --m2-unified-port 18082 \
  --m2-rx9070-port 18084 \
  --m2-rx9070-draft-port 18085 \
  --primary-model Qwen4-35B-A3B-4bit \
  --alias splice/assistant \
  --oversized-model Qwen4-122B-Q4_K_M \
  --rx9070-model Qwen4-14B-Q4_K_M \
  --drafter-model Qwen4-1.7B-Q4_K_M \
  --out ~/.config/neuralsplice/m5-m2-mesh.json
```

You can also embed the generated JSON under a `"fleet_mesh"` key inside an
existing `route.json`; `splice serve route.json` detects both schemas
automatically.

## 2. Inspect health, OECP-1.0 L0 discovery, and routing plan

```sh
splice mesh status ~/.config/neuralsplice/m5-m2-mesh.json
splice mesh plan ~/.config/neuralsplice/m5-m2-mesh.json \
  --model splice/assistant --prompt-tokens 4096 --priority p1
```

During `status` / probing, NeuralSplice queries each endpoint over its highest
priority healthy link (`tb4-direct`, then `lan-10gbe`) for:

- `GET /v1/models` (liveness + RTT EWMA)
- `GET /.well-known/oecp` or `GET /v1/oecp/capabilities` (SandRunes / OECP-1.0
  L0 `vocab_fingerprint`, `state_topology.kind`, and `native_drafters`)
- `GET /health` (optional slot and `native_speculation` / `spec_mechanisms`
  hints)

## 3. Serve the Fleet Mesh front door

```sh
splice mesh serve ~/.config/neuralsplice/m5-m2-mesh.json \
  --bind 127.0.0.1 --port 18092 --probe-on-start
```

Or through the standard `splice serve` entrypoint:

```sh
splice serve ~/.config/neuralsplice/m5-m2-mesh.json --bind 127.0.0.1 --port 18092
```

Every chat/completion response includes transparent routing headers:

- `X-Splice-Mesh-Node`: serving host (`m5max` or `m2max`)
- `X-Splice-Mesh-Endpoint`: serving endpoint (`m5-primary`, `m2-unified`, `m2-rx9070-chat`)
- `X-Splice-Mesh-Link`: active interconnect (`loopback`, `tb4-direct`, `lan-10gbe`)
- `X-Splice-Mesh-Spillover`: `1` if spilled over or priority-steered, `0` otherwise
- `X-Splice-Mesh-Failover`: comma-separated pre-first-byte failover trace when a link or peer failed

Inspection endpoints exposed on the door:

- `GET /v1/splice/ready` — ready when at least one chat/spillover endpoint is reachable
- `GET /v1/splice/stats` — request, spillover, prefix-hit, link-failover, and node-failover counters
- `GET /v1/splice/mesh/status` — live per-node link states, per-endpoint circuits, and drafter plan
- `GET /v1/splice/mesh/plan?model=...&prompt_tokens=...&priority=...` — live route + drafter dry-run
- `GET /.well-known/oecp` and `GET /v1/oecp/capabilities` — honest OECP-1.0 L0 discovery document

## Honest telemetry notes

With affinity enabled, prompts of at least 4,096 estimated tokens prefer the
last successful endpoint for that model and prefix over a faster cold link.
Health, context limits, slot and KV budgets, and local spillover still apply.
`cache_prompt: false` bypasses affinity. Streams establish affinity only at `[DONE]`.

In `/v1/splice/stats`, `mesh.prefix_hits` counts returns to a remembered
endpoint. `cache.prefix_hits` and `cache.prefix_tokens_reused` count only reuse
reported by the backend through `usage.prompt_tokens_details.cached_tokens`
or `timings.cache_n`, once per successful request. A routing hit is not proof of reuse.

- Fleet Mesh routing, prefix affinity, and concurrent spillover are **not**
  speculative decoding acceleration. `/v1/splice/stats` always reports
  `mode: "fleet-mesh"`, `spec_decode_active: false`, and `spec: {"offered": 0, "accepted": 0}`.
- `plan_drafter_offload()` fails closed to `target-only` when OECP-1.0
  `vocab_fingerprint` is missing or mismatched, when the target already runs
  native speculation, when link RTT/bandwidth violates bounds, or when the M2
  Max / RX 9070 eGPU is offline. Actual cross-box draft/verify execution still
  requires a parity-gated managed executor (`SpecFabric` / `splice up MODEL`).
