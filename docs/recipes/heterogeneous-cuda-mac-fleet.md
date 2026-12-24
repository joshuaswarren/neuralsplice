# Recipe: heterogeneous CUDA + Apple Silicon LAN fleet

How to run NeuralSplice across a mixed LAN: Linux boxes with NVIDIA GPUs
beside Apple Silicon Macs running Metal/MLX and ANE engines. The running
example is a fleet like @arnaud_breton's: one Linux workstation with
5x RTX 3090 + 1x RTX 4090, plus an M5 Pro and an M3 Pro MacBook on the
same LAN.

Each host serves its own engine with the weights it can run; NeuralSplice
on one front host discovers them, measures each link, and routes by model
ID over one OpenAI-compatible endpoint.

## Topology

```text
clients
   |
   |  http://<front>:18092/v1   (splice up on the front host)
   v
+--------------------+    LAN    +-----------------------------+
| splice-engine-door | --------> | gpu0 (Linux, 5x3090+4090)    |
|  routes by model ID|           |  llama.cpp :8080             |
+--------------------+           |  Strata Q4Lite :8090         |
        |                        +-----------------------------+
        |                        +-----------------------------+
        +----------------------> | mac-m5 (M5 Pro)              |
        |                        |  mlx-serve :8081, oMLX :8082 |
        |                        +-----------------------------+
        |                        +-----------------------------+
        +----------------------> | mac-m3 (M3 Pro)              |
                                 |  oMLX :8083                  |
                                 +-----------------------------+
```

One door on the front host is the single client base URL. Engines stay
where the hardware is; nothing moves weights.

## 1. Start an engine on every host

Each engine reads its own weight format — GGUF for llama.cpp, `.strata`
packs for Strata, MLX directories for oMLX/mlx-serve/omarchy-mlx. Keep one
copy of the model per engine. Bind the ones the fleet should reach to the
LAN interface, not loopback:

```sh
# gpu0 (Linux, CUDA) — llama.cpp
llama-server -m /models/Qwen3-32B-Q4_K_M.gguf --host 0.0.0.0 --port 8080 -ngl 99

# gpu0 — Strata Q4Lite (see docs/standing-service.md; `splice install strata`
# applies the SDK patches and builds the worker)
splice up Qwen4-35B-A3B-Compact.strata   # serves the worker port

# mac-m5 (Apple Silicon) — mlx-serve and oMLX on separate ports
mlx-serve --model /models/DeepSeek-V4.1-mlx --port 8081
omlx serve --model /models/Qwen3-32B-mlx --port 8082

# mac-m3 — oMLX
omlx serve --model /models/Qwen3-32B-mlx --port 8083
```

Check each `/v1/models` answers from the front host before wiring it in.

## 2. Measure the links

On every engine host, run the probe responder (port 47800):

```sh
splice probe-serve
```

On the front host, measure RTT and goodput per peer:

```sh
splice probe-link gpu0.local
splice probe-link mac-m5.local
splice probe-link mac-m3.local
```

A link slower than the engine's decode adds latency to every token; the
link numbers go into the discovery snapshot so `splice up` can weigh them.

## 3. Discover the fleet

Point discovery at every endpoint. The `@family` hint pins detection when
two engines share a port shape:

```sh
splice discover \
  --endpoints http://gpu0.local:8080@llamacpp,http://gpu0.local:8090@strata,\
http://mac-m5.local:8081@mlx-serve,http://mac-m5.local:8082@omlx,\
http://mac-m3.local:8083@omlx \
  --peers gpu0.local,mac-m5.local,mac-m3.local
```

The snapshot records each engine's model IDs, health and the measured
link to it. `--bench` adds a short decode measurement per endpoint.

## 4. Serve

```sh
splice up --endpoints http://gpu0.local:8080@llamacpp,http://mac-m5.local:8082@omlx
```

The door listens on `http://<front>:18092/v1` and routes each request by
`model` to the engine that serves it — `GET /v1/models` on the door lists
the union. A request for a model only the Mac serves goes over the LAN to
mlx-serve; a model only the 3090 serves goes to llama.cpp.

Set the client base URL to `http://<front>:18092/v1` with the exact model
ID the door reports.

## Buffered long prefills over a LAN

A buffered (`"stream": false`) request's response head arrives only after
the upstream finishes the whole generation — tens of seconds on one GPU
or a long prompt. The door waits 300 s for it, plus a second for every
400 bytes of request, up to an hour. A 240K-token prompt gets about
45 minutes, so most routes need no setting. A value you set yourself is
used as given for every request, long or short:

```sh
splice-engine-door route.json 0.0.0.0 18092 --head-timeout 3600
# or
SPLICE_RELAY_HEAD_TIMEOUT_S=3600 splice up ...
```

Prefer `"stream": true` for interactive clients: the head wins as soon as
the first SSE event lands and token latency hides the LAN hop.

## Honest routing notes

- Routing alone is not acceleration. `curl http://<front>:18092/v1/splice/stats`
  reports `mode`, `spec_decode_active` and offered/accepted counters; a
  proxy route shows `spec_decode_active:false` — say "routed", not
  "sped up", until a managed-decode route carries it.
- Mixed-endian KV handoffs (xkv) engage only on routes that pass the
  parity gate; a fleet of unlike engines mostly forwards, which is fine.
- One model ID must map to one engine. Serve the same model from two
  engines and the door pins the route; use distinct model IDs per engine
  when you want both reachable.
- Link quality decides whether a remote engine is worth it: a 2 GB/s
  Thunderbolt link and a 100 Mb/s Wi-Fi hop are both "reachable".

## Cross-box KV handoffs

For a DGX Spark, RTX 5090, and Mac mini fleet, see the
[cross-box xkv recipe](cross-box-xkv-spark-5090-mac.md): LAN-bound
`xkv-bridge` prefill and decode services, matched-precision GGUFs via
`tools/matched_gguf.py`, and `splice slot-relay` for containerized
multi-box slot splits.
