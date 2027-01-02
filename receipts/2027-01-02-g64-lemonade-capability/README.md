# G64: live Lemonade Server capability-metadata verification (RX 9070 / RX 7600)

Receipts for goal G64 — NeuralSplice discovering, health-checking, and
reporting GPU (Radeon Vulkan/ROCm) and NPU (Ryzen AI/Strix Halo XDNA2)
capability metadata from Lemonade Server backends on the fleet's target
hardware. Probed 2027-01-02, Lemonade `2026.52.0` (Arch `extra`,
`lemonade-server 2026.52.0-1`), spec pinned at
`lemonade-sdk/lemonade @ de870365` (`docs/api/lemonade.md`). Internal host
aliases stay in the private fleet map; this receipt names hardware.

## Backends

| Label | Host | Silicon | GPU on PCI | Lemonade |
|---|---|---|---|---|
| `rx9070-m2max-egpu` | Apple M2 Max (T6021), Omarchy Linux | RX 9070 eGPU `[1002:7550]` Navi 48 | `0001:18:00.0` | `lemond` on `127.0.0.1:13305` |
| `rx7600-egpu` | Apple M6, Omarchy Linux | RX 7600 eGPU `[1002:7480]` Navi 33 | `0002:05:00.0` | `lemond` on `127.0.0.1:13305` |

Bring-up performed for this receipt (no drivers, no model weights):

1. `sudo pacman -S lemonade-server` (Arch `extra` package).
2. `sudo systemctl start lemond` — started, **not enabled**: boot-time
   persistence on shared measurement laptops is the owning lane's call.
3. `POST /v1/install {"recipe":"llamacpp","backend":"vulkan"}` — flips the
   recipe's Vulkan backend to `installed`.

## What NeuralSplice ran

- Discovery: `hccomposer.discovery` now watches `:13305`
  (`ENGINE_PORTS["lemonade"]`), names the family from the
  `/v1/system-info` device schema / `/v1/health`
  `status`+`all_models_loaded` shape / legacy `/api/v1/info`, and attaches
  the capability metadata to `DiscoveredEngine.capabilities` — including
  on a freshly installed backend whose model catalog is still empty.
- Health-check: `GET /v1/health` → `status: "ok"`, `version 2026.52.0`.
- Capability metadata: `GET /v1/system-info` + `GET /v1/system-stats`,
  normalized in `hccomposer.lemonade.LemonadeCapabilities` and receipted by
  `python -m hccomposer.lemonade` with SHA-256 pins of the raw payloads.
  Run over `ssh -L` loopback tunnels to each host's `127.0.0.1:13305`;
  both `*.json` receipts carry `discovery.confirmed: true` and
  `healthy: true` with empty `probe.errors`.

## What the servers reported (and what they honestly did not)

Per-host, from `discovery-snapshot.json` and the pinned payloads:

- `system-stats.gpus` — the live GPU identity, seen on both hosts:
  `AMD Radeon RX 9070` at `amd:0001:18:00.0` (15.9 GiB dedicated) and
  `AMD Radeon RX 7600` at `amd:0002:05:00.0` (7.98 GiB dedicated), each
  with `primary_gpu_id` and utilization.
- `recipes.llamacpp.backends.vulkan` — `installed` (after the opt-in
  install above; `installable` from a clean package).
- `recipes.llamacpp.backends.rocm` — `unsupported`, message
  "Unsupported GPU": Lemonade's own support table, recorded as reported.
- `devices.amd_gpu` — **empty on both hosts, and that is the honest
  metadata**: Lemonade's Linux enumeration walks ROCm's HSA runtime
  (`/opt/rocm/lib/libhsa-runtime64.so.1`), which is not installed here
  (installing ROCm means installing drivers, which the repo reserves for
  the owner). `system-stats` is the GPU surface that works without it.
- `devices.amd_npu` — `available: false`, error "No NPU device found with
  amdxdna driver" on both hosts. True: these are Apple-Silicon hosts; no
  Ryzen AI / Strix Halo XDNA2 machine exists in the reachable fleet
  (measured sweep recorded in the private research notebook). The XDNA2
  reporting path itself is verified against the pinned schema by
  `composer/tests/test_lemonade.py` (`XDNA2`, `tops_max_int: 58` Strix
  Halo fixture) and by this live negative; a Strix Halo host would ride
  the identical code path.
- Routing-health of both endpoints is `false` with reason
  "/v1/models lists no models": the backends have no model weights
  installed (weights require owner opt-in). `/v1/health` itself answers
  `status: "ok"` — the distinction is recorded, never smoothed over.
- One redaction, marked in place: the M2 Max host's kernel id carries a
  lab suffix, so `capabilities.system.os_version` is reported as
  `-[redacted]`; the `payload_sha256` pins still hash the true response
  bytes, so the raw fact stays verifiable without restating the id.

## Files

- `rx9070-m2max-egpu.json`, `rx7600-egpu.json` — verify receipts
  (`hccomposer.lemonade.verify_endpoint`): discovery markers, health,
  normalized capability metadata, raw-payload SHA-256 pins.
- `discovery-snapshot.json` — the `probe_all` sweep over every watched
  loopback URL plus both backends: family, health flag, capabilities.
- `SHA256SUMS` — integrity of everything in this directory.

Reproduce (host aliases in the private fleet map):

```sh
. .venv/bin/activate
ssh <m2max-linux-host> -N -L 127.0.0.1:15305:127.0.0.1:13305 &
ssh <m6-linux-host>    -N -L 127.0.0.1:15306:127.0.0.1:13305 &
python -m hccomposer.lemonade --url http://127.0.0.1:15305 --label rx9070-m2max-egpu
python -m hccomposer.lemonade --url http://127.0.0.1:15306 --label rx7600-egpu
```
