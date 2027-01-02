# G29: Dynamic Thermal Governor Ceilings in Concurrent Agent Slot Admission (macOS Verification)

Live integration receipt for wiring upstream thermal governor state and dynamic
`max_agent_slots` ceilings (`omarchy-mlx` `/v1/models` `admission` block +
`/health` polling contract, PRs #3085/#3086) into Composer's `ChatAdmissionGate`.

## Host and Conditions

- **Host:** Apple M1 Ultra (`Darwin arm64`, macOS `26.6.2`, Python `3.15.3`)
- **Live host OS thermal probes:** unmocked (`host_probe_mocked: false`),
  production `THERMAL_TICK_S = 2.0`. Live `pmset -g therm` reported no CPU
  power status recorded and `NSProcessInfo.processInfo.thermalState` returned
  `0` (`nominal`).
- **Integration path:** real Composer HTTP Router (`load_router` + `make_server`)
  with `max_inflight: 4` and real concurrent streaming HTTP clients against a
  local HTTP upstream engine serving the `omarchy-mlx` `/v1/models` `admission`
  and `/health` wire contract.
- **Scope note:** Thermal governor state transitions were driven by the local
  governor HTTP endpoint without physically overheating the Mac Studio.

## Observed Transitions

| Step | Governor State / Ceiling | Transition Latency (ms) | `effective_max_inflight` | `active_inflight` | `queued` | `thermal_throttle_level` |
|---|---|---:|---:|---:|---:|---:|
| `nominal_4` | `nominal` / `4` | 0.6 | 4 | 4 | 0 | 0 |
| `throttled_2` | `throttled` / `2` | 2093.0 | 2 | 4 | 0 | 1 |
| `critical_1` | `critical` / `1` | 2102.4 | 1 | 1 | 3 | 2 |
| `recover_throttled_2` | `throttled` / `2` | 2071.7 | 2 | 2 | 2 | 1 |
| `recover_nominal_4` | `nominal` / `4` | 2110.0 | 4 | 4 | 0 | 0 |

- All 7 concurrent streaming HTTP chats completed with HTTP `200` and `[DONE]`.
- Live in-flight chats were never revoked on downward transitions (`4 -> 2 -> 1`).
- Queued agents were dispatched immediately on each upward step (`1 -> 2 -> 4`)
  within one 2.0 s thermal tick (`2071.7 ms` and `2110.0 ms`).
- On the same macOS host, `pytest -q composer/tests/test_host_profile.py composer/tests/test_router_batch_door.py composer/tests/test_egpu_health.py` passed **98/98** in `13.47 s`.

Raw JSON: [`receipt.json`](receipt.json).
