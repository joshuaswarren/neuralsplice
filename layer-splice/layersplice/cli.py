"""layersplice_plan: Viterbi DP auto-planner over real mailbox measurements.

  layersplice_plan bench  [--reps N] [--bytes N]   SHM handoff microbench
  layersplice_plan solve  MATRIX.json [--out DIR]  DP solve from measured matrix
  layersplice_plan demo   [--layers N]             end-to-end: mock engine workers,
                                                   parity gate, DP, plan.json

MATRIX.json: {"stages":[{"layer":0,"component":"attention"},...],
              "engines":["e1","e2"],
              "lat_us":{"0:e1": 42.0, ...},        key "<stage_idx>:<engine>"
              "switch_us":{"e1:e2": 3.5, ...},     key "<from>:<to>"
              "parity":{"0:e1": true, ...}}
"""

from __future__ import annotations

import argparse
import array
import json
import os
import statistics
import sys
import time
from pathlib import Path

from . import bench as _bench
from . import planner
from .mailbox import DTYPE_FP32, ChannelReader, ChannelWriter, destroy

# --- demo mock engines -------------------------------------------------------
# transform codes: 0=identity, 1=identity+<1ulp noise (parity pass),
#                  2=flip half dims (parity fail). Transforms touch the first
#                  64 dims only — Python element loops are slow enough to
#                  swamp the simulated work_us otherwise.
# work_us is per-component: "fast" is an attention specialist that loses ffn,
# so the demo exercises real splicing, not just best-single-engine.
_ENGINES = {
    "ref": ({"attention": 80.0, "ffn": 80.0}, 0),
    "fast": ({"attention": 30.0, "ffn": 250.0}, 1),
    "broken": ({"attention": 10.0, "ffn": 10.0}, 2),
}


def _engine_worker(
    session: str, engine: str, n_probes: int, comps: list, shape: tuple, work_us: dict, mode: int
) -> None:
    rd = ChannelReader.open(session, f"in-{engine}")
    wr = ChannelWriter.create(session, f"out-{engine}", shape, "fp32")
    for k in range(n_probes):
        comp = comps[k % len(comps)]
        payload, _end = rd.recv()
        t_end = time.monotonic_ns() + int(work_us[comp] * 1e3)
        out = array.array("f", bytes(payload))
        if mode == 1:
            for i in range(64):
                out[i] += out[i] * 1e-7  # relative: <= ~1 ulp per element
        elif mode == 2:
            for i in range(0, 64, 2):
                out[i] = -out[i]
        while time.monotonic_ns() < t_end:
            pass
        wr.send(out.tobytes())
    os._exit(0)


def _cmd_demo(args) -> int:
    session = f"demo-{os.getpid()}"
    destroy(session)
    shape = (1, 1, 2560)
    stages = [planner.Stage(l, c) for l in range(args.layers) for c in ("attention", "ffn")]
    engines = list(_ENGINES)
    fixture = array.array("f", [(((i * 2654435761) % 2001) - 1000) / 500.0 for i in range(2560)])
    probe = fixture.tobytes()

    reps = 3
    comps = [s.component for s in stages]
    wins = {e: ChannelWriter.create(session, f"in-{e}", shape, "fp32") for e in engines}
    pids = {}
    for e, (work_us, mode) in _ENGINES.items():
        pid = os.fork()
        if pid == 0:
            _engine_worker(session, e, reps * len(stages), comps, shape, work_us, mode)
        pids[e] = pid
    rds = {e: ChannelReader.open(session, f"out-{e}") for e in engines}

    lat: dict = {}
    par: dict = {}
    outs: dict = {}
    for e in engines:
        rtts, last = [[] for _ in stages], None
        for k in range(reps * len(stages)):
            t0 = time.monotonic_ns()
            wins[e].send(probe)
            payload, _ = rds[e].recv()
            rtts[k % len(stages)].append((time.monotonic_ns() - t0) / 1e3)
            last = payload
        wins[e].finish()
        outs[e] = last
        for i in range(len(stages)):
            lat[(i, e)] = statistics.median(rtts[i])
    for i in range(len(stages)):
        for e in engines:
            par[(i, e)] = planner.parity_ok(memoryview(outs["ref"]), memoryview(outs[e]), DTYPE_FP32)

    pairs = [(a, b) for a in engines for b in engines if a != b]
    sw = _bench.measure_switch_latency(session, pairs, reps=30)
    for pid in pids.values():
        os.waitpid(pid, 0)

    result = planner.solve(stages, engines, lat, sw, par)
    matrix = {
        "stages": [{"layer": s.layer, "component": s.component} for s in stages],
        "engines": engines,
        "lat_us": {f"{i}:{e}": v for (i, e), v in lat.items()},
        "switch_us": {f"{a}:{b}": v for (a, b), v in sw.items()},
        "parity": {f"{i}:{e}": v for (i, e), v in par.items()},
        "session": session,
    }
    Path(args.out).mkdir(parents=True, exist_ok=True)
    Path(args.out, "matrix.json").write_text(json.dumps(matrix, indent=2) + "\n")
    out = planner.emit_plan(result, session, Path(args.out) / "plan.json")
    print(json.dumps({"median_one_way_us": statistics.median(sw.values()),
                      "assignment": result.assignment,
                      "total_us": result.total_us,
                      "best_single_engine": result.best_single_engine,
                      "best_single_us": result.best_single_us,
                      "switched": result.switched}, indent=2))
    print(f"wrote {out}")
    destroy(session)
    return 0


def _cmd_bench(args) -> int:
    r = _bench.run_bench(args.session, payload_bytes=args.bytes, reps=args.reps)
    print(f"payload={r.payload_bytes}B reps={r.reps}")
    print(f"one-way produce->consume: median {r.median_one_way_us:.2f} us  p90 {r.p90_one_way_us:.2f} us")
    print(f"round-trip:               median {r.median_rtt_us:.2f} us")
    ok = r.median_one_way_us < 15.0
    print(f"contract <15us one-way:   {'PASS' if ok else 'MISS'}")
    return 0 if ok else 1


class MatrixError(ValueError):
    """A MATRIX.json that does not match the schema in the module docstring."""


def _load_matrix(path: Path) -> dict:
    """Read MATRIX.json and name the first schema problem, instead of a KeyError two layers down."""
    doc = json.loads(Path(path).read_text())
    if not isinstance(doc, dict):
        raise MatrixError("the matrix must be a JSON object")
    for key in ("stages", "engines", "lat_us", "parity"):
        if key not in doc:
            raise MatrixError(f"the matrix is missing {key!r}")
    if not doc["stages"] or not doc["engines"]:
        raise MatrixError("the matrix needs at least one stage and one engine")
    for i, stage in enumerate(doc["stages"]):
        if not isinstance(stage, dict) or "layer" not in stage or "component" not in stage:
            raise MatrixError(f"stages[{i}] needs 'layer' and 'component'")
    for key in ("lat_us", "parity"):
        bad = [k for k in doc[key] if ":" not in str(k)]
        if bad:
            raise MatrixError(f"{key} keys must be '<stage>:<engine>', got {bad[0]!r}")
    for k in doc.get("switch_us", {}):
        if k.count(":") != 1:
            raise MatrixError(f"switch_us keys must be '<from>:<to>', got {k!r}")
    return doc


def _cmd_solve(args) -> int:
    doc = _load_matrix(args.matrix)
    stages = [planner.Stage(s["layer"], s["component"]) for s in doc["stages"]]
    engines = doc["engines"]
    lat = {(int(k.split(":")[0]), k.split(":", 1)[1]): v for k, v in doc["lat_us"].items()}
    sw = {tuple(k.split(":")): v for k, v in doc.get("switch_us", {}).items()}
    par = {(int(k.split(":")[0]), k.split(":", 1)[1]): v for k, v in doc["parity"].items()}
    colocate = [tuple(g) for g in doc.get("colocate", ())]
    if args.loop:
        try:
            lo_s, lo_e, lo_c = (int(x) for x in args.loop.split(":"))
        except ValueError:
            print(f"--loop {args.loop!r} must be start:end:count", file=sys.stderr)
            return 2
        colocate += planner.loop_colocate_groups(stages, lo_s, lo_e, lo_c)
    result = planner.solve(stages, engines, lat, sw, par,
                           colocate=colocate or None)
    out = planner.emit_plan(result, doc.get("session", "plan"), Path(args.out) / "plan.json")
    print(json.dumps({"assignment": result.assignment, "total_us": result.total_us,
                      "best_single": result.best_single_engine,
                      "best_single_us": result.best_single_us}, indent=2))
    print(f"wrote {out}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="layersplice_plan", description=__doc__)
    ap.add_argument("--session", default=f"ls-{os.getpid()}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bench")
    b.add_argument("--reps", type=int, default=200)
    b.add_argument("--bytes", type=int, default=8192)
    b.set_defaults(fn=_cmd_bench)
    s = sub.add_parser("solve")
    s.add_argument("matrix")
    s.add_argument("--out", default=".")
    s.add_argument("--loop", default="",
                   help="looped trunk geometry start:end:count — all passes "
                        "of each physical layer in [start,end) are forced "
                        "onto one engine")
    s.set_defaults(fn=_cmd_solve)
    d = sub.add_parser("demo")
    d.add_argument("--layers", type=int, default=4)
    d.add_argument("--out", default=f"/tmp/layersplice-{os.getpid()}")
    d.set_defaults(fn=_cmd_demo)
    args = ap.parse_args(argv)
    try:
        return args.fn(args)
    except MatrixError as e:
        print(f"layersplice_plan: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
