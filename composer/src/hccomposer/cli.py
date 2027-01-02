from __future__ import annotations

import argparse
import json
import os
import platform
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from hccomposer import (
    autosplit,
    coreai,
    devices,
    discovery,
    drafters,
    fleet_mesh,
    hardware,
    host_profile,
    linkprobe,
    llamacpp_sdk,
    native_draft,
    onboard,
    policy_tune,
    recommend,
    service,
    strata_sdk,
)
from hccomposer.engine import OpenAICompletions, bench, cost_from_bench, kv_handoff
from hccomposer.hardware import probe_host
from hccomposer.mtp_bench import BONSAI_PTQ1, DEFAULT_WIDTHS, run_mtp_bench
from hccomposer.parity import ParityLedger, run_parity_gate
from hccomposer.planfile import has_apple_gpu_routes, identity_fingerprint, load_plan
from hccomposer.planner import LinkCost, Request, Single, choose, crossover_segments
from hccomposer.policy_tune import tune_served
from hccomposer.relay import make_relay
from hccomposer.router import load_router, make_server
from hccomposer.system import run_command


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _emit(value: Any) -> None:
    print(json.dumps(value, indent=2, ensure_ascii=False))


def _devices(args: argparse.Namespace) -> int:
    """What the engine can run on here: 1 when it can drive nothing but the CPU."""
    found = devices.discover(bench=args.llama_bench)
    _emit({
        "devices": [asdict(device) for device in found.devices],
        "undriven": found.undriven,
        "notes": found.notes,
        "hardware_signature": hardware.hardware_signature(found.inventory),
    })
    return 0 if found.devices else 1


def _bus_rate(text: str) -> tuple[str, float]:
    name, _, rate = text.rpartition("=")
    try:
        Bps = float(rate)
    except ValueError:
        Bps = 0.0
    if not name or not 0 < Bps < float("inf"):
        raise argparse.ArgumentTypeError(f"expected DEVICE=BYTES_PER_SECOND, got {text!r}")
    return name, Bps


def _seconds(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        value = -1.0
    if not 0 <= value < float("inf"):
        raise argparse.ArgumentTypeError(f"expected seconds, got {text!r}")
    return value


def _coreai_plan(args: argparse.Namespace) -> int:
    host = probe_host()
    report: dict[str, Any] = {"profile": coreai.PROFILE}
    try:
        backend = coreai.discover(host, args.pack)
    except (OSError, ValueError) as error:
        backend = None
        report["unavailable"] = str(error)
    report["backend"] = asdict(backend) if backend else None
    try:
        memory = coreai.budget(backend, hardware.free_model_memory(), args.gpu_reserve_bytes)
        report["budget"] = asdict(memory)
        route = coreai.route(
            backend, memory, Request(args.prompt_tokens, args.output_tokens),
            gpu_available=any(a.kind == "gpu" for a in host.accelerators),
            model=args.model, vision=args.vision,
        )
    except ValueError as error:
        _emit({**report, "error": str(error)})
        return 1
    _emit({**report, "route": asdict(route)})
    return 0


def _auto_plan(args: argparse.Namespace) -> int:
    """Measure the model on every device that can hold it, and plan which one reads and which one writes."""
    bench = args.llama_bench or devices.find_llama_bench()
    if bench is None:
        raise SystemExit("auto-plan needs llama-bench, which was not found: build llama.cpp, or pass --llama-bench")
    found = devices.discover(bench=bench)
    try:
        size = autosplit.footprint(args.model)
        result = autosplit.plan(found.devices, args.model, size, bench=bench, context=args.context,
                                output_tokens=args.output, bus_Bps=dict(args.bus_bps), handoff_s=args.handoff_s)
    except autosplit.NothingFits as error:
        _emit({"error": "no device here can run this model", "left_out": error.reasons,
               "undriven": found.undriven, "notes": found.notes})
        return 1
    except (OSError, ValueError) as error:
        raise SystemExit(f"auto-plan: {error}") from None
    if args.plan_out:
        args.plan_out.write_text(json.dumps(autosplit.to_plan_file(result, size), indent=2) + "\n", encoding="utf-8")
    _emit({
        "context": result.context,
        "output_tokens": result.output_tokens,
        "measured_to_tokens": result.measured_to_tokens,
        "modes": [mode.label for mode in result.modes],
        "serve_now": [asdict(s) for s in result.single_segments],
        "after_parity": [asdict(s) for s in result.segments],
        "left_out": result.left_out,
        "undriven": found.undriven,
        "notes": found.notes,
        "plan_file": str(args.plan_out) if args.plan_out else None,
    })
    return 0


def _probe_host(args: argparse.Namespace) -> int:
    inventory = probe_host()
    _emit({**asdict(inventory), "hardware_signature": hardware.hardware_signature(inventory)})
    return 0


def _serve(args: argparse.Namespace) -> int:
    linkprobe.serve(args.bind, args.port, args.lifetime_s, allow=args.allow)
    return 0


def _probe_link(args: argparse.Namespace) -> int:
    label = args.label or args.host
    ip = linkprobe.resolve_ip(args.host, args.port)
    interface = linkprobe.route_interface(ip, system=platform.system().lower(), run=run_command)
    with linkprobe.TcpPeer(ip, args.port) as peer:
        measurement = linkprobe.probe_link(
            peer, label, interface, clock=time.perf_counter, measured_at=_now(), target_s=args.target_s
        )
    _emit({"measurement": asdict(measurement), "link": asdict(LinkCost.from_measurement(label, measurement))})
    return 0


def _nonce() -> str:
    return secrets.token_hex(8)


def _baseline_url(arg: str, own_url: str) -> tuple[str, str] | None:
    """The baseline engine as (url, model). "auto" probes the watched ports
    and takes the first healthy endpoint that is not the engine under bench;
    the discovered model id rides along so the bench does not fall back to
    the empty-model 400/404 that oMLX/vLLM/Ollama return for model-less
    completions. An explicit URL has no discovered model, so it keeps the
    empty-model form (servers that accept it stay unchanged)."""
    if arg != "auto":
        return arg, ""
    own = own_url.rstrip("/")
    probe = lambda url: discovery.probe_endpoint(  # noqa: E731 - same shape onboard.detect_engines uses
        url, clock=time.perf_counter, now=lambda: datetime.now(UTC))
    for engine in discovery.probe_all(discovery.default_endpoint_urls(), probe):
        if engine.healthy and engine.url.rstrip("/") != own:
            return engine.url, engine.models[0] if engine.models else ""
    return None


def _vs_baseline(points: Sequence[Any], base_points: Sequence[Any]) -> list[dict[str, Any]]:
    """Per-length side-by-side of the bench and the baseline: >1 speedup means
    the engine under test is faster than the baseline on that leg."""
    rows = []
    for p, b in zip(points, base_points, strict=False):
        rows.append({
            "prompt_tokens": p.prompt_tokens,
            "prefill_s": p.prefill_s,
            "baseline_prefill_s": b.prefill_s,
            "prefill_speedup": b.prefill_s / p.prefill_s if p.prefill_s > 0 else None,
            "decode_s_per_token": p.decode_s_per_token,
            "baseline_decode_s_per_token": b.decode_s_per_token,
            "decode_speedup": (b.decode_s_per_token / p.decode_s_per_token
                               if p.decode_s_per_token > 0 else None),
        })
    return rows


def _bench_table(name: str, points: Sequence[Any], baseline: Mapping[str, Any] | None) -> None:
    """One stderr line per measured length: the timing breakdown a JSON
    receipt cannot glance at. Speedups read engine/baseline."""
    head = f"{'tokens':>8} {'prefill_s':>10} {'decode_tok/s':>13}"
    if baseline:
        head += f" {'base_prefill_s':>15} {'base_tok/s':>11} {'prefill_x':>10} {'decode_x':>9}"
    print(f"bench {name}:", head, sep="\n", file=sys.stderr)
    for i, p in enumerate(points):
        # A zero or negative timing is a clock fault, not a measurement:
        # print "n/a" instead of dividing by it (same guard as _vs_baseline).
        tok_s = f"{1 / p.decode_s_per_token:>13.1f}" if p.decode_s_per_token > 0 else f"{'n/a':>13}"
        row = f"{p.prompt_tokens:>8} {p.prefill_s:>10.3f} {tok_s}"
        if baseline:
            b = baseline["points"][i]
            base_tok_s = (f"{1 / b['decode_s_per_token']:>11.1f}"
                          if b['decode_s_per_token'] > 0 else f"{'n/a':>11}")
            prefill_x = (f"{b['prefill_s'] / p.prefill_s:>9.2f}x"
                         if p.prefill_s > 0 else f"{'n/a':>10}")
            decode_x = (f"{b['decode_s_per_token'] / p.decode_s_per_token:>8.2f}x"
                        if p.decode_s_per_token > 0 else f"{'n/a':>9}")
            row += f" {b['prefill_s']:>15.3f} {base_tok_s} {prefill_x} {decode_x}"
        print(row, file=sys.stderr)


def _bench(args: argparse.Namespace) -> int:
    engine = OpenAICompletions(args.url, args.model)
    # bench() draws 1 + 2*len(lengths) nonces (one filler probe, a prefill and
    # a decode nonce per length). Draw the sequence once and hand each engine
    # a fresh iterator over it, so the baseline leg sends byte-identical
    # prompts and reports the same prompt_tokens for the same --lengths entry.
    nonces = [secrets.token_hex(8) for _ in range(1 + 2 * len(args.lengths))]
    try:
        points = bench(engine, args.lengths, decode_tokens=args.decode_tokens,
                       clock=time.perf_counter, nonce=iter(nonces).__next__)
    except (OSError, ValueError) as error:
        print(f"splice bench: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    receipt: dict[str, Any] = {"points": [asdict(p) for p in points]}
    kv = None
    if args.kv_file:
        # The curve above is already measured; a server that cannot save or restore its KV is a finding to record.
        try:
            kv = kv_handoff(engine, args.kv_tokens, args.kv_file, clock=time.perf_counter, nonce=_nonce)
            receipt["kv"] = asdict(kv)
        except (OSError, ValueError) as error:
            receipt["kv_error"] = f"{type(error).__name__}: {error}"
    out: dict[str, Any] = {"engine": asdict(cost_from_bench(args.name, points, kv)), **receipt}
    baseline = None
    if args.baseline:
        picked = _baseline_url(args.baseline, args.url)
        if picked is None:
            print("splice bench: --baseline auto found no other healthy engine on the watched ports",
                  file=sys.stderr)
        else:
            url, base_model = picked
            try:
                base_points = bench(OpenAICompletions(url, base_model), args.lengths,
                                    decode_tokens=args.decode_tokens, clock=time.perf_counter,
                                    nonce=iter(nonces).__next__)
            except (OSError, ValueError) as error:
                # The baseline is a comparison, not the measurement: its failure
                # is recorded on the receipt and the primary result still ships.
                out["baseline_error"] = f"{type(error).__name__}: {error}"
                print(f"splice bench: baseline {url} failed — {type(error).__name__}: {error}",
                      file=sys.stderr)
            else:
                baseline = {"url": url, "engine": asdict(cost_from_bench(url, base_points)),
                            "points": [asdict(p) for p in base_points]}
                out["baseline"] = baseline
                out["vs_baseline"] = _vs_baseline(points, base_points)
    _emit(out)
    _bench_table(args.name, points, baseline)
    return 0


def _width_list(text: str) -> tuple[int, ...]:
    try:
        widths = tuple(int(part) for part in text.split(",") if part)
    except ValueError as error:
        raise argparse.ArgumentTypeError("widths must be comma-separated integers") from error
    if widths != tuple(sorted(set(widths))) or not widths or widths[0] < 1:
        raise argparse.ArgumentTypeError("widths must be unique, ascending and >= 1")
    return widths


def _mtp_bench(args: argparse.Namespace) -> int:
    engine = OpenAICompletions(args.url, args.model)
    try:
        report = run_mtp_bench(
            engine,
            args.widths,
            clock=time.perf_counter,
            row_length=args.row_length,
            seed=args.seed,
        )
    except (OSError, ValueError) as error:
        print(f"splice mtp-bench: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    _emit(asdict(report))
    print(
        f"mtp-bench {report.model}: acceptance {report.acceptance:.3f} "
        f"({report.accepted}/{report.drafted}) at {report.widths[-1]} rows, "
        f"{report.committed_per_ms:.4f} committed/ms",
        file=sys.stderr,
    )
    return 0


def _plan(args: argparse.Namespace) -> int:
    loaded = load_plan(args.config)
    modes = loaded.modes
    passed = ParityLedger(args.ledger).active_fingerprints() if args.ledger else set()
    allowed = [m for m, fp in modes if isinstance(m, Single) or args.assume_active or fp in passed]
    gated = [*loaded.blocked_modes, *(m.label for m, _ in modes if m not in allowed)]
    report: dict[str, Any] = {"gated": gated}
    if loaded.apple_gpu is not None:
        report["apple_gpu"] = loaded.apple_gpu.report()
        report["hardware_gated"] = loaded.blocked_modes
        if not any(isinstance(m, Single) for m in allowed):
            _emit({**report, "segments": [], "error": "no eligible single-engine fallback"})
            return 1
    report.update({
        "segments": [
            asdict(s)
            for s in crossover_segments(
                allowed,
                args.output,
                min_prompt=args.min_prompt,
                max_prompt=args.max_prompt,
                objective=args.objective,
            )
        ],
    })
    if args.prompt is not None:
        plan = choose(
            [m for m, _ in modes],
            Request(args.prompt, args.output),
            active=lambda m: m in allowed,
            objective=args.objective,
        )
        report["plan"] = asdict(plan)
    _emit(report)
    return 0


def _parity(args: argparse.Namespace) -> int:
    receipt = run_parity_gate(
        OpenAICompletions(args.reference, args.reference_model),
        OpenAICompletions(args.candidate, args.candidate_model),
        mode=args.mode,
        fingerprint=identity_fingerprint(args.identity),
        created_at=_now(),
        max_new_tokens=args.max_new_tokens,
        repeats=args.repeats,
        max_logprob_delta=args.max_logprob_delta,
        tie_margin=args.tie_margin,
    )
    path = ParityLedger(args.ledger).record(receipt)
    _emit({"receipt": str(path), **asdict(receipt)})
    return 0 if receipt.passed else 1


def _profile_host(args: argparse.Namespace) -> int:
    """Measure this machine and write its host profile; print one summary line.

    Called by `splice-door` on first boot as a subprocess: the door's lane may
    not import this one, and this command is the seam between them. The last
    stdout line is what the door shows the operator.
    """
    profile = host_profile.measure_host(scratch_dir=args.scratch_dir or Path.home())
    host_profile.save(profile, args.profile_out)
    power = profile.power.value
    if not profile.ram_read_Bps:
        summary = f"RAM bandwidth unmeasured, power {power}"
    else:
        summary = (f"RAM {profile.ram_read_Bps / 1e9:.1f} GB/s, "
                   f"storage {profile.ssd_seq_read_Bps / 1e9:.1f} GB/s, power {power}")
    print(summary)
    return 0


def _draft_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--hf-repo", default="", help="target Hugging Face repo ID for a loose GGUF")
    parser.add_argument("--no-auto-draft", action="store_true", help="skip Hugging Face drafter discovery")


def _native_dflash2_running(weights: Path) -> str | None:
    """First live bus engine that natively drafts this model with DFlash2, or None.

    Only an *advertised* native DFlash2 capability (hccomposer.native_draft)
    counts: an engine serving the model but advertising nothing never
    suppresses local drafter discovery, so double speculation stays
    impossible by default."""
    stem = weights.stem.lower()
    for url in discovery.default_endpoint_urls():
        engine = discovery.probe_endpoint(
            url, clock=time.monotonic, now=lambda: datetime.now(UTC),
            timeout_s=discovery.HEALTH_TIMEOUT_S,
        )
        # "openai" joins the gate because mlx-lm lines expose no family
        # marker: an mlx-serve server advertising native DFlash2 is
        # detected as generic "openai". The capability checks below still
        # decide — a silent generic endpoint carries no delegation and is
        # skipped exactly as before.
        if engine.family not in (*native_draft.NATIVE_DRAFT_FAMILIES, "tensorfold", "openai"):
            continue
        if not engine.healthy or not any(
            stem and (stem in m.lower() or Path(m).stem.lower() == stem) for m in engine.models
        ):
            continue
        caps = engine.capabilities or {}
        mechs = {str(m).lower() for m in (caps.get("spec_mechanisms") or ())}
        if not any(m in ("dflash2", "draft-dflash2") for m in mechs):
            continue
        if not (caps.get("delegation") or {}).get("delegate_speculation"):
            continue
        return f"{engine.family} @ {engine.url}"
    return None


def _draft_args(model: Path, args: argparse.Namespace) -> list[str]:
    if args.no_auto_draft or os.environ.get("LS_DFLASH2_DRAFT") or model.suffix.lower() != ".gguf":
        return []
    flags = []
    for row in drafters.discover(model, hf_repo=args.hf_repo):
        print(f"splice: {row['spec']} {row['repo']}: {row['state']}", file=sys.stderr)
        if row["gguf"]:
            flags.extend(["--draft-candidate", row["spec"], row["gguf"]])
    return flags


def _launch_door(cmd: list[str]) -> int:
    try:
        if sys.platform == "win32":
            return subprocess.run(cmd).returncode
        os.execv(cmd[0], cmd)
    except OSError as error:
        print(f"splice: {error}", file=sys.stderr)
        return 1
    return 0


def _tune(args: argparse.Namespace) -> int:
    """Re-measure this machine for the Conductor. The model supervisor owns the
    per-box profile path and the running doors, so it does the work."""
    binary = shutil.which("splice-door")
    if not binary:
        print("splice tune needs the model supervisor: `python -m pip install -e ./layer-splice`.", file=sys.stderr)
        return 1
    cmd = [binary, "tune"]
    if args.host_profile:
        cmd += ["--host-profile", args.host_profile]
    if args.model:
        model = Path(args.model).absolute()
        cmd += ["--model", str(model), *_draft_args(model, args)]
    return _launch_door(cmd)


def _engines_tune(args: argparse.Namespace) -> int:
    """Tune policy configs a server exposes as model aliases; save the best lossless one."""
    try:
        result = tune_served(
            url=args.url,
            reference=args.reference,
            candidates=tuple(args.candidate),
            objective=args.objective,
            host=args.host,
            tie_margin=args.tie_margin,
            repeats=args.repeats,
        )
    except ValueError as error:
        print(f"splice engines tune: {error}", file=sys.stderr)
        return 2
    policy_tune.save(result, args.out)
    _emit(
        {
            "profile": str(args.out),
            "chosen": result.chosen,
            "rejected": {k: list(v) for k, v in result.rejected.items()},
            "unverified": {k: list(v) for k, v in result.unverified.items()},
            "candidates": result.profile["candidates"],
        }
    )
    if result.chosen is None:
        # Nothing was both lossless and measurable. Say so plainly and exit
        # nonzero: there is no profile to act on.
        print("splice engines tune: no candidate was both lossless and measurable", file=sys.stderr)
        return 1
    return 0


def _route(args: argparse.Namespace) -> int:
    with make_server(
        load_router(args.config, conversation_cache_mib=getattr(args, "conversation_cache_mib", None)),
        args.bind, args.port,
    ) as server:
        print(f"routing on http://{args.bind}:{server.server_address[1]}", flush=True)
        server.serve_forever()
    return 0


def _slot_relay(args: argparse.Namespace) -> int:
    try:
        server = make_relay(args.slot_dir, args.bind, args.port, args.allow)
    except ValueError as error:
        print(f"splice slot-relay: {error} (--allow ADDRESS)", file=sys.stderr)
        return 2
    with server:
        print(f"relaying {args.slot_dir} on http://{args.bind}:{server.server_address[1]}", flush=True)
        server.serve_forever()
    return 0


def _urls(text: str | None) -> list[str] | None:
    return [part.strip() for part in text.split(",") if part.strip()] if text else None


def _endpoints(text: str | None) -> tuple[list[str] | None, dict[str, str]]:
    """`url` or `url@family` per comma token; a family hint overrides detection for that endpoint."""
    tokens = _urls(text)
    if not tokens:
        return None, {}
    urls: list[str] = []
    families: dict[str, str] = {}
    for token in tokens:
        url, at, family = token.rpartition("@")
        if at and "/" not in family:
            family = family.strip().lower()
            known = set(discovery.ENGINE_PORTS) | {"openai"}
            if family not in known:
                raise ValueError(
                    f"unknown family {family!r} in --endpoints {token!r}; known: {', '.join(sorted(known))}"
                )
            url = url.strip()
            families[url.rstrip("/")] = family
        else:
            url = token
        urls.append(url)
    return urls, families


def _discover(args: argparse.Namespace) -> int:
    try:
        urls, families = _endpoints(args.endpoints)
    except ValueError as error:
        print(f"splice discover: {error}", file=sys.stderr)
        return 2
    snapshot = discovery.discover(
        urls,
        families=families,
        peers=_urls(args.peers) or (),
        peer_port=args.peer_port,
        link_target_s=args.target_s,
        clock=time.perf_counter,
        nonce=_nonce,
    )
    if args.bench:
        measured = []
        for engine in snapshot.engines:
            if engine.healthy:
                try:
                    engine = discovery.bench_engine(
                        engine,
                        args.lengths,
                        decode_tokens=args.decode_tokens,
                        clock=time.perf_counter,
                        nonce=_nonce,
                    )
                except (OSError, ValueError) as error:
                    engine = replace(engine, error=f"bench: {type(error).__name__}: {error}")
            measured.append(engine)
        snapshot = replace(snapshot, engines=tuple(measured))
    if args.state:
        discovery.TopologyStore(args.state).save(snapshot)
    _emit(snapshot.as_dict())
    return 0


def _status(args: argparse.Namespace) -> int:
    store = discovery.TopologyStore(args.state)
    snapshot = store.load()
    if args.refresh:
        snapshot = discovery.refresh_health(snapshot, clock=time.perf_counter)
        store.save(snapshot)
    _emit(snapshot.as_dict())
    up = snapshot.healthy_engines()
    print(
        f"{len(up)}/{len(snapshot.engines)} engines healthy, {len(snapshot.links)} links, probed {snapshot.probed_at}",
        file=sys.stderr,
    )
    return 0 if up or args.allow_empty else 1


def _load_extra(path: Path | None, key: str) -> Any:
    """A hand-authored modes/engines JSON file, or empty. Route-side
    additions (split modes, slot_dir/relay endpoints) stay hand-authored
    — they carry parity identities the snapshot cannot invent."""
    if path is None:
        return [] if key == "modes" else {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list) or key not in data:
        return data
    return data[key]


def _render(args: argparse.Namespace) -> int:
    snapshot = discovery.TopologyStore(args.state).load()
    extra_modes = _load_extra(args.modes, "modes")
    extra_engines = _load_extra(args.engines, "engines")
    written = service.write_service_files(
        args.out,
        snapshot,
        extra_modes=extra_modes,
        extra_engines=extra_engines,
        model=json.loads(args.model.read_text(encoding="utf-8")) if args.model else None,
        specfabric_executor=args.specfabric_executor,
        spec_pairs=not args.no_spec_pairs,
        include_local=args.spec_local,
        spec_acceptance=args.spec_acceptance,
        spec_overhead=args.spec_overhead,
        spec_url=args.spec_url,
    )
    report = {
        "route": str(written["route"]),
        "plan": str(written["plan"]),
        "ledger": str(written["ledger"]),
        "modes": written["modes"],
        "spec_candidates": written["spec_candidates"],
        "skipped_unmeasured": written["skipped"],
    }
    _emit(report)
    return _report_routes(args, written)


def _report_routes(args: argparse.Namespace, written: dict[str, Any]) -> int:
    if written["spec_candidates"] and not args.specfabric_executor and not args.spec_url:
        print(
            "Speculative candidates require a separate executor and parity checks. "
            "The native door routes by served model ID.",
            file=sys.stderr,
        )
    if written["skipped"]:
        print(
            "unmeasured engines skipped (bench them to add single modes): " + ", ".join(written["skipped"]),
            file=sys.stderr,
        )
    if not written["modes"]:
        print("No measured route. Check the engine's completions endpoint and run `splice up`.", file=sys.stderr)
        return 1
    return 0


def _dominant_family(snapshot: discovery.TopologySnapshot) -> str:
    """The model family the healthy engines actually serve — the
    recommendation ranks against this, not an abstract 'best engine'."""
    for engine in snapshot.healthy_engines():
        for model in engine.models:
            family = recommend.classify_model(model)
            if family != "*":
                return family
    return "*"


def _engine_hint(state: Path) -> None:
    """One crisp line to stderr when a materially faster engine is
    missing. Advisory only: reads the stored snapshot, probes nothing,
    and can never block or break the command it rides on."""
    try:
        snapshot = discovery.TopologyStore(state).load()
        recs = recommend.recommendations(
            snapshot.host,
            [e.family for e in snapshot.healthy_engines()],
            _dominant_family(snapshot),
        )
        line = recommend.hint_line(recs)
        if line:
            print(line, file=sys.stderr)
    except Exception:
        pass


def _launch_hint(family: str) -> str:
    """The catalog's serve command for an installed-but-idle engine, or ""."""
    if family == "sandrune":
        return "sandrunes serve MODEL.gguf --foreground"
    spec = recommend.ENGINE_CATALOG.get(family)
    return spec.install.launch if spec and spec.install else ""


def _recovery(found: Mapping[str, str]) -> str:
    """The single next command for a dead or absent door, from what engine
    detection found on this host."""
    running = sorted(f for f, s in found.items() if s == "running")
    if running:
        return (f"{', '.join(running)} answering on watched ports — "
                "route them through the front door: `splice up`")
    if found:
        launches = [f"{f}: `{_launch_hint(f)}`" for f in sorted(found) if _launch_hint(f)]
        first = f"start one, e.g. {launches[0]}; " if launches else "start a model server; "
        return (f"{', '.join(sorted(found))} installed but nothing serving — "
                f"{first}then `splice up`")
    return ("no engine detected — `splice init` picks the engine pair for this "
            "hardware and finishes the install")


def _doctor(args: argparse.Namespace) -> int:
    ok, body = service.readiness(args.url)
    if not ok:
        found = onboard.detect_engines()
        if "error" not in body:
            # The door answered JSON but is not ready: its engines or worker
            # are down, the door process itself is fine.
            status = body.get("status") or "not ready"
            nudge = (f"the front door answers but is not ready ({status}); start or restart "
                     "its model engine — re-run `splice up MODEL` for managed decode")
        else:
            nudge = _recovery(found)
        body = {**body, "engines_detected": dict(sorted(found.items())), "next": nudge}
        print(f"splice: {nudge}", file=sys.stderr)
    _emit(body)
    _engine_hint(args.state)
    return 0 if ok else 1


def _init(args: argparse.Namespace) -> int:
    return onboard.run(args)


def _prepare(args: argparse.Namespace, *, prior_route=None, prior_plan=None) -> tuple[dict[str, Any] | None, int]:
    """The discover + render half of `up` and `install`. Returns (written,
    exit code) — written is service.write_service_files's report; None on
    a hard failure. A stored cost is carried onto a still-live engine, so
    only genuinely new engines bench (a re-run stays cheap)."""
    try:
        urls, families = _endpoints(args.endpoints)
        if not urls and getattr(args, "port", None):
            # never probe the port this run's own door will bind
            default_urls = discovery.default_endpoint_urls()
            if any(u.endswith(f":{args.port}") for u in default_urls):
                urls = [u for u in default_urls if not u.endswith(f":{args.port}")]
    except ValueError as error:
        print(f"splice: {error}", file=sys.stderr)
        return None, 2
    store = discovery.TopologyStore(args.state)
    try:
        stored = store.load()
    except (OSError, ValueError):
        stored = None
    snapshot = discovery.discover(
        urls,
        families=families,
        peers=_urls(args.peers) or (),
        peer_port=args.peer_port,
        link_target_s=args.target_s,
        clock=time.perf_counter,
        nonce=_nonce,
    )
    if getattr(args, "run", None) is _up and not (snapshot.healthy_engines() or args.engines or args.modes):
        choice = _install_choice(recommend.recommendations(snapshot.host, []))
        # The ports were just probed and are silent; binaries are the cheap
        # half of detection. Name what's installed and the one command that
        # starts it, so the next step is never a hunt.
        installed = onboard.detect_installed()
        if installed:
            launches = [_launch_hint(f) for f in installed if _launch_hint(f)]
            start = f"start one, e.g. `{launches[0]}`; " if launches else "start a model server; "
            print(
                f"No local model is serving ({', '.join(installed)} installed, no watched port answering). "
                f"{start}then `splice up`.",
                file=sys.stderr,
            )
        else:
            print(
                f"No local model is serving. Recommended: {choice.title}. "
                "Run `splice init` for the engine pair and install steps for this hardware "
                "(or `splice engines install` for this one), start a model, then run `splice up`.",
                file=sys.stderr,
            )
        return None, 1
    selected = getattr(args, "gguf_backend", None) if getattr(args, "run", None) is _up else None
    if selected not in (None, "auto"):
        snapshot = replace(snapshot, engines=tuple(e for e in snapshot.engines if e.family == selected))
        if not snapshot.healthy_engines():
            print(f"splice: no {selected} server discovered; start it or use "
                  f"`splice up MODEL --gguf-backend {selected}`", file=sys.stderr)
            return None, 1
    costs = {(e.url, e.models): e.cost for e in stored.engines if e.cost} if stored else {}
    engines = []
    for engine in snapshot.engines:
        if engine.healthy and engine.cost is None:
            carried = costs.get((engine.url, engine.models))
            if carried is not None and not args.rediscover:
                engine = replace(engine, cost=carried)
            elif not args.no_bench:
                try:
                    engine = discovery.bench_engine(
                        engine, args.lengths, decode_tokens=args.decode_tokens, clock=time.perf_counter, nonce=_nonce
                    )
                    print(f"measured {engine.url}", file=sys.stderr)
                except (OSError, ValueError) as error:
                    engine = replace(engine, error=f"bench: {type(error).__name__}: {error}")
        engines.append(engine)
    snapshot = replace(snapshot, engines=tuple(engines))
    prior_route = prior_route or {}
    prior_plan = prior_plan or {}
    written = service.write_service_files(
        args.out,
        snapshot,
        extra_modes=_load_extra(args.modes, "modes"),
        extra_engines=prior_route.get("engines") or _load_extra(args.engines, "engines"),
        model=json.loads(args.model.read_text(encoding="utf-8")) if args.model else prior_plan.get("model"),
        specfabric_executor=args.specfabric_executor,
        spec_pairs=not args.no_spec_pairs,
        include_local=args.spec_local,
        spec_acceptance=args.spec_acceptance,
        spec_overhead=args.spec_overhead,
        spec_url=args.spec_url,
    )
    if written["modes"] or not getattr(args, "reprofiling", False):
        store.save(snapshot)
    if _report_routes(args, written):
        return None, 1
    return written, 0


def _install_choice(choices):
    return next((choice for choice in choices if choice.installable), choices[0])


def _zig_from_common_locations() -> str | None:
    """Find zig where fresh Linux GPU hosts actually install it."""
    candidates = [Path.home() / ".local/bin/zig", Path("/usr/local/bin/zig")]
    for prefix in sorted(Path("/opt").glob("zig*/zig"), reverse=True):
        candidates.append(prefix)
    for prefix in sorted(Path.home().glob(".local/opt/zig*/zig"), reverse=True):
        candidates.append(prefix)
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def _splice_core() -> str | None:
    """The splice-core binary splice-door serve needs for managed decode, found
    the same way layer-splice's find_splice_core() looks: env, PATH, checkout."""
    env = os.environ.get("SPLICE_CORE_BIN")
    if env and os.path.isfile(env):
        return env
    name = "splice-core.exe" if sys.platform == "win32" else "splice-core"
    if found := shutil.which(name):
        return found
    core = Path(__file__).resolve().parents[3] / "layer-splice/native/splice-core/zig-out/bin" / name
    return str(core) if core.is_file() else None


def _engine_door() -> str:
    name = "splice-engine-door.exe" if sys.platform == "win32" else "splice-engine-door"
    if binary := shutil.which(name):
        return binary
    # Resolve the checkout relative to this installation, never the working directory.
    core = Path(__file__).resolve().parents[3] / "layer-splice/native/splice-core"
    source = core / "src/engine_door.zig"
    output = core / "zig-out/bin" / name
    if output.is_file() and (not source.exists() or output.stat().st_mtime_ns >= source.stat().st_mtime_ns):
        return str(output)
    if not source.is_file():
        raise FileNotFoundError("Install splice-engine-door on PATH or use `pip install -e ./composer`.")
    zig = shutil.which("zig")
    if not zig:
        zig = _zig_from_common_locations()
    if not zig:
        raise FileNotFoundError(
            "zig 0.17.1 not found: install it (https://ziglang.org/download) "
            "into ~/.local/bin or /usr/local/bin, or `pip install -e ./composer` "
            "with a prebuilt splice-engine-door"
        )
    # Compile just the standalone door, not the build runner and worker toolchain.
    print("Building splice-engine-door...", file=sys.stderr)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as stage:
        candidate = Path(stage) / name
        cmd = [zig, "build-exe", str(source), "-lc", "-O", "ReleaseSmall", f"-femit-bin={candidate}"]
        # engine_door.zig calls the OECP-1 cxl_shm transport via externs; the
        # objects must link on POSIX. Windows call sites are dead branches, so
        # the mmap/flock C99 sources stay out of the Windows build.
        oecp_c = core.parents[2] / "oecp" / "c"
        if sys.platform != "win32" and (oecp_c / "oecp_shm.c").is_file():
            cmd[2:2] = [str(oecp_c / "oecp.c"), str(oecp_c / "oecp_shm.c")]
        # Skip LLVM's cold startup on the host where we test Zig's native backend.
        if sys.platform == "linux" and platform.machine() == "x86_64":
            cmd.append("-fno-llvm")
        subprocess.run(cmd, check=True)
        candidate.replace(output)
    return str(output)


# Endpoint keys only the Router can serve: xkv handoffs, slot-file splits,
# relays, prefix residency and offload proofs all need the plan modes, parity
# gating and session root leases the engine door knows nothing about.
_ROUTER_ONLY_KEYS = frozenset({
    "xkv", "prefill_node", "slot_dir", "relay", "prefix_tokens", "offload_proof", "sandrunes_slots", "llamacpp_slots",
})


def _splice_needs_router(route: Any) -> bool:
    """True when a route file declares state the engine door cannot run: a
    specfabric executor, a handoff block, or a stateful/xkv endpoint. Plain
    engine-only routes keep the door's model-ID routing, streaming and all."""
    if not isinstance(route, dict):
        return False
    if route.get("specfabric_executor") or "handoff" in route:
        return True
    engines = route.get("engines")
    if not isinstance(engines, dict):
        return False
    return any(isinstance(spec, dict) and not _ROUTER_ONLY_KEYS.isdisjoint(spec) for spec in engines.values())


def _is_model(path: Path) -> bool:
    """A model directory, GGUF file, or .strata pack, told by its magic and not its name."""
    try:
        if path.is_dir():
            return True
        with path.open("rb") as file:
            head = file.read(7)
            return head[:4] == b"GGUF" or head == b"STRATA\x00"
    except OSError:
        return False


def _splice_serve(args: argparse.Namespace) -> int:
    """Stateful and xkv configs need the Router executor; a plain direct
    engine-only route keeps the single-binary door. `splice serve` and
    `splice route` load one schema."""
    if args.spec_url:
        print("splice-engine-door routes by model ID and does not support --spec-url.", file=sys.stderr)
        return 2
    if _is_model(args.config):
        # `splice serve MODEL` is `splice up MODEL`: a model is never read as a route file.
        if args.bind != "127.0.0.1":
            print("splice: managed decode listens on 127.0.0.1 only; drop --bind.", file=sys.stderr)
            return 2
        return _up_model([str(args.config), "--port", str(args.port)])
    try:
        route = json.loads(args.config.read_text(encoding="utf-8"))
        if fleet_mesh.is_fleet_mesh_config(route):
            mesh_cfg = fleet_mesh.FleetMeshConfig.from_dict(route)
            mesh_router = fleet_mesh.FleetMeshRouter.from_env_defaults(mesh_cfg)
            models_out = mesh_router.models_list()
            with fleet_mesh.make_mesh_server(mesh_router, args.bind, args.port) as server:
                port = server.server_address[1]
                print(
                    f"OpenAI base URL: http://{args.bind}:{port}/v1\n"
                    f"Models: {', '.join(models_out)}\n"
                    "Fleet Mesh routing (mode=fleet-mesh, spec_decode_active=false): "
                    "multi-path TB4/10GbE health, prefix affinity, concurrent spillover and "
                    "graceful peer fallback.",
                    file=sys.stderr,
                )
                server.serve_forever()
            return 0
        models = [e["model"] for e in route["engines"].values() if e.get("model") and e.get("url")]
        if not models:
            raise ValueError("No served model in the route. Start a model and run `splice up`.")
        plan_file = args.config.parent / route["plan"] if route.get("plan") else None
        uses_router = _splice_needs_router(route)
        if not uses_router and plan_file is not None:
            # A declared but unreadable plan must not fall through to a door
            # that cannot enforce the hardware restrictions it may carry.
            uses_router = has_apple_gpu_routes(plan_file)
        if uses_router:
            # Stateful/XKV and Apple GPU plans need the Router executor.
            # Engine-only routes below keep the native door untouched.
            router = load_router(args.config, conversation_cache_mib=getattr(args, "conversation_cache_mib", None))
            if not router.endpoints:
                raise ValueError("No served model passed route admission.")
            model = next(iter(router.endpoints.values())).model
            with make_server(router, args.bind, args.port) as server:
                port = server.server_address[1]
                print(
                    f"OpenAI base URL: http://{args.bind}:{port}/v1\nModel: {model}",
                    file=sys.stderr,
                )
                if "handoff" in route:
                    print("Router: /v1/completions plus /v1/chat/completions for model 'handoff' only. "
                          "Handoffs are routing, not speculative acceleration.", file=sys.stderr)
                server.serve_forever()
            return 0
        binary = _engine_door()
        print(
            f"OpenAI base URL: http://{args.bind}:{args.port}/v1\nModel: {models[0]}\n"
            "Routing only: requests go to the engine unchanged, with no drafts and no speedup. "
            "For managed decode run `splice up MODEL.gguf` (docs/standing-service.md).",
            file=sys.stderr,
        )
        return _launch_door([binary, str(args.config), args.bind, str(args.port)])
    except (OSError, ValueError, KeyError, AttributeError, TypeError, subprocess.CalledProcessError) as error:
        print(f"splice: {error}", file=sys.stderr)
        return 1


def _context(text: str) -> int:
    try:
        size = int(text)
    except ValueError:
        size = 0
    if size < 1:
        raise argparse.ArgumentTypeError(f"{text!r} is not a context size: use a positive token count")
    return size


def proxy_vs_managed_guidance(
    weights: Path,
    *,
    has_worker: bool,
    live_http_url: str | None,
    system: str | None = None,
) -> str | None:
    """Actionable proxy-vs-managed guidance when HTTP llama-server is live
    without a local spawnable ls-worker-llamacpp binary."""
    if has_worker or not live_http_url or weights.suffix.lower() != ".gguf":
        return None
    os_name = (system or platform.system()).lower()
    worker_name = "ls-worker-llamacpp.exe" if os_name == "windows" else "ls-worker-llamacpp"
    build_hint = (
        "packaging/windows/build-worker-llamacpp.ps1"
        if os_name == "windows"
        else "make -C layer-splice/native ls-worker-llamacpp"
    )
    return (
        f"splice: HTTP llama-server is live at {live_http_url}, but no local {worker_name} "
        "managed LSP1 worker was found.\n"
        f"splice: Use bare `splice up` for http-proxy routing (no speedup), or build "
        f"{worker_name} ({build_hint}) / set LS_LLAMACPP_BIN for managed decode on {weights.name}."
    )


def _live_http_llamacpp_url(state: Path = discovery.DEFAULT_STATE) -> str | None:
    """Return a live local HTTP llama.cpp URL if one is known or answers on :8080."""
    try:
        snapshot = discovery.TopologyStore(state).load()
        for eng in snapshot.healthy_engines():
            if eng.family == "llamacpp":
                return eng.url
    except (OSError, ValueError):
        pass
    try:
        probe = discovery.probe_endpoint(
            "http://127.0.0.1:8080",
            clock=time.monotonic,
            now=lambda: datetime.now(UTC),
            timeout_s=0.25,
        )
        if probe.healthy and probe.family == "llamacpp":
            return probe.url
    except OSError:
        pass
    return None


def _up_model(argv: Sequence[str]) -> int:
    """A model path gives us the decode loop; existing servers keep their own."""
    parser = argparse.ArgumentParser(prog="splice up")
    parser.add_argument("weights", type=Path, metavar="MODEL")
    parser.add_argument("--gguf-backend", choices=("auto", "llamacpp", "sandrune"), default="auto",
                        help="pin the upstream llama.cpp or SandRunes GGUF worker instead of racing servers")
    parser.add_argument("--require-sandrunes-abi", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--tokenizer-url", help="tokenizer service on this host instead of a sidecar")
    parser.add_argument("--port", type=_port, default=18092)
    parser.add_argument("--splice-only", action="store_true",
                        help="require the managed door instead of a direct native server")
    parser.add_argument("--meta-weights", help="Neural Reflex SPLM weights instead of online adaptation")
    parser.add_argument("--tier2-shm", help="fresh advisory page for a separate Neural Conductor worker")
    parser.add_argument("--strata-vision-url", metavar="LOCAL_URL",
                        help="send only .strata chat requests containing images to this local OpenAI vision server")
    parser.add_argument(
        "--draft-spec",
        help="managed decode: speculator types the target worker hosts in-process (draft-mtp, draft-dflash2, ...)",
    )
    parser.add_argument("--draft-model", help="managed decode: draft GGUF for --draft-spec types that need one")
    parser.add_argument("--chonk-cache-mib", type=int, help="NemoChonk expert cache in MiB; requires an MTP draft")
    parser.add_argument(
        "--n-ctx",
        type=_context,
        help="context size in tokens (default 262144 for .strata, 8192 otherwise)",
    )
    parser.add_argument(
        "--kv-int8",
        action="store_true",
        help="enable INT8 (q8_0) KV cache on llama.cpp and strata-q4 workers",
    )
    parser.add_argument(
        "--kv",
        choices=("fp16", "int8"),
        help="KV cache precision (fp16 or int8; overrides zero-flag IQ4_XS q8_0 default)",
    )
    parser.add_argument("--cache-type-k", help="K cache type for llama.cpp/strata-q4 (e.g. f16, q8_0)")
    parser.add_argument("--cache-type-v", help="V cache type for llama.cpp/strata-q4 (e.g. f16, q8_0)")
    _draft_options(parser)
    parser.add_argument(
        "--no-persist-state",
        action="store_true",
        help="disable default per-box Neural Reflex/Conductor state persistence",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        help="seconds a request may take inside the door; the managed door's own default is 300 s and a "
        "245,760-token prompt needs more than that to read",
    )
    parser.add_argument(
        "--ready-wait",
        type=float,
        help="seconds a worker may take to report ready; the default 120 s is shorter than a cold 19 GB "
        "IQ4_XS load, which then fails as 'stage0 never became ready'",
    )
    parser.add_argument(
        "--retune",
        action="store_true",
        help="measure every serving arm again instead of replaying the Neural Conductor's recorded decision",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if not (args.weights.is_file() or args.weights.is_dir()):
        parser.error(f"model not found: {args.weights}")
    binary = shutil.which("splice-door")
    if not binary:
        print(
            "Install the model supervisor with `python -m pip install -e ./layer-splice` "
            "and build the native workers (see AGENTS.md).",
            file=sys.stderr,
        )
        guidance = proxy_vs_managed_guidance(
            args.weights,
            has_worker=recommend.find_managed_worker("llamacpp") is not None,
            live_http_url=(_live_http_llamacpp_url() if args.weights.suffix.lower() == ".gguf"
                           and args.gguf_backend != "sandrune" else None),
        )
        if guidance:
            print(guidance, file=sys.stderr)
        return 1
    if not args.dry_run and args.weights.suffix.lower() == ".gguf" and args.gguf_backend != "sandrune":
        has_worker = recommend.find_managed_worker("llamacpp") is not None
        if not has_worker and args.gguf_backend == "auto":
            has_worker = recommend.find_managed_worker("sandrune") is not None
        if not has_worker:
            guidance = proxy_vs_managed_guidance(
                args.weights,
                has_worker=False,
                live_http_url=_live_http_llamacpp_url(),
            )
            if guidance:
                print(guidance, file=sys.stderr)
    cmd = [binary, "serve", "--model", str(args.weights.absolute()), "--port", str(args.port)]
    if args.gguf_backend != "auto":
        cmd.extend(["--gguf-backend", args.gguf_backend])
    if args.require_sandrunes_abi:
        cmd.append("--require-sandrunes-abi")
    if args.tokenizer_url:
        cmd.extend(["--tokenizer-url", args.tokenizer_url])
    if args.strata_vision_url is not None:
        if args.weights.suffix != ".strata" or not args.strata_vision_url.strip():
            parser.error("--strata-vision-url requires a .strata pack and a nonempty local server URL")
        cmd.extend(["--strata-vision-url", args.strata_vision_url])
    managed = []
    if args.draft_spec:
        managed += ["--draft-spec", args.draft_spec]
    if args.draft_model:
        managed += ["--draft-model", args.draft_model]
    if args.chonk_cache_mib is not None:
        managed += ["--chonk-cache-mib", str(args.chonk_cache_mib)]
    if managed:
        if args.meta_weights or args.tier2_shm:
            parser.error("--draft-spec/--draft-model start managed decode, which replaces Neural Reflex and Conductor")
        if args.draft_spec or args.draft_model:
            native = _native_dflash2_running(args.weights)
            if native:
                print(f"splice: WARNING {native} natively drafts DFlash2 for this model; "
                      "--draft-spec/--draft-model stack a second speculator on top of it", file=sys.stderr)
        cmd.extend(managed)
    else:
        cmd.extend(["--metacontroller", "on" if args.meta_weights else "online"])
        if not args.splice_only and not args.meta_weights and not args.tier2_shm:
            native = _native_dflash2_running(args.weights)
            if native and not (args.draft_spec or args.draft_model):
                print(f"splice: {native} natively drafts DFlash2 for this model; skipping local "
                      "drafter discovery — decoding delegates to its native speculation", file=sys.stderr)
            else:
                cmd.extend(_draft_args(args.weights, args))
    if args.splice_only or args.meta_weights:
        cmd.append("--splice-only")
    if args.meta_weights:
        cmd.extend(["--meta-weights", args.meta_weights])
    if args.tier2_shm:
        cmd.extend(["--tier2-shm", args.tier2_shm])
    if args.kv_int8 and args.kv == "fp16":
        parser.error("--kv-int8 conflicts with --kv fp16")
    if args.kv_int8:
        cmd.append("--kv-int8")
    elif args.kv:
        cmd.extend(["--kv", args.kv])
    if args.cache_type_k:
        cmd.extend(["--cache-type-k", args.cache_type_k])
    if args.cache_type_v:
        cmd.extend(["--cache-type-v", args.cache_type_v])
    if args.n_ctx:
        cmd.extend(["--n-ctx", str(args.n_ctx)])
    if args.timeout is not None:
        cmd.extend(["--timeout", f"{args.timeout:g}"])
    if args.ready_wait is not None:
        cmd.extend(["--ready-wait", f"{args.ready_wait:g}"])
    if args.no_persist_state:
        cmd.append("--no-persist-state")
    if args.retune:
        cmd.append("--retune")
    if args.dry_run:
        cmd.append("--dry-run")
    return _launch_door(cmd)


def _managed_engine(name: str, engine: dict[str, Any]) -> tuple[Path | None, str]:
    """The GGUF file one served engine lets managed decode load, or why it cannot.

    Managed decode owns the decode loop, so it loads the model itself beside
    the engine already serving it: that is only safe when the engine is a
    local llama.cpp whose /props names an absolute GGUF on this host.
    """
    if engine.get("family") == "sandrune" and not discovery.is_sandrune_l0(
            (engine.get("capabilities") or {}).get("oecp")):
        return None, "SandRunes has no OECP L0; use the HTTP route (slot save/restore when configured)"
    url = urlparse(engine["url"])
    host = url.hostname
    if host not in ("127.0.0.1", "localhost", "::1"):
        return None, f"the engine is on another host ({host})"
    try:
        path = discovery._get_json(f"{engine['url'].rstrip('/')}/props", discovery.HEALTH_TIMEOUT_S)["model_path"]
    except (OSError, ValueError, KeyError):
        path = ""
    # llama-server echoes -m as given: a relative path is relative to its cwd, not ours.
    if not isinstance(path, str) or not os.path.isabs(path):
        # service.engine_name keys are `<family>-<host>-<port>`; loopback hosts hold no '-'.
        family = re.sub(r"-[^-]*-\d+$", "", name)
        if family == "llamacpp":
            return None, "the engine does not report a model file (llama.cpp /props model_path)"
        return None, (f"{family} on :{url.port} does not report its model file (only llama.cpp's /props does): "
                      "for managed decode, serve its weights with `splice up MODEL` instead")
    model = Path(path)
    if not model.is_file():
        return None, f"{model} is not a file on this host"
    return model, ""


def _managed_model(route: Any, bind: str, *, n_ctx: int | None = None) -> tuple[Path | None, str, list[str], list[str]]:
    """The model managed decode can serve for this route, why it cannot, and
    the served engines it does not cover, and any engine-specific launcher arguments.

    A second discovery engine must not disable managed decode: the first
    served engine it can honestly accelerate — local llama.cpp, GGUF on disk,
    a second copy fits beside the running engine — becomes the managed target.
    The rest of the route's engines keep running at their own URLs; they are
    named in the return so the caller can say so instead of implying the door
    still fronts them.
    """
    if _splice_needs_router(route):
        return None, "the route needs the Router executor (stateful or xkv keys)", [], []
    served = [(name, e) for name, e in route["engines"].items() if e.get("model") and e.get("url")]
    if not served:
        return None, "no engine is serving a model", [], []
    resolved = [(name, *_managed_engine(name, engine)) for name, engine in served]
    endpoints = dict(served)
    candidates = [(name, model) for name, model, _ in resolved if model is not None]
    if not candidates:
        return None, "; ".join(dict.fromkeys(why for _, _, why in resolved)), [], []
    if bind != "127.0.0.1":
        return None, "managed decode listens on 127.0.0.1 only", [], []
    door = shutil.which("splice-door")
    if not door:
        return None, "splice-door is not installed (python -m pip install -e ./layer-splice)", [], []
    free = hardware.free_model_memory()
    if free is None:
        return None, "free memory cannot be measured on this host", [], []
    whys = []
    for name, model in candidates:
        # The supervisor knows whether its binaries are built and an engine can load this model.
        engine_args = []
        sandrune = endpoints[name].get("family") == "sandrune"
        if sandrune:
            engine_args = ["--gguf-backend", "sandrune", "--require-sandrunes-abi",
                           "--tokenizer-url", endpoints[name]["url"]]
        if n_ctx:
            engine_args.extend(["--n-ctx", str(n_ctx)])
        try:
            plan = subprocess.run(
                [door, "serve", "--model", str(model), *engine_args, "--dry-run"],
                capture_output=True, text=True, timeout=120,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            whys.append(f"splice-door has no plan for it: {error}")
            continue
        if plan.returncode != 0:
            said = plan.stderr.strip().splitlines()
            detail = said[-1] if said else f"exit {plan.returncode}"
            if not sandrune and recommend.find_managed_worker("llamacpp") is None:
                worker_name = "ls-worker-llamacpp.exe" if sys.platform == "win32" else "ls-worker-llamacpp"
                detail += (f" (HTTP llama-server is proxy-only; build {worker_name} "
                           "or set LS_LLAMACPP_BIN for managed decode)")
            whys.append(f"splice-door has no plan for it: {detail}")
            continue
        # A Nano plan counts every shard, live state and compute slack.
        # Keep the previous approximation for supervisors without a footprint.
        try:
            need = json.loads(plan.stdout)["memory"]["live_bytes"]
            if type(need) is not int or need <= 0:
                raise ValueError("invalid live footprint")
        except (ValueError, TypeError, KeyError):
            need = model.stat().st_size * 6 // 5
        if free < need:
            whys.append(
                f"a second copy of {model.name} needs {need / 2**30:.1f} GiB and "
                f"{free / 2**30:.1f} GiB is free beside the running engine"
            )
            continue
        return model, "", [n for n, _ in served if n != name], engine_args
    return None, "; ".join(dict.fromkeys(whys)), [], []


def _up(args: argparse.Namespace) -> int:
    """One command: discover engines and links, bench what is new, render
    the route file, then start managed decode on the model the one local
    engine serves, or the routing door when that cannot start. --dry-run
    stops after the render report."""
    written, rc = _prepare(args)
    if rc != 0:
        return rc
    try:
        route = json.loads(written["route"].read_text(encoding="utf-8"))
        model, why_not, uncovered, engine_args = _managed_model(route, args.bind, n_ctx=args.n_ctx)
    except (OSError, ValueError, KeyError, AttributeError, TypeError) as error:
        model, why_not, uncovered, engine_args = None, f"unreadable route: {error}", [], []
    if model and _splice_core() is None:
        why_not = ("managed decode needs the splice-core binary: build it with `zig build` in "
                   "layer-splice/native/splice-core (zig 0.17.1) or set SPLICE_CORE_BIN")
        model = None
    report = {
        "route": str(args.out / service.ROUTE_NAME),
        "modes": written["modes"],
        "spec_candidates": written["spec_candidates"],
        "managed_decode": {"model": str(model) if model else None, "why_not": why_not,
                           "uncovered_engines": uncovered if model else []},
    }
    if args.dry_run:
        _emit(report)
        return 0
    _engine_hint(args.state)
    if model:
        print(f"splice: managed decode on {model}", file=sys.stderr)
        if uncovered:
            print(f"splice: managed decode covers {model.name} only; "
                  f"{', '.join(uncovered)} keep running at their own URLs "
                  "(the route file still fronts them via `splice serve`)", file=sys.stderr)
        return _up_model([str(model), "--port", str(args.port), *engine_args])
    print(f"splice: managed decode not started: {why_not}", file=sys.stderr)
    args.config = written["route"]
    return _splice_serve(args)


def _install(args: argparse.Namespace) -> int:
    """The same prepare, then the platform service files: systemd user
    units on Linux, launchd agents on macOS. --dry-run prints the plan.
    `splice install strata` instead patches and builds the Strata SDK for
    the managed-decode worker, and `splice install llamacpp` does the same
    for the pinned llama.cpp tree (docs/standing-service.md without the
    manual git apply + cmake steps)."""
    if getattr(args, "target", None) == "strata":
        src = getattr(args, "strata_src", None) or os.environ.get("STRATA")
        if not src:
            print("splice install strata: pass --strata-src or set STRATA to a clean "
                  "Strata checkout", file=sys.stderr)
            return 2
        plan, rc = strata_sdk.install(
            Path(src),
            cuda_arch_arg=getattr(args, "cuda_arch", None),
            jobs=args.jobs,
            no_build=args.no_build,
            dry_run=args.dry_run,
        )
        if plan is not None:
            _emit(plan)
        return rc
    if getattr(args, "target", None) == "llamacpp":
        src = getattr(args, "llamacpp_src", None) or os.environ.get("LLAMA_SRC")
        if not src:
            print("splice install llamacpp: pass --llamacpp-src or set LLAMA_SRC to a clean "
                  "llama.cpp checkout", file=sys.stderr)
            return 2
        llama_build = getattr(args, "llama_build", None) or os.environ.get("LLAMA_BUILD")
        plan, rc = llamacpp_sdk.install(
            Path(src),
            build=Path(llama_build) if llama_build else None,
            cuda_arch_arg=getattr(args, "cuda_arch", None),
            jobs=args.jobs,
            no_build=args.no_build,
            dry_run=args.dry_run,
        )
        if plan is not None:
            _emit(plan)
        return rc
    deploy = service.deploy_dir(args.deploy)
    if deploy is None:
        print(
            "splice install: deploy/ not found — pass --deploy pointing at the service-template directory",
            file=sys.stderr,
        )
        return 2
    written, rc = _prepare(args)
    if rc != 0:
        return rc
    result = service.install(deploy, dry_run=args.dry_run, route=written["route"])
    result["modes"] = written["modes"]
    result["spec_candidates"] = written["spec_candidates"]
    _emit(result)
    return 0 if not result["errors"] else 1


def _engines_recommend(args: argparse.Namespace) -> int:
    host = probe_host()
    try:
        snapshot = discovery.TopologyStore(getattr(args, "state", discovery.DEFAULT_STATE)).load()
        present = [e.family for e in snapshot.healthy_engines()]
        family = _dominant_family(snapshot)
    except (OSError, ValueError):
        present, family = [], getattr(args, "model_family", "")
    family = getattr(args, "model_family", "") or family or "*"
    model_path = getattr(args, "model_path", "") or None
    recs = recommend.recommendations(host, present, family, model_path)
    hw = recommend.classify_host(host)
    wf = recommend.detect_weight_format(model_path) if model_path else None
    modes = recommend.engine_mode_summary(present, system=host.os)
    _emit(
        {
            "hardware": {"class": hw.cls, "chip": hw.chip, "accel": hw.accel_note},
            "installed_engines": sorted(set(present)),
            "http_endpoints": modes["http_endpoints"],
            "managed_workers": modes["managed_workers"],
            "http_only_endpoints": modes["http_only_endpoints"],
            "mode_note": modes["mode_note"],
            "model_family": family,
            "weight_format": ({"fmt": wf.fmt, "note": wf.note, "source": wf.source}
                              if wf else None),
            "recommendations": [
                {
                    "engine": r.engine,
                    "title": r.title,
                    "reason": r.reason,
                    "evidence": r.evidence,
                    "expected_gain": r.gain,
                    "gain_scope": r.gain_scope,
                    "auto_installable": r.installable,
                    "install": r.install_command,
                }
                for r in recs
            ],
            "hint": recommend.hint_line(recs),
        }
    )
    if note := recommend.no_fit_note(host, family, model_path):
        print(f"splice: {note}", file=sys.stderr)
    if modes["mode_note"]:
        print(f"splice: {modes['mode_note']}", file=sys.stderr)
    line = recommend.hint_line(recs)
    if line:
        print(line, file=sys.stderr)
    if getattr(args, "auto_install", False) and recs:
        args.engine = _install_choice(recs).engine
        args.dry_run = False
        args.no_reprofile = False
        args.wait = 20.0
        args.out = service.DEFAULT_SERVICE_STATE
        return _engines_install(args)
    return 0


def _reprofile_engine(args: argparse.Namespace, port: int) -> int:
    """Re-run discovery+bench+render so Neural Reflex and the planner
    price the new engine. Never destroys a working setup: probes the
    port first and requires the answering server to be the installed
    family (vLLM and SGLang share :8000 — a cohabitant must not count
    as the new engine); sweeps the union of stored endpoints + the new
    port so prior engines and links stay listed; restores the stored
    snapshot and service files byte-for-byte when the re-render
    produces no runnable mode."""
    url = f"http://127.0.0.1:{port}"
    store = discovery.TopologyStore(args.state)
    try:
        stored = store.load()
    except (OSError, ValueError):
        stored = None
    probe = discovery.probe_endpoint(url, clock=time.perf_counter, now=lambda: datetime.now(UTC))
    if not probe.healthy or not probe.models:
        print(
            f"splice: {args.engine} answers no models on :{port} — topology and routes left untouched", file=sys.stderr
        )
        return 1
    if probe.family == args.engine:
        family = probe.family
    elif probe.family in ("openai", "unknown"):
        family = args.engine
    else:
        print(
            f"splice: :{port} serves {probe.family}, not {args.engine} — refusing to re-profile over a cohabitant",
            file=sys.stderr,
        )
        return 1
    urls = sorted({e.url for e in stored.engines} | {url}) if stored else [url]
    families = {e.url: e.family for e in stored.engines if e.family not in ("openai", "unknown")} if stored else {}
    families[url] = family
    peers = sorted({link.peer for link in stored.links}) if stored else []

    def read_prior(name):
        path = args.out / name
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}

    route = read_prior(service.ROUTE_NAME)
    plan = read_prior(service.PLAN_NAME)
    ns = argparse.Namespace(
        state=args.state,
        out=args.out,
        endpoints=",".join(f"{u}@{families[u]}" if u in families else u for u in urls),
        peers=",".join(peers) or None,
        peer_port=linkprobe.DEFAULT_PORT,
        target_s=0.5,
        lengths=[512, 2048, 8192],
        decode_tokens=64,
        no_bench=False,
        rediscover=False,
        modes=None,
        engines=None,
        model=None,
        reprofiling=True,
        specfabric_executor=route.get("specfabric_executor", False),
        no_spec_pairs=False,
        spec_local=False,
        spec_acceptance=service.AUTO_SPEC_ACCEPTANCE,
        spec_overhead=service.AUTO_SPEC_ROUND_OVERHEAD_S,
        spec_url=route.get("spec_url"),
    )
    # Stage identity deletions too: an empty render must never alter the live service.
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out) as staging:
        ns.out = Path(staging)
        written, rc = _prepare(ns, prior_route=route, prior_plan=plan)
        if written is None or rc != 0 or not written.get("modes"):
            print("splice: re-profile produced no runnable mode — prior topology and routes unchanged", file=sys.stderr)
            return 1
        (args.out / service.LEDGER_NAME).mkdir(exist_ok=True)
        identities = args.out / service.IDENTITIES_NAME
        identities.mkdir(exist_ok=True)
        for item in (ns.out / service.IDENTITIES_NAME).glob("*.json"):
            item.replace(identities / item.name)
        for name in (service.PLAN_NAME, service.ROUTE_NAME):
            (ns.out / name).replace(args.out / name)
    _emit({"reprofiled": [str(args.out / service.ROUTE_NAME)], "modes": written["modes"]})
    return 0


def _engines_install(args: argparse.Namespace) -> int:
    auto = args.auto_install or getattr(args, "auto", False)
    if args.engine:
        candidates = [args.engine]
    else:
        choices = recommend.recommendations(probe_host(), [])
        if not choices:
            print("splice engines install: no engine is recommended on this hardware — "
                  "pass a name (`splice engines recommend` lists candidates)", file=sys.stderr)
            return 1
        # --auto walks every auto-installable candidate in rank order until
        # one lands; the interactive path still takes just the top pick.
        installable = [r.engine for r in choices if r.installable]
        candidates = installable if auto and installable else [_install_choice(choices).engine]
    plan, rc = None, 1
    for engine in candidates:
        args.engine = engine
        try:
            plan, rc = recommend.run_install(
                engine,
                auto=auto,
                dry_run=args.dry_run,
            )
        except RuntimeError as error:
            print(f"splice engines install: {error}", file=sys.stderr)
            return 1
        if plan is None or rc == 0:
            break
        if engine != candidates[-1]:
            print(f"splice engines install: {engine} could not install (exit {rc}) — "
                  "trying the next recommendation", file=sys.stderr)
    _emit(plan or {"engine": args.engine, "installed": False})
    if plan is None or rc != 0 or args.dry_run:
        return rc
    port = plan.get("verify_port")
    if not port or args.no_reprofile:
        return rc
    if not recommend.wait_healthy(port, args.wait):
        launch = f"`{plan['launch']}`" if plan.get("launch") else "the printed upstream steps"
        print(
            f"splice: {args.engine} installed — start it with {launch} then `splice up` to bench and wire it",
            file=sys.stderr,
        )
        return 0
    print(f"splice: {args.engine} is serving on :{port} — re-profiling", file=sys.stderr)
    return _reprofile_engine(args, port)


def _lengths(text: str) -> list[int]:
    return [int(part) for part in text.split(",")]


def _port(text: str, low: int = 1) -> int:
    """A listen port, checked before discovery or a door starts: the door is
    exec'd after the URL is printed, so it cannot be the one to refuse."""
    try:
        port = int(text)
    except ValueError:
        port = -1
    if not low <= port <= 65535:
        raise argparse.ArgumentTypeError(f"{text!r} is not a port: use {low} to 65535")
    return port


def _port_or_any(text: str) -> int:
    """0 asks the OS for a free port; the Router executor prints the one it got."""
    return _port(text, 0)


def _mesh_init(args: argparse.Namespace) -> int:
    """Generate a validated M5 Max <-> M2 Max (TB4 + 10GbE) + RX 9070 eGPU Fleet Mesh config."""
    try:
        cfg = fleet_mesh.m5_m2_rx9070_topology(
            m5_host=args.m5_host,
            m5_port=args.m5_port,
            m2_tb4_host=args.m2_tb4_host,
            m2_10gbe_host=args.m2_10gbe_host,
            m2_unified_port=args.m2_unified_port,
            m2_rx9070_port=args.m2_rx9070_port,
            m2_rx9070_draft_port=None if args.no_drafter else args.m2_rx9070_draft_port,
            primary_model=args.primary_model,
            primary_aliases=tuple(args.alias) if args.alias else ("splice/assistant",),
            oversized_models=tuple(args.oversized_model),
            rx9070_models=tuple(args.rx9070_model),
            drafter_model=None if args.no_drafter else args.drafter_model,
            vocab_fingerprint=args.vocab_fingerprint or None,
        )
    except ValueError as error:
        print(f"splice mesh init: {error}", file=sys.stderr)
        return 2
    if args.out:
        cfg.save(args.out)
    _emit(cfg.as_dict())
    return 0


def _mesh_status(args: argparse.Namespace) -> int:
    """Show node links, endpoint circuits, OECP L0 discovery, and drafter-offload readiness."""
    try:
        router = fleet_mesh.FleetMeshRouter.from_file(args.config)
    except (OSError, ValueError) as error:
        print(f"splice mesh status: {error}", file=sys.stderr)
        return 1
    if not args.no_probe:
        router.health.probe_all(force=True)
    status = router.status()
    _emit(status)
    ok, _ = router.ready()
    return 0 if ok else 1


def _mesh_plan(args: argparse.Namespace) -> int:
    """Dry-run route selection and speculative drafter offloading for a Fleet Mesh config."""
    try:
        router = fleet_mesh.FleetMeshRouter.from_file(args.config)
    except (OSError, ValueError) as error:
        print(f"splice mesh plan: {error}", file=sys.stderr)
        return 1
    if not args.no_probe:
        router.health.probe_all(force=True)
    try:
        route_plan = router.plan_route(
            {"model": args.model},
            prefix_hash=args.prefix_hash or "",
            prompt_tokens=args.prompt_tokens,
            priority=fleet_mesh.parse_priority(body={"priority": args.priority}),
        )
    except fleet_mesh.MeshError as error:
        print(f"splice mesh plan: {error}", file=sys.stderr)
        return 1
    try:
        drafter = router.plan_drafter_offload(
            prompt_tokens=args.prompt_tokens,
            output_tokens=args.output_tokens,
            allow_unverified_vocab=args.allow_unverified_vocab,
        ).as_dict()
    except fleet_mesh.MeshError:
        drafter = None
    _emit({"route": route_plan.as_dict(), "drafter": drafter})
    return 0


def _mesh_serve(args: argparse.Namespace) -> int:
    """Start the NeuralSplice Fleet Mesh OpenAI + OECP L0 front door."""
    try:
        router = fleet_mesh.FleetMeshRouter.from_file(args.config)
    except (OSError, ValueError) as error:
        print(f"splice mesh serve: {error}", file=sys.stderr)
        return 1
    if args.probe_on_start:
        router.health.probe_all(force=True)
    with fleet_mesh.make_mesh_server(router, args.bind, args.port) as server:
        port = server.server_address[1]
        print(
            f"OpenAI base URL: http://{args.bind}:{port}/v1\n"
            f"Models: {', '.join(router.models_list())}\n"
            "Fleet Mesh routing (mode=fleet-mesh, spec_decode_active=false): "
            "multi-path TB4/10GbE health, prefix affinity, concurrent spillover and "
            "graceful peer fallback.",
            file=sys.stderr,
        )
        server.serve_forever()
    return 0


def _bisect(args: argparse.Namespace) -> int:
    """Run xkv/bisect.py through admit.py. Composer does not import xkv."""
    from hccomposer.router import RouteError, _xkv_admit_cli

    try:
        cli = _xkv_admit_cli()
    except RouteError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    try:
        body: dict[str, Any] = {
            "left": json.loads(args.left.read_text(encoding="utf-8")),
            "right": json.loads(args.right.read_text(encoding="utf-8")),
        }
        if args.proof is not None:
            body["proof"] = json.loads(args.proof.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"splice bisect: {exc}", file=sys.stderr)
        return 2
    proc = subprocess.run(
        [sys.executable, str(cli), "bisect"],
        input=json.dumps(body),
        capture_output=True,
        text=True,
    )
    if proc.stdout:
        sys.stdout.write(proc.stdout if proc.stdout.endswith("\n") else proc.stdout + "\n")
    if proc.returncode not in (0, 1):
        sys.stderr.write(proc.stderr)
        return proc.returncode or 2
    return proc.returncode


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="splice",
        description="NeuralSplice: discover, plan and parity-gate split inference across heterogeneous silicon.",
    )
    commands = parser.add_subparsers(required=True)

    command = commands.add_parser(
        "tune",
        help="re-measure this machine (GPU and NPU inventory, RAM, storage, power mode) and hand the profile "
        "to the running doors",
    )
    command.add_argument("--host-profile", default="", help="profile to refresh (default: this box's persisted one)")
    command.add_argument(
        "--model",
        default="",
        help="also measure every serving arm for this model and record the fastest lossless one for the Conductor",
    )
    _draft_options(command)
    command.set_defaults(run=_tune)

    command = commands.add_parser("profile-host", help="measure this machine's RAM, storage and power mode")
    command.add_argument("--profile-out", type=Path, required=True, help="where to write the host profile")
    command.add_argument("--scratch-dir", type=Path, default=None,
                         help="where the storage probe writes its scratch file (default: home; it lands on the "
                              "disk the profile is read from)")
    command.set_defaults(run=_profile_host)
    command = commands.add_parser(
        "devices", help="list every device the engine can use here: free memory, bus link, eGPU or not"
    )
    command.add_argument("--llama-bench", help="the llama-bench to ask (default: PATH, then the usual build folders)")
    command.set_defaults(run=_devices)

    command = commands.add_parser(
        "coreai-plan", help="discover local Tier-2 Gemma and plan ANE/GPU placement without launching a model",
        description="Plan a co-resident Tier-2 decoder alongside GPU workloads. GPU placement is advisory; "
                    "supply the additional GPU working set to check memory fit.",
    )
    command.add_argument("--pack", type=Path, help="local .litertlm file or directory (default: local HF cache)")
    command.add_argument("--model", default="auto", help="auto, the exact Core AI repo id, or a primary GPU model id")
    command.add_argument("--vision", action="store_true", help="require the GPU image encoder")
    command.add_argument("--prompt-tokens", type=int, default=0, help="input tokens including image tokens")
    command.add_argument("--output-tokens", type=int, default=256)
    command.add_argument("--gpu-reserve-bytes", type=int, default=0,
                         help="additional bytes to protect for vision or a primary GPU model, excluding resident loads")
    command.set_defaults(run=_coreai_plan)

    command = commands.add_parser(
        "auto-plan", help="measure a model on every device here and plan which reads the prompt and which writes"
    )
    command.add_argument("model", type=Path, help="GGUF file")
    command.add_argument("--context", type=int, default=8192, help="tokens of context every device must have room for")
    command.add_argument("--output", type=int, default=256, help="tokens to write per request")
    command.add_argument("--bus-bps", type=_bus_rate, action="append", default=[], metavar="DEVICE=BYTES_PER_SECOND",
                         help="measured copy rate of a device's bus, for one the OS does not report (Thunderbolt)")
    command.add_argument("--handoff-s", type=_seconds, default=autosplit.HANDOFF_S,
                         help="fixed cost of one handoff between two servers, if measured (default: %(default)s)")
    command.add_argument("--plan-out", type=Path, help="write the plan file for `splice plan` and `splice route` here")
    command.add_argument("--llama-bench", help="the llama-bench to use (default: PATH, then the usual build folders)")
    command.set_defaults(run=_auto_plan)

    command = commands.add_parser("probe-host", help="list this host's GPUs and NPUs as JSON")
    command.set_defaults(run=_probe_host)

    command = commands.add_parser("probe-serve", help="answer link probes from peers")
    command.add_argument("--bind", default="127.0.0.1")
    command.add_argument("--allow", action="append", default=[], metavar="PEER_IP")
    command.add_argument("--port", type=_port_or_any, default=linkprobe.DEFAULT_PORT)
    command.add_argument("--lifetime-s", type=float, default=600.0)
    command.set_defaults(run=_serve)

    command = commands.add_parser("probe-link", help="measure RTT and goodput to a peer running `probe-serve`")
    command.add_argument("host")
    command.add_argument("--port", type=_port_or_any, default=linkprobe.DEFAULT_PORT)
    command.add_argument("--label")
    command.add_argument("--target-s", type=float, default=0.5)
    command.set_defaults(run=_probe_link)

    command = commands.add_parser("bench", help="fit an engine's prefill and decode cost model")
    command.add_argument("url")
    command.add_argument("model")
    command.add_argument("--name", required=True)
    command.add_argument("--lengths", type=_lengths, default=[512, 2048, 8192, 16384])
    command.add_argument("--decode-tokens", type=int, default=64)
    command.add_argument(
        "--kv-file",
        help="also time KV export and import through llama.cpp slot save and restore of this file; the server "
        "needs --slot-save-path and must serve only this bench, because the checks compare sizes, not prompts",
    )
    command.add_argument("--kv-tokens", type=int, default=4096, help="prompt length whose KV state --kv-file moves")
    command.add_argument(
        "--baseline",
        metavar="URL|auto",
        help="also bench this engine as the baseline and report per-length speedups against it; "
        "'auto' probes the watched ports and picks the first other healthy engine",
    )
    command.set_defaults(run=_bench)

    command = commands.add_parser(
        "mtp-bench",
        help="measure multi-row batched verify and the built-in MTP head of a PTQ1_0 pack",
    )
    command.add_argument("url")
    command.add_argument("--model", default=BONSAI_PTQ1)
    command.add_argument("--widths", type=_width_list, default=DEFAULT_WIDTHS)
    command.add_argument("--row-length", type=int, default=8)
    command.add_argument("--seed", type=int, default=242, help="row seed; 242 is Workbook #242")
    command.set_defaults(run=_mtp_bench)

    command = commands.add_parser("plan", help="crossover segments and the chosen mode from a plan file")
    command.add_argument("config", type=Path)
    command.add_argument("--ledger", type=Path)
    command.add_argument("--assume-active", action="store_true", help="ignore the parity ledger")
    command.add_argument("--prompt", type=int)
    command.add_argument("--output", type=int, default=256)
    command.add_argument("--min-prompt", type=int, default=16)
    command.add_argument("--max-prompt", type=int, default=131072)
    command.add_argument("--objective", choices=("total", "ttft"), default="total")
    command.set_defaults(run=_plan)

    command = commands.add_parser(
        "bisect",
        help="name the first diverging bitexact.trace.v1 stage; optional Certunda proof annotates borderline layers",
    )
    command.add_argument("left", type=Path, help="causal residual trace JSON")
    command.add_argument("right", type=Path, help="causal residual trace JSON")
    command.add_argument(
        "--proof",
        type=Path,
        help="offload proof; Certunda metadata must certify every borderline layer",
    )
    command.set_defaults(run=_bisect)

    command = commands.add_parser("parity", help="gate a split mode against its single-engine reference")
    command.add_argument("--reference", required=True)
    command.add_argument("--reference-model", required=True)
    command.add_argument("--candidate", required=True)
    command.add_argument("--candidate-model", required=True)
    command.add_argument("--mode", required=True)
    command.add_argument("--identity", type=Path, required=True)
    command.add_argument("--ledger", type=Path, required=True)
    command.add_argument("--max-new-tokens", type=int, default=64)
    command.add_argument("--repeats", type=int, default=2)
    command.add_argument("--max-logprob-delta", type=float)
    command.add_argument(
        "--tie-margin",
        type=float,
        default=0.1,
        help="backend argmax tie bound: a divergence where both engines share the same top-2 and "
        "each margin stays under this value is calibrated, not failed (0 = strict token-exact, "
        "opt in to a wider nats bound deliberately)",
    )
    command.set_defaults(run=_parity)

    command = commands.add_parser("route", help="serve OpenAI completions and run each request in its planned mode")
    command.add_argument("config", type=Path, help="route file: the plan, the parity ledger and each engine's server")
    command.add_argument("--bind", default="127.0.0.1")
    command.add_argument("--port", type=_port_or_any, default=18090)
    command.add_argument(
        "--conversation-cache-mib", type=float, default=None, metavar="MIB",
        help="host-RAM MiB for parking evicted conversation roots (0/off by "
        "default; the route file's conversation_cache_mib sets it too)",
    )
    command.set_defaults(run=_route)

    commands.add_parser("verify-pr", help="run the contributor checks from a NeuralSplice checkout")
    serve = commands.add_parser("serve", help="start the native OpenAI endpoint from a saved route")
    serve.add_argument("config", type=Path, help="route file: the plan, the parity ledger and each engine's server")
    serve.add_argument("--bind", default="127.0.0.1")
    serve.add_argument("--port", type=_port_or_any, default=18092)
    serve.add_argument(
        "--spec-url",
        help=argparse.SUPPRESS,
    )
    serve.add_argument(
        "--conversation-cache-mib", type=float, default=None, metavar="MIB",
        help="host-RAM MiB for parking evicted conversation roots (0/off by "
        "default; the route file's conversation_cache_mib sets it too)",
    )
    serve.set_defaults(run=_splice_serve)
    # Older installed service units still invoke `splice splice serve`.
    legacy = commands.add_parser("splice", help="compatibility alias for older service units")
    legacy.add_subparsers(required=True).add_parser("serve", parents=[serve], add_help=False)

    command = commands.add_parser(
        "discover", help="auto-probe engines, accelerators and links into a topology snapshot"
    )
    command.add_argument(
        "--endpoints",
        help="comma-separated engine base URLs, each optionally url@family to override "
        "detection; default probes every watched port on loopback",
    )
    command.add_argument("--peers", help="comma-separated hosts running `splice probe-serve` to link-probe")
    command.add_argument("--peer-port", type=_port, default=linkprobe.DEFAULT_PORT)
    command.add_argument("--target-s", type=float, default=0.5, help="goodput measurement seconds per direction")
    command.add_argument("--bench", action="store_true", help="also fit a measured cost curve per healthy engine")
    command.add_argument("--lengths", type=_lengths, default=[512, 2048, 8192])
    command.add_argument("--decode-tokens", type=int, default=64)
    command.add_argument(
        "--state",
        type=Path,
        default=discovery.DEFAULT_STATE,
        help="write the snapshot here for `splice status` and the front door",
    )
    command.set_defaults(run=_discover)

    command = commands.add_parser("status", help="show the stored topology snapshot, optionally re-probing health")
    command.add_argument("--state", type=Path, default=discovery.DEFAULT_STATE)
    command.add_argument("--refresh", action="store_true", help="re-probe every engine's health first")
    command.add_argument("--allow-empty", action="store_true", help="exit 0 even when no engine is healthy")
    command.set_defaults(run=_status)

    command = commands.add_parser(
        "render", help="turn the stored topology snapshot into the route.json/plan.json `splice serve` runs on"
    )
    command.add_argument("--state", type=Path, default=discovery.DEFAULT_STATE)
    command.add_argument(
        "--out", type=Path, default=service.DEFAULT_SERVICE_STATE, help="service state dir the unit ExecStarts on"
    )
    command.add_argument("--modes", type=Path, help="hand-authored extra modes JSON (xkv/specfabric stay parity-gated)")
    command.add_argument(
        "--engines", type=Path, help="hand-authored extra route engines JSON (slot_dir/relay endpoints)"
    )
    command.add_argument("--model", type=Path, help="ModelShape JSON for plan modes that need it (xkv)")
    command.add_argument(
        "--specfabric-executor", action="store_true", help="declare a spec-fabric front door runs specfabric modes"
    )
    command.add_argument(
        "--no-spec-pairs",
        action="store_true",
        help="do not auto-emit specfabric modes for vocab-matched draft/target pairs",
    )
    command.add_argument(
        "--spec-local",
        action="store_true",
        help="also emit same-host specfabric pairs on a loopback link "
        "(engines sharing one accelerator contend — opt in deliberately)",
    )
    command.add_argument(
        "--spec-acceptance",
        type=float,
        default=service.AUTO_SPEC_ACCEPTANCE,
        help=f"assumed draft acceptance for auto-emitted specfabric modes (default {service.AUTO_SPEC_ACCEPTANCE})",
    )
    command.add_argument(
        "--spec-overhead",
        type=float,
        default=service.AUTO_SPEC_ROUND_OVERHEAD_S,
        help="per-round door+rollback seconds priced into auto-emitted "
        "specfabric modes (measured ~0.2 on in-process hybrid verify)",
    )
    command.add_argument(
        "--spec-url",
        help="spec-fabric executor service, baked into route.json so a service-managed door wires it on ExecStart",
    )
    command.set_defaults(run=_render)

    command = commands.add_parser(
        "init",
        help="first run: detect this hardware and its engines, pick the engine pair, finish the install",
    )
    command.add_argument(
        "--model", default="", help="model id, file or directory: picks the pair that can serve it (default: any)"
    )
    command.add_argument(
        "--partner", default="", help="pair llama.cpp with this engine instead of the first listed for this hardware"
    )
    command.add_argument(
        "--install", action="store_true", help="run the automated installers for missing engines (asks first)"
    )
    command.add_argument("--yes", action="store_true", help="with --install: do not ask before an automated installer")
    command.add_argument("--json", action="store_true", help="print the plan as JSON instead of text")
    _draft_options(command)
    command.set_defaults(run=_init)

    command = commands.add_parser("doctor", help="probe a running front door's /v1/splice/ready; exit 1 when not ready")
    command.add_argument("--url", default="http://127.0.0.1:18092")
    command.add_argument(
        "--state", type=Path, default=discovery.DEFAULT_STATE, help="topology snapshot the missing-engine hint reads"
    )
    command.set_defaults(run=_doctor)

    def _prepare_args(command: argparse.ArgumentParser) -> None:
        command.add_argument(
            "--state",
            type=Path,
            default=discovery.DEFAULT_STATE,
            help="topology snapshot; stored costs carry onto live engines",
        )
        command.add_argument(
            "--out",
            type=Path,
            default=service.DEFAULT_SERVICE_STATE,
            help="service state dir the rendered route.json/plan.json land in",
        )
        command.add_argument(
            "--endpoints",
            help="comma-separated engine base URLs, each optionally url@family; "
            "default probes every watched port on loopback",
        )
        command.add_argument("--peers", help="comma-separated hosts running `splice probe-serve` to link-probe")
        command.add_argument("--peer-port", type=_port, default=linkprobe.DEFAULT_PORT)
        command.add_argument("--target-s", type=float, default=0.5)
        command.add_argument("--lengths", type=_lengths, default=[512, 2048, 8192])
        command.add_argument("--decode-tokens", type=int, default=64)
        command.add_argument(
            "--no-bench", action="store_true", help="never measure: healthy engines without a carried cost get no mode"
        )
        command.add_argument(
            "--rediscover", action="store_true", help="re-bench every healthy engine instead of carrying stored costs"
        )
        command.add_argument(
            "--modes", type=Path, help="hand-authored extra modes JSON (xkv/specfabric stay parity-gated)"
        )
        command.add_argument(
            "--engines", type=Path, help="hand-authored extra route engines JSON (slot_dir/relay endpoints)"
        )
        command.add_argument("--model", type=Path, help="ModelShape JSON for plan modes that need it")
        command.add_argument(
            "--specfabric-executor", action="store_true", help="declare a spec-fabric front door runs specfabric modes"
        )
        command.add_argument(
            "--no-spec-pairs",
            action="store_true",
            help="do not auto-emit specfabric modes for vocab-matched draft/target pairs",
        )
        command.add_argument(
            "--spec-local",
            action="store_true",
            help="also emit same-host specfabric pairs on a loopback link "
            "(engines sharing one accelerator contend — opt in deliberately)",
        )
        command.add_argument(
            "--spec-acceptance",
            type=float,
            default=service.AUTO_SPEC_ACCEPTANCE,
            help=f"assumed draft acceptance for auto-emitted specfabric modes (default {service.AUTO_SPEC_ACCEPTANCE})",
        )
        command.add_argument(
            "--spec-overhead",
            type=float,
            default=service.AUTO_SPEC_ROUND_OVERHEAD_S,
            help="per-round door+rollback seconds priced into auto-emitted "
            "specfabric modes (measured ~0.2 on in-process hybrid verify)",
        )
        command.add_argument(
            "--spec-url",
            help="spec-fabric executor service, baked into route.json so a service-managed door wires it on ExecStart",
        )
        command.add_argument(
            "--dry-run",
            action="store_true",
            help="discover and render, then print the plan without changing anything else",
        )

    command = commands.add_parser(
        "up",
        help="discover running engines or serve a local model with `splice up MODEL`",
        epilog="To control decoding, use splice up MODEL [--meta-weights FILE] [--tier2-shm PATH].",
    )
    command.add_argument("--bind", default="127.0.0.1")
    command.add_argument("--port", type=_port, default=18092)
    command.add_argument("--gguf-backend", choices=("auto", "llamacpp", "sandrune"), default="auto")
    command.add_argument("--n-ctx", type=_context, help="context size when launching a native worker")
    _prepare_args(command)
    command.set_defaults(run=_up, lengths=[32, 64, 128], decode_tokens=8)

    command = commands.add_parser(
        "install",
        help="the same prepare, then the platform service: systemd user units on Linux, launchd on macOS",
    )
    command.add_argument(
        "target",
        nargs="?",
        choices=("strata", "llamacpp"),
        help="strata: detect+apply the Strata SDK patches and rebuild the managed-decode worker; "
        "llamacpp: apply llama-ls-partial.patch to the pinned llama.cpp and build "
        "llama-common/llama-server/ls-worker-llamacpp/ls-tokenizer "
        "(no manual git apply / cmake steps)",
    )
    command.add_argument(
        "--strata-src", type=Path, help="Strata checkout root (default: $STRATA); "
        "verified against " + strata_sdk.STRATA_PINNED[:12],
    )
    command.add_argument(
        "--llamacpp-src", "--llama-src", dest="llamacpp_src", type=Path,
        help="llama.cpp checkout root (default: $LLAMA_SRC); verified against "
        + llamacpp_sdk.LLAMACPP_PINNED[:12],
    )
    command.add_argument(
        "--llama-build", type=Path,
        help="llama.cpp build dir (default: <llamacpp-src>/build-ls, i.e. $LLAMA_BUILD)",
    )
    command.add_argument(
        "--cuda-arch",
        help="CUDA compute capability for the GPU build, e.g. 86 or 120 "
        "(strata: Q4LITE_CUDA_ARCH; llamacpp: CMAKE_CUDA_ARCHITECTURES; "
        "default: GPU-detected, off without nvcc; 'off' forces a CPU build)",
    )
    command.add_argument("--jobs", type=int, default=8, help="parallel build jobs (default: 8)")
    command.add_argument(
        "--no-build", action="store_true", help="apply the patches only; skip the cmake/make/zig builds",
    )
    command.add_argument(
        "--deploy", type=Path, help="the service-template dir; default is the packaged hccomposer/deploy"
    )
    _prepare_args(command)
    command.set_defaults(run=_install)

    command = commands.add_parser(
        "slot-relay", help="serve a llama-server's slot directory to a router on another host"
    )
    command.add_argument("slot_dir", type=Path, help="the server's --slot-save-path")
    command.add_argument("--bind", default="127.0.0.1")
    command.add_argument(
        "--allow",
        action="append",
        default=[],
        metavar="ADDRESS",
        help="a peer address the relay serves besides loopback, such as the router's host; repeat for more",
    )
    command.add_argument("--port", type=_port_or_any, default=18091)
    command.set_defaults(run=_slot_relay)

    engines = commands.add_parser("engines", help="hardware-aware engine recommendations and opt-in installs")
    engine_cmds = engines.add_subparsers(required=False)
    engines.set_defaults(run=_engines_recommend, state=discovery.DEFAULT_STATE, model_family="", auto_install=False)

    command = engine_cmds.add_parser(
        "tune",
        help="tune policy configs a server serves as model aliases; keep the fastest lossless one",
    )
    command.add_argument("url", help="base URL of the engine serving every alias")
    command.add_argument(
        "--reference", required=True, help="model alias of the engine's own default: what candidates are judged against"
    )
    command.add_argument(
        "--candidate", action="append", required=True, help="model alias of one policy config to try (repeatable)"
    )
    command.add_argument("--out", type=Path, required=True, help="where to write the policy profile")
    command.add_argument("--objective", choices=("total", "ttft"), default="total")
    command.add_argument("--host", default="", help="name this profile is for (default: this hostname)")
    command.add_argument(
        "--repeats",
        type=int,
        default=2,
        help="runs per side in the parity gate; 2 is what detects an unstable reference",
    )
    command.add_argument(
        "--tie-margin",
        type=float,
        default=0.0,
        help="backend argmax tie bound (0 = strict token-exact; widen deliberately)",
    )
    command.set_defaults(run=_engines_tune)
    command = engine_cmds.add_parser(
        "recommend",
        help="rank engines this hardware is missing against the verified per-family matrix",
    )
    command.add_argument(
        "--model-family", default="", help="rank for this model family (default: what the healthy engines serve)"
    )
    command.add_argument(
        "--model-path",
        default="",
        help="inspect this model file/dir's weight format (PTQ1_0, GGUF, safetensors, ...) "
        "and lead with the engines that natively load it",
    )
    command.add_argument(
        "--state", type=Path, default=discovery.DEFAULT_STATE, help="topology snapshot naming the installed engines"
    )
    command.add_argument("--auto-install", action="store_true", help="install the top recommendation without asking")
    command.set_defaults(run=_engines_recommend)

    command = engine_cmds.add_parser("install", help="install one engine — explicit opt-in, never silent")
    command.add_argument(
        "engine",
        nargs="?",
        choices=sorted(recommend.ENGINE_CATALOG),
        help="default: recommended installer for this hardware",
    )
    command.add_argument(
        "--auto",
        action="store_true",
        help="hands-off: no engine name needed — install the top auto-installable recommendation "
        "without prompting, falling through to the next candidate when one cannot install",
    )
    command.add_argument("--auto-install", action="store_true", help="run the install without the confirm prompt")
    command.add_argument("--dry-run", action="store_true", help="print the install plan, change nothing")
    command.add_argument("--no-reprofile", action="store_true", help="skip discovery+bench+render after the install")
    command.add_argument(
        "--wait", type=float, default=20.0, help="seconds to wait for the new engine to answer before re-profiling"
    )
    command.add_argument("--state", type=Path, default=discovery.DEFAULT_STATE)
    command.add_argument("--out", type=Path, default=service.DEFAULT_SERVICE_STATE)
    command.set_defaults(run=_engines_install)

    mesh = commands.add_parser(
        "mesh",
        help="multi-node Fleet Mesh (M5 Max <-> M2 Max TB4/10GbE + RX 9070 eGPU) config, planning and serving",
    )
    mesh_cmds = mesh.add_subparsers(required=True)

    m_init = mesh_cmds.add_parser(
        "init",
        help="emit a validated M5 Max <-> M2 Max (TB4 + 10GbE) + RX 9070 eGPU Fleet Mesh topology JSON",
    )
    m_init.add_argument("--m5-host", default="127.0.0.1")
    m_init.add_argument("--m5-port", type=_port, default=18082)
    m_init.add_argument("--m2-tb4-host", default="m2-tb4.example", help="M2 Max direct Thunderbolt 4 IP/host")
    m_init.add_argument(
        "--m2-10gbe-host", default="m2-lan.example", help="M2 Max 10GbE LAN fallback IP/host (empty to disable)"
    )
    m_init.add_argument("--m2-unified-port", type=_port, default=18082)
    m_init.add_argument("--m2-rx9070-port", type=_port, default=18084)
    m_init.add_argument("--m2-rx9070-draft-port", type=_port, default=18085)
    m_init.add_argument("--primary-model", default="Qwen4-35B-A3B-4bit")
    m_init.add_argument(
        "--alias", action="append", default=[], help="OpenAI model alias (repeatable; default splice/assistant)"
    )
    m_init.add_argument(
        "--oversized-model", action="append", default=[], help="peer-only oversized model served on M2 Max unified RAM"
    )
    m_init.add_argument(
        "--rx9070-model", action="append", default=[], help="model served for concurrent chat/spillover on RX 9070 eGPU"
    )
    m_init.add_argument(
        "--drafter-model", default="Qwen4-1.7B-Q4_K_M", help="speculative drafter model on RX 9070 eGPU"
    )
    m_init.add_argument("--no-drafter", action="store_true", help="omit the RX 9070 drafter endpoint")
    m_init.add_argument(
        "--vocab-fingerprint", default="", help="OECP-1.0 SHA-256 vocab fingerprint shared by target & drafter"
    )
    m_init.add_argument("--out", type=Path, help="write the generated mesh config JSON to this path")
    m_init.set_defaults(run=_mesh_init)

    m_status = mesh_cmds.add_parser(
        "status", help="probe and inspect Fleet Mesh link/endpoint health and OECP L0 state"
    )
    m_status.add_argument("config", type=Path, help="Fleet Mesh topology JSON (or route.json with a fleet_mesh block)")
    m_status.add_argument("--no-probe", action="store_true", help="skip live HTTP probes and print configured state")
    m_status.set_defaults(run=_mesh_status)

    m_plan = mesh_cmds.add_parser("plan", help="dry-run route and speculative drafter-offload planning")
    m_plan.add_argument("config", type=Path, help="Fleet Mesh topology JSON")
    m_plan.add_argument("--model", default="splice", help="requested model ID or alias")
    m_plan.add_argument("--prompt-tokens", type=int, default=2048)
    m_plan.add_argument("--output-tokens", type=int, default=128)
    m_plan.add_argument("--priority", default="p1", help="p0/interactive, p1/normal, p2/low, p3/background")
    m_plan.add_argument("--prefix-hash", default="", help="optional 16-char prefix affinity hash")
    m_plan.add_argument("--no-probe", action="store_true", help="skip live HTTP probes before planning")
    m_plan.add_argument(
        "--allow-unverified-vocab", action="store_true", help="allow drafter plan without OECP vocab_fingerprint"
    )
    m_plan.set_defaults(run=_mesh_plan)

    m_serve = mesh_cmds.add_parser("serve", help="run the Fleet Mesh OpenAI + OECP L0 front door")
    m_serve.add_argument("config", type=Path, help="Fleet Mesh topology JSON (or route.json with a fleet_mesh block)")
    m_serve.add_argument("--bind", default="127.0.0.1")
    m_serve.add_argument("--port", type=_port_or_any, default=18092)
    m_serve.add_argument("--probe-on-start", action="store_true", help="probe all endpoints and links before serving")
    m_serve.set_defaults(run=_mesh_serve)
    return parser


def _splice_version() -> str:
    try:
        from importlib.metadata import version
        return version("neuralsplice")
    except Exception:
        text = Path(__file__).resolve().parents[2].joinpath("pyproject.toml").read_text(encoding="utf-8")
        match = re.search(r'^version = "([^"]+)"', text, re.M)
        return match.group(1) if match else "unknown"


def main(argv: Sequence[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--version"]:
        print(f"splice {_splice_version()}")
        return 0
    if argv and argv[0] == "up":
        # Whatever bare `up` cannot place is a model: `up MODEL --flag` and `up --flag MODEL` both serve it.
        rest = _parser().parse_known_args(argv)[1]
        if any(not arg.startswith("-") for arg in rest):
            return _up_model(argv[1:])
    if argv and argv[0] == "verify-pr":
        tool = Path(__file__).resolve().parents[3] / "tools" / "splice_verify_pr.py"
        if tool.is_file():
            return subprocess.call([sys.executable, "-I", str(tool), *argv[1:]])
        print("splice verify-pr requires a NeuralSplice checkout", file=sys.stderr)
        return 2
    args = _parser().parse_args(argv)
    try:
        return args.run(args)
    except FileNotFoundError as error:
        # A missing input file is the user's to fix: one line, no traceback.
        print(f"splice: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
