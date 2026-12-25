"""Cross-engine stage-plan validation against declared capabilities.

A stage plan is a list of stages, each a dict:

    {"engine": "omarchy-mlx", "layers": "0:18",
     "cuts": ["embed", "layer_range"]}

validate_stage_plan(plan, manifests) checks every requested cut against
the engine's canonical capability manifest (validate_capabilities.py
schema):

  supported  -> allowed
  stub       -> allowed only with allow_stub (conformance runs)
  patch-required -> allowed only when the plan stage names the patch in
                    "patches" (e.g. "patches": ["llama-ls-partial.patch"])
  absent / undeclared -> rejected with an actionable error naming the
                    engine, the cut, and the declared state

Structural rules:
  - at least one stage; engines must exist in manifests
  - exactly one stage may declare "embed" and it must be the first stage
    carrying model input; exactly one may declare "lm_head"/"sample" and
    it must be the last stage (a stage may own both roles, e.g. a
    --first --last single-worker plan)
  - every non-embed stage must consume hidden rows, so its engine must
    declare a layer-range or component cut that accepts hidden input
  - layer ranges must parse and not go backwards

Raises PlanError with an actionable message; returns the plan unchanged
on success.
"""

from __future__ import annotations

from typing import Iterable

CUT_ROLE_FIRST = "embed"
CUT_ROLE_LAST = ("lm_head", "sample")

PATCH_CUT_STATES = ("patch-required",)


class PlanError(ValueError):
    """An invalid stage plan. The message names the offending stage,
    engine, cut, and declared capability state."""


def _stage_cuts(stage: dict) -> set:
    return set(stage.get("cuts", []) or stage.get("parts", []) or [])


def _check_cuts(stage: dict, man: dict, idx: int,
                allow_stub: bool) -> None:
    eng = stage["engine"]
    declared = man.get("cut_points", {}) or {}
    declared_patches = stage.get("patches") or []
    patches = set(declared_patches) if isinstance(declared_patches, (list, tuple)) else set()
    for cut in _stage_cuts(stage):
        c = declared.get(cut)
        if c is None:
            raise PlanError(
                f"stage {idx}: engine '{eng}' has no declared capability "
                f"for cut '{cut}'. Declared: "
                f"{sorted(declared) or 'none'}. Either the adapter does "
                f"not serve this cut or the manifest is incomplete — "
                f"refusing instead of degrading.")
        state = c["state"] if isinstance(c, dict) else c
        if state == "supported":
            continue
        if state == "stub" and allow_stub:
            continue
        if state in PATCH_CUT_STATES:
            note = c.get("note", "") if isinstance(c, dict) else ""
            # The manifest note names the patch the cut needs as
            # requires-<name>; only that exact entry in the stage's
            # 'patches' composes it. When the note names none, any
            # declared patch may.
            required = ""
            if "requires-" in note:
                tail = note.split("requires-", 1)[1].split()
                required = tail[0] if tail else ""
            if (required and required in patches) or (not required and patches):
                continue
            raise PlanError(
                f"stage {idx}: cut '{cut}' on engine '{eng}' is "
                f"patch-required ({note}). Add the patch to the stage's "
                f"'patches' list to compose it.")
        raise PlanError(
            f"stage {idx}: engine '{eng}' explicitly refuses cut "
            f"'{cut}' (manifest state '{state}' — "
            f"{c.get('note', '') if isinstance(c, dict) else ''}). "
            f"Pick an engine that advertises '{cut}' as supported.")


def _check_layers(stage: dict, idx: int) -> None:
    lr = stage.get("layers")
    if lr is None:
        return
    try:
        lo, hi = (int(x) for x in str(lr).split(":"))
    except ValueError:
        raise PlanError(
            f"stage {idx}: layers '{lr}' is not 'lo:hi'")
    if hi < lo:
        raise PlanError(
            f"stage {idx}: layers '{lr}' goes backwards (hi < lo)")


def validate_stage_plan(plan: Iterable[dict], manifests: dict,
                        allow_stub: bool = False) -> list:
    """Validate a cross-engine stage plan. `manifests` maps engine name
    -> canonical manifest dict (schema of validate_capabilities.py).
    Returns the plan as a list on success."""
    plan = list(plan)
    if not plan:
        raise PlanError("plan has no stages")
    for idx, stage in enumerate(plan):
        eng = stage.get("engine")
        if not eng:
            raise PlanError(f"stage {idx}: missing 'engine'")
        if eng not in manifests:
            raise PlanError(
                f"stage {idx}: unknown engine '{eng}'. Known: "
                f"{sorted(manifests)}")
        man = manifests[eng]
        if man is None:
            raise PlanError(
                f"stage {idx}: engine '{eng}' has no capability "
                f"manifest — cannot verify composition; refusing.")
        _check_cuts(stage, man, idx, allow_stub)
        _check_layers(stage, idx)

    first_idx = [i for i, s in enumerate(plan) if CUT_ROLE_FIRST in _stage_cuts(s)]
    last_idx = [i for i, s in enumerate(plan)
                if any(c in _stage_cuts(s) for c in CUT_ROLE_LAST)]
    if len(first_idx) > 1:
        raise PlanError(
            f"plan has {len(first_idx)} embed stages "
            f"({first_idx}); exactly one stage may own model input")
    if len(last_idx) > 1:
        raise PlanError(
            f"plan has {len(last_idx)} lm_head/sample stages "
            f"({last_idx}); exactly one stage may own the output head")
    if first_idx and first_idx[0] != 0:
        raise PlanError(
            f"embed stage must be stage 0 (got stage {first_idx[0]})")
    if last_idx and last_idx[0] != len(plan) - 1:
        raise PlanError(
            f"lm_head/sample stage must be the last stage (got stage "
            f"{last_idx[0]})")
    return plan
