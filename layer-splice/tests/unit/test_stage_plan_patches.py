"""A patch-required cut composes only when the stage names the patch the
manifest note requires. The gate used to accept any entry at all (a wrong
patch name fell back to "any patch counts"), and `p in note` was a
substring test, so "ls" or "patch" satisfied it without naming the patch —
and a string `patches` iterated into characters, any of which matched.
Host-only; nothing runs."""

import pytest

from layersplice import stage_plan
from layersplice.stage_plan import PlanError

NEED = "strata-ls-partial.patch"
MANIFESTS = {
    "Strata": {"cut_points": {
        "kv_export": {"state": "patch-required", "note": f"requires-{NEED}"},
        "layer_range": {"state": "supported", "note": ""},
    }},
    "Bare": {"cut_points": {
        # a patch-required cut whose note names no patch keeps the
        # "any declared patch" fallback
        "kv_pin": {"state": "patch-required", "note": "needs engine-side support"},
    }},
}


def _plan(*, engine="Strata", patches=None, cut="kv_export"):
    stage = {"engine": engine, "cuts": [cut]}
    if patches is not None:
        stage["patches"] = patches
    return [stage]


def test_stage_naming_the_required_patch_composes():
    plan = _plan(patches=[NEED])
    assert stage_plan.validate_stage_plan(plan, MANIFESTS) == plan


def test_a_different_patch_name_does_not_compose():
    with pytest.raises(PlanError, match="patch-required"):
        stage_plan.validate_stage_plan(_plan(patches=["unrelated.patch"]), MANIFESTS)


def test_a_substring_of_the_note_is_not_the_patch():
    for fake in ("ls", "patch", "partial", "strata-ls", ".", NEED[:-1]):
        with pytest.raises(PlanError, match="patch-required"):
            stage_plan.validate_stage_plan(_plan(patches=[fake]), MANIFESTS)


def test_patches_as_a_string_is_not_a_list_of_patches():
    # str iterates into characters; before the fix any character appearing
    # in the note satisfied the gate
    with pytest.raises(PlanError, match="patch-required"):
        stage_plan.validate_stage_plan(_plan(patches=NEED), MANIFESTS)


def test_a_non_string_patch_entry_does_not_compose():
    with pytest.raises(PlanError, match="patch-required"):
        stage_plan.validate_stage_plan(_plan(patches=[12345]), MANIFESTS)


def test_no_patches_still_refused():
    with pytest.raises(PlanError, match="patch-required"):
        stage_plan.validate_stage_plan(_plan(), MANIFESTS)


def test_a_nameless_note_keeps_the_any_patch_fallback():
    plan = _plan(engine="Bare", patches=["anything.patch"], cut="kv_pin")
    assert stage_plan.validate_stage_plan(plan, MANIFESTS) == plan


def test_a_nameless_note_with_no_patches_is_refused():
    with pytest.raises(PlanError, match="patch-required"):
        stage_plan.validate_stage_plan(_plan(engine="Bare", cut="kv_pin"), MANIFESTS)
