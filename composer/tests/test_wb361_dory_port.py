"""Dory 2.0 Dec 24 port (Workbook #361): namespaced KV/prefix cache keys and the
recurrent-state FP32 guard with constant-folded loop gates. Host-only; nothing
runs, no engine is started."""

import pytest

from hccomposer import hybrid_drafter as hd
from hccomposer import router as rt


# --- the namespaced prefix-cache digest ---------------------------------------

def test_the_namespace_never_aliases_by_concatenation():
    """Length prefixes: ('ab', '') can never equal ('a', 'b') inside one field."""
    base = [42]
    with_ns = rt._root_digest(base, model="ab", tenant_salt="cd")
    assert rt._root_digest(base, model="a", tenant_salt="bcd") != with_ns
    assert rt._root_digest(base, model="abcd") != with_ns
    # the same triple always reproduces the same digest
    assert rt._root_digest(base, model="ab", tenant_salt="cd") == with_ns


def test_multi_depth_and_multi_tenant_entries_never_collide():
    roots = [1, 2, 3, 4]
    digests = {
        rt._root_digest(roots, model="dory-2", loop_depth=1),
        rt._root_digest(roots, model="dory-2", loop_depth=2),
        rt._root_digest(roots, model="dory-2", loop_depth=1, tenant_salt="t1"),
        rt._root_digest(roots, model="dory-2", loop_depth=1, tenant_salt="t2"),
        rt._root_digest(roots, model="other", loop_depth=1),
    }
    assert len(digests) == 5  # every namespace is its own entry


def test_a_caller_that_never_namespaces_keeps_its_digest():
    roots = [9, 8, 7]
    assert rt._root_digest(roots) == rt._root_digest(roots, model=None, loop_depth=0, tenant_salt=None)
    import hashlib
    raw = b"".join(i.to_bytes(4, "little") for i in roots)
    assert rt._root_digest(roots) == hashlib.sha256(raw).hexdigest()[:16]


def test_group_id_still_salts_on_top_of_the_namespace():
    roots = [5, 6]
    assert rt._root_digest(roots, model="dory-2") != rt._root_digest(roots, model="dory-2", group_id="g1")
    assert rt._root_digest(roots, group_id="g1") == rt._root_digest(roots, group_id="g1", model=None)


def test_a_negative_loop_depth_is_refused():
    with pytest.raises(ValueError):
        rt._root_digest([1], model="dory-2", loop_depth=-1)


# --- the FP32 recurrent-state guard -------------------------------------------

def test_real_fp32_state_passes_through_untouched():
    import array
    state = array.array("f", [1.0, -2.5, 3.125])
    view = hd.guard_recurrent_state_fp32(state.tobytes(), cells=3)
    assert isinstance(view, memoryview) and len(view) == 12


def test_non_multiple_of_four_bytes_is_refused():
    with pytest.raises(ValueError):
        hd.guard_recurrent_state_fp32(b"\x01\x02\x03")          # fp16 pair
    with pytest.raises(ValueError):
        hd.guard_recurrent_state_fp32(b"")                      # no state at all


def test_a_cell_count_mismatch_is_refused():
    state = b"\x00" * 16                                        # four fp32 cells
    hd.guard_recurrent_state_fp32(state, cells=4)
    with pytest.raises(ValueError):
        hd.guard_recurrent_state_fp32(state, cells=3)


# --- the constant-folded loop gates -------------------------------------------

def _drafter(**kwargs):
    return hd.HybridDrafterRouter(hd.HybridDrafterConfig(**kwargs), max_drafts=4)


def test_an_unlooped_trunk_folds_to_all_zero_gates():
    assert _drafter().folded_loop_gates() == (0, 0, 0)
    assert _drafter().is_looped is False
    # a lone nonzero loop_start on an elastic-depth model is refused at
    # construction, so the fold only ever sees complete geometry or none
    with pytest.raises(ValueError):
        _drafter(loop_start=3)


def test_a_looped_trunk_keeps_its_geometry():
    looped = _drafter(loop_start=2, loop_end=5, loop_count=3, deep_kv_floor=1)
    assert looped.is_looped is True
    assert looped.folded_loop_gates() == (2, 5, 3)
