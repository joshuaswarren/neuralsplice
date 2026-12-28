"""Root-lease digest boundary guards: a NUL inside group_id and a non-int
loop_depth both alias another namespace by construction. Host-only; nothing
runs, no engine is started."""

import hashlib

import pytest

from hccomposer import router as rt


def _raw(group_id, root_ids):
    return group_id.encode("utf-8") + b"\x00" + b"".join(
        i.to_bytes(4, "little") for i in root_ids)


def test_nul_group_id_aliased_another_groups_digest_before_the_guard():
    """The separator is only unambiguous while group_id holds no NUL:
    'a\x00b\x00\x00' + ids encodes byte-for-byte as 'a' + ids[98, ...]."""
    forged = _raw("a\x00b\x00\x00", [7, 8])
    honest = _raw("a", [98, 7, 8])
    assert forged == honest  # the alias this guard now refuses to build
    with pytest.raises(ValueError, match="NUL"):
        rt._root_digest([7, 8], "a\x00b\x00\x00")


def test_group_id_with_nul_anywhere_is_refused():
    for gid in ("\x00", "tenant\x00", "tenant\x00x", "\x00\x00"):
        with pytest.raises(ValueError, match="NUL"):
            rt._root_digest([1], gid)


def test_a_plain_group_id_keeps_its_digest_bit_for_bit():
    roots = [5, 6, 7]
    want = hashlib.sha256(_raw("grp-a", roots)).hexdigest()[:16]
    assert rt._root_digest(roots, "grp-a") == want
    assert rt._root_digest(roots, "grp-a") != rt._root_digest(roots, "grp-b")


def test_loop_depth_must_be_an_int():
    """float/bool/str used to int()-coerce into a different depth's namespace."""
    for bad in (1.5, 0.9, True, "2", -1, -0.5):
        with pytest.raises(ValueError, match="loop_depth"):
            rt._root_digest([1], loop_depth=bad)


@pytest.mark.parametrize("container", [list, tuple])
def test_long_root_digest_keeps_legacy_little_endian_namespace(container):
    roots = container((1, 0x01020304, 0x80000000, 0xFFFFFFFF) * 8192)
    namespace = b"gr\xc3\xbcp\0m\x03\0\0\0m\xc3\xb6d\x02\0\0\0t\x01\0\0\0t"
    words = bytes.fromhex("01000000 04030201 00000080 ffffffff") * 8192
    want = hashlib.sha256(namespace + words).hexdigest()[:16]
    assert rt._root_digest(roots, "grüp", model="mö", loop_depth=2, tenant_salt="t") == want


def test_root_digest_treats_a_bytes_sequence_as_ids_not_prepacked_words():
    roots = b"\x01\x02\x03\x04"
    assert rt._root_digest(roots) == rt._root_digest(list(roots))


@pytest.mark.parametrize("token", [-1, 2**32])
def test_root_digest_rejects_values_outside_uint32(token):
    with pytest.raises(OverflowError):
        rt._root_digest([token])


def test_loop_depth_zero_and_none_stay_unnamespaced():
    assert rt._root_digest([1], loop_depth=0) == rt._root_digest([1])
    assert rt._root_digest([1], loop_depth=None) == rt._root_digest([1])


def test_real_loop_depths_still_namespace():
    assert rt._root_digest([1], loop_depth=1) != rt._root_digest([1], loop_depth=2)
    assert rt._root_digest([1], loop_depth=1) != rt._root_digest([1])
