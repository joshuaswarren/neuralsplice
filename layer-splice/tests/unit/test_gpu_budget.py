"""gpu_budget: VRAM-aware --n-gpu-layers budgeting for llama.cpp workers,
plus the emit_plan wiring that applies it to stage argv."""
import os
import struct
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from layersplice import auto_router as ar, gpu_budget


def _prof(**kw):
    base = dict(path="/tmp/m.gguf", fmt="gguf", n_layers=40,
                n_kv=4, head_dim=128, size_bytes=10 << 30)
    base.update(kw)
    return ar.ModelProfile(**base)


def _ngl(argv):
    return argv[argv.index("--n-gpu-layers") + 1]


def test_kv_ctx_bytes_scales_with_ctx_and_precision():
    p = _prof()
    # 40 layers * 8192 ctx * 4 kv heads * 128 dim * (f16 K+V = 4 B/elem)
    assert gpu_budget.kv_ctx_bytes(p, 8192) == 40 * 8192 * 4 * 128 * 4
    q8 = gpu_budget.kv_ctx_bytes(p, 8192, "q8_0", "q8_0")
    assert q8 == pytest.approx(40 * 8192 * 4 * 128 * 2 * (34.0 / 32.0))
    # hybrid layout: only attention + sliding layers carry per-ctx KV
    hybrid = _prof(attention_layers=10, sliding_layers=5, recurrent_layers=25)
    assert gpu_budget.kv_ctx_bytes(hybrid, 8192) == 15 * 8192 * 4 * 128 * 4


def test_layers_for_budgets_weights_plus_kv():
    p = _prof()
    # 12 GiB card - 2 GiB headroom = 10 GiB; per layer = 256 MiB weights
    # + 16 MiB KV -> 37 layers fit, 38 does not.
    assert gpu_budget.layers_for(
        p, n_ctx=8192, vram_bytes=12 << 30, headroom_bytes=2 << 30) == 37


def test_layers_for_subtracts_draft_model_bytes():
    p = _prof()
    assert gpu_budget.layers_for(
        p, n_ctx=8192, vram_bytes=12 << 30, headroom_bytes=2 << 30,
        draft_bytes=1 << 30) == 33


def test_layers_for_returns_zero_when_nothing_fits():
    p = _prof()
    assert gpu_budget.layers_for(
        p, n_ctx=8192, vram_bytes=1 << 30, headroom_bytes=2 << 30) == 0


def test_layers_for_returns_none_without_vram_or_profile(monkeypatch):
    monkeypatch.setattr(gpu_budget, "probe_vram_bytes", lambda: None)
    assert gpu_budget.layers_for(_prof(), n_ctx=8192) is None
    assert gpu_budget.layers_for(_prof(size_bytes=0), n_ctx=8192,
                                 vram_bytes=12 << 30) is None
    assert gpu_budget.layers_for(_prof(n_layers=0), n_ctx=8192,
                                 vram_bytes=12 << 30) is None


def test_probe_vram_bytes_env_override(monkeypatch):
    monkeypatch.setenv("LS_GPU_VRAM_BYTES", str(24 << 30))
    assert gpu_budget.probe_vram_bytes() == 24 << 30


def test_file_size_missing_is_zero(tmp_path):
    f = tmp_path / "d.gguf"
    f.write_bytes(b"x" * 100)
    assert gpu_budget.file_size(f) == 100
    assert gpu_budget.file_size(tmp_path / "nope.gguf") == 0
    assert gpu_budget.file_size("") == 0
    assert gpu_budget.file_size(None) == 0


def _split_pack(folder, count=3, pad=500_000):
    """What `llama-gguf-split --split --no-tensor-first-split` writes: the metadata in the
    first file, the weights in the others. Returns every path."""
    def text(value):
        return struct.pack("<Q", len(value)) + value.encode()

    keys = {"block_count": 10, "embedding_length": 8, "attention.head_count": 1,
            "attention.head_count_kv": 1, "feed_forward_length": 16, "vocab_size": 32}
    body = struct.pack("<IIQQ", 0x46554747, 3, 0, len(keys) + 2)
    body += text("general.architecture") + struct.pack("<I", 8) + text("llama")
    body += text("split.count") + struct.pack("<IH", 2, count)  # llama-gguf-split writes a u16
    for key, value in keys.items():
        body += text(f"llama.{key}") + struct.pack("<II", 4, value)
    files = [folder / f"m-{i:05d}-of-{count:05d}.gguf" for i in range(1, count + 1)]
    files[0].write_bytes(body)
    for part in files[1:]:
        part.write_bytes(bytes(pad))
    return files


def test_a_split_model_is_budgeted_at_the_size_of_every_file(tmp_path):
    files = _split_pack(tmp_path)
    p = ar.profile_model(str(files[0]))
    assert p.size_bytes == files[0].stat().st_size + 1_000_000
    # 500 KB of card holds the first file and its KV with room to spare, but not the 1 MB model.
    fits = gpu_budget.layers_for(p, n_ctx=1, vram_bytes=500_000, headroom_bytes=0)
    assert 0 < fits < p.n_layers
    engines = {"llamacpp": {"spawnable": True, "kind": "bin", "verify": True}}
    assert ar.decide(p, engines, budget_gb=0.0005).mode == "split"


def test_a_split_model_that_cannot_load_is_refused_by_name(tmp_path):
    files = _split_pack(tmp_path)
    renamed = tmp_path / "renamed.gguf"
    renamed.write_bytes(files[0].read_bytes())
    with pytest.raises(ValueError, match=r"open the first, NAME-00001-of-00003\.gguf"):
        ar.profile_model(str(renamed))
    files[2].unlink()
    with pytest.raises(FileNotFoundError, match=r"m-00003-of-00003\.gguf"):
        ar.profile_model(str(files[0]))


def test_a_merged_model_that_kept_its_split_name_counts_once(tmp_path):
    merged = _split_pack(tmp_path, count=1)[0]
    merged = merged.rename(tmp_path / "m-00001-of-00003.gguf")
    assert ar.profile_model(str(merged)).size_bytes == merged.stat().st_size
    assert gpu_budget.file_size(merged) == merged.stat().st_size


def test_file_size_of_a_split_draft_covers_every_file(tmp_path):
    files = _split_pack(tmp_path)
    assert gpu_budget.file_size(files[0]) == files[0].stat().st_size + 1_000_000
    assert gpu_budget.file_size(files[1]) == 500_000  # not the first file: only itself


def test_emit_plan_budgets_monolith_ngl():
    p = _prof(n_layers=64, n_kv=8)
    r = ar.Route(mode="monolith", engine="llamacpp")
    gpu = {"vram_bytes": 12 << 30, "kv_k": "f16", "kv_v": "f16",
           "headroom": 2 << 30, "draft_bytes": 0, "n_ctx": 8192}
    plan = ar.emit_plan(p, r, "t", n_ctx=8192, gpu=gpu)
    argv = plan["stages"][0]["argv"]
    # 10 GiB usable; per layer = 160 MiB weights + 32 MiB KV -> 53 fit.
    assert _ngl(argv) == "53"
    # without the gpu dict the legacy blind offload stands
    plan = ar.emit_plan(p, ar.Route(mode="monolith", engine="llamacpp"),
                        "t", n_ctx=8192)
    assert _ngl(plan["stages"][0]["argv"]) == "99"


def test_emit_plan_budgets_specsplit_draft_against_remainder(tmp_path):
    # draft stage shares the card: its ngl is sized against what the main
    # stage reserved, not the whole card.
    target = _prof(n_layers=64, n_kv=8)
    draft = _prof(path="/tmp/d.gguf", n_layers=8, n_kv=8,
                  size_bytes=1 << 30)
    r = ar.Route(mode="specsplit", engine="llamacpp",
                 draft_engine="llamacpp", draft_model=draft.path, spec_k=4)
    import layersplice.auto_router as _ar
    orig = _ar.profile_model
    _ar.profile_model = lambda path: draft if "d.gguf" in str(path) else target
    try:
        gpu = {"vram_bytes": 12 << 30, "kv_k": "f16", "kv_v": "f16",
               "headroom": 2 << 30, "draft_bytes": 0, "n_ctx": 8192}
        plan = ar.emit_plan(target, r, "t", n_ctx=8192, gpu=gpu)
    finally:
        _ar.profile_model = orig
    main_ngl = int(_ngl(plan["stages"][0]["argv"]))
    draft_ngl = int(_ngl(plan["stages"][1]["argv"]))
    assert main_ngl == 53
    # the draft sees only gpu_left - main_bytes: far less than the card
    assert 0 <= draft_ngl < 99


def test_layers_for_zero_vram_is_zero_not_unknown():
    """A probed card with no room left is a known 0, not an absent probe —
    None would fall back to the legacy full offload and OOM the card."""
    p = _prof()
    for vram in (0, -1, (2 << 30) - 1, 2 << 30, (2 << 30) + 1):
        got = gpu_budget.layers_for(p, n_ctx=8192, vram_bytes=vram,
                                    headroom_bytes=2 << 30)
        assert got == 0, (vram, got)


def test_emit_plan_specsplit_draft_gets_zero_when_main_takes_the_card(tmp_path):
    """Regression: remainder <= 0 used to emit the legacy 99 for the draft
    stage; a known-exhausted budget must emit 0."""
    target = _prof(n_layers=64, n_kv=8)
    draft = _prof(path="/tmp/d.gguf", n_layers=8, n_kv=8,
                  size_bytes=1 << 30)
    r = ar.Route(mode="specsplit", engine="llamacpp",
                 draft_engine="llamacpp", draft_model=draft.path, spec_k=4)
    import layersplice.auto_router as _ar
    orig = _ar.profile_model
    _ar.profile_model = lambda path: draft if "d.gguf" in str(path) else target
    try:
        # gpu_left exactly equals the main stage's bytes at its chosen ngl,
        # so the draft's remainder is a known zero.
        probe = gpu_budget.gpu_bytes_for(target, 10, 8192, "f16", "f16")
        gpu = {"vram_bytes": probe + (2 << 30), "kv_k": "f16", "kv_v": "f16",
               "headroom": 2 << 30, "draft_bytes": 0, "n_ctx": 8192}
        plan = ar.emit_plan(target, r, "t", n_ctx=8192, gpu=gpu)
    finally:
        _ar.profile_model = orig
    assert _ngl(plan["stages"][0]["argv"]) == "10"
    assert _ngl(plan["stages"][1]["argv"]) == "0"


def test_sysfs_vram_bytes_finds_cardN_device(tmp_path):
    """Linux exposes the pool at cardN/device/mem_info_vram_total; the old
    amdgpu*/xe* globs missed it and returned None (full offload)."""
    dev = tmp_path / "card0" / "device"
    dev.mkdir(parents=True)
    (dev / "mem_info_vram_total").write_text(str(24 << 30))
    (tmp_path / "card1" / "device").mkdir(parents=True)  # no file: skipped
    assert gpu_budget._sysfs_vram_bytes(tmp_path) == 24 << 30
    empty = tmp_path / "empty"
    empty.mkdir()
    assert gpu_budget._sysfs_vram_bytes(empty) is None


def test_kv_sizing_uses_head_dim_v_for_v_plane():
    """K and V planes can carry different head dims (GQA-style profiles):
    sizing V with head_dim undercounts the cache and over-offloads."""
    p = _prof(n_layers=32, n_kv=8, head_dim=128, head_dim_v=256)
    # per token per layer: 8 * (128*2B K + 256*2B V) = 6144 B
    assert gpu_budget.kv_ctx_bytes(p, 65536) == 32 * 65536 * 8 * (128 * 2 + 256 * 2)
    per_layer = gpu_budget._kv_per_token_layer(p, "f16", "f16")
    assert per_layer == 8 * (128 * 2 + 256 * 2)
    # no head_dim_v on the profile: V falls back to the K head dim
    same = _prof(n_layers=32, n_kv=8, head_dim=128)
    assert gpu_budget.kv_ctx_bytes(same, 65536) == 32 * 65536 * 8 * (128 * 2 + 128 * 2)


def test_layers_for_and_emit_plan_count_wider_v_heads():
    """8 GiB weights, 32 layers, n_kv=8, hd=128, hd_v=256,
    64K ctx f16, 18 GiB card -> K=4 GiB + V=8 GiB KV, 20 GiB at full
    offload; only 25 layers fit under the 2 GiB headroom, not 99."""
    p = _prof(n_layers=32, n_kv=8, head_dim=128, head_dim_v=256,
              size_bytes=8 << 30)
    assert gpu_budget.layers_for(p, n_ctx=65536, vram_bytes=18 << 30) == 25
    r = ar.Route(mode="monolith", engine="llamacpp")
    gpu = {"vram_bytes": 18 << 30, "kv_k": "f16", "kv_v": "f16",
           "headroom": 2 << 30, "draft_bytes": 0, "n_ctx": 65536}
    plan = ar.emit_plan(p, r, "t", n_ctx=65536, gpu=gpu)
    assert _ngl(plan["stages"][0]["argv"]) == "25"


def _iq4(**kw):
    # q8_0 KV: 40 layers * 2 heads * 256 wide * 2 planes * 34/32 = 43,520 bytes per token, 10.625 GiB at 262,144.
    return _prof(**{"n_kv": 2, "head_dim": 256, "size_bytes": 4 << 30, "context_length": 262144, **kw})


def _context(p, free_gib):
    return gpu_budget.context_for(p, free_bytes=int(free_gib * (1 << 30)), floor=8192, cap=262144,
                                  kv_k="q8_0", kv_v="q8_0")


def test_context_for_takes_the_largest_step_that_fits():
    need = 4 + 10.625 + 2  # weights + KV + headroom
    assert _context(_iq4(), need) == 262144
    assert _context(_iq4(), need - 0.01) == 245760
    assert _context(_iq4(), need - 1) == 131072
    assert _context(_iq4(), 4 + 10.625 / 8 + 2) == 32768
    assert _context(_iq4(), 6) == 8192


def test_context_for_stays_within_the_trained_length():
    assert _context(_iq4(context_length=40960), 80) == 40960
    assert _context(_iq4(context_length=1 << 20), 80) == 262144
    assert _context(_iq4(context_length=4096), 80) == 8192


@pytest.mark.parametrize("unknown", [
    {"context_length": 0}, {"n_kv": 0}, {"head_dim": 0}, {"loop_start": 1, "loop_end": 3, "loop_count": 2},
])
def test_context_for_never_grows_on_a_guess(unknown):
    assert _context(_iq4(**unknown), 80) == 8192


@pytest.mark.parametrize("reply,free", [
    ("8135\n", 8135 << 20),
    ("20000\n512\n", 512 << 20),  # CUDA may number the GPUs differently, so the fullest one decides
    ("0\n", 0),
    ("[N/A]\n", None),
    ("20000\n[N/A]\n", None),  # the unread one may be the fullest
    ("", None),
])
def test_probe_free_vram_reads_nvidia_smi(tmp_path, monkeypatch, reply, free):
    smi = tmp_path / "nvidia-smi"
    smi.write_text(f"#!/bin/sh\n[ \"$1\" = --query-gpu=memory.free ] && printf '{reply}'\n")
    smi.chmod(0o755)
    monkeypatch.delenv("LS_GPU_VRAM_BYTES", raising=False)
    monkeypatch.setattr(gpu_budget.shutil, "which", lambda name: str(smi))
    monkeypatch.setattr(gpu_budget, "_sysfs_vram_bytes", lambda root, free=False: None)
    assert gpu_budget.probe_free_vram_bytes() == free


def _fake_smi(tmp_path, monkeypatch, total, used, free="", first=""):
    """An nvidia-smi that knows these fields, one line per GPU. `first` is shell to run before it answers."""
    both = "\n".join(f"{t}, {u}" for t, u in zip(total.split("\n"), used.split("\n"), strict=True))
    smi = tmp_path / "nvidia-smi"
    smi.write_text(f"#!/bin/sh\n{first}\ncase \"$1\" in\n"
                   f"  --query-gpu=memory.total) echo '{total}';;\n  --query-gpu=memory.used) echo '{used}';;\n"
                   f"  --query-gpu=memory.total,memory.used) echo '{both}';;\n"
                   f"  --query-gpu=memory.free) echo '{free}';;\nesac\n")
    smi.chmod(0o755)
    monkeypatch.delenv("LS_GPU_VRAM_BYTES", raising=False)
    monkeypatch.setattr(gpu_budget.shutil, "which", lambda name: str(smi))


def test_a_query_that_fails_never_makes_a_busy_card_look_empty(tmp_path, monkeypatch):
    """nvidia-smi can answer once and then fail. A total without its used memory planned a full offload."""
    asked = tmp_path / "asked"
    _fake_smi(tmp_path, monkeypatch, "24576", "736", first=f"[ -e {asked} ] && exit 1\ntouch {asked}")
    monkeypatch.setattr(gpu_budget, "_sysfs_vram_bytes", lambda root, free=False: None)
    assert gpu_budget.probe_vram_bytes() == 23840 << 20
    assert gpu_budget.probe_vram_bytes() is None  # now every query fails: unknown, not empty


@pytest.mark.parametrize("used", ["", "[N/A]"])
def test_a_missing_used_field_is_not_an_empty_card(tmp_path, monkeypatch, used):
    _fake_smi(tmp_path, monkeypatch, "24576", used)
    monkeypatch.setattr(gpu_budget, "_sysfs_vram_bytes", lambda root, free=False: None)
    assert gpu_budget.probe_vram_bytes() is None


# MiB. An RTX 3090 read on 2026-12-23, except the empty card, whose free memory is that reading's used + free.
# The driver reserves about 457 MiB more, so `memory.free` alone would refuse full offload on an empty card.
@pytest.mark.parametrize("total,used,free,left", [
    ("24576", "0", "24119", 24576),  # empty: full offload fits
    ("24576", "736", "23383", 23840),  # one other process
    ("24576", "768", "23353", 23808),
    ("24576", "1025", "23095", 23551),  # two other processes
    ("24576\n2048", "0\n2000", "24119\n0", 24576),  # a busy second GPU takes nothing from the first
    ("24576\n[N/A]", "736\n[N/A]", "23383\n[N/A]", 23840),  # a second GPU that cannot say hides nothing
    ("24576", "24576", "0", 0),  # full, with the driver's own share counted as used
])
def test_vram_budget_leaves_out_what_other_processes_hold(tmp_path, monkeypatch, total, used, free, left):
    _fake_smi(tmp_path, monkeypatch, total, used, free)
    assert gpu_budget.probe_vram_bytes() == left << 20
    # Qwen4-35B IQ4_XS at 262,144 tokens is about 22,286 MiB at full offload. Beside a 736 MiB process on an
    # RTX 3090 it was still planned at 99 layers, and llama-server ran out of memory on its compute buffer.
    layers = gpu_budget.layers_for(_prof(size_bytes=22286 << 20, n_kv=0), n_ctx=262144)
    assert (layers == 99) == (left > 24334), layers


def test_a_full_sysfs_card_is_zero_and_no_card_is_unknown(tmp_path):
    assert gpu_budget._sysfs_vram_bytes(tmp_path, free=True) is None
    dev = tmp_path / "card0" / "device"
    dev.mkdir(parents=True)
    for name in ("mem_info_vram_total", "mem_info_vram_used"):
        (dev / name).write_text(str(24 << 30))
    assert gpu_budget._sysfs_vram_bytes(tmp_path, free=True) == 0


def test_probe_free_vram_env_override(monkeypatch):
    monkeypatch.setenv("LS_GPU_VRAM_BYTES", str(24 << 30))
    assert gpu_budget.probe_free_vram_bytes() == 24 << 30


def test_sysfs_free_vram_is_the_roomiest_cards_own(tmp_path):
    for card, total, used in (("card0", 1 << 30, 0), ("card1", 24 << 30, 20 << 30)):
        dev = tmp_path / card / "device"
        dev.mkdir(parents=True)
        (dev / "mem_info_vram_total").write_text(str(total))
        (dev / "mem_info_vram_used").write_text(str(used))
    assert gpu_budget._sysfs_vram_bytes(tmp_path, free=True) == 4 << 30
    assert gpu_budget._sysfs_vram_bytes(tmp_path) == 24 << 30


def _sysfs_gpu(root, card, *, vendor="0x1002", device="0x1586", gc=(11, 5, 1),
               total=2 << 30, used=1 << 29, driver="amdgpu", uma=False):
    dev = root / card / "device"
    dev.mkdir(parents=True)
    (dev / "mem_info_vram_total").write_text(str(total))
    (dev / "mem_info_vram_used").write_text(str(used))
    for name, value in (("vendor", vendor), ("device", device)):
        if value is not None:
            (dev / name).write_text(value)
    if gc is not None:
        ip = dev / "ip_discovery" / "die" / "0" / "GC" / "0"
        ip.mkdir(parents=True)
        for name, value in zip(("major", "minor", "revision"), gc, strict=True):
            (ip / name).write_text(str(value))
    if driver is not None:
        target = root / "drivers" / driver
        target.mkdir(parents=True, exist_ok=True)
        (dev / "driver").symlink_to(target)
    if uma:
        (dev / "uma").mkdir()
        for name in ("carveout_options", "carveout"):
            (dev / "uma" / name).write_text("")
    return dev


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="sysfs driver symlinks")
def test_sysfs_ignores_an_apu_with_the_kernel_uma_interface(tmp_path):
    _sysfs_gpu(tmp_path, "card0", vendor="0x1002", device="0x15d8", gc=None, uma=True)
    assert gpu_budget._sysfs_vram_bytes(tmp_path) is None
    assert gpu_budget._sysfs_vram_bytes(tmp_path, free=True) is None


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="sysfs driver symlinks")
def test_sysfs_uma_interface_does_not_apply_to_another_driver(tmp_path):
    _sysfs_gpu(tmp_path, "card0", device="0x15d8", gc=None, driver="xe", uma=True)
    assert gpu_budget._sysfs_vram_bytes(tmp_path) == 2 << 30
    assert gpu_budget._sysfs_vram_bytes(tmp_path, free=True) == (3 << 30) // 2


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="sysfs driver symlinks")
@pytest.mark.parametrize("control", ["carveout_options", "carveout"])
def test_sysfs_uma_controls_must_be_regular_files(tmp_path, control):
    dev = _sysfs_gpu(tmp_path, "card0", device="0x15d8", gc=None, uma=True)
    control = dev / "uma" / control
    control.unlink()
    for directory in (False, True):
        if directory:
            control.mkdir()
        assert gpu_budget._sysfs_vram_bytes(tmp_path) == 2 << 30
        assert gpu_budget._sysfs_vram_bytes(tmp_path, free=True) == (3 << 30) // 2


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="sysfs driver symlinks")
def test_sysfs_old_kernel_keeps_an_unconfirmed_apu_reservation(tmp_path):
    _sysfs_gpu(tmp_path, "card0", device="0x15d8", gc=None)
    assert gpu_budget._sysfs_vram_bytes(tmp_path) == 2 << 30
    assert gpu_budget._sysfs_vram_bytes(tmp_path, free=True) == (3 << 30) // 2


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="sysfs driver symlinks")
def test_sysfs_ignores_only_the_confirmed_strix_halo_reservation(tmp_path):
    _sysfs_gpu(tmp_path, "card0")
    assert gpu_budget._sysfs_vram_bytes(tmp_path) is None
    assert gpu_budget._sysfs_vram_bytes(tmp_path, free=True) is None


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="sysfs driver symlinks")
@pytest.mark.parametrize("apu", [{"uma": True, "device": "0x15d8", "gc": None}, {}])
def test_sysfs_retains_the_dedicated_card_beside_an_apu(tmp_path, apu):
    _sysfs_gpu(tmp_path, "card0", total=32 << 30, used=0, **apu)
    _sysfs_gpu(tmp_path, "card1", device="0x744c", gc=(11, 0, 0),
               total=16 << 30, used=4 << 30)
    assert gpu_budget._sysfs_vram_bytes(tmp_path) == 16 << 30
    assert gpu_budget._sysfs_vram_bytes(tmp_path, free=True) == 12 << 30


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="sysfs driver symlinks")
@pytest.mark.parametrize("changed", [
    {"driver": None}, {"driver": "xe"},
    {"vendor": "0x8086"}, {"device": "0x164e"},
    {"gc": (11, 5, 0)}, {"gc": (11, 0, 1)}, {"gc": (10, 5, 1)},
])
def test_sysfs_identity_mismatch_keeps_the_memory_pool(tmp_path, changed):
    _sysfs_gpu(tmp_path, "card0", **changed)
    assert gpu_budget._sysfs_vram_bytes(tmp_path) == 2 << 30
    assert gpu_budget._sysfs_vram_bytes(tmp_path, free=True) == (3 << 30) // 2


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="sysfs driver symlinks")
@pytest.mark.parametrize("missing", ["vendor", "device", "major", "minor", "revision"])
def test_sysfs_incomplete_strix_halo_identity_keeps_the_memory_pool(tmp_path, missing):
    dev = _sysfs_gpu(tmp_path, "card0")
    if missing in ("vendor", "device"):
        (dev / missing).unlink()
    else:
        (dev / "ip_discovery" / "die" / "0" / "GC" / "0" / missing).unlink()
    assert gpu_budget._sysfs_vram_bytes(tmp_path) == 2 << 30
    assert gpu_budget._sysfs_vram_bytes(tmp_path, free=True) == (3 << 30) // 2


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="sysfs driver symlinks")
@pytest.mark.parametrize("probe", ["probe_vram_bytes", "probe_free_vram_bytes"])
def test_strix_halo_does_not_bypass_the_operator_override(tmp_path, monkeypatch, probe):
    _sysfs_gpu(tmp_path, "card0")
    original = gpu_budget._sysfs_vram_bytes
    monkeypatch.setattr(gpu_budget, "_sysfs_vram_bytes",
                        lambda root, free=False: original(tmp_path, free=free))
    monkeypatch.setattr(gpu_budget.shutil, "which", lambda name: None)
    monkeypatch.setenv("LS_GPU_VRAM_BYTES", str(6 << 30))
    assert getattr(gpu_budget, probe)() == 6 << 30


def test_kv_ctx_bytes_latent_budgets_the_first_loop_pass():
    # A looped MLA trunk evicts to loop_window only on LATER passes; the
    # first pass holds every layer at full depth. Sizing the launch on the
    # steady-state window let a first pass needing 13.4 GiB onto a card with
    # 1.8 GiB free (probe-proven before the fix).
    # physical_layers is a derived property (loop_start/loop_end/loop_count):
    # n_layers=200, span 20, count 10 -> 20 physical layers
    p = _prof(n_layers=200, loop_start=80, loop_end=100, loop_count=10,
              latent_kv=8192, indexer_kv=0, loop_window=1)
    n_ctx = 4096
    assert gpu_budget.kv_ctx_bytes(p, n_ctx) == 200 * n_ctx * 8192 * 2
    # indexer keys stay priced per token of the full context
    pi = _prof(n_layers=200, loop_start=80, loop_end=100, loop_count=10,
               latent_kv=8192, indexer_kv=64, loop_window=1)
    # indexer keys are priced at the K element size, once per token
    assert gpu_budget.kv_ctx_bytes(pi, n_ctx) == (200 * n_ctx * 8192 + n_ctx * 64) * 2


def test_context_for_looped_trunk_never_exceeds_first_pass_budget():
    p = _prof(n_layers=200, loop_start=80, loop_end=100, loop_count=10,
              latent_kv=8192, indexer_kv=0, loop_window=1,
              context_length=262144, size_bytes=1 << 30)
    free = 20 << 30
    ctx = gpu_budget.context_for(p, free_bytes=free, floor=4096, cap=262144)
    # whatever context comes back, the FIRST pass must fit with headroom
    assert gpu_budget.gpu_bytes_for(p, p.n_layers + 1, ctx) + gpu_budget.HEADROOM_BYTES <= free
    # and the old window-shaped answer (8192 at this budget) must be refused
    assert gpu_budget.gpu_bytes_for(p, p.n_layers + 1, 8192) + gpu_budget.HEADROOM_BYTES > free


@pytest.mark.parametrize("trained", [262144, 245760])
def test_context_for_keeps_240k_on_a_card_that_cannot_hold_256k(trained):
    need_240k = 4 + 43520 * 245760 / (1 << 30) + 2  # weights + KV + headroom
    assert _context(_iq4(context_length=trained), need_240k) == 245760
    below = 122880 if trained == 245760 else 131072
    assert _context(_iq4(context_length=trained), need_240k - 0.01) == below


def _unified(total_gib, available_gib, **kw):
    # n_kv=1: 21,760 q8_0 bytes per token, 4.98 GiB at 240K and 5.31 GiB at 256K, beside 4 GiB of weights.
    meminfo = f"MemTotal: {int(total_gib * (1 << 20))} kB\nMemAvailable: {int(available_gib * (1 << 20))} kB\n"
    return gpu_budget.unified_context_for(_iq4(n_kv=1, **kw), meminfo=meminfo, floor=8192, cap=262144,
                                          kv_k="q8_0", kv_v="q8_0")


@pytest.mark.parametrize("total,available,context", [
    (32, 28, 262144),
    (32, 22.3, 245760),  # room for 240K and its parked copy, not for 256K
    (16, 14, 131072),    # weights and 256K of KV fit, but the worker would refuse to park them
    (8, 5, 8192),
])
def test_unified_context_leaves_room_for_the_parked_root(monkeypatch, total, available, context):
    monkeypatch.delenv("LS_ROOT_MAX_BYTES", raising=False)
    assert _unified(total, available) == context


def test_unified_context_honors_the_root_cap_and_never_grows_on_a_guess(monkeypatch):
    monkeypatch.setenv("LS_ROOT_MAX_BYTES", str(3 << 30))
    assert _unified(64, 60) == 131072
    monkeypatch.setenv("LS_ROOT_MAX_BYTES", str(1 << 40))  # a huge cap does not create memory
    assert _unified(16, 8) == 32768
    assert _unified(64, 60, context_length=0) == 8192
    assert gpu_budget.unified_context_for(_iq4(), meminfo="", floor=8192, cap=262144) == 8192


@pytest.mark.parametrize("compatible,apple", [
    (b"apple,j413\0apple,t8112\0apple,arm-platform\0", True),
    (b"raspberrypi,5-model-b\0brcm,bcm2712\0", False),
    (None, False),  # no device tree: x86
])
def test_probe_unified_memory_is_apple_silicon_only(tmp_path, compatible, apple):
    node, meminfo = tmp_path / "compatible", tmp_path / "meminfo"
    if compatible is not None:
        node.write_bytes(compatible)
    meminfo.write_text("MemTotal: 1 kB\n")
    assert gpu_budget.probe_unified_memory(node, meminfo) == ("MemTotal: 1 kB\n" if apple else None)
