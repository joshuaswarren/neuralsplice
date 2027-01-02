"""Offline tests for the standalone portable controller exporter."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import sys

import pytest

pytest.importorskip('onnx')
pytest.importorskip('numpy')

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / 'layer-splice' / 'tier2-ane' / 'export_controllers.py'
SPEC = importlib.util.spec_from_file_location('export_controllers', SCRIPT)
assert SPEC is not None and SPEC.loader is not None


@pytest.fixture(autouse=True)
def source_paths(monkeypatch: pytest.MonkeyPatch):
    for path in (ROOT / 'composer' / 'src', ROOT / 'layer-splice', SCRIPT.parent):
        monkeypatch.syspath_prepend(path)


portable = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = portable
SPEC.loader.exec_module(portable)

STEMS = (
    'coda_kv_scorer', 'tier2_tile', 'tier2_temporal_arbiter',
    'draft_tree_pruner', 'thinking_budget', 'prompt_shield', 'augur_cost',
)
INPUTS = {
    'coda_kv_scorer': ('kv_pages', [1, 32, 64, 1]),
    'tier2_tile': ('query', [1, 256, 1, 1]),
    'tier2_temporal_arbiter': ('temporal_window', [1, 64, 1, 8]),
    'draft_tree_pruner': ('branches', [1, 64, 64, 1]),
    'thinking_budget': ('prompt_features', [1, 64, 1, 1]),
    'prompt_shield': ('shield_features', [1, 32, 1, 1]),
    'augur_cost': ('augur_features', [1, 64, 1, 1]),
}
OUTPUTS = {
    'coda_kv_scorer': ('page_scores', [1, 1, 64, 1]),
    'tier2_tile': ('scores', [1, 256, 1, 1]),
    'tier2_temporal_arbiter': ('arbiter_logits', [1, 16, 1, 1]),
    'draft_tree_pruner': ('branch_scores', [1, 1, 64, 1]),
    'thinking_budget': ('effort_logits', [1, 4, 1, 1]),
    'prompt_shield': ('shield_logits', [1, 4, 1, 1]),
    'augur_cost': ('augur_logits', [1, 8, 1, 1]),
}


def test_complete_export_and_portable_manifest(tmp_path: Path):
    from hashlib import sha256
    import onnx

    out = tmp_path / 'controllers'
    reported = portable.export_controllers(out)
    manifest = json.loads((out / 'manifest.json').read_text(encoding='utf-8'))
    assert manifest == reported
    assert manifest['schema'] == 'neuralsplice/portable-controllers/v1'
    assert set(path.name for path in out.iterdir()) == {f'{s}.onnx' for s in STEMS} | {'manifest.json'}
    assert [record['file'] for record in manifest['models']] == [f'{s}.onnx' for s in STEMS]

    for stem, record in zip(STEMS, manifest['models'], strict=True):
        model = onnx.load(out / record['file'])
        onnx.checker.check_model(model, full_check=True)
        assert record['sha256'] == sha256((out / record['file']).read_bytes()).hexdigest()
        expected = [dict(name=name, dtype='float32', shape=shape) for name, shape in (INPUTS[stem], OUTPUTS[stem])]
        actual = [{'name': item['name'], 'dtype': item['dtype'], 'shape': item['shape']}
                  for item in record['inputs'] + record['outputs']]
        assert actual == expected
        assert set(record) == {'file', 'sha256', 'inputs', 'outputs'}
    assert str(tmp_path) not in json.dumps(manifest)


def test_refuses_existing_directory_and_symlink(tmp_path: Path):
    existing = tmp_path / 'existing'
    existing.mkdir()
    marker = existing / 'keep'
    marker.write_text('unchanged', encoding='utf-8')
    with pytest.raises(FileExistsError):
        portable.export_controllers(existing)
    assert marker.read_text(encoding='utf-8') == 'unchanged'

    link = tmp_path / 'link'
    try:
        link.symlink_to(tmp_path / 'missing')
    except OSError as exc:
        if sys.platform == 'win32':
            pytest.skip(f'Windows cannot create symlink: {exc}')
        raise
    with pytest.raises(FileExistsError):
        portable.export_controllers(link)
    assert link.is_symlink()


def test_export_failure_removes_new_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from hccomposer import npu_router

    out = tmp_path / 'failed'
    monkeypatch.setattr(npu_router, 'export_augur_cost_onnx', lambda path: (_ for _ in ()).throw(ValueError('boom')))
    with pytest.raises(ValueError, match='boom'):
        portable.export_controllers(out)
    assert not out.exists()
    assert not list(tmp_path.glob('.failed-*'))


def test_publish_collision_preserves_concurrent_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    out = tmp_path / 'controllers'
    original_link = os.link
    link_calls = 0

    def concurrent_file(src, dst):
        nonlocal link_calls
        link_calls += 1
        if link_calls == 3:
            Path(dst).write_text('unrelated', encoding='utf-8')
        original_link(src, dst)

    monkeypatch.setattr(portable.os, 'link', concurrent_file)
    with pytest.raises(FileExistsError):
        portable.export_controllers(out)
    assert (out / 'tier2_temporal_arbiter.onnx').read_text(encoding='utf-8') == 'unrelated'
    assert set(path.name for path in out.iterdir()) == {'tier2_temporal_arbiter.onnx'}
    assert not list(tmp_path.glob('.controllers-*'))
