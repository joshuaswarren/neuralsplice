"""Export the seven reference controllers as portable, validated ONNX files."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any

HAILO_STEMS = ('coda_kv_scorer', 'tier2_tile', 'tier2_temporal_arbiter')
OTHER_STEMS = ('draft_tree_pruner', 'thinking_budget', 'prompt_shield', 'augur_cost')
MANIFEST = 'manifest.json'


def _tensor_info(value: Any) -> dict[str, Any]:
    import onnx

    tensor = value.type.tensor_type
    dtype = str(onnx.helper.tensor_dtype_to_np_dtype(tensor.elem_type))
    return {
        'name': value.name,
        'dtype': dtype,
        'shape': [dim.dim_value for dim in tensor.shape.dim],
    }


def _model_record(path: Path) -> dict[str, Any]:
    import onnx

    model = onnx.load(path, load_external_data=False)
    onnx.checker.check_model(model, full_check=True)
    return {
        'file': path.name,
        'sha256': sha256(path.read_bytes()).hexdigest(),
        'inputs': [_tensor_info(value) for value in model.graph.input],
        'outputs': [_tensor_info(value) for value in model.graph.output],
    }


def export_controllers(out_dir: str | Path) -> dict[str, Any]:
    """Build privately, then publish validated files without overwriting concurrent files."""
    out = Path(out_dir)
    if out.exists() or out.is_symlink():
        raise FileExistsError(f'refusing existing output path: {out}')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f'.{out.name}-', dir=out.parent) as private:
        staging = Path(private)
        import hailo_policy
        from hccomposer.npu_router import export_augur_cost_onnx
        from tier2_ane.prompt_shield import export_prompt_shield_onnx
        from tier2_ane.thinking_budget import export_thinking_budget_onnx
        from tier2_ane.tree_pruner import default_tree_pruner_weights, export_tree_pruner_onnx

        with tempfile.TemporaryDirectory(dir=staging) as hailo_staging:
            hailo_policy.export_all_onnx(Path(hailo_staging))
            for stem in HAILO_STEMS:
                shutil.copyfile(Path(hailo_staging) / f'{stem}.onnx', staging / f'{stem}.onnx')
        export_tree_pruner_onnx(staging / 'draft_tree_pruner.onnx', default_tree_pruner_weights())
        export_thinking_budget_onnx(staging / 'thinking_budget.onnx')
        export_prompt_shield_onnx(staging / 'prompt_shield.onnx')
        export_augur_cost_onnx(staging / 'augur_cost.onnx')
        manifest = {
            'schema': 'neuralsplice/portable-controllers/v1',
            'models': [_model_record(staging / f'{stem}.onnx') for stem in HAILO_STEMS + OTHER_STEMS],
        }
        (staging / MANIFEST).write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
        out.mkdir()
        published: list[Path] = []
        try:
            for basename in [f'{stem}.onnx' for stem in HAILO_STEMS + OTHER_STEMS] + [MANIFEST]:
                os.link(staging / basename, out / basename)
                published.append(out / basename)
        except BaseException:
            for path in published:
                path.unlink()
            if not any(out.iterdir()):
                out.rmdir()
            raise
        return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='new output directory (must not exist)')
    args = parser.parse_args(argv)
    try:
        manifest = export_controllers(args.output)
    except ImportError as exc:
        parser.exit(2, f'optional export dependency is missing: {exc}\n')
    except (FileExistsError, ValueError, OSError) as exc:
        parser.exit(2, f'controller export failed: {exc}\n')
    print(f"Exported {len(manifest['models'])} validated ONNX controllers and {MANIFEST} to {args.output}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
