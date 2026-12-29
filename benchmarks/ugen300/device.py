"""HailoRT 5.x, batch one. A slot owns its buffers until job.wait includes the callback."""

from contextlib import contextmanager
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
import sys
from time import perf_counter_ns
from typing import Any

import numpy as np


TIMEOUT_MS = 10000


def preflight():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'layer-splice' / 'tier2-ane'))
    try:
        report = import_module('hailo_spark').check()
        if report['issues']:
            raise RuntimeError('; '.join(report['issues']))
        return import_module('tier2_ane.hailo').runtime(), report
    finally:
        sys.path.pop(0)


@dataclass
class Slot:
    configured: Any
    binding: Any
    input: np.ndarray
    names: list[str]
    completed_ns: int = 0

    def submit(self):
        errors = []

        def callback(completion_info):
            self.completed_ns = perf_counter_ns()
            if completion_info.exception is not None:
                errors.append(completion_info.exception)

        self.configured.wait_for_async_ready(TIMEOUT_MS)
        job = self.configured.run_async([self.binding], callback)

        def complete():
            job.wait(TIMEOUT_MS)
            if errors:
                raise errors[0]
            return {name: self.binding.output(name).get_buffer() for name in self.names}

        return complete


@dataclass
class Network:
    slots: list[Slot]
    outputs: dict[str, tuple]
    kind: str

    def infer(self, values):
        slot, = self.slots
        dest = slot.input
        if values is not dest:
            source = values.squeeze()
            if self.kind == 'audio' and source.ndim == 2 and source.T.shape == dest.squeeze().shape:
                source = source.T
            if source.shape != dest.squeeze().shape:
                raise ValueError(f'{self.kind}: incompatible tensor {values.shape} for {dest.shape}')
            np.copyto(dest.squeeze(), source, casting='no')
        outputs = slot.submit()()
        if self.kind == 'head':
            return outputs
        output, = outputs.values()
        if not output.size or not np.isfinite(output).all():
            raise ValueError('expected nonempty finite HEF output')
        return output.copy() if self.kind == 'backbone' else output


@contextmanager
def open_hef(rt, device, path, kind, confidence, iou):
    model = device.create_infer_model(str(path))
    model.set_batch_size(1)
    inp, = model.inputs
    outputs = model.outputs
    image = kind not in ('audio', 'head')
    if image and (len(inp.shape) != 3 or inp.shape[-1] != 3):
        raise ValueError(f'expected HWC RGB HEF, got {inp.shape}')
    inp.set_format_type(rt.FormatType.UINT8 if image else rt.FormatType.FLOAT32)
    if kind == 'fused':
        if len(outputs) != 1 or not outputs[0].is_nms or outputs[0].format.order != rt.FormatOrder.HAILO_NMS_BY_CLASS:
            raise ValueError('expected one HAILO_NMS_BY_CLASS output in the fused HEF')
        outputs[0].set_nms_score_threshold(confidence)
        outputs[0].set_nms_iou_threshold(iou)
    elif not outputs or any(out.is_nms for out in outputs):
        raise ValueError(f'{kind} requires non-NMS outputs')
    if kind in ('audio', 'backbone') and len(outputs) != 1:
        raise ValueError(f'{kind} requires a single output')
    for out in outputs:
        out.set_format_type(rt.FormatType.FLOAT32)
    shapes = {out.name: tuple(out.shape) for out in outputs}
    with model.configure() as configured:
        slots = []
        for _ in range(2 if kind == 'fused' else 1):
            x = np.empty(inp.shape, dtype=np.uint8 if image else np.float32)
            y = {name: np.empty(shape, dtype=np.float32) for name, shape in shapes.items()}
            binding = configured.create_bindings({inp.name: x}, y)
            slots.append(Slot(configured, binding, x, list(shapes)))
        yield Network(slots, shapes, kind)
