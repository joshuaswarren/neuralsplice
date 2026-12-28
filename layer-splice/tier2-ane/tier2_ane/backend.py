"""Vendor-neutral NPU conductor tile binding for multi-horizon banks."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager
from typing import Protocol

import numpy as np

from .horizon import WIDTH, Bank

ProjectFn = Callable[[np.ndarray], np.ndarray]


class NpuConductorBackend(Protocol):
    """A worker owns each engine. Keep its tiles resident until the worker drains."""

    @property
    def engines(self) -> int:
        """Independent scorer streams (zero-based indexing)."""

    def resident(self, weights: np.ndarray, engine: int, slot: int) -> AbstractContextManager[ProjectFn]:
        """Bind a 256x256 fp16 tile. Each call returns an owned fp16 row (query @ weights)."""


def _check_weights(weights: np.ndarray) -> None:
    if weights.shape != (WIDTH, WIDTH):
        raise ValueError(f"weights must be ({WIDTH}, {WIDTH}), got {weights.shape}")
    if weights.dtype != np.float16:
        raise ValueError(f"weights must be float16, got {weights.dtype}")
    if not np.isfinite(weights).all():
        raise ValueError("weights must be finite")


def _check_query(x: np.ndarray) -> None:
    if x.shape != (WIDTH,):
        raise ValueError(f'query must be ({WIDTH},), got {x.shape}')
    if x.dtype != np.float16:
        raise ValueError(f'query must be float16, got {x.dtype}')
    if not np.isfinite(x).all():
        raise ValueError('query must be finite')


@contextmanager
def bind_banks(
    backend: NpuConductorBackend,
    banks: Sequence[Bank],
) -> Iterator[list[tuple[Bank, ProjectFn]]]:
    """Bind each bank's weights to an engine; slot 0 per engine (pack layout)."""
    if not banks:
        raise ValueError("at least one bank is required")
    if len(banks) > backend.engines:
        raise ValueError(f"{len(banks)} banks exceed {backend.engines} engine(s)")
    with ExitStack() as stack:
        bound: list[tuple[Bank, ProjectFn]] = []
        for engine, bank in enumerate(banks):
            project = stack.enter_context(backend.resident(bank.weights, engine, 0))
            bound.append((bank, project))
        yield bound
