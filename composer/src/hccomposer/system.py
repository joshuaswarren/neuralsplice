from __future__ import annotations

import subprocess
from collections.abc import Callable, Sequence

Clock = Callable[[], float]
CommandRunner = Callable[[Sequence[str]], str]


def run_command(argv: Sequence[str], *, timeout: float = 20) -> str:
    return subprocess.run(argv, check=True, capture_output=True, text=True, errors="replace", timeout=timeout).stdout
