"""Keep trained branch drafters loaded, so a prompt that adds little to an earlier one pays no setup.

Reuse can change which tokens are proposed, never which are committed: the target verifies
every draft, whatever net it came from. A net reused for its own training window also
proposes exactly what a retrained one would, because training is a pure function of that
window and the draft width.
"""

from collections import OrderedDict
from contextlib import ExitStack
from dataclasses import dataclass
from time import perf_counter_ns as clock
from typing import Any

from .branch_mlp import BranchMLP
from .horizon import WIDTH

# How many tokens a prompt may add before its drafter is retrained. Replaying ten recorded 96-token
# continuations at width 3, a net this stale needed 2% more verify rounds than a fresh one. At 32
# tokens it was 12% more, and at 96 44%: one edit prompt went from 36 rounds to 82.
MAX_STALE = 16


@dataclass(frozen=True)
class Drafter:
    """One loaded net. project belongs to the device model that load() opened."""

    net: BranchMLP
    project: Any
    hit: str        # 'miss', 'exact' or 'prefix'
    stale: int      # prompt tokens the net was not trained on
    train_ms: float
    load_ms: float


@dataclass
class _Entry:
    window: tuple[int, ...]
    end: int  # prompt length that window ended
    net: BranchMLP
    project: Any
    device: ExitStack


class BranchCache:
    """Least recently used drafters, closed on eviction. One decode at a time.

    load(net) is a context manager that yields the net's project function. A get() may
    close the drafter an earlier get() returned, so finish that decode first.
    """

    def __init__(self, load, width, *, limit: int = 2, max_stale: int = MAX_STALE):
        if type(limit) is not int or limit < 1 or type(max_stale) is not int or max_stale < 0:
            raise ValueError('expected room for one drafter and a nonnegative staleness bound, both whole numbers')
        self.load, self.width, self.limit, self.max_stale = load, width, limit, max_stale
        self.entries: OrderedDict[tuple[int, ...], _Entry] = OrderedDict()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        with ExitStack() as stack:  # Close every model, even if one of them fails to close.
            while self.entries:
                stack.push(self.entries.popitem()[1].device)

    def _find(self, prompt, window):
        """The matching entry that has missed the fewest tokens, and that count."""
        if window in self.entries:
            entry = self.entries[window]
            entry.end = len(prompt)  # The same tail can end a longer prompt. Extend from there.
            return entry, 0
        matches = []
        for entry in self.entries.values():
            stale = len(prompt) - entry.end
            # Only the window shapes the net, so only the window has to match, at its old position.
            if (0 < stale <= self.max_stale
                    and tuple(prompt[entry.end - len(entry.window):entry.end]) == entry.window):
                matches.append((entry, stale))
        return min(matches, key=lambda match: match[1], default=None)

    def get(self, prompt):
        """The drafter for this prompt: a loaded one if it is recent enough, else a new one."""
        window = tuple(prompt[-WIDTH:])
        found = self._find(prompt, window)
        if found:
            entry, stale = found
            self.entries.move_to_end(entry.window)
            return Drafter(entry.net, entry.project, 'prefix' if stale else 'exact', stale, 0.0, 0.0)
        start = clock()
        net = BranchMLP(prompt, self.width)
        trained = clock()
        while len(self.entries) >= self.limit:  # Free the device model before loading the next.
            self.entries.popitem(last=False)[1].device.close()
        with ExitStack() as device:
            project = device.enter_context(self.load(net))
            loaded = clock()
            self.entries[window] = _Entry(window, len(prompt), net, project, device.pop_all())
        return Drafter(net, project, 'miss', 0, (trained - start) / 1e6, (loaded - trained) / 1e6)
