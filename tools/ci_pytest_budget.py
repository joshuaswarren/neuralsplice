"""One CPU share for the entire python-gates job, not one per pytest pool."""

import os
import sys
from pathlib import Path


def job_workers(host_cpus: int, runner_slots: int, runner_limit: int) -> int:
    # Keel's headroom: keep at least two cores and ceil(10%) for other work.
    reserve = max(2, (host_cpus + 9) // 10)
    return max(1, min(runner_limit, (host_cpus - reserve) // runner_slots))


def setting(name: str, default: int) -> int:
    value = os.environ.get(name, str(default))
    if not value.isascii() or not value.isdecimal() or int(value) < 1:
        raise SystemExit(f"{name} must be a positive integer")
    return int(value)


def runner_limit(cpu_max: Path = Path("/sys/fs/cgroup/cpu.max")) -> int:
    # Affinity and cgroup v2 quota can constrain a runner independently.
    limit = (
        len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    )
    if cpu_max.is_file():
        quota, period = cpu_max.read_text().split()
        if quota != "max":
            limit = min(limit, max(1, int(quota) // int(period)))
    return min(limit, setting("KEEL_ALLOCATED_CPUS", limit))


if __name__ == "__main__":
    # Set these on each runner service, consistently across a shared host.
    # Budget for peak simultaneous jobs, not a racy count of currently busy runners.
    # A container may see only its own CPUs. An explicit host size refers to
    # the whole machine; runner_limit still bounds the share inside the container.
    host = setting("CI_HOST_CPUS", min(os.cpu_count() or 1, 24))
    slots = setting("CI_RUNNER_SLOTS", 3)
    limit = runner_limit()
    workers = job_workers(host, slots, limit)
    print(
        f"pytest: host_cpus={host} runner_slots={slots} runner_limit={limit} workers={workers}",
        file=sys.stderr,
    )
    print(f"workers={workers}")
