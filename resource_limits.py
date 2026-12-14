"""CPU/RAM-aware limits for memory-intensive background workers."""

from __future__ import annotations

import os
from typing import Any


def physical_cpu_count() -> int:
    """Return the physical CPU count, with a portable fallback."""
    try:
        import psutil
        count = psutil.cpu_count(logical=False)
        if count:
            return max(1, int(count))
    except Exception:
        pass
    return max(1, (os.cpu_count() or 2) // 2)


def available_memory_bytes() -> int | None:
    """Return currently available RAM, or None when it cannot be measured."""
    try:
        import psutil
        return max(0, int(psutil.virtual_memory().available))
    except Exception:
        return None


def worker_limits(
    task_count: int,
    requested_workers: int | None = None,
    *,
    memory_per_worker_mb: int = 512,
    reserve_memory_mb: int = 2048,
    memory_fraction: float = 0.35,
    hard_max_workers: int = 12,
) -> dict[str, Any]:
    """Calculate conservative worker and in-flight task limits.

    ``requested_workers`` is an upper bound, not a way to bypass CPU or RAM
    limits. A minimum of one worker is retained so small-memory machines can
    still process work sequentially.
    """
    task_count = max(0, int(task_count))
    physical_cpus = physical_cpu_count()
    requested = max(1, int(requested_workers)) if requested_workers else physical_cpus
    cpu_limit = min(physical_cpus, requested, max(1, int(hard_max_workers)))
    available = available_memory_bytes()
    ram_limit = cpu_limit
    if available is not None:
        available_after_reserve = max(0, available - max(0, reserve_memory_mb) * 1024 * 1024)
        ram_budget = int(available_after_reserve * max(0.05, min(0.80, memory_fraction)))
        per_worker = max(128, int(memory_per_worker_mb)) * 1024 * 1024
        ram_limit = max(1, ram_budget // per_worker)
    worker_count = min(cpu_limit, ram_limit, task_count) if task_count else 0
    max_in_flight = min(task_count, max(worker_count, worker_count * 2)) if worker_count else 0
    return {
        "workers": worker_count,
        "max_in_flight": max_in_flight,
        "physical_cpus": physical_cpus,
        "available_memory_bytes": available,
        "cpu_limit": cpu_limit,
        "ram_limit": ram_limit,
        "memory_per_worker_mb": max(128, int(memory_per_worker_mb)),
    }
