"""Worker-count resolution for parallel metadata operations."""

import os
from typing import Optional


_MAX_AUTO_WORKERS = 8


def resolve_num_workers(num_workers: Optional[int], n_tasks: int) -> int:
    """Number of worker threads (1 = sequential, no pool).

    Args:
        num_workers: explicit count (values < 1 become 1); None picks ``min(n_tasks, cpu_count, 8)``.
        n_tasks: number of parallelizable tasks.
    """
    if n_tasks <= 1:
        return 1
    if num_workers is not None:
        return max(1, int(num_workers))
    cpus = os.cpu_count() or 1
    return max(1, min(n_tasks, cpus, _MAX_AUTO_WORKERS))
