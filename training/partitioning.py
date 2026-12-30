"""Allocate recorded shards and row budgets to heterogeneous learners."""

import json
import os


def configured_sizes(total, replicas):
    value = os.environ.get("NYCK_LEARNER_BATCHES")
    if value is None:
        return None
    sizes = json.loads(value)
    if (
        not isinstance(sizes, list)
        or len(sizes) != replicas
        or any(type(size) is not int or size < 1 for size in sizes)
        or sum(sizes) != total
    ):
        raise ValueError("Learner batch sizes must cover the global batch")
    return sizes


def assign_shards(manifest, sizes):
    """Keep every shard exactly once; balance training rows per update."""
    counts = [sum(row["counts"][:7]) for row in manifest]
    assigned = [[] for _ in sizes]
    loads = [0] * len(sizes)
    for shard in sorted(range(len(counts)), key=lambda i: -counts[i]):
        rank = min(
            range(len(sizes)),
            key=lambda i: (loads[i] + counts[shard]) / sizes[i],
        )
        assigned[rank].append(shard)
        loads[rank] += counts[shard]
    if any(not shards for shards in assigned):
        raise ValueError("Every learner needs at least one data shard")
    return [sorted(shards) for shards in assigned]
