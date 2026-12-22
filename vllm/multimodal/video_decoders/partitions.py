# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from bisect import bisect_right
from collections.abc import Sequence
from typing import NamedTuple


class DecodePartition(NamedTuple):
    start: int
    stop: int


def _partition_capacity(weights: list[int], partitions: int) -> int:
    lower, upper = max(weights), sum(weights)
    while lower < upper:
        capacity = (lower + upper) // 2
        used, needed = 0, 1
        for weight in weights:
            if used + weight > capacity:
                used = 0
                needed += 1
            used += weight
        if needed <= partitions:
            upper = capacity
        else:
            lower = capacity + 1
    return lower


def plan_decode_partitions(
    frame_indices: Sequence[int],
    keyframes: Sequence[int],
    total_frames: int,
    max_partitions: int,
) -> tuple[DecodePartition, ...]:
    """Partition the original sample list without splitting a sampled GOP.

    Minimize the largest contiguous chunk's cost. The decode-work proxy counts
    frames from each sampled GOP's anchor through its last requested frame;
    it is not a predictor of elapsed time. Keep one chunk when the index cannot
    establish usable split points or the sample list repeats indices. Workers
    use exact indexed reads on the original source, not remuxed byte ranges.
    """
    if max_partitions < 1:
        raise ValueError("max_partitions must be positive")
    if not frame_indices:
        return ()
    serial = (DecodePartition(0, len(frame_indices)),)
    if (
        max_partitions == 1
        or len(frame_indices) < 2
        or len(keyframes) < 2
        or keyframes[0] != 0
        or keyframes[-1] >= total_frames
        or any(left >= right for left, right in zip(keyframes, keyframes[1:]))
        or frame_indices[0] < 0
        or frame_indices[-1] >= total_frames
        or any(left >= right for left, right in zip(frame_indices, frame_indices[1:]))
    ):
        return serial

    starts = [0]
    weights = []
    anchor = 0
    for position, frame in enumerate(frame_indices):
        current = bisect_right(keyframes, frame, lo=anchor) - 1
        if position and current != anchor:
            weights.append(frame_indices[position - 1] - keyframes[anchor] + 1)
            starts.append(position)
        anchor = current
    weights.append(frame_indices[-1] - keyframes[anchor] + 1)
    remaining = min(max_partitions, len(weights))
    if remaining == 1:
        return serial

    capacity = _partition_capacity(weights, remaining)
    partitions = []
    start, cost = 0, 0
    for group, weight in enumerate(weights):
        if cost and (cost + weight > capacity or len(weights) - group == remaining - 1):
            partitions.append(DecodePartition(start, starts[group]))
            start, cost = starts[group], 0
            remaining -= 1
        cost += weight
    partitions.append(DecodePartition(start, len(frame_indices)))
    return tuple(partitions)
