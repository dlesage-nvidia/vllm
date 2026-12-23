# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import threading
from queue import Queue

import pytest

from vllm.multimodal.video_decoders.partition_scheduler import DecodePartitionScheduler
from vllm.multimodal.video_decoders.partitions import DecodePartition

pytestmark = pytest.mark.cpu_test


def test_parallel_decode_prioritizes_oldest_frontend_arrival():
    scheduler = DecodePartitionScheduler(2)
    entered: Queue[tuple[str, int]] = Queue()
    parts = tuple(DecodePartition(offset, offset + 1) for offset in range(4))
    gates = {
        (video, part.start): threading.Event()
        for video in ("older", "newer")
        for part in parts
    }

    def decode(video, part):
        key = (video, part.start)
        entered.put(key)
        assert gates[key].wait(timeout=5)
        return True

    release = threading.Event()
    running = scheduler.submit(
        parts[:2], lambda part: release.wait(timeout=5), arrival_ns=1
    )
    newer = scheduler.submit(
        parts[:1], lambda part: decode("newer", part), arrival_ns=3
    )
    older = scheduler.submit(parts, lambda part: decode("older", part), arrival_ns=2)
    try:
        release.set()
        assert {entered.get(timeout=5), entered.get(timeout=5)} == {
            ("older", 0),
            ("older", 1),
        }
        gates["older", 0].set()
        assert entered.get(timeout=5) == ("older", 2)
        gates["older", 2].set()
        assert entered.get(timeout=5) == ("older", 3)
        gates["older", 3].set()
        assert entered.get(timeout=5) == ("newer", 0)
    finally:
        release.set()
        for gate in gates.values():
            gate.set()
        assert running.result(timeout=5)
        assert older.result(timeout=5)
        assert newer.result(timeout=5)
        scheduler.close()


@pytest.mark.parametrize("throws", [False, True])
def test_parallel_decode_drains_in_flight_chunks_before_returning_failure(throws):
    scheduler = DecodePartitionScheduler(2)
    release_failure = threading.Event()
    release_sibling = threading.Event()
    parts = tuple(DecodePartition(offset, offset + 1) for offset in range(3))

    def decode(part):
        if part.start == 0:
            assert release_failure.wait(timeout=5)
            if throws:
                raise ValueError("test decode failure")
            return False
        assert part.start == 1
        assert release_sibling.wait(timeout=5)
        return True

    failed = scheduler.submit(parts, decode, arrival_ns=1)
    other = scheduler.submit(parts[:1], lambda part: True, arrival_ns=2)
    try:
        release_failure.set()
        assert other.result(timeout=5)
        assert not failed.done()
    finally:
        release_sibling.set()
        if throws:
            with pytest.raises(ValueError, match="test decode failure"):
                failed.result(timeout=5)
        else:
            assert failed.result(timeout=5) is False
        scheduler.close()
