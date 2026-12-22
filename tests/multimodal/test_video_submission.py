# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from concurrent.futures import ThreadPoolExecutor
from queue import Queue
from threading import Event

import pytest

from vllm.multimodal.video_decoders.submission import (
    _SubmissionQueue,
    serve_video_submissions,
    video_submission,
)

pytestmark = pytest.mark.cpu_test


def test_shared_queue_dispatches_oldest_eligible_work():
    queue = _SubmissionQueue(slots=2, local_slots=1)
    entered = Queue()
    releases = {pid: Event() for pid in (1, 3, 4)}
    assert queue.acquire(1, 1)
    assert queue.acquire(2, 2)

    def run(pid, arrival):
        if not queue.acquire(pid, arrival):
            return
        try:
            entered.put(pid)
            assert releases[pid].wait(timeout=5)
        finally:
            queue.finish(pid, drained=True)

    with ThreadPoolExecutor(max_workers=3) as executor:
        jobs = []
        try:
            for queued, (pid, arrival) in enumerate(((4, 4), (3, 3), (1, 1)), 1):
                jobs.append(executor.submit(run, pid, arrival))
                with queue.changed:
                    assert queue.changed.wait_for(
                        lambda count=queued: len(queue.waiting) == count, timeout=5
                    )
            queue.finish(2, drained=True)
            assert entered.get(timeout=5) == 3
            queue.finish(1, drained=True)
            assert entered.get(timeout=5) == 1
            releases[1].set()
            assert entered.get(timeout=5) == 4
        except BaseException:
            with queue.changed:
                queue.failed = True
                queue.changed.notify_all()
            raise
        finally:
            for event in releases.values():
                event.set()
        for job in jobs:
            job.result(timeout=5)
    assert queue.active == 0
    assert not queue.active_by_pid
    assert not queue.waiting


def test_submission_permit_requires_a_drain_receipt(tmp_path):
    path = str(tmp_path / "submit")
    with serve_video_submissions(path, slots=1, local_slots=1):
        with (
            pytest.raises(ValueError, match="decoder rejected video"),
            video_submission(path, 1) as drained,
        ):
            drained()
            raise ValueError("decoder rejected video")
        with video_submission(path, 2):
            pass
        with (
            pytest.raises(RuntimeError, match="submission queue unavailable"),
            video_submission(path, 3),
        ):
            pytest.fail("Work was admitted after an ambiguous decoder exit")
