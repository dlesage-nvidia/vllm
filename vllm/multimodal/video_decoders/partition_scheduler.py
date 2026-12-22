# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from threading import Lock

from .partitions import DecodePartition


@dataclass(eq=False)
class _DecodeRequest:
    pending: deque[DecodePartition]
    decode: Callable[[DecodePartition], bool]
    arrival_ns: int
    done: Future[bool] = field(default_factory=Future)
    running: int = 0
    complete_frames: bool = True
    error: BaseException | None = None


class DecodePartitionScheduler:
    """Dispatch the oldest ready video's chunks onto available local workers."""

    def __init__(self, slots: int) -> None:
        self._slots = slots
        self._executor = ThreadPoolExecutor(
            max_workers=slots, thread_name_prefix="nvdec"
        )
        self._lock = Lock()
        self._requests: dict[_DecodeRequest, None] = {}
        self._active = 0
        self._closed = False

    def close(self) -> None:
        with self._lock:
            if self._requests:
                raise RuntimeError("Cannot close a busy video partition scheduler")
            self._closed = True
        self._executor.shutdown()

    def submit(
        self,
        partitions: Sequence[DecodePartition],
        decode: Callable[[DecodePartition], bool],
        *,
        arrival_ns: int,
    ) -> Future[bool]:
        if not partitions:
            raise ValueError("Cannot schedule an empty video partition list")
        request = _DecodeRequest(deque(partitions), decode, arrival_ns)
        with self._lock:
            if self._closed:
                raise RuntimeError("Video partition scheduler is closed")
            request.done.set_running_or_notify_cancel()
            self._requests[request] = None
            self._dispatch()
        return request.done

    def _dispatch(self) -> None:
        while self._requests and self._active < self._slots:
            pending = [request for request in self._requests if request.pending]
            if not pending:
                return
            request = min(pending, key=lambda job: job.arrival_ns)
            partition = request.pending.popleft()
            request.running += 1
            self._active += 1
            self._executor.submit(self._run_partition, request, partition)

    def _run_partition(
        self, request: _DecodeRequest, partition: DecodePartition
    ) -> None:
        error = None
        try:
            complete_frames = request.decode(partition)
        except BaseException as exc:
            error = exc
            complete_frames = False
        with self._lock:
            self._active -= 1
            request.running -= 1
            if not complete_frames:
                request.complete_frames = False
                request.pending.clear()
            if error is not None and request.error is None:
                request.error = error
            if not request.pending and not request.running:
                del self._requests[request]
                if request.error is None:
                    request.done.set_result(request.complete_frames)
                else:
                    request.done.set_exception(request.error)
            self._dispatch()
