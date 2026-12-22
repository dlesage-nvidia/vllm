# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import socket
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from socketserver import BaseRequestHandler, ThreadingUnixStreamServer
from struct import Struct
from threading import Condition, Thread
from typing import cast

_ARRIVAL = Struct("!Q")
_CREDENTIALS = Struct("iII")
SUBMISSION_SOCKET = "video-submit"


@dataclass(eq=False)
class _Ticket:
    pid: int
    arrival_ns: int


class _SubmissionQueue:
    def __init__(self, slots: int, local_slots: int) -> None:
        self.slots = slots
        self.local_slots = local_slots
        self.active = 0
        self.active_by_pid: Counter[int] = Counter()
        self.waiting: dict[_Ticket, None] = {}
        self.changed = Condition()
        self.failed = False

    def _next(self) -> _Ticket | None:
        if self.active >= self.slots:
            return None
        return min(
            (
                ticket
                for ticket in self.waiting
                if self.active_by_pid[ticket.pid] < self.local_slots
            ),
            key=lambda ticket: ticket.arrival_ns,
            default=None,
        )

    def acquire(self, pid: int, arrival_ns: int) -> bool:
        ticket = _Ticket(pid, arrival_ns)
        with self.changed:
            self.waiting[ticket] = None
            self.changed.notify_all()
            self.changed.wait_for(lambda: self.failed or self._next() is ticket)
            del self.waiting[ticket]
            if self.failed:
                return False
            self.active += 1
            self.active_by_pid[pid] += 1
            self.changed.notify_all()
            return True

    def finish(self, pid: int, drained: bool) -> None:
        with self.changed:
            if drained:
                self.active -= 1
                self.active_by_pid[pid] -= 1
                if not self.active_by_pid[pid]:
                    del self.active_by_pid[pid]
            else:
                self.failed = True
            self.changed.notify_all()


class _SubmissionHandler(BaseRequestHandler):
    def handle(self) -> None:
        queue = cast("_SubmissionServer", self.server).submission_queue
        try:
            data = self.request.recv(_ARRIVAL.size, socket.MSG_WAITALL)
            if len(data) != _ARRIVAL.size:
                return
            (arrival_ns,) = _ARRIVAL.unpack(data)
            pid, _, _ = _CREDENTIALS.unpack(
                self.request.getsockopt(
                    socket.SOL_SOCKET, socket.SO_PEERCRED, _CREDENTIALS.size
                )
            )
            if not queue.acquire(pid, arrival_ns):
                return
            drained = True
            try:
                self.request.sendall(b"G")
                drained = False
                drained = self.request.recv(1) == b"R"
            finally:
                queue.finish(pid, drained)
            if drained:
                self.request.sendall(b"K")
        except OSError:
            return


class _SubmissionServer(ThreadingUnixStreamServer):
    daemon_threads = True
    request_queue_size = 128

    def __init__(self, path: str, slots: int, local_slots: int) -> None:
        self.submission_queue = _SubmissionQueue(slots, local_slots)
        super().__init__(path, _SubmissionHandler)


@contextmanager
def serve_video_submissions(path: str, slots: int, local_slots: int):
    """Run the serving instance's shared NVDEC submission queue."""
    with _SubmissionServer(path, slots, local_slots) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield
        finally:
            with server.submission_queue.changed:
                server.submission_queue.failed = True
                server.submission_queue.changed.notify_all()
            server.shutdown()
            thread.join()


@contextmanager
def video_submission(path: str, arrival_ns: int):
    """Hold a submission permit until the decoder stream has been drained."""
    drained = False

    def mark_drained():
        nonlocal drained
        drained = True

    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.connect(path)
        connection.sendall(_ARRIVAL.pack(arrival_ns))
        if connection.recv(1) != b"G":
            raise RuntimeError("NVDEC submission queue unavailable; restart the server")
        try:
            yield mark_drained
        finally:
            if drained:
                connection.sendall(b"R")
                if connection.recv(1) != b"K":
                    raise RuntimeError(
                        "NVDEC submission permit lost its release receipt"
                    )
