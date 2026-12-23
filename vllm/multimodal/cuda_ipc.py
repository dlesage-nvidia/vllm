# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Single-reader CUDA tensor handoff over a trusted local connection."""

import os
import stat
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from multiprocessing.connection import Client, Connection
from pathlib import Path
from socketserver import BaseRequestHandler, ThreadingUnixStreamServer
from threading import Lock, Thread
from typing import TYPE_CHECKING, cast
from uuid import uuid4

import torch

from vllm.exceptions import RetryableRequestError
from vllm.multimodal.gpu_ipc_memory import (
    MultiModalGPUMemoryLease,
    MultiModalGPUMemoryPool,
)
from vllm.multimodal.inputs import CudaIpcTensor

if TYPE_CHECKING:
    from vllm.config import VllmConfig

_DONE = b"\x01"


def configure_serving_cuda_ipc(config: "VllmConfig", directory: str) -> None:
    from vllm.platforms import current_platform

    model = config.model_config
    mm_config = model.multimodal_config
    parallel = config.parallel_config
    if (
        mm_config is None
        or not set(model.architectures).intersection(
            {
                "NemotronH_Nano_Omni_Reasoning_V3",
                "NemotronH_Super_Omni_Reasoning_V3",
                "NemotronH_Omni_Reasoning_V3",
            }
        )
        or not current_platform.is_cuda()
        or parallel.world_size != 1
        or parallel.data_parallel_size != 1
        or parallel.data_parallel_size_local != 1
        or parallel.data_parallel_backend != "mp"
        or parallel.enable_elastic_ep
        or parallel.distributed_executor_backend != "uni"
    ):
        raise ValueError("--frontend-cuda-ipc requires a supported single-GPU Nemotron")
    if (
        config.cache_config.enable_prefix_caching
        or mm_config.mm_processor_cache_gb != 0
        or mm_config.mm_ipc_gpu_memory_gb <= 0
        or mm_config.enable_mm_embeds
        or mm_config.mm_tensor_ipc != "direct_rpc"
        or config.ec_transfer_config is not None
        or config.kv_transfer_config is not None
        or not mm_config.mm_processor_kwargs
        or mm_config.mm_processor_kwargs.get("device_resize") is not True
    ):
        raise ValueError(
            "--frontend-cuda-ipc requires device_resize, a positive GPU IPC "
            "memory budget, and no caches, disaggregation or MM embeddings"
        )
    media = mm_config.media_io_kwargs or {}
    if (
        media.get("video", {}).get("backend") != "pynvvideocodec"
        or mm_config.get_limit_per_prompt("video") != 1
        or any(mm_config.get_limit_per_prompt(kind) != 0 for kind in ("image", "audio"))
    ):
        raise ValueError(
            "--frontend-cuda-ipc requires one PyNvVideoCodec video per request, "
            "with image and audio disabled"
        )
    _socket_path(Path(directory), bytes(16))
    mm_config.frontend_cuda_ipc_dir = directory


def _socket_path(directory: Path, producer_id: bytes) -> str:
    info = directory.stat(follow_symlinks=False)
    if (
        not directory.is_absolute()
        or not stat.S_ISDIR(info.st_mode)
        or info.st_uid != os.getuid()
        or stat.S_IMODE(info.st_mode) & 0o077
    ):
        raise ValueError("CUDA IPC requires a private server-owned directory")
    return str(directory / producer_id.hex())


def require_private_engine_socket(directory: str, address: str) -> None:
    prefix = f"ipc://{directory}/"
    name = address.removeprefix(prefix)
    if name == address or name in {"", ".", ".."} or "/" in name:
        raise ValueError("Video CUDA IPC requires a private local engine socket")


@dataclass(slots=True)
class _Offer:
    pixels: torch.Tensor
    lease: MultiModalGPUMemoryLease
    ready: torch.cuda.Event
    expires: float
    claimed: bool = False


class CudaIpcProducer:
    """Own each export and its byte reservation through the reader's receipt.

    Tickets, not imported tensors, can be relayed between processes. An offer
    can expire before it is claimed. Once exported, an ambiguous outcome
    poisons the producer and must not return credit or free the allocation.
    """

    def __init__(
        self, pool: MultiModalGPUMemoryPool, *, offer_timeout: float = 120.0
    ) -> None:
        self.producer_id = uuid4().bytes
        self._pool = pool
        self._offer_timeout = offer_timeout
        self._offers: dict[bytes, _Offer] = {}
        self._lock = Lock()
        self._failed = False

    def _check_alive(self) -> None:
        if self._failed:
            raise RuntimeError("CUDA IPC consumer was lost; restart the server")

    def is_healthy(self) -> bool:
        with self._lock:
            return not self._failed

    def _reap_expired(self, now: float) -> None:
        for ticket in tuple(self._offers):
            offer = self._offers[ticket]
            if not offer.claimed and offer.expires <= now and offer.ready.query():
                del self._offers[ticket]
                lease = offer.lease
                del offer
                lease.release()

    def reserve(self, nbytes: int, *, timeout: float = 0) -> MultiModalGPUMemoryLease:
        """Obtain credit before allocating the result, with optional backpressure."""
        with self._lock:
            self._check_alive()
            self._reap_expired(time.monotonic())
        try:
            lease = self._pool.acquire(nbytes, timeout=timeout)
        except TimeoutError as error:
            raise RetryableRequestError(str(error)) from error
        with self._lock:
            if self._failed:
                lease.release()
                self._check_alive()
        return lease

    def publish(
        self, pixels: torch.Tensor, lease: MultiModalGPUMemoryLease
    ) -> CudaIpcTensor:
        """Publish an owned output on its producing stream; take the lease."""
        if (
            not pixels.is_cuda
            or pixels.dtype != torch.uint8
            or not pixels.is_contiguous()
            or not 0 < pixels.untyped_storage().nbytes() <= lease.nbytes
        ):
            raise ValueError("CUDA IPC requires a contiguous, reserved uint8 output")
        ready = torch.cuda.Event()
        ready.record(torch.cuda.current_stream(pixels.device))
        with self._lock:
            self._check_alive()
            ref = CudaIpcTensor(self.producer_id, uuid4().bytes, tuple(pixels.shape))
            self._offers[ref.ticket] = _Offer(
                pixels, lease, ready, time.monotonic() + self._offer_timeout
            )
            return ref

    def cancel(self, ref: CudaIpcTensor) -> bool:
        """Discard only if no reader can have received a memory handle."""
        with self._lock:
            offer = self._offers.get(ref.ticket)
            if offer is None or offer.claimed:
                return False
            offer.expires = 0.0
            del offer
            self._reap_expired(time.monotonic())
            return True

    def serve(self, connection: Connection) -> None:
        """Handle one claim on a private, same-host peer connection."""
        with connection:
            if not connection.poll(5):
                return
            ticket = connection.recv_bytes(16)
            with self._lock:
                now = time.monotonic()
                self._reap_expired(now)
                offer = self._offers.get(ticket)
                rejected = (
                    self._failed
                    or offer is None
                    or offer.claimed
                    or offer.expires <= now
                )
                if not rejected and offer is not None:
                    offer.claimed = True
            if rejected or offer is None:
                connection.send(None)
                return
            try:
                offer.ready.synchronize()
                connection.send(offer.pixels)
                if (
                    not connection.poll(300)
                    or connection.recv_bytes(len(_DONE)) != _DONE
                ):
                    raise RuntimeError("Invalid CUDA IPC completion receipt")
            except BaseException:
                with self._lock:
                    self._failed = True
                raise
            with self._lock:
                del self._offers[ticket]
                lease = offer.lease
                del offer
                lease.release()


class _CudaIpcRequest(BaseRequestHandler):
    def handle(self) -> None:
        server = cast(CudaIpcServer, self.server)
        server.producer.serve(Connection(self.request.detach()))


class CudaIpcServer(ThreadingUnixStreamServer):
    """Expose a decoder owner's exports in the serving process group's directory."""

    daemon_threads = True

    def __init__(self, directory: Path, producer: CudaIpcProducer) -> None:
        self.producer = producer
        self._address = _socket_path(directory, producer.producer_id)
        super().__init__(self._address, _CudaIpcRequest)
        self._thread = Thread(target=self.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self.shutdown()
        self._thread.join()
        self.server_close()
        Path(self._address).unlink(missing_ok=True)


class CudaIpcConsumer:
    """Read an export on the current stream and acknowledge it off-thread."""

    def __init__(self, directory: Path) -> None:
        self._directory = directory
        self._completion = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="cuda-ipc-completion"
        )

    def consume(
        self,
        ref: CudaIpcTensor,
        read: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        """Run one same-stream operation returning an independently owned result."""
        connection = Client(_socket_path(self._directory, ref.producer_id), "AF_UNIX")
        submitted = False
        try:
            connection.send_bytes(ref.ticket)
            retained = [connection.recv()]
            if not isinstance(retained[0], torch.Tensor):
                raise RuntimeError("CUDA IPC ticket is unavailable or has expired")
            stream = torch.cuda.current_stream(retained[0].device)
            try:
                if retained[0].device.index != torch.accelerator.current_device_index():
                    raise ValueError("CUDA IPC pixels must be on the model device")
                if (
                    retained[0].shape != ref.shape
                    or retained[0].dtype != torch.uint8
                    or not retained[0].is_contiguous()
                ):
                    raise ValueError("Unexpected CUDA IPC pixel layout")
                result = read(retained[0])
                if result.untyped_storage().data_ptr() == (
                    retained[0].untyped_storage().data_ptr()
                ):
                    raise ValueError("CUDA IPC results must not retain the input")
            finally:
                done = torch.cuda.Event()
                done.record(stream)
                self._completion.submit(self._acknowledge, connection, done, retained)
                submitted = True
        finally:
            if not submitted:
                connection.close()
        return result

    @staticmethod
    def _acknowledge(
        connection: Connection, done: torch.cuda.Event, retained: list[torch.Tensor]
    ) -> None:
        with connection:
            done.synchronize()
            retained.clear()
            connection.send_bytes(_DONE)

    def close(self) -> None:
        self._completion.shutdown()
