# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import multiprocessing as mp
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

import vllm.multimodal.image_decoders.nvimagecodec as nvcodec
from vllm.config.multimodal import MultiModalConfig
from vllm.exceptions import RetryableRequestError
from vllm.multimodal.cuda_ipc import CudaIpcConsumer, CudaIpcProducer, CudaIpcServer
from vllm.multimodal.gpu_ipc_memory import (
    MultiModalGPUMemoryPool,
    get_mm_gpu_ipc_pool,
    maybe_init_mm_gpu_ipc_pool,
    reserve_mm_ipc_gpu_memory,
    set_mm_gpu_ipc_pool,
)
from vllm.multimodal.video_decoders import PYNVVIDEOCODEC_VIDEO_BACKEND
from vllm.multimodal.video_decoders.pynvvideocodec import (
    PYNVVIDEOCODEC_CUDA_CONTEXT_BYTES,
    PYNVVIDEOCODEC_DECODER_GPU_MEMORY_BYTES,
    _pynv_decoder_pool,
    get_pynvvideocodec_decoder_gpu_memory_bytes,
)
from vllm.utils.math_utils import cdiv
from vllm.utils.mem_constants import GiB_bytes

NVDEC_ENGINES = 7


def test_ipc_reservation_can_wait_without_blocking_producer():
    pool = MultiModalGPUMemoryPool(1024)
    producer = CudaIpcProducer(pool)
    waiting = threading.Event()

    def reserve():
        waiting.set()
        return producer.reserve(1024, timeout=5)

    with ThreadPoolExecutor(max_workers=2) as executor:
        lease = producer.reserve(1024)
        pending = executor.submit(reserve)
        try:
            assert waiting.wait(timeout=2)
            assert executor.submit(producer.is_healthy).result(timeout=2)
            assert not pending.done()
        finally:
            lease.release()
        with pending.result(timeout=2):
            assert pool.available_bytes == 0
    assert pool.available_bytes == 1024


def test_decode_workspace_credit_returns_while_output_is_still_leased():
    pool = MultiModalGPUMemoryPool(1024)
    producer = CudaIpcProducer(pool)
    first = producer.reserve(768)
    with pytest.raises(RetryableRequestError, match="budget is exhausted"):
        producer.reserve(768)

    first.shrink(256)
    with producer.reserve(768):
        assert pool.available_bytes == 0
        assert first.nbytes == 256
        with pytest.raises(ValueError, match="shrink"):
            first.shrink(257)
        assert pool.available_bytes == 0
        first.release()
        first.release()
        assert pool.available_bytes == 256

    assert pool.available_bytes == pool.total_bytes


def _consume_ipc_pixels(directory, ticket, reading, finish, results):
    consumer = CudaIpcConsumer(directory)

    def read(pixels: torch.Tensor) -> torch.Tensor:
        assert pixels.is_cuda
        reading.set()
        assert finish.wait(30)
        return pixels.sum()

    try:
        with torch.cuda.stream(torch.cuda.Stream()):
            result = consumer.consume(ticket, read)
        results.put(result.item())
    finally:
        consumer.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("reader_exits", [False, True])
def test_cuda_ipc_lease_requires_remote_completion(tmp_path, reader_exits):
    ctx = mp.get_context("spawn")
    reading, finish = ctx.Event(), ctx.Event()
    results = ctx.Queue()
    pool = MultiModalGPUMemoryPool(256)
    producer = CudaIpcProducer(pool)
    lease = producer.reserve(256)
    with torch.cuda.stream(torch.cuda.Stream()):
        ticket = producer.publish(
            torch.arange(256, dtype=torch.uint8, device="cuda"), lease
        )
    process = ctx.Process(
        target=_consume_ipc_pixels,
        args=(tmp_path, ticket, reading, finish, results),
    )
    tmp_path.chmod(0o700)
    server = CudaIpcServer(tmp_path, producer)
    process.start()
    try:
        assert reading.wait(30)
        assert pool.available_bytes == 0
        assert not producer.cancel(ticket)
        with pytest.raises(RetryableRequestError, match="budget is exhausted"):
            producer.reserve(256)
        if reader_exits:
            process.kill()
            process.join(timeout=10)
            assert not process.is_alive()
            deadline = time.monotonic() + 10
            while producer.is_healthy():
                assert time.monotonic() < deadline
                time.sleep(0.01)
            with pytest.raises(RuntimeError, match="restart the server"):
                producer.reserve(256)
            assert pool.available_bytes == 0
            return
        finish.set()
        assert results.get(timeout=30) == sum(range(256))
        with pool.acquire(256, timeout=30):
            assert pool.available_bytes == 0
        assert pool.available_bytes == 256
    finally:
        if not reader_exits:
            finish.set()
        process.join(timeout=10)
        if process.is_alive():
            process.kill()
            process.join(timeout=10)
        server.close()
        results.close()
    assert process.exitcode == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_cuda_ipc_discard_of_unclaimed_ticket_returns_credit():
    pool = MultiModalGPUMemoryPool(256)
    producer = CudaIpcProducer(pool)
    lease = producer.reserve(256)
    ticket = producer.publish(torch.zeros(256, device="cuda", dtype=torch.uint8), lease)
    torch.cuda.current_stream().synchronize()
    assert producer.cancel(ticket)
    assert pool.available_bytes == 256


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_cuda_ipc_unclaimed_expiry_returns_credit():
    pool = MultiModalGPUMemoryPool(256)
    producer = CudaIpcProducer(pool, offer_timeout=0)
    producer.publish(
        torch.zeros(256, device="cuda", dtype=torch.uint8), producer.reserve(256)
    )
    torch.cuda.current_stream().synchronize()
    with producer.reserve(256):
        assert pool.available_bytes == 0


@pytest.fixture(autouse=True)
def restore_decoder_pool(monkeypatch: pytest.MonkeyPatch):
    for name in ("max_slots", "api_process_count"):
        monkeypatch.setattr(_pynv_decoder_pool, name, getattr(_pynv_decoder_pool, name))


@pytest.fixture
def nvdec_engines(monkeypatch: pytest.MonkeyPatch):
    nvc = types.SimpleNamespace(
        GetDecoderCaps=lambda device: {"num_decoder_engines": NVDEC_ENGINES}
    )
    monkeypatch.setitem(sys.modules, "PyNvVideoCodec", nvc)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)


def _mm_config(
    *,
    mm_ipc_gpu_memory_gb: float = 0,
    video_backend: str | None = None,
    hw_decoders: int | None = None,
    max_width: int | None = None,
    max_height: int | None = None,
) -> MultiModalConfig:
    video_kwargs: dict[str, object] = (
        {} if video_backend is None else {"video_backend": video_backend}
    )
    if hw_decoders is not None:
        video_kwargs["hw_decoders"] = hw_decoders
    if max_width is not None:
        video_kwargs["max_width"] = max_width
    if max_height is not None:
        video_kwargs["max_height"] = max_height

    return MultiModalConfig(
        mm_ipc_gpu_memory_gb=mm_ipc_gpu_memory_gb,
        media_io_kwargs={"video": video_kwargs} if video_kwargs else {},
    )


def _pynvvideocodec_decoder_budget(
    api_process_count: int = 1,
    hw_decoders: int | None = None,
    max_width: int | None = None,
    max_height: int | None = None,
) -> int:
    if hw_decoders is None:
        hw_decoders = cdiv(NVDEC_ENGINES, api_process_count)
    return api_process_count * (
        get_pynvvideocodec_decoder_gpu_memory_bytes(max_width, max_height) * hw_decoders
        + PYNVVIDEOCODEC_CUDA_CONTEXT_BYTES
    )


def test_acquire_release_accounting():
    pool = MultiModalGPUMemoryPool(total_bytes=100)
    assert pool.available_bytes == 100

    lease = pool.acquire(40)
    assert pool.available_bytes == 60

    lease.release()
    assert pool.available_bytes == 100


def test_acquire_too_large_raises():
    pool = MultiModalGPUMemoryPool(total_bytes=100)
    with pytest.raises(ValueError):
        pool.acquire(101)
    # Nothing should have been reserved.
    assert pool.available_bytes == 100


def test_negative_acquire_raises():
    pool = MultiModalGPUMemoryPool(total_bytes=100)
    with pytest.raises(ValueError):
        pool.acquire(-1)


def test_double_release_is_noop():
    pool = MultiModalGPUMemoryPool(total_bytes=100)
    lease = pool.acquire(50)
    lease.release()
    assert pool.available_bytes == 100
    # Releasing again must not inflate the pool past its capacity.
    lease.release()
    assert pool.available_bytes == 100


def test_context_manager_releases_on_exception():
    pool = MultiModalGPUMemoryPool(total_bytes=100)
    with pytest.raises(RuntimeError), pool.acquire(50):
        assert pool.available_bytes == 50
        raise RuntimeError("boom")
    assert pool.available_bytes == 100


def test_acquire_blocks_until_release():
    pool = MultiModalGPUMemoryPool(total_bytes=100)
    first = pool.acquire(80)

    acquired = threading.Event()

    def waiter():
        # Needs 50 bytes but only 20 are free; must block until `first`
        # is released.
        with pool.acquire(50):
            acquired.set()

    t = threading.Thread(target=waiter)
    t.start()

    # The waiter cannot proceed yet.
    assert not acquired.wait(timeout=0.2)

    # Releasing the first lease frees enough budget to unblock the waiter.
    first.release()
    assert acquired.wait(timeout=2.0)
    t.join(timeout=2.0)
    assert not t.is_alive()
    assert pool.available_bytes == 100


def test_concurrent_acquires_serialize():
    pool = MultiModalGPUMemoryPool(total_bytes=100)
    # Each task needs 60 bytes, so only one can hold the budget at a time.
    in_section = []
    max_concurrent = 0
    lock = threading.Lock()

    def task():
        nonlocal max_concurrent
        with pool.acquire(60):
            with lock:
                in_section.append(1)
                max_concurrent = max(max_concurrent, len(in_section))
            time.sleep(0.05)
            with lock:
                in_section.pop()

    threads = [threading.Thread(target=task) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
        assert not t.is_alive()

    assert max_concurrent == 1
    assert pool.available_bytes == 100


def test_zero_total_bytes_rejected():
    with pytest.raises(ValueError):
        MultiModalGPUMemoryPool(total_bytes=0)


def test_global_pool_accessor():
    try:
        assert maybe_init_mm_gpu_ipc_pool(0) is None
        assert get_mm_gpu_ipc_pool() is None

        pool = maybe_init_mm_gpu_ipc_pool(2)
        assert pool is not None
        assert get_mm_gpu_ipc_pool() is pool
        assert pool.total_bytes == 2 * GiB_bytes
    finally:
        set_mm_gpu_ipc_pool(None)


def test_global_pool_splits_budget_across_api_processes():
    try:
        pool = maybe_init_mm_gpu_ipc_pool(2, api_process_count=4)
        assert pool is not None
        assert get_mm_gpu_ipc_pool() is pool
        assert pool.total_bytes == GiB_bytes // 2
    finally:
        set_mm_gpu_ipc_pool(None)


def test_global_pool_rejects_invalid_api_process_count():
    with pytest.raises(ValueError):
        maybe_init_mm_gpu_ipc_pool(2, api_process_count=0)


@pytest.mark.parametrize("video_backend", [None, "opencv"])
def test_reserve_mm_ipc_gpu_memory_raw_frame_budget_only(
    monkeypatch: pytest.MonkeyPatch,
    video_backend: str | None,
):
    monkeypatch.setenv("VLLM_VIDEO_LOADER_BACKEND", "opencv")
    mm_config = _mm_config(
        mm_ipc_gpu_memory_gb=0.25,
        video_backend=video_backend,
    )

    assert reserve_mm_ipc_gpu_memory(GiB_bytes, mm_config) == int(0.75 * GiB_bytes)


@pytest.mark.usefixtures("nvdec_engines")
def test_reserve_mm_ipc_gpu_memory_includes_pynvvideocodec_decoder_budget(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("VLLM_VIDEO_LOADER_BACKEND", "opencv")
    mm_config = _mm_config(
        mm_ipc_gpu_memory_gb=0.25,
        video_backend=PYNVVIDEOCODEC_VIDEO_BACKEND,
    )
    available_bytes = 64 * GiB_bytes

    assert reserve_mm_ipc_gpu_memory(available_bytes, mm_config) == (
        available_bytes - int(0.25 * GiB_bytes) - _pynvvideocodec_decoder_budget()
    )


@pytest.mark.usefixtures("nvdec_engines")
def test_reserve_mm_ipc_gpu_memory_uses_env_video_backend(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("VLLM_VIDEO_LOADER_BACKEND", PYNVVIDEOCODEC_VIDEO_BACKEND)
    available_bytes = 64 * GiB_bytes

    assert reserve_mm_ipc_gpu_memory(available_bytes, _mm_config()) == (
        available_bytes - _pynvvideocodec_decoder_budget()
    )


@pytest.mark.usefixtures("nvdec_engines")
def test_reserve_mm_ipc_gpu_memory_scales_decoder_budget_by_api_servers(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("VLLM_VIDEO_LOADER_BACKEND", PYNVVIDEOCODEC_VIDEO_BACKEND)
    available_bytes = 64 * GiB_bytes

    assert reserve_mm_ipc_gpu_memory(
        available_bytes,
        _mm_config(),
        api_process_count=3,
    ) == available_bytes - _pynvvideocodec_decoder_budget(api_process_count=3)


def test_reserve_mm_ipc_gpu_memory_uses_configured_hw_decoders(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("VLLM_VIDEO_LOADER_BACKEND", "opencv")
    available_bytes = 64 * GiB_bytes
    mm_config = _mm_config(
        video_backend=PYNVVIDEOCODEC_VIDEO_BACKEND,
        hw_decoders=3,
    )

    assert reserve_mm_ipc_gpu_memory(available_bytes, mm_config) == (
        available_bytes - _pynvvideocodec_decoder_budget(hw_decoders=3)
    )


@pytest.mark.usefixtures("nvdec_engines")
def test_reserve_mm_ipc_gpu_memory_scales_for_configured_decoder_dimensions(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("VLLM_VIDEO_LOADER_BACKEND", "opencv")
    available_bytes = 64 * GiB_bytes
    max_width = 7680
    max_height = 4320
    mm_config = _mm_config(
        video_backend=PYNVVIDEOCODEC_VIDEO_BACKEND,
        max_width=max_width,
        max_height=max_height,
    )

    assert reserve_mm_ipc_gpu_memory(available_bytes, mm_config) == (
        available_bytes
        - _pynvvideocodec_decoder_budget(
            max_width=max_width,
            max_height=max_height,
        )
    )
    assert (
        get_pynvvideocodec_decoder_gpu_memory_bytes(max_width, max_height)
        > PYNVVIDEOCODEC_DECODER_GPU_MEMORY_BYTES
    )


@pytest.mark.usefixtures("nvdec_engines")
def test_frontend_decoder_slots_match_reservation(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VLLM_VIDEO_LOADER_BACKEND", PYNVVIDEOCODEC_VIDEO_BACKEND)
    monkeypatch.setattr(_pynv_decoder_pool, "max_slots", None)
    maybe_init_mm_gpu_ipc_pool(0, api_process_count=3)
    _pynv_decoder_pool.configure(None)
    hw_decoders = _pynv_decoder_pool.max_slots

    assert hw_decoders == 3  # 7 NVDEC engines over 3 API servers, rounded up
    assert reserve_mm_ipc_gpu_memory(
        64 * GiB_bytes, _mm_config(), api_process_count=3
    ) == 64 * GiB_bytes - _pynvvideocodec_decoder_budget(3, hw_decoders)


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "api_process_count,workspace,reserved_bytes",
    [(1, None, 2_465_685_504), (4, 640, 1_391_943_680)],
)
def test_nvimagecodec_batch_cap_reservation(
    monkeypatch: pytest.MonkeyPatch,
    api_process_count: int,
    workspace: int | None,
    reserved_bytes: int,
):
    monkeypatch.setattr(nvcodec, "ensure_nvimagecodec_available", lambda: None)
    monkeypatch.setenv("VLLM_VIDEO_LOADER_BACKEND", "opencv")
    mm_config = MultiModalConfig(
        media_io_kwargs={
            "image": {
                "backend": "nvimagecodec",
                "batch_cap": 1,
                "workspace_reservation_mib": workspace,
            }
        }
    )
    assert (
        reserve_mm_ipc_gpu_memory(
            16 * GiB_bytes, mm_config, api_process_count=api_process_count
        )
        == 16 * GiB_bytes - reserved_bytes
    )


def test_nvimagecodec_memory_reservations(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        "vllm.multimodal.image_decoders.nvimagecodec.ensure_nvimagecodec_available",
        lambda: None,
    )
    monkeypatch.setenv("VLLM_VIDEO_LOADER_BACKEND", "opencv")
    available_bytes = 16 * GiB_bytes
    api_process_count = 2
    reserved = (
        nvcodec.get_nvimagecodec_non_context_bytes()
        + nvcodec.NVIMAGECODEC_CUDA_CONTEXT_BYTES
    )
    mm_config = MultiModalConfig(media_io_kwargs={"image": {"backend": "nvimagecodec"}})
    assert reserve_mm_ipc_gpu_memory(
        available_bytes,
        mm_config,
        api_process_count=api_process_count,
    ) == (available_bytes - reserved)


@pytest.mark.cpu_test
@pytest.mark.parametrize("with_video", [False, True])
def test_shared_image_reservation_counts_one_owner(monkeypatch, with_video):
    monkeypatch.setattr(nvcodec, "ensure_nvimagecodec_available", lambda: None)
    monkeypatch.setenv("VLLM_VIDEO_LOADER_BACKEND", "opencv")
    media_kwargs = {"image": {"backend": "nvimagecodec"}}
    expected = (
        nvcodec.get_nvimagecodec_non_context_bytes()
        + nvcodec.NVIMAGECODEC_CUDA_CONTEXT_BYTES
    )
    if with_video:
        media_kwargs["video"] = {"backend": "deepstream"}
        expected += 4 * (
            PYNVVIDEOCODEC_DECODER_GPU_MEMORY_BYTES + PYNVVIDEOCODEC_CUDA_CONTEXT_BYTES
        )
    config = MultiModalConfig(media_io_kwargs=media_kwargs)
    assert (
        reserve_mm_ipc_gpu_memory(16 * GiB_bytes, config, api_process_count=4)
        == 16 * GiB_bytes - expected
    )


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("api_process_count", "reserved_bytes"),
    [(1, 2_337_505_280), (4, 2_337_505_280)],
)
def test_nvimagecodec_calibrated_workspace_reservation(
    monkeypatch: pytest.MonkeyPatch, api_process_count: int, reserved_bytes: int
):
    monkeypatch.setattr(
        "vllm.multimodal.image_decoders.nvimagecodec.ensure_nvimagecodec_available",
        lambda: None,
    )
    monkeypatch.setenv("VLLM_VIDEO_LOADER_BACKEND", "opencv")
    mm_config = MultiModalConfig(
        media_io_kwargs={
            "image": {"backend": "nvimagecodec", "workspace_reservation_mib": 640}
        }
    )
    assert (
        reserve_mm_ipc_gpu_memory(
            16 * GiB_bytes, mm_config, api_process_count=api_process_count
        )
        == 16 * GiB_bytes - reserved_bytes
    )
