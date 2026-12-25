# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
import tempfile
import threading
from collections.abc import Callable
from contextlib import contextmanager, suppress
from functools import lru_cache
from pathlib import Path
from time import monotonic_ns
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple

import numpy as np
import numpy.typing as npt

from vllm.logger import init_logger
from vllm.utils.mem_constants import MiB_bytes

from .base import (
    PYNVVIDEOCODEC_DEFAULT_HW_DECODERS,
    VideoSourceMetadata,
    VideoTargetMetadata,
    charge_sampled_frames,
    check_frame_pixel_limit,
)
from .local_snapshot import LocalVideoSnapshot
from .partition_scheduler import DecodePartitionScheduler
from .partitions import DecodePartition, plan_decode_partitions

if TYPE_CHECKING:
    import torch

    from vllm.multimodal.cuda_ipc import CudaIpcProducer
    from vllm.multimodal.inputs import CudaIpcTensor

logger = init_logger(__name__)


class FrontendVideoIpc(NamedTuple):
    producer: "CudaIpcProducer"
    frame_size: Callable[[int, int], tuple[int, int]]


_frontend_ipc: FrontendVideoIpc | None = None


@contextmanager
def frontend_pynv_cuda_ipc(
    directory: str, frame_size: Callable[[int, int], tuple[int, int]]
):
    from vllm.multimodal.cuda_ipc import CudaIpcProducer, CudaIpcServer
    from vllm.multimodal.gpu_ipc_memory import get_mm_gpu_ipc_pool

    global _frontend_ipc
    pool = get_mm_gpu_ipc_pool()
    if pool is None or _frontend_ipc is not None:
        raise RuntimeError("CUDA IPC requires one initialized frontend pool")
    producer = CudaIpcProducer(pool)
    server = CudaIpcServer(Path(directory), producer)
    _frontend_ipc = FrontendVideoIpc(producer, frame_size)
    try:
        yield
    finally:
        _frontend_ipc = None
        server.close()


def decode_pynvvideocodec(
    loader_cls,
    data: bytes | LocalVideoSnapshot,
    target: VideoTargetMetadata,
    sampling_kwargs: dict,
    *,
    hw_decoders: int = PYNVVIDEOCODEC_DEFAULT_HW_DECODERS,
    max_width: int | None = None,
    max_height: int | None = None,
    keyframe_sampling: str | None = None,
    parallel_decode: bool = False,
) -> tuple["npt.NDArray | CudaIpcTensor", VideoSourceMetadata, list[int], list[int]]:
    arrival_ns = monotonic_ns() if parallel_decode else None
    max_width, max_height = validate_pynvvideocodec_max_dimensions(
        max_width, max_height
    )
    if keyframe_sampling not in (None, "nearest"):
        raise ValueError("keyframe_sampling must be None or 'nearest'")
    slots = resolve_pynvvideocodec_decoder_slots(hw_decoders, parallel_decode)
    PyNvVideoCodecVideoBackendMixin._configure_decoder_slots(slots)
    return PyNvVideoCodecVideoBackendMixin.decode_frames_pynvvideocodec(
        loader_cls,
        data,
        target,
        max_width=max_width,
        max_height=max_height,
        keyframe_sampling=keyframe_sampling,
        max_chunks=slots if parallel_decode else 1,
        arrival_ns=arrival_ns,
        frontend=_frontend_ipc,
        **sampling_kwargs,
    )


class PyNvVideoCodecSourceMetadata(NamedTuple):
    """Metadata needed before GPU video decode."""

    source: VideoSourceMetadata
    width: int
    height: int
    key_frame_indices: tuple[int, ...] = ()
    allow_hevc_trail_n_skip: bool = False
    verified_header_source: str | None = None


@lru_cache
def nvdec_engine_count() -> int:
    import PyNvVideoCodec as nvc
    import torch

    if torch.accelerator.device_count() != 1:
        raise ValueError("Parallel decode requires one visible CUDA device")
    engines = nvc.GetDecoderCaps(0).get("num_decoder_engines")
    if type(engines) is not int or engines < 1:
        raise ValueError("Parallel decode requires a reported NVDEC engine count")
    return engines


def resolve_pynvvideocodec_decoder_slots(
    hw_decoders: object, parallel_decode: object
) -> int:
    if type(parallel_decode) is not bool:
        raise ValueError("parallel_decode must be a boolean")
    if parallel_decode:
        return nvdec_engine_count()
    return validate_pynvvideocodec_hw_decoders(hw_decoders)


# Per-decoder baseline reserved for persistent PyNvVideoCodec surfaces.
PYNVVIDEOCODEC_DECODER_GPU_MEMORY_BYTES = 128 * MiB_bytes
PYNVVIDEOCODEC_DECODER_CACHE_SIZE = 2
# Bound native frame surfaces retained by each batch decode call.
PYNVVIDEOCODEC_DECODE_BATCH_SIZE = 32
# Per-API-server CUDA context and driver allocation, measured with
# PyNvVideoCodec 2.0.4 on H100.
PYNVVIDEOCODEC_CUDA_CONTEXT_BYTES = int(1.8 * 1024 * MiB_bytes)
# Peak GPU memory multiplier for the pool lease during PyNvVideoCodec decode.
# Inside _decode_to_pinned_host, up to three batch-sized GPU allocations are
# simultaneously live: (1) native decoded frames held via DLPack wrappers,
# (2) the torch.stack result, and (3) the contiguous NHWC tensor produced by
# permute().contiguous() when the decoder outputs NCHW. Accounting for only
# one batch allows requests to pass admission while real transient usage
# exceeds the pool budget.
_PYNVVC_LEASE_MULTIPLIER = 3


def validate_pynvvideocodec_hw_decoders(hw_decoders: object) -> int:
    if (
        isinstance(hw_decoders, bool)
        or not isinstance(hw_decoders, int)
        or hw_decoders < 1
    ):
        raise ValueError("hw_decoders must be a positive integer")
    return hw_decoders


def validate_pynvvideocodec_max_dimensions(
    max_width: object,
    max_height: object,
) -> tuple[int | None, int | None]:
    if max_width is None and max_height is None:
        return None, None
    if max_width is None or max_height is None:
        raise ValueError("max_width and max_height must be set together")
    if isinstance(max_width, bool) or not isinstance(max_width, int) or max_width < 1:
        raise ValueError("max_width must be a positive integer")
    if (
        isinstance(max_height, bool)
        or not isinstance(max_height, int)
        or max_height < 1
    ):
        raise ValueError("max_height must be a positive integer")
    return max_width, max_height


def get_pynvvideocodec_decoder_gpu_memory_bytes(
    max_width: object,
    max_height: object,
) -> int:
    max_width, max_height = validate_pynvvideocodec_max_dimensions(
        max_width, max_height
    )
    if max_width is None or max_height is None:
        return PYNVVIDEOCODEC_DECODER_GPU_MEMORY_BYTES

    configured_surface_bytes = _decoder_surface_bytes(max_width, max_height)
    return max(PYNVVIDEOCODEC_DECODER_GPU_MEMORY_BYTES, configured_surface_bytes)


def _decoder_surface_bytes(width: int, height: int) -> int:
    return width * height * 3 * PYNVVIDEOCODEC_DECODER_CACHE_SIZE


# Distinct (device, codec, chroma format, bit depth) combinations; real deployments
# see a handful, so this bound only guards against unbounded growth.
PYNVVIDEOCODEC_DECODER_CAPS_CACHE_SIZE = 64


@lru_cache(maxsize=PYNVVIDEOCODEC_DECODER_CAPS_CACHE_SIZE)
def _get_decoder_caps(
    nvc, device_index: int, codec, chroma_format, bit_depth: int
) -> dict[str, Any]:
    """`nvc.GetDecoderCaps`, cached per device and stream format.

    Each call takes ~180 ms and holds the GIL, which stalls every other request in
    the API process; the result only depends on these arguments. Callers must not
    mutate the returned dict.
    """
    return nvc.GetDecoderCaps(device_index, codec, chroma_format, bit_depth)


def _sample_nearest_keyframes(
    uniform_indices: list[int],
    key_frame_indices: tuple[int, ...],
    total_frames: int,
) -> list[int]:
    """Snap uniform sample indices to the nearest keyframes.

    Keyframes decode without walking their GOP. The result stays distinct and
    chronological; the uniform indices are returned unchanged when there are
    fewer usable keyframes than targets.
    """
    keyframes = sorted(
        {index for index in key_frame_indices if 0 <= index < total_frames}
    )
    count = len(uniform_indices)
    if count == 0 or len(keyframes) < count:
        return uniform_indices

    costs: list[float] = [
        (keyframe - uniform_indices[0]) ** 2 for keyframe in keyframes
    ]
    predecessors: list[list[int]] = []
    for target in uniform_indices[1:]:
        next_costs = [float("inf")] * len(keyframes)
        previous = [-1] * len(keyframes)
        best_cost = float("inf")
        best_index = -1
        for index, keyframe in enumerate(keyframes):
            if index and costs[index - 1] < best_cost:
                best_cost = costs[index - 1]
                best_index = index - 1
            if best_index >= 0:
                next_costs[index] = best_cost + (keyframe - target) ** 2
                previous[index] = best_index
        costs = next_costs
        predecessors.append(previous)

    final_index = min(range(len(keyframes)), key=lambda index: costs[index])
    sampled = [keyframes[final_index]]
    for previous in reversed(predecessors):
        final_index = previous[final_index]
        sampled.append(keyframes[final_index])
    sampled.reverse()
    return sampled


def _pynvvideocodec_exception_types(nvc) -> tuple[type[Exception], ...]:
    return tuple(
        exception_type
        for name in dir(nvc)
        if name.startswith("PyNvVCException")
        and isinstance((exception_type := getattr(nvc, name)), type)
        and issubclass(exception_type, Exception)
    )


def _pynvvc_frames_to_nhwc(frames):
    """Return a stacked PyNvVideoCodec frame batch as contiguous NHWC."""
    if frames.shape[-1] != 3 and frames.shape[-3] == 3:
        frames = frames.permute(0, 2, 3, 1)
    return frames.contiguous()


class PyNvVideoCodecDecoderSlot:
    """A retained PyNv decoder slot and its CUDA stream.

    The decoder is reused across requests: `reconfigure_decoder` repoints the
    existing decoder at each new source instead of paying a fresh
    `SimpleDecoder` construction per request. Construction (CUVID parser +
    decoder + surface-pool allocation) is the dominant per-request cost, so
    reconfiguring is far cheaper. Decoder dimensions are bounded at construction
    so resolution changes do not replace its native frame pool. A single decoder
    serves both metadata (`len`/`get_stream_metadata`) and frame decode -- no
    separate metadata decoder.
    """

    def __init__(self, stream) -> None:
        self.stream = stream
        self.decoder = None
        self.source_path: str | None = None
        self.requested_scan = True
        self.checked_hevc = False
        self.max_width = 0
        self.max_height = 0

    def invalidate(self) -> None:
        decoder = self.decoder
        self.decoder = None
        self.source_path = None
        self.max_width = 0
        self.max_height = 0
        if decoder is not None:
            with suppress(Exception):
                decoder.stop()

    def reset(self) -> None:
        """Rebuild this slot after draining only its CUDA stream."""
        with suppress(Exception):
            self.stream.synchronize()
        self.invalidate()

    def recover(self) -> None:
        """Release decoder resources and drain work after a failed request."""
        self.reset()

        with suppress(Exception):
            import torch

            with torch.accelerator.device_index(self.stream.device.index):
                torch.accelerator.synchronize()
                torch.accelerator.empty_cache()

    def _construct(
        self,
        file_path: str,
        nvc,
        device_index: int,
        max_width: int,
        max_height: int,
        check_hevc_trail_n: bool,
        request_scan: bool,
    ) -> None:
        decoder = nvc.SimpleDecoder(
            file_path,
            output_color_type=nvc.OutputColorType.RGB,
            use_device_memory=True,
            need_scanned_stream_metadata=request_scan,
            gpu_id=device_index,
            cuda_stream=self.stream.cuda_stream,
            decoder_cache_size=PYNVVIDEOCODEC_DECODER_CACHE_SIZE,
            max_width=max_width,
            max_height=max_height,
            **({"check_hevc_trail_n": True} if check_hevc_trail_n else {}),
        )
        self.decoder = decoder
        self.source_path = file_path
        self.requested_scan = request_scan
        self.checked_hevc = check_hevc_trail_n
        self.max_width = max_width
        self.max_height = max_height

    def get_decoder(
        self,
        file_path: str,
        nvc,
        device_index: int,
        max_width: int,
        max_height: int,
        *,
        check_hevc_trail_n: bool = False,
        request_scan: bool = True,
    ):
        def construct():
            self._construct(
                file_path,
                nvc,
                device_index,
                max_width,
                max_height,
                check_hevc_trail_n,
                request_scan,
            )

        if self.decoder is None:
            construct()
        elif (
            self.source_path is not file_path
            or (request_scan and not self.requested_scan)
            or (check_hevc_trail_n and not self.checked_hevc)
        ):
            if max_width > self.max_width or max_height > self.max_height:
                self.reset()
                construct()
            else:
                try:
                    self.decoder.reconfigure_decoder(
                        file_path,
                        **(
                            {"need_scanned_stream_metadata": request_scan}
                            if hasattr(self.decoder, "has_guarded_header_index")
                            else {}
                        ),
                        **({"check_hevc_trail_n": True} if check_hevc_trail_n else {}),
                    )
                    self.source_path = file_path
                    self.requested_scan = request_scan
                    self.checked_hevc = check_hevc_trail_n
                except Exception:
                    # reconfigure unsupported/unsafe for this source -> rebuild.
                    self.reset()
                    construct()
        return self.decoder


class _PyNvDecoderPool:
    """Process-wide singleton managing PyNvVideoCodec decoder slot state.

    Prevents subclass counter shadowing (GHSA-j682-9xp5-rrf3) by storing
    all mutable pool state in a single module-level instance rather than
    in ClassVar attributes that get shadowed by Python's augmented
    assignment semantics on subclasses.
    """

    def __init__(self) -> None:
        self.slots: list[PyNvVideoCodecDecoderSlot] = []
        self.active: int = 0
        self.cond: threading.Condition = threading.Condition()
        self.max_slots: int | None = None
        self.scheduler: DecodePartitionScheduler | None = None

    def partition_scheduler(self) -> DecodePartitionScheduler:
        with self.cond:
            if self.max_slots is None:
                raise RuntimeError("PyNvVideoCodec decoder slots are not configured")
            if self.scheduler is None:
                self.scheduler = DecodePartitionScheduler(self.max_slots)
            return self.scheduler

    def configure(self, hw_decoders: int) -> None:
        with self.cond:
            if self.max_slots is None:
                self.max_slots = hw_decoders
            elif self.max_slots != hw_decoders:
                raise RuntimeError(
                    "PyNvVideoCodec decoder count is already configured as "
                    f"{self.max_slots}, got {hw_decoders}"
                )


_pynv_decoder_pool = _PyNvDecoderPool()


class PyNvVideoCodecVideoBackendMixin:
    """PyNvVideoCodec utilities for GPU-backed frame decode."""

    _DEVICE_INDEX: ClassVar[int] = 0

    @classmethod
    def _create_decoder_slot(cls) -> PyNvVideoCodecDecoderSlot:
        import torch

        return PyNvVideoCodecDecoderSlot(torch.cuda.Stream(device=cls._DEVICE_INDEX))

    @classmethod
    def _configure_decoder_slots(cls, hw_decoders: object) -> None:
        hw_decoders = validate_pynvvideocodec_hw_decoders(hw_decoders)
        _pynv_decoder_pool.configure(hw_decoders)

    @staticmethod
    @contextmanager
    def _torch_stream_context(stream):
        import torch

        torch.accelerator.set_device_index(stream.device.index)
        previous_stream = torch.accelerator.current_stream()
        torch.accelerator.set_stream(stream)
        try:
            yield
        finally:
            torch.accelerator.set_stream(previous_stream)

    @classmethod
    @contextmanager
    def _borrow_decoder_slot(cls):
        pool = _pynv_decoder_pool
        create_slot = False
        with pool.cond:
            if pool.max_slots is None:
                raise RuntimeError("PyNvVideoCodec decoder slots are not configured")
            while True:
                if pool.slots:
                    slot = pool.slots.pop()
                    break
                if pool.active < pool.max_slots:
                    pool.active += 1
                    create_slot = True
                    break
                pool.cond.wait()

        if create_slot:
            try:
                slot = cls._create_decoder_slot()
            except Exception:
                with pool.cond:
                    pool.active -= 1
                    pool.cond.notify()
                raise

        borrow_succeeded = False
        try:
            yield slot
            borrow_succeeded = True
        finally:
            if not borrow_succeeded:
                slot.recover()
            with pool.cond:
                if borrow_succeeded:
                    pool.slots.append(slot)
                else:
                    pool.active -= 1
                pool.cond.notify()

    @staticmethod
    def _metadata_value(metadata, *names: str, default=None):
        for name in names:
            value = getattr(metadata, name, None)
            if value is not None:
                return value
        return default

    @classmethod
    def _validate_decoder_caps(
        cls,
        file_path: str,
        nvc,
        max_width: int | None = None,
        max_height: int | None = None,
    ) -> tuple[int, int]:
        demuxer = nvc.CreateDemuxer(file_path)
        return cls._validate_format_caps(
            nvc,
            demuxer.Width(),
            demuxer.Height(),
            demuxer.GetNvCodecId(),
            demuxer.ChromaFormat(),
            demuxer.BitDepth(),
            max_width,
            max_height,
        )

    @classmethod
    def _validate_format_caps(
        cls, nvc, width, height, codec, chroma, depth, max_width, max_height
    ):
        caps = _get_decoder_caps(
            nvc,
            cls._DEVICE_INDEX,
            codec,
            chroma,
            depth,
        )
        width_min = int(caps["width_min"])
        width_max = int(caps["width_max"])
        height_min = int(caps["height_min"])
        height_max = int(caps["height_max"])
        mb_num_max = int(caps["mb_num_max"])
        macroblock_count = ((width + 15) // 16) * ((height + 15) // 16)
        if (
            not caps["supported"]
            or width < width_min
            or width > width_max
            or height < height_min
            or height > height_max
            or macroblock_count > mb_num_max
        ):
            raise ValueError("Invalid or unsupported video file.")

        if max_width is None or max_height is None:
            max_dimension = max(width, height)
            orientation_mb_count = ((max_dimension + 15) // 16) ** 2
            if (
                max_dimension <= width_max
                and max_dimension <= height_max
                and orientation_mb_count <= mb_num_max
                and _decoder_surface_bytes(max_dimension, max_dimension)
                <= PYNVVIDEOCODEC_DECODER_GPU_MEMORY_BYTES
            ):
                return max_dimension, max_dimension
            return width, height

        decoder_max_width = min(max_width, width_max)
        decoder_max_height = min(max_height, height_max)
        decoder_mb_count = ((decoder_max_width + 15) // 16) * (
            (decoder_max_height + 15) // 16
        )
        if decoder_mb_count > mb_num_max:
            decoder_max_width = width
            decoder_max_height = height
        if width > decoder_max_width or height > decoder_max_height:
            raise ValueError("Invalid or unsupported video file.")
        return decoder_max_width, decoder_max_height

    @classmethod
    def _read_source_metadata(
        cls,
        file_path: str,
        nvc,
        max_width: int,
        max_height: int,
        *,
        include_keyframes: bool = False,
        hevc_trail_n_mode: str = "off",
    ) -> PyNvVideoCodecSourceMetadata:
        check_hevc = include_keyframes and hevc_trail_n_mode in ("1", "check")
        allow_hevc_skip = False
        with cls._borrow_decoder_slot() as decoder_slot:
            with cls._torch_stream_context(decoder_slot.stream):
                decoder = decoder_slot.get_decoder(
                    file_path,
                    nvc,
                    device_index=cls._DEVICE_INDEX,
                    max_width=max_width,
                    max_height=max_height,
                    **({"check_hevc_trail_n": True} if check_hevc else {}),
                )
                key_frame_indices: tuple[int, ...] = ()
                try:
                    metadata = decoder.get_stream_metadata()
                    total_frames_num = len(decoder)
                    # Only scan the entire stream if finding keyframes.
                    if include_keyframes:
                        scanned = decoder.get_scanned_stream_metadata()
                        if check_hevc:
                            eligible = scanned.hevc_trail_n_eligible
                            allow_hevc_skip = eligible and hevc_trail_n_mode == "1"
                            logger.debug(
                                "HEVC TRAIL_N scan: eligible=%s skip=%s",
                                eligible,
                                allow_hevc_skip,
                            )
                        key_frame_indices = tuple(
                            int(index)
                            for index in cls._metadata_value(
                                scanned, "key_frame_indices", default=()
                            )
                        )
                finally:
                    del decoder
            width = int(cls._metadata_value(metadata, "width", default=0))
            height = int(cls._metadata_value(metadata, "height", default=0))
            original_fps = float(
                cls._metadata_value(
                    metadata,
                    "average_fps",
                    "avg_frame_rate",
                    "frame_rate",
                    "frameRate",
                    default=0.0,
                )
            )
            duration = float(
                cls._metadata_value(metadata, "duration", default=0.0)
                or (total_frames_num / original_fps if original_fps > 0 else 0.0)
            )
            if total_frames_num <= 0:
                raise ValueError("Could not determine video frame count")
            if width <= 0 or height <= 0:
                raise ValueError("Could not determine video dimensions")
            return PyNvVideoCodecSourceMetadata(
                source=VideoSourceMetadata(total_frames_num, original_fps, duration),
                width=width,
                height=height,
                key_frame_indices=key_frame_indices,
                allow_hevc_trail_n_skip=allow_hevc_skip,
            )

    @classmethod
    def _decode_to_pinned_host(
        cls,
        file_path: str,
        frame_idx: list[int],
        nvc,
        max_width: int,
        max_height: int,
        *,
        host_frames=None,
        allow_hevc_trail_n_skip: bool = False,
    ) -> npt.NDArray:
        import torch

        def copy_to_host(frames, offset):
            nonlocal host_frames
            if host_frames is None:
                host_frames = torch.empty(
                    (len(frame_idx), *frames.shape[1:]),
                    dtype=frames.dtype,
                    device="cpu",
                    pin_memory=True,
                )
            elif tuple(frames.shape[1:]) != tuple(host_frames.shape[1:]):
                raise ValueError(
                    "PyNvVideoCodec returned frames with inconsistent shapes"
                )
            host_frames[offset : offset + len(frames)].copy_(frames, non_blocking=True)

        valid = cls._decode_batches(
            file_path,
            frame_idx,
            nvc,
            max_width,
            max_height,
            copy_to_host,
            allow_hevc_trail_n_skip=allow_hevc_trail_n_skip,
        )
        if host_frames is None:
            return np.empty((0,), dtype=np.uint8)
        return host_frames[:valid].numpy()

    @classmethod
    def _decode_batches(
        cls,
        file_path: str,
        frame_idx: list[int],
        nvc,
        max_width: int,
        max_height: int,
        consume: Callable[["torch.Tensor", int], None],
        *,
        allow_hevc_trail_n_skip: bool = False,
        planned_source: PyNvVideoCodecSourceMetadata | None = None,
    ) -> int:
        import torch

        if not frame_idx:
            return 0

        expected_header = None
        if (
            allow_hevc_trail_n_skip
            and planned_source is not None
            and planned_source.verified_header_source is file_path
        ):
            expected_header = (
                planned_source.source.total_frames_num,
                planned_source.width,
                planned_source.height,
            )

        with cls._borrow_decoder_slot() as decoder_slot:
            stream = decoder_slot.stream
            with cls._torch_stream_context(stream):
                try:
                    decoder = decoder_slot.get_decoder(
                        file_path,
                        nvc,
                        device_index=cls._DEVICE_INDEX,
                        max_width=max_width,
                        max_height=max_height,
                        request_scan=expected_header is None,
                    )
                except Exception as exc:
                    if expected_header is None:
                        raise
                    raise ValueError("Cannot open indexed worker") from exc
                decoded_count = 0
                decode_kwargs = (
                    {"allow_hevc_trail_n_skip": True} if allow_hevc_trail_n_skip else {}
                )
                for start in range(0, len(frame_idx), PYNVVIDEOCODEC_DECODE_BATCH_SIZE):
                    chunk_indices = frame_idx[
                        start : start + PYNVVIDEOCODEC_DECODE_BATCH_SIZE
                    ]
                    invalid_video = False
                    try:
                        if expected_header is not None:
                            decoded_frames = decoder._get_verified_index_batch(
                                chunk_indices, expected_header
                            )
                        else:
                            decoded_frames = decoder.get_batch_frames_by_index(
                                chunk_indices, **decode_kwargs
                            )
                    except Exception as exc:
                        decoder = None
                        if expected_header is not None:
                            raise ValueError("Indexed worker batch failed") from exc
                        if not isinstance(
                            exc,
                            _pynvvideocodec_exception_types(nvc) + (IndexError,),
                        ):
                            raise
                        invalid_video = True
                    if invalid_video:
                        raise ValueError("Invalid or unsupported video file.")

                    torch_frames = [
                        torch.from_dlpack(frame) for frame in decoded_frames
                    ]
                    if not torch_frames:
                        stream.synchronize()
                        break
                    device_frames = _pynvvc_frames_to_nhwc(torch.stack(torch_frames))
                    try:
                        if device_frames.ndim != 4 or len(device_frames) > len(
                            chunk_indices
                        ):
                            raise ValueError(
                                "PyNvVideoCodec returned frames with unexpected shape "
                                f"{tuple(device_frames.shape)}"
                            )
                        consume(device_frames, decoded_count)
                    finally:
                        stream.synchronize()
                    decoded_count += len(device_frames)
                    del decoded_frames, torch_frames, device_frames

                    if decoded_count < start + len(chunk_indices):
                        break

                if decoded_count < len(frame_idx):
                    logger.warning(
                        "pynvvideocodec video loading: expected %d frames but got %d.",
                        len(frame_idx),
                        decoded_count,
                    )
                return decoded_count

    @classmethod
    def _decode_to_frontend_ipc(
        cls,
        file_path: str,
        frame_idx: list[int],
        nvc,
        max_width: int,
        max_height: int,
        source: PyNvVideoCodecSourceMetadata,
        frontend: FrontendVideoIpc,
        max_chunks: int,
        arrival_ns: int | None,
    ) -> "CudaIpcTensor":
        import torch

        from vllm.transformers_utils.processors.nano_nemotron_vl import (
            _CVCUDA_SCRATCH_BYTES,
            cvcuda_bicubic_resize,
        )

        count = len(frame_idx)
        if not count:
            raise ValueError("PyNvVideoCodec has no frames to sample")
        partitions = (
            plan_decode_partitions(
                frame_idx,
                source.key_frame_indices,
                source.source.total_frames_num,
                max_chunks,
            )
            if arrival_ns is not None
            else ()
        )
        serial = DecodePartition(0, count)
        batch = min(count, PYNVVIDEOCODEC_DECODE_BATCH_SIZE)
        decode_frames = max(
            batch,
            sum(
                min(part.stop - part.start, PYNVVIDEOCODEC_DECODE_BATCH_SIZE)
                for part in partitions
            ),
        )
        size = frontend.frame_size(source.height, source.width)
        raw_shape = (source.height, source.width, 3)
        packed_bytes = size[0] * size[1] * 3
        decode_bytes = decode_frames * source.height * source.width * 3
        lease = frontend.producer.reserve(
            (count + batch) * packed_bytes
            + decode_bytes * _PYNVVC_LEASE_MULTIPLIER
            + _CVCUDA_SCRATCH_BYTES,
            timeout=15,
        )
        try:
            device = torch.device("cuda", cls._DEVICE_INDEX)
            resize_stream = torch.cuda.Stream(device=device)
            resize_lock = threading.Lock()
            with torch.cuda.stream(resize_stream):
                pixels = torch.empty(
                    (count, 3, *size), device=device, dtype=torch.uint8
                )

            def decode(partition: DecodePartition, *, allow_skip: bool) -> int:
                def resize(frames: torch.Tensor, offset: int) -> None:
                    if frames.shape[1:] != raw_shape or frames.dtype != torch.uint8:
                        raise ValueError(
                            "PyNvVideoCodec frame layout disagrees with metadata"
                        )
                    start = partition.start + offset
                    decode_stream = torch.cuda.current_stream(device)
                    with resize_lock, torch.cuda.stream(resize_stream):
                        resize_stream.wait_stream(decode_stream)
                        try:
                            cvcuda_bicubic_resize(
                                frames,
                                size,
                                device,
                                out=pixels[start : start + len(frames)],
                            )
                        finally:
                            decode_stream.wait_stream(resize_stream)

                return cls._decode_batches(
                    file_path,
                    frame_idx[partition.start : partition.stop],
                    nvc,
                    max_width,
                    max_height,
                    resize,
                    allow_hevc_trail_n_skip=allow_skip,
                    planned_source=source,
                )

            def scheduled(parts, work):
                assert arrival_ns is not None
                future = _pynv_decoder_pool.partition_scheduler().submit(
                    parts, work, arrival_ns=arrival_ns
                )
                try:
                    return future.result()
                finally:
                    if not future.done():
                        with suppress(BaseException):
                            future.result()

            def split(partition: DecodePartition) -> bool:
                valid = decode(partition, allow_skip=source.allow_hevc_trail_n_skip)
                return valid == partition.stop - partition.start

            valid = 0
            if len(partitions) > 1:
                try:
                    if scheduled(partitions, split):
                        valid = count
                except ValueError:
                    pass
                if not valid:
                    logger.warning(
                        "Parallel PyNvVideoCodec IPC decode fell back to serial"
                    )
            if not valid:
                if arrival_ns is None:
                    valid = decode(serial, allow_skip=False)
                else:

                    def decode_serial(partition: DecodePartition) -> bool:
                        nonlocal valid
                        valid = decode(partition, allow_skip=False)
                        return bool(valid)

                    scheduled((serial,), decode_serial)
            if not valid:
                raise ValueError("PyNvVideoCodec decoded no usable frames")
            torch.cuda.current_stream(device).wait_stream(resize_stream)
            lease.shrink(pixels.untyped_storage().nbytes())
            return frontend.producer.publish(pixels[:valid], lease)
        except BaseException:
            lease.release()
            raise

    @classmethod
    def _decode_with_host_partitions(
        cls,
        path: str,
        indices: list[int],
        nvc,
        max_width: int,
        max_height: int,
        source: PyNvVideoCodecSourceMetadata,
        max_chunks: int,
        arrival_ns: int,
    ) -> npt.NDArray:
        import torch

        partitions = plan_decode_partitions(
            indices,
            source.key_frame_indices,
            source.source.total_frames_num,
            max_chunks,
        )
        if not partitions:
            return cls._decode_to_pinned_host(path, indices, nvc, max_width, max_height)
        scheduler = _pynv_decoder_pool.partition_scheduler()

        def complete(parts, decode):
            future = scheduler.submit(parts, decode, arrival_ns=arrival_ns)
            try:
                return future.result()
            finally:
                if not future.done():
                    with suppress(BaseException):
                        future.result()

        def serial():
            frames = None

            def decode(_part: DecodePartition) -> bool:
                nonlocal frames
                frames = cls._decode_to_pinned_host(
                    path, indices, nvc, max_width, max_height
                )
                return True

            complete((DecodePartition(0, len(indices)),), decode)
            return frames

        if len(partitions) < 2:
            return serial()
        output = torch.empty(
            (len(indices), source.height, source.width, 3),
            dtype=torch.uint8,
            device="cpu",
            pin_memory=True,
        )

        def decode_part(part: DecodePartition) -> bool:
            frames = cls._decode_to_pinned_host(
                path,
                indices[part.start : part.stop],
                nvc,
                max_width,
                max_height,
                host_frames=output[part.start : part.stop],
                **(
                    {"allow_hevc_trail_n_skip": True}
                    if source.allow_hevc_trail_n_skip
                    else {}
                ),
            )
            return len(frames) == part.stop - part.start

        try:
            if complete(partitions, decode_part):
                return output.numpy()
        except ValueError:
            pass
        logger.warning("Parallel PyNvVideoCodec decode fell back to serial")
        return serial()

    @classmethod
    def decode_frames_pynvvideocodec(
        cls,
        loader_cls,
        data: bytes | LocalVideoSnapshot,
        target: VideoTargetMetadata,
        max_width: int | None = None,
        max_height: int | None = None,
        *,
        keyframe_sampling: str | None = None,
        max_chunks: int = 1,
        arrival_ns: int | None = None,
        frontend: FrontendVideoIpc | None = None,
        **kwargs,
    ) -> tuple[
        "npt.NDArray | CudaIpcTensor", VideoSourceMetadata, list[int], list[int]
    ]:
        import PyNvVideoCodec as nvc

        from vllm.multimodal.gpu_ipc_memory import get_mm_gpu_ipc_pool

        hevc_mode = os.environ.get("VLLM_PYNVVC_HEVC_TRAIL_N", "off")
        prepared = dimensions = None
        if isinstance(data, LocalVideoSnapshot):
            module = None
            if (
                frontend is not None
                and arrival_ns is not None
                and max_chunks > 1
                and hevc_mode == "1"
                and hasattr(nvc.SimpleDecoder, "_get_verified_index_batch")
            ):
                try:
                    import _capture_plan as module
                except ModuleNotFoundError as exc:
                    if exc.name != "_capture_plan":
                        raise
            if module is None:
                data = data.stock_bytes()
            else:

                def check_caps(width, height, codec, chroma, depth):
                    nonlocal dimensions
                    dimensions = cls._validate_format_caps(
                        nvc,
                        width,
                        height,
                        nvc.cudaVideoCodec(codec),
                        nvc.cudaVideoChromaFormat(chroma),
                        depth,
                        max_width,
                        max_height,
                    )

                with cls._borrow_decoder_slot():
                    temp_path, fields = data.capture(module, check_caps)
                if fields is None:
                    dimensions = None
                if fields is not None:
                    width, height, count, fps, duration, keys, eligible, verified = (
                        fields
                    )
                    if dimensions is None or min(width, height, count) <= 0:
                        raise ValueError("Invalid or unsupported video file.")
                    prepared = PyNvVideoCodecSourceMetadata(
                        VideoSourceMetadata(
                            count, fps, duration or (count / fps if fps > 0 else 0.0)
                        ),
                        width,
                        height,
                        tuple(keys),
                        eligible,
                        temp_path if eligible and verified else None,
                    )
        snapshot = isinstance(data, LocalVideoSnapshot)
        if not snapshot:
            temp_fd, temp_path = tempfile.mkstemp(suffix=".mp4")
        try:
            if isinstance(data, bytes):
                with os.fdopen(temp_fd, "wb") as temp_file:
                    temp_file.write(data)

            invalid_video = False
            try:
                decoder_max_width, decoder_max_height = (
                    dimensions
                    or cls._validate_decoder_caps(
                        temp_path,
                        nvc,
                        max_width=max_width,
                        max_height=max_height,
                    )
                )
            except Exception as exc:
                if not isinstance(exc, _pynvvideocodec_exception_types(nvc)):
                    raise
                invalid_video = True
            if invalid_video:
                raise ValueError("Invalid or unsupported video file.")

            try:
                gpu_source = prepared or cls._read_source_metadata(
                    temp_path,
                    nvc,
                    decoder_max_width,
                    decoder_max_height,
                    include_keyframes=keyframe_sampling is not None or max_chunks > 1,
                    **(
                        {"hevc_trail_n_mode": hevc_mode}
                        if arrival_ns is not None and hevc_mode != "off"
                        else {}
                    ),
                )
            except Exception as exc:
                if not isinstance(exc, _pynvvideocodec_exception_types(nvc)):
                    raise
                invalid_video = True
            if invalid_video:
                raise ValueError("Invalid or unsupported video file.")
            check_frame_pixel_limit(gpu_source.width, gpu_source.height)
            source = loader_cls._prepare_source(gpu_source.source)
            frame_idx = loader_cls.compute_frames_index_to_sample(
                source=source, target=target, **kwargs
            )
            if keyframe_sampling is not None:
                frame_idx = _sample_nearest_keyframes(
                    frame_idx,
                    gpu_source.key_frame_indices,
                    source.total_frames_num,
                )
            charge_sampled_frames(len(frame_idx), gpu_source.width, gpu_source.height)
            if frontend is not None:
                frames = cls._decode_to_frontend_ipc(
                    temp_path,
                    frame_idx,
                    nvc,
                    decoder_max_width,
                    decoder_max_height,
                    gpu_source,
                    frontend,
                    max_chunks,
                    arrival_ns,
                )
                return frames, source, frame_idx, frame_idx[: frames.shape[0]]
            raw_frame_bytes = len(frame_idx) * gpu_source.height * gpu_source.width * 3
            pool = get_mm_gpu_ipc_pool()

            def decode():
                if arrival_ns is None:
                    return cls._decode_to_pinned_host(
                        temp_path, frame_idx, nvc, decoder_max_width, decoder_max_height
                    )
                return cls._decode_with_host_partitions(
                    temp_path,
                    frame_idx,
                    nvc,
                    decoder_max_width,
                    decoder_max_height,
                    gpu_source,
                    max_chunks,
                    arrival_ns,
                )

            if pool is None or raw_frame_bytes == 0:
                frames = decode()
            else:
                lease_bytes = raw_frame_bytes * _PYNVVC_LEASE_MULTIPLIER
                with pool.acquire(lease_bytes):
                    frames = decode()
        finally:
            if not snapshot:
                with suppress(FileNotFoundError):
                    os.unlink(temp_path)

        valid_frame_indices = frame_idx[: int(frames.shape[0])]
        return frames, source, frame_idx, valid_frame_indices
