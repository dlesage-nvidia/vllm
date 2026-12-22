# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import contextlib
import os
import struct
import threading
from collections.abc import Callable
from concurrent.futures import Executor
from dataclasses import dataclass, replace
from io import BytesIO
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np
import pybase64
import torch
from PIL import Image, TiffImagePlugin, WebPImagePlugin

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.multimodal.image_decoders.nvimagecodec import (
    NVIMAGECODEC_IMAGE_BACKEND,
    PILLOW_IMAGE_BACKEND,
    NvImageCodecInput,
    SharedNvImageCodecClient,
    SharedNvImageCodecManager,
    get_nvimagecodec_batch_cap,
    get_nvimagecodec_interleaved_output,
    preflight_image_nvimagecodec,
    validate_image_backend,
)
from vllm.utils.import_utils import has_torchcodec_image_decoding
from vllm.utils.serial_utils import numpy2tensor, tensor2base64
from vllm.utils.sparse_utils import (
    check_sparse_tensor_invariants_threadsafe,
    load_torch_payload,
    safe_to_dense,
)

from ..image import (
    can_decode_with_torchcodec,
    convert_image_mode,
    decode_image_torchcodec,
    normalize_image,
    open_image,
)
from .base import MediaDecodedBudget, MediaIO, MediaWithBytes

logger = init_logger(__name__)

MAGIC_NUMPY_PREFIX = b"\x93NUMPY"  # https://numpy.org/devdocs/reference/generated/numpy.lib.format.html#format-version-1-0

# Image decoding backends selectable via
# `--media-io-kwargs '{"image": {"image_backend": ...}}'`.
IMAGE_BACKENDS = ("pil", "torchcodec")


def _webp_canvas_size(data: bytes) -> tuple[int, int] | None:
    header = data[:30]
    if WebPImagePlugin._accept(header) is not True:
        return None
    size = WebPImagePlugin._get_size(header)
    if size is None or min(size) <= 0:
        raise Image.UnidentifiedImageError("Invalid WebP canvas size")
    return size


def _tiff_directory_tags(
    data: bytes, directory: TiffImagePlugin.ImageFileDirectory_v2
) -> set[int]:
    endian = "<" if data[:2] == b"II" else ">"
    bigtiff = data[2:4] in (b"+\0", b"\0+")
    offset = directory.offset
    count_struct = struct.Struct(endian + ("Q" if bigtiff else "H"))
    entry_struct = struct.Struct(endian + ("H18x" if bigtiff else "H10x"))
    if offset is None or offset + count_struct.size > len(data):
        raise Image.UnidentifiedImageError("Invalid TIFF directory offset")
    (count,) = count_struct.unpack_from(data, offset)
    start = offset + count_struct.size
    end = start + count * entry_struct.size
    if end > len(data):
        raise Image.UnidentifiedImageError("Incomplete TIFF directory")

    # Pillow and libtiff must account for the same directory entries.
    tags = {tag for (tag,) in entry_struct.iter_unpack(memoryview(data)[start:end])}
    if len(tags) != count:
        raise Image.UnidentifiedImageError("Duplicate TIFF directory tags")
    return tags


def _decode_size(image: Image.Image, data: bytes) -> tuple[int, int]:
    size = image.size
    if isinstance(image, TiffImagePlugin.TiffImageFile):
        tags = image.tag_v2
        directory_tags = _tiff_directory_tags(data, tags)
        if not directory_tags.isdisjoint(
            (
                TiffImagePlugin.TILEWIDTH,
                TiffImagePlugin.TILELENGTH,
                TiffImagePlugin.TILEOFFSETS,
            )
        ):
            width = tags.get(TiffImagePlugin.TILEWIDTH)
            height = tags.get(TiffImagePlugin.TILELENGTH)
            if not (
                isinstance(width, int)
                and isinstance(height, int)
                and width > 0
                and height > 0
            ):
                raise Image.UnidentifiedImageError("Invalid TIFF tile size")
            # The native decoder reads a whole tile, including any edge padding.
            if width * height > size[0] * size[1]:
                return width, height
    return size


DecodedImage: TypeAlias = Image.Image | torch.Tensor | NvImageCodecInput
LoadedImage: TypeAlias = MediaWithBytes[DecodedImage]


@dataclass
class _NvImageCodecState:
    api_process_count: int
    device_index: int
    batch_cap: int
    interleaved_output: bool
    service: Any
    manager: Any = None
    users: int = 1


_nvimagecodec_state: _NvImageCodecState | None = None
_nvimagecodec_service_lock = threading.Lock()
_shared_nvimagecodec_endpoint: Any = None


def set_shared_nvimagecodec_endpoint(endpoint: Any) -> None:
    global _shared_nvimagecodec_endpoint
    if _nvimagecodec_state is not None:
        raise RuntimeError("Image decoder ownership is fixed at startup")
    _shared_nvimagecodec_endpoint = endpoint


def _get_nvimagecodec_decode_service():
    """Return the service created during post-fork server initialization."""
    state = _nvimagecodec_state
    if state is None:
        raise RuntimeError(
            "The nvImageCodec image backend was not initialized in this process."
        )
    return state.service


def decode_jpeg_for_cuda_ipc(item: NvImageCodecInput, size: tuple[int, int, int]):
    service = _get_nvimagecodec_decode_service()
    return service.submit(replace(item, resize=size)).result()


def is_nvimagecodec_decode_service_healthy() -> bool:
    """Check an initialized decoder without starting one for Pillow servers."""
    state = _nvimagecodec_state
    return state is None or state.service.is_healthy()


def initialize_nvimagecodec_decode_service(
    api_process_count: int = 1,
    device_index: int = 0,
    *,
    batch_cap: int | None = None,
    interleaved_output: bool = False,
) -> Callable[[], None]:
    """Acquire a client of the supervised GPU owner and its release handle."""
    global _nvimagecodec_state
    effective_cap = get_nvimagecodec_batch_cap(batch_cap=batch_cap)

    with _nvimagecodec_service_lock:
        if _nvimagecodec_state is not None:
            if (
                _nvimagecodec_state.api_process_count != api_process_count
                or _nvimagecodec_state.device_index != device_index
            ):
                raise RuntimeError(
                    "The nvImageCodec image backend was already initialized "
                    "with different process topology."
                )
            if _nvimagecodec_state.batch_cap != effective_cap:
                raise RuntimeError(
                    "The nvImageCodec image backend was already initialized "
                    "with a different batch cap."
                )
            if _nvimagecodec_state.interleaved_output != interleaved_output:
                raise RuntimeError("The nvImageCodec RGB output layout differs.")
            _nvimagecodec_state.users += 1
        else:
            manager = service = None
            endpoint = _shared_nvimagecodec_endpoint
            if endpoint is None:
                if api_process_count != 1:
                    raise RuntimeError("Shared nvImageCodec owner was not initialized")
                manager = SharedNvImageCodecManager(
                    1, effective_cap, device_index, interleaved_output
                )
                endpoint = manager.endpoint
            try:
                if endpoint.batch_cap != effective_cap:
                    raise RuntimeError("Shared nvImageCodec owner batch cap differs")
                if endpoint.interleaved_output != interleaved_output:
                    raise RuntimeError("Shared nvImageCodec owner RGB layout differs")
                service = SharedNvImageCodecClient(endpoint)
                service.wait_until_ready()
            except BaseException:
                if service is not None:
                    with contextlib.suppress(BaseException):
                        service.close()
                if manager is not None:
                    with contextlib.suppress(BaseException):
                        manager.close()
                raise
            _nvimagecodec_state = _NvImageCodecState(
                api_process_count,
                device_index,
                effective_cap,
                interleaved_output,
                service,
                manager,
            )
        acquired_state = _nvimagecodec_state

    released = False

    def release() -> None:
        nonlocal released
        global _nvimagecodec_state

        with _nvimagecodec_service_lock:
            if released:
                return
            released = True
            state = _nvimagecodec_state
            if state is not acquired_state:
                return
            state.users -= 1
            if state.users == 0:
                _nvimagecodec_state = None
                try:
                    state.service.close()
                finally:
                    if state.manager is not None:
                        state.manager.close()

    return release


def initialize_image_decode_backend(
    vllm_config: Any,
) -> Callable[[], None] | None:
    """Acquire a configured GPU image backend after process creation."""
    mm_config = vllm_config.model_config.multimodal_config
    if mm_config is not None and mm_config.use_gpu_image_backend():
        parallel_config = vllm_config.parallel_config
        return initialize_nvimagecodec_decode_service(
            parallel_config._api_process_count,
            device_index=_nvimagecodec_device_index(
                parallel_config.assigned_physical_gpu_ids
            ),
            batch_cap=mm_config.media_io_kwargs.get("image", {}).get("batch_cap"),
            interleaved_output=get_nvimagecodec_interleaved_output(
                vllm_config.model_config.hf_config.model_type
            ),
        )
    return None


def _nvimagecodec_device_index(assigned_physical_gpu_ids: list[int] | None) -> int:
    if not assigned_physical_gpu_ids:
        return 0

    from vllm.platforms import current_platform

    physical_id = assigned_physical_gpu_ids[0]
    visible = os.environ.get(current_platform.device_control_env_var, "")
    if not visible:
        return physical_id
    visible_physical_ids = [
        current_platform.device_control_id_to_physical_device_id(item)
        for item in visible.split(",")
    ]
    if physical_id not in visible_physical_ids:
        raise RuntimeError(
            f"Assigned physical GPU {physical_id} is not visible in "
            f"{current_platform.device_control_env_var}={visible}."
        )
    return visible_physical_ids.index(physical_id)


def _reset_nvimagecodec_decode_service_after_fork() -> None:
    global \
        _nvimagecodec_state, \
        _nvimagecodec_service_lock, \
        _shared_nvimagecodec_endpoint

    # Only the thread that called fork survives in the child. Never inherit a
    # service owner thread or a lock that another parent thread may have held.
    _nvimagecodec_state = None
    _nvimagecodec_service_lock = threading.Lock()
    _shared_nvimagecodec_endpoint = None


os.register_at_fork(after_in_child=_reset_nvimagecodec_decode_service_after_fork)


class ImageMediaIO(MediaIO[LoadedImage]):
    """Configuration values can be user-provided either by --media-io-kwargs or
    by the runtime API field "media_io_kwargs". Ensure proper validation and
    error handling.
    """

    @classmethod
    def merge_kwargs(
        cls,
        default_kwargs: dict[str, Any] | None,
        runtime_kwargs: dict[str, Any] | None,
    ) -> dict[str, Any]:
        configured = (default_kwargs or {}).get("backend", PILLOW_IMAGE_BACKEND)
        if (
            configured == NVIMAGECODEC_IMAGE_BACKEND
            and runtime_kwargs
            and "ownership" in runtime_kwargs
        ):
            raise ValueError("Image decoder ownership is not configurable.")
        if runtime_kwargs and "backend" in runtime_kwargs:
            requested = runtime_kwargs["backend"]
            if requested != configured:
                raise ValueError(
                    f"Image backend is fixed at startup as {configured!r}, "
                    f"not {requested!r}."
                )
        if (
            configured == NVIMAGECODEC_IMAGE_BACKEND
            and runtime_kwargs
            and "batch_cap" in runtime_kwargs
        ):
            requested_cap = get_nvimagecodec_batch_cap(
                batch_cap=runtime_kwargs["batch_cap"],
            )
            configured_cap = get_nvimagecodec_batch_cap(
                batch_cap=(default_kwargs or {}).get("batch_cap")
            )
            if requested_cap != configured_cap:
                raise ValueError("Image batch cap is fixed at startup.")
        if (
            configured == NVIMAGECODEC_IMAGE_BACKEND
            and runtime_kwargs
            and "workspace_reservation_mib" in runtime_kwargs
        ):
            from vllm.multimodal.image_decoders.nvimagecodec import (
                get_nvimagecodec_workspace_bytes,
            )

            configured_bytes = get_nvimagecodec_workspace_bytes(
                (default_kwargs or {}).get("workspace_reservation_mib")
            )
            requested_bytes = get_nvimagecodec_workspace_bytes(
                runtime_kwargs["workspace_reservation_mib"]
            )
            if requested_bytes != configured_bytes:
                raise ValueError("Image workspace reservation is fixed at startup.")
        return super().merge_kwargs(default_kwargs, runtime_kwargs)

    def __init__(
        self,
        image_mode: str | None = "RGB",
        *,
        decoded_budget: MediaDecodedBudget | None = None,
        max_filesize_mb: int | float | None = 256,
        backend: str = PILLOW_IMAGE_BACKEND,
        **kwargs,
    ) -> None:
        super().__init__(max_filesize_mb=max_filesize_mb)

        # Target mode for loaded images; `None` keeps the original mode
        # (i.e. no conversion, alpha channel is preserved as-is).
        self.image_mode = image_mode
        self.decoded_budget = decoded_budget
        self.backend = validate_image_backend(backend)
        if self.backend == NVIMAGECODEC_IMAGE_BACKEND and "ownership" in kwargs:
            raise ValueError("Image decoder ownership is not configurable.")
        self.requires_async_loading = self.backend == NVIMAGECODEC_IMAGE_BACKEND

        # The torchcodec backend returns CHW uint8 tensors instead of PIL
        # images, for the images it supports.
        image_backend = kwargs.pop("image_backend", "pil")
        if image_backend not in IMAGE_BACKENDS:
            raise ValueError(
                f"Unknown image_backend {image_backend!r}. "
                f"Available backends: {list(IMAGE_BACKENDS)}"
            )
        if image_backend == "torchcodec" and not has_torchcodec_image_decoding():
            logger.warning_once(
                "image_backend='torchcodec' requires torchcodec >= 0.16; "
                "falling back to Pillow."
            )
            image_backend = "pil"
        self.image_backend = image_backend

        # `kwargs` contains custom arguments from
        # --media-io-kwargs for this modality, merged with
        # per-request runtime media_io_kwargs via merge_kwargs().
        # They can be passed to the underlying
        # media loaders (e.g. custom implementations)
        # for flexible control.
        self.kwargs = kwargs

        # Extract RGBA background color from kwargs if provided
        # Default to white background for backward compatibility
        rgba_bg = kwargs.get("rgba_background_color", (255, 255, 255))
        # Convert list to tuple for consistency
        if isinstance(rgba_bg, list):
            rgba_bg = tuple(rgba_bg)

        # Validate rgba_background_color format
        if not (
            isinstance(rgba_bg, tuple)
            and len(rgba_bg) == 3
            and all(isinstance(c, int) and 0 <= c <= 255 for c in rgba_bg)
        ):
            raise ValueError(
                "rgba_background_color must be a list or tuple of 3 integers "
                "in the range [0, 255]."
            )
        self.rgba_background_color = rgba_bg

    def _convert_image_mode(
        self, image: Image.Image | MediaWithBytes[Image.Image]
    ) -> Image.Image:
        """Convert image mode with custom background color."""
        if isinstance(image, MediaWithBytes):
            image = image.media
        if self.image_mode is None:
            return image
        return convert_image_mode(image, self.image_mode, self.rgba_background_color)

    def _io_config(self, mode_converted: bool) -> dict[str, Any] | None:
        if not mode_converted:
            return None
        return {
            "image_mode": self.image_mode,
            "rgba_background_color": self.rgba_background_color,
        }

    def _charge_decode_size(self, width: int, height: int) -> None:
        pixels = width * height
        max_pixels = envs.VLLM_MAX_IMAGE_PIXELS
        if max_pixels > 0 and pixels > max_pixels:
            raise ValueError(
                f"Image dimensions {width}x{height} ({pixels} pixels) exceed "
                f"the maximum of {max_pixels} pixels. Set "
                "VLLM_MAX_IMAGE_PIXELS to increase this limit."
            )
        if self.decoded_budget is not None:
            self.decoded_budget.charge(pixels * 4)

    def _load_bytes_pillow(self, data: bytes) -> LoadedImage:
        self._validate_encoded_size(len(data))
        try:
            # Pillow allocates the WebP canvas during open.
            webp_size = _webp_canvas_size(data)
            if webp_size is not None:
                self._charge_decode_size(*webp_size)

            image = open_image(BytesIO(data))
            if webp_size is None:
                self._charge_decode_size(*_decode_size(image, data))
            elif image.size != webp_size:
                raise Image.UnidentifiedImageError("Inconsistent WebP canvas size")
            if (
                self.image_backend == "torchcodec"
                and self.image_mode == "RGB"
                and can_decode_with_torchcodec(image, data)
                and (tensor := decode_image_torchcodec(data)) is not None
            ):
                io_config = self._io_config(image.mode != self.image_mode)
                return MediaWithBytes(tensor, data, io_config)
            image = normalize_image(image)
            image.load()
            converted = self._convert_image_mode(image)
        # Pillow can raise SyntaxError for corrupt chunks and RuntimeError
        # for decoder failures.
        except (
            OSError,
            Image.UnidentifiedImageError,
            SyntaxError,
            RuntimeError,
            Image.DecompressionBombError,
        ) as e:
            raise ValueError(f"Failed to load image: {e}") from e

        return MediaWithBytes(converted, data, self._io_config(converted is not image))

    def _prepare_bytes(self, data: bytes) -> LoadedImage | NvImageCodecInput:
        if self.backend == PILLOW_IMAGE_BACKEND:
            return self._load_bytes_pillow(data)
        self._validate_encoded_size(len(data))
        prepared = preflight_image_nvimagecodec(
            data,
            image_mode=self.image_mode,
        )
        if self.decoded_budget is not None:
            self.decoded_budget.charge(prepared.width * prepared.height * 4)
        return prepared

    def load_bytes(self, data: bytes) -> LoadedImage:
        if self.backend == NVIMAGECODEC_IMAGE_BACKEND:
            raise RuntimeError("nvImageCodec requires asynchronous image loading.")
        return self._load_bytes_pillow(data)

    async def load_bytes_async(
        self,
        data: bytes,
        *,
        executor: Executor | None = None,
    ) -> LoadedImage:
        return await self._load_async(lambda: data, executor=executor)

    async def _load_async(
        self,
        read_bytes: Callable[[], bytes],
        *,
        executor: Executor | None,
    ) -> LoadedImage:
        loop = asyncio.get_running_loop()
        prepared = await loop.run_in_executor(
            executor, lambda: self._prepare_bytes(read_bytes())
        )
        if isinstance(prepared, MediaWithBytes):
            return prepared

        if getattr(_shared_nvimagecodec_endpoint, "ipc_directory", None) is not None:
            return MediaWithBytes(
                prepared, prepared.data, {"backend": NVIMAGECODEC_IMAGE_BACKEND}
            )
        result = await _get_nvimagecodec_decode_service().decode(prepared)
        return MediaWithBytes(
            result, prepared.data, {"backend": NVIMAGECODEC_IMAGE_BACKEND}
        )

    async def load_base64_async(
        self,
        media_type: str,
        data: str,
        *,
        executor: Executor | None = None,
    ) -> LoadedImage:
        def read_bytes() -> bytes:
            self._validate_base64_size(data)
            return pybase64.b64decode(data, validate=True)

        return await self._load_async(read_bytes, executor=executor)

    async def load_file_async(
        self,
        filepath: Path,
        *,
        executor: Executor | None = None,
    ) -> LoadedImage:
        def read_bytes() -> bytes:
            self._validate_encoded_size(filepath.stat().st_size)
            return filepath.read_bytes()

        return await self._load_async(read_bytes, executor=executor)

    def load_base64(self, media_type: str, data: str) -> LoadedImage:
        self._validate_base64_size(data)
        return self.load_bytes(pybase64.b64decode(data, validate=True))

    def load_file(self, filepath: Path) -> LoadedImage:
        self._validate_encoded_size(filepath.stat().st_size)
        return self.load_bytes(filepath.read_bytes())

    def encode_base64(
        self,
        media: Image.Image,
        *,
        image_format: str = "PNG",
    ) -> str:
        image = media

        with BytesIO() as buffer:
            image = self._convert_image_mode(image)
            image.save(buffer, image_format)
            data = buffer.getvalue()

        return pybase64.b64encode(data).decode("utf-8")


class ImageEmbeddingMediaIO(MediaIO[torch.Tensor]):
    """Image embedding MediaIO implementation.

    Configuration values can be user-provided either by --media-io-kwargs or
    by the runtime API field "media_io_kwargs". Ensure proper validation and
    error handling.
    """

    def __init__(self) -> None:
        super().__init__()

    def _load_pickled_torch(self, data: bytes) -> torch.Tensor:
        return load_torch_payload(data, parameter="image_embeds")

    def _load_numpy(self, data: bytes) -> torch.Tensor:
        with BytesIO(data) as buffer:
            return numpy2tensor(np.load(buffer))

    def load_bytes(self, data: bytes) -> torch.Tensor:
        if data[:6] == MAGIC_NUMPY_PREFIX:
            return self._load_numpy(data)

        return self._load_pickled_torch(data)

    def load_base64(self, media_type: str, data: str) -> torch.Tensor:
        return self.load_bytes(pybase64.b64decode(data, validate=True))

    def load_file(self, filepath: Path) -> torch.Tensor:
        if filepath.suffix == ".npy":
            return numpy2tensor(np.load(filepath))

        with check_sparse_tensor_invariants_threadsafe():
            tensor = torch.load(filepath, weights_only=True)
            return safe_to_dense(tensor, parameter="image_embeds")

    def encode_base64(self, media: torch.Tensor) -> str:
        return tensor2base64(media)
