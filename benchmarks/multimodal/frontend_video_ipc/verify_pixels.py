# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import hashlib
import json
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from torch.multiprocessing import get_context

from vllm.multimodal.cuda_ipc import CudaIpcConsumer
from vllm.multimodal.gpu_ipc_memory import maybe_init_mm_gpu_ipc_pool
from vllm.multimodal.media.image import ImageMediaIO
from vllm.multimodal.media.video import VideoMediaIO
from vllm.multimodal.video_decoders import pynvvideocodec as loader
from vllm.transformers_utils.processors.nano_nemotron_vl import (
    cvcuda_bicubic_resize,
    get_video_target_size_and_feature_size,
)


def pixel_digest(pixels):
    return hashlib.sha256(pixels.cpu().numpy()).hexdigest()


def consume(directory, connection):
    consumer = CudaIpcConsumer(Path(directory))
    while (ticket := connection.recv()) is not None:
        pixels = consumer.consume(ticket, lambda pixels: pixels.clone())
        connection.send((tuple(pixels.shape), pixel_digest(pixels)))


def verify():
    config = json.loads(Path("/processor.json").read_bytes())
    if "video_target_num_patches" not in config:
        config = config["image_processor"]

    def frame_size(height, width):
        out_width, out_height, _ = get_video_target_size_and_feature_size(
            orig_w=width,
            orig_h=height,
            target_patches=config["video_target_num_patches"],
            maintain_aspect_ratio=config["video_maintain_aspect_ratio"],
            patch_size=config["patch_size"],
            downsample_ratio=config["downsample_ratio"],
        )
        return out_height, out_width

    observed: list[tuple[int, int, bool]] = []
    original_get_decoder = loader.PyNvVideoCodecDecoderSlot.get_decoder

    class Observe:
        def __init__(self, decoder):
            self.decoder = decoder

        def __len__(self):
            return len(self.decoder)

        def __getattr__(self, name):
            return getattr(self.decoder, name)

        def get_batch_frames_by_index(self, indices, **kwargs):
            frames = self.decoder.get_batch_frames_by_index(indices, **kwargs)
            observed.extend(
                (index, frame.timestamp, bool(kwargs))
                for index, frame in zip(indices, frames, strict=True)
            )
            return frames

    def observe_decoder(slot, *args, **kwargs):
        return Observe(original_get_decoder(slot, *args, **kwargs))

    patch.object(
        loader.PyNvVideoCodecDecoderSlot, "get_decoder", observe_decoder
    ).start()
    pool = maybe_init_mm_gpu_ipc_pool(16, 4)
    assert pool is not None
    device = torch.device("cuda:0")
    video_io = VideoMediaIO(
        ImageMediaIO(),
        num_frames=128,
        fps=2,
        video_backend="nemotron_vl",
        backend="pynvvideocodec",
        parallel_decode=True,
        max_width=1920,
        max_height=1920,
    )
    manifest = json.loads(Path("/kit/manifest.json").read_bytes())
    names = [
        row["path"]
        for row in manifest["records"]
        if row["path"].rsplit("/", 1)[-1]
        in {
            "035.mp4",
            "716.mp4",
            "215.mp4",
            "314.mp4",
        }
        and row["kind"] == "video"
    ]
    assert len(names) >= 3, names
    names = list(dict.fromkeys(names))
    ctx = get_context("spawn")
    with TemporaryDirectory(prefix="vmm-", dir="/tmp") as directory:
        parent, child = ctx.Pipe()
        reader = ctx.Process(target=consume, args=(directory, child))
        reader.start()
        child.close()
        try:
            for path in names + names[:1]:
                source = (Path("/corpus") / path).read_bytes()
                observed.clear()
                frames, baseline_metadata = video_io.load_bytes(source).media
                baseline_pts = sorted(observed)
                baseline_metadata.pop("original_video_bytes")
                size = frame_size(*frames.shape[1:3])
                resized = cvcuda_bicubic_resize(torch.as_tensor(frames), size, device)
                baseline_pixels = tuple(resized.shape), pixel_digest(resized)

                observed.clear()
                with loader.frontend_pynv_cuda_ipc(directory, frame_size):
                    ticket, candidate_metadata = video_io.load_bytes(source).media
                    parent.send(ticket)
                    assert parent.poll(120), "IPC consumer did not receive pixels"
                    candidate_pixels = parent.recv()
                candidate_metadata.pop("original_video_bytes")
                assert baseline_metadata == candidate_metadata
                assert baseline_pts == sorted(observed)
                assert baseline_pixels == candidate_pixels, (
                    path,
                    baseline_pixels,
                    candidate_pixels,
                )
                deadline = time.monotonic() + 10
                while (
                    pool.available_bytes != pool.total_bytes
                    and time.monotonic() < deadline
                ):
                    time.sleep(0.01)
                assert pool.available_bytes == pool.total_bytes
                print(
                    json.dumps(
                        {
                            "path": path,
                            "samples": len(observed),
                            "resize_digest": candidate_pixels[1],
                        }
                    ),
                    flush=True,
                )
            parent.send(None)
            reader.join(30)
            assert reader.exitcode == 0, reader.exitcode
        finally:
            parent.close()
            if reader.is_alive():
                reader.terminate()
                reader.join(10)


if __name__ == "__main__":
    assert os.environ["VLLM_PYNVVC_HEVC_TRAIL_N"] == "1"
    verify()
