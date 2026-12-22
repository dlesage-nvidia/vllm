# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Opt-in registry for offline HEVC proofs bound to sealed local videos."""

import argparse
import fcntl
import json
import os
import sys
from collections.abc import Generator
from contextlib import contextmanager
from hashlib import sha256
from io import FileIO
from pathlib import Path
from threading import Lock
from typing import BinaryIO, NamedTuple

_SNAPSHOT_ENV = "VLLM_PYNVVC_HEVC_SNAPSHOTS"
_MAX_SNAPSHOT_BYTES = 4 << 30


def _snapshot_seals() -> int:
    return (
        fcntl.F_SEAL_SEAL | fcntl.F_SEAL_WRITE | fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK
    )


class VideoSnapshot(NamedTuple):
    handle: str
    device: int
    inode: int
    length: int
    track_id: int


class CertifiedVideos:
    def __init__(self, sources: dict[str, VideoSnapshot]) -> None:
        self._sources = sources
        self._pinned: dict[VideoSnapshot, BinaryIO] = {}
        self._active: dict[int, tuple[bytes, str, int]] = {}
        self._lock = Lock()

    @contextmanager
    def read(self, path: Path) -> Generator[bytes | None]:
        source = self._sources.get(str(path))
        handle = None if source is None else self._pin_snapshot(source)
        if handle is None or source is None:
            yield None
            return
        try:
            with open(handle, "rb") as stream:
                data = stream.read()
        except OSError:
            yield None
            return
        if len(data) != source.length:
            yield None
            return

        with self._lock:
            self._active[id(data)] = (data, handle, source.track_id)
        try:
            yield data
        finally:
            with self._lock:
                del self._active[id(data)]

    def _pin_snapshot(self, source: VideoSnapshot) -> str | None:
        with self._lock:
            pinned = self._pinned.get(source)
            if pinned is not None:
                return f"/proc/self/fd/{pinned.fileno()}"
            try:
                with open(source.handle, "rb") as stream:
                    fd = stream.fileno()
                    info = os.fstat(fd)
                    seals = _snapshot_seals()
                    if (info.st_dev, info.st_ino, info.st_size) != source[1:4] or (
                        fcntl.fcntl(fd, fcntl.F_GET_SEALS) & seals != seals
                    ):
                        return None
                    pinned = FileIO(os.dup(fd), "rb")
            except (AttributeError, OSError):
                return None
            self._pinned[source] = pinned
            return f"/proc/self/fd/{pinned.fileno()}"

    def decoder_input(self, data: bytes) -> tuple[bytes | str, int]:
        with self._lock:
            active = self._active.get(id(data))
        return (active[1], active[2]) if active and active[0] is data else (data, 0)


def _configured_videos() -> CertifiedVideos | None:
    raw = os.environ.get(_SNAPSHOT_ENV)
    if raw is None:
        return None
    return CertifiedVideos(
        {path: VideoSnapshot(*row) for path, row in json.loads(raw).items()}
    )


certified_videos = _configured_videos()


def _seal(path: Path, fd: int, length: int, checksum: str) -> None:
    digest = sha256()
    size = 0
    with path.open("rb") as stream, open(fd, "wb", closefd=False) as target:
        while block := stream.read(4 << 20):
            size += len(block)
            if size > length:
                raise ValueError("File is larger than its proof")
            digest.update(block)
            target.write(block)
    if size != length or digest.hexdigest() != checksum:
        raise ValueError("File content differs from its proof")
    fcntl.fcntl(fd, fcntl.F_ADD_SEALS, _snapshot_seals())


@contextmanager
def seal_certified_videos(
    root: Path, proofs: list[dict]
) -> Generator[dict[str, VideoSnapshot]]:
    """Keep certified input bytes and open descriptors alive for the launcher."""
    root = root.resolve(strict=True)
    snapshots: dict[str, VideoSnapshot] = {}
    descriptors = []
    seen = set()
    budget = _MAX_SNAPSHOT_BYTES
    try:
        for proof in proofs:
            path = (root / proof["path"]).resolve()
            length, track_id = proof["length"], proof["track_id"]
            if (
                root not in path.parents
                or path in seen
                or proof["validator"] != "fixed-hev1-v1"
                or not isinstance(length, int)
                or not 0 < length <= budget
                or not isinstance(track_id, int)
                or not 0 < track_id < 2**32
            ):
                raise ValueError(f"Invalid proof or snapshot budget exceeded: {path}")
            seen.add(path)
            fd = os.memfd_create("vllm-hevc-proof", os.MFD_ALLOW_SEALING)
            try:
                _seal(path, fd, length, proof["sha256"])
            except (OSError, ValueError) as error:
                os.close(fd)
                print(f"HEVC proof ignored for {path}: {error}", file=sys.stderr)
                continue
            except BaseException:
                os.close(fd)
                raise
            descriptors.append(fd)
            info = os.fstat(fd)
            snapshots[str(path)] = VideoSnapshot(
                f"/proc/{os.getpid()}/fd/{fd}",
                info.st_dev,
                info.st_ino,
                length,
                track_id,
            )
            budget -= length
        yield snapshots
    finally:
        for fd in descriptors:
            os.close(fd)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--media-root", required=True, type=Path)
    parser.add_argument("--proofs", required=True, type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("a serving command is required after --")
    with args.proofs.open() as stream:
        proofs = [json.loads(line) for line in stream if line.strip()]
    with seal_certified_videos(args.media_root, proofs) as snapshots:
        env = dict(os.environ, **{_SNAPSHOT_ENV: json.dumps(snapshots)})
        os.execvpe(command[0], command, env)


if __name__ == "__main__":
    main()
