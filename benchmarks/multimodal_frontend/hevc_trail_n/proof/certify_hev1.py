# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Certify fixed HEVC parameter sets on an immutable local video snapshot."""

import argparse
import fcntl
import json
import os
import shutil
from contextlib import contextmanager
from pathlib import Path
from struct import iter_unpack, unpack

from audit_hev1_payloads import probe
from inspect_sample_entries import boxes
from prove_fixed_sets import scan


def singleton(stream, extent, kind):
    (match,) = [item[1:] for item in boxes(stream, *extent) if item[0] == kind]
    return match


def u32(stream):
    return unpack(">I", stream.read(4))[0]


def track_and_extents(path):
    with path.open("rb") as stream:
        file_size = path.stat().st_size
        root = list(boxes(stream, 0, file_size))
        if any(kind == b"moof" for kind, *_ in root):
            raise ValueError("Fragmented video")
        (movie,) = [item[1:] for item in root if item[0] == b"moov"]
        children = list(boxes(stream, *movie))
        if any(kind == b"mvex" for kind, *_ in children):
            raise ValueError("Fragmented movie")
        videos = []
        for kind, start, end in children:
            if kind != b"trak":
                continue
            track = (start, end)
            media = singleton(stream, track, b"mdia")
            handler, _ = singleton(stream, media, b"hdlr")
            stream.seek(handler + 8)
            if stream.read(4) == b"vide":
                videos.append((track, media))
        ((track, media),) = videos
        header, _ = singleton(stream, track, b"tkhd")
        stream.seek(header)
        version = stream.read(1)
        if version not in (b"\0", b"\1"):
            raise ValueError("Unknown track ID format")
        stream.seek(header + (12 if version == b"\0" else 20))
        track_id = u32(stream)
        info = singleton(stream, media, b"minf")
        data = singleton(stream, info, b"dinf")
        dref, dref_end = singleton(stream, data, b"dref")
        stream.seek(dref)
        if u32(stream) != 0 or u32(stream) != 1:
            raise ValueError("Expected one local data reference")
        ((kind, flags, end),) = boxes(stream, dref + 8, dref_end)
        stream.seek(flags)
        if kind != b"url " or end - flags != 4 or u32(stream) != 1:
            raise ValueError("External data reference")
        table = singleton(stream, info, b"stbl")
        descriptions, desc_end = singleton(stream, table, b"stsd")
        stream.seek(descriptions)
        if u32(stream) != 0 or u32(stream) != 1:
            raise ValueError("Expected one video sample description")
        ((kind, entry, entry_end),) = boxes(stream, descriptions + 8, desc_end)
        stream.seek(entry + 6)
        if kind != b"hev1" or entry_end - entry < 78 or stream.read(2) != b"\0\1":
            raise ValueError("Not a self-contained hev1 entry")
        config = singleton(stream, (entry + 78, entry_end), b"hvcC")
        if not 23 <= config[1] - config[0] <= 16 * 1024:
            raise ValueError("Invalid configuration size")
        stream.seek(config[0])
        configuration = stream.read(config[1] - config[0])
        mapping, mapping_end = singleton(stream, table, b"stsc")
        stream.seek(mapping)
        if u32(stream) != 0:
            raise ValueError("Unknown sample-to-chunk version")
        entries = u32(stream)
        if not entries or mapping_end - mapping != 8 + entries * 12:
            raise ValueError("Invalid sample-to-chunk extent")
        runs = list(iter_unpack(">III", stream.read(entries * 12)))
        previous = 0
        for first, samples, description in runs:
            if (
                not samples
                or description != 1
                or first <= previous
                or (not previous and first != 1)
            ):
                raise ValueError("Invalid sample-to-chunk mapping")
            previous = first
        sizes, sizes_end = singleton(stream, table, b"stsz")
        stream.seek(sizes)
        if u32(stream) != 0:
            raise ValueError("Unknown sample-size table version")
        fixed, count = u32(stream), u32(stream)
        if not count or sizes_end - sizes != 12 + (0 if fixed else count * 4):
            raise ValueError("Invalid sample-size table")
        lengths = (
            (fixed for _ in range(count))
            if fixed
            else (size for (size,) in iter_unpack(">I", stream.read(count * 4)))
        )
        ((kind, offsets, offsets_end),) = [
            item for item in boxes(stream, *table) if item[0] in (b"stco", b"co64")
        ]
        stream.seek(offsets)
        if u32(stream) != 0:
            raise ValueError("Unknown chunk-offset table version")
        chunks = u32(stream)
        width = 4 if kind == b"stco" else 8
        if chunks < previous or offsets_end - offsets != 8 + chunks * width:
            raise ValueError("Invalid chunk-offset table")
        positions = iter_unpack(
            ">I" if width == 4 else ">Q", stream.read(chunks * width)
        )
        extents = []
        run = 0
        for chunk, (offset,) in enumerate(positions, 1):
            if run + 1 < len(runs) and chunk == runs[run + 1][0]:
                run += 1
            for _ in range(runs[run][1]):
                size = next(lengths, 0)
                if not size or offset + size > file_size:
                    raise ValueError("Sample outside source or table")
                extents.append((offset, size))
                offset += size
        if len(extents) != count:
            raise ValueError("Chunk map did not cover all samples")
        extents.sort()
        if any(
            start + size > following
            for (start, size), (following, _) in zip(extents, extents[1:])
        ):
            raise ValueError("Overlapping samples")
        return track_id, configuration, extents


@contextmanager
def snapshot(source):
    fd = os.memfd_create("hev1-proof", os.MFD_ALLOW_SEALING | os.MFD_CLOEXEC)
    with os.fdopen(fd, "w+b") as target, source.open("rb") as original:
        shutil.copyfileobj(original, target, length=4 * 1024 * 1024)
        target.flush()
        fcntl.fcntl(
            fd,
            fcntl.F_ADD_SEALS,
            fcntl.F_SEAL_WRITE
            | fcntl.F_SEAL_GROW
            | fcntl.F_SEAL_SHRINK
            | fcntl.F_SEAL_SEAL,
        )
        yield Path(f"/proc/{os.getpid()}/fd/{fd}")


def certify(source):
    with snapshot(source) as sealed:
        track, configuration, extents = track_and_extents(sealed)
        (selected,) = probe(
            sealed,
            "-show_streams",
            "-show_data",
            "-show_entries",
            "stream=id,codec_tag_string,extradata",
        )["streams"]
        raw = bytes.fromhex(
            " ".join(
                line.partition(":")[2].strip().split("  ", 1)[0]
                for line in selected["extradata"].splitlines()
                if ":" in line
            )
        )
        if (
            selected["codec_tag_string"] != "hev1"
            or raw != configuration
            or ("id" in selected and int(selected["id"], 0) != track)
        ):
            raise ValueError(
                "Selected track or configuration disagrees with the container"
            )
        packets = probe(
            sealed, "-show_packets", "-show_entries", "packet=pos,size,flags"
        )["packets"]
        if (
            any("C" in packet["flags"] for packet in packets)
            or sorted((int(packet["pos"]), int(packet["size"])) for packet in packets)
            != extents
        ):
            raise ValueError("Demuxed packets do not cover the exact container samples")
        audit = scan(sealed, packets)
        return {
            "validator": "fixed-hev1-v1",
            "path": source.name,
            "track_id": track,
            "sha256": audit["sha256"],
            "length": sealed.stat().st_size,
            "samples": len(extents),
            "slice_headers": audit["slice_headers"],
            "trail_n": audit["trail_n"],
            "identical_repeats": audit["identical_repeats"],
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    for path in parser.parse_args().paths:
        print(json.dumps(certify(path)), flush=True)
