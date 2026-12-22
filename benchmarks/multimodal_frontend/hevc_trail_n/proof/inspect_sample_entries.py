# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Inspect container and HEVC configuration without decoding or copying videos."""

import json
import sys
from pathlib import Path
from struct import unpack


def boxes(stream, start, end):
    while start < end:
        stream.seek(start)
        size, kind = unpack(">I4s", stream.read(8))
        header = 8
        if size == 1:
            (size,) = unpack(">Q", stream.read(8))
            header = 16
        if size == 0:
            size = end - start
        if size < header or start + size > end:
            raise ValueError(f"Bad box extent for {kind}: {start} {size} {end}")
        yield kind, start + header, start + size
        start += size


def children(stream, parents, kind):
    return [
        (start, end)
        for low, high in parents
        for name, start, end in boxes(stream, low, high)
        if name == kind
    ]


def inspect_video(file):
    with file.open("rb") as stream:
        top = [(0, file.stat().st_size)]
        moov = children(stream, top, b"moov")
        tracks = children(stream, moov, b"trak")
        media = children(stream, tracks, b"mdia")
        info = children(stream, media, b"minf")
        tables = children(stream, info, b"stbl")
        entries = []
        for start, stop in children(stream, tables, b"stsd"):
            stream.seek(start + 4)
            (count,) = unpack(">I", stream.read(4))
            for tag, payload, end in boxes(stream, start + 8, stop):
                entry = {"tag": tag.decode("ascii"), "entry_count": count}
                if tag in (b"hvc1", b"hev1"):
                    config = children(stream, [(payload + 78, end)], b"hvcC")
                    entry["configurations"] = len(config)
                    if len(config) == 1:
                        stream.seek(config[0][0])
                        data = stream.read(config[0][1] - config[0][0])
                        entry["summary_layers"] = (data[21] >> 3) & 7
                        layers, offset = {}, 23
                        for _ in range(data[22]):
                            header, nals = unpack(">BH", data[offset : offset + 3])
                            offset += 3
                            for _ in range(nals):
                                (length,) = unpack(">H", data[offset : offset + 2])
                                nal = data[offset + 2 : offset + 2 + length]
                                kind = header & 63
                                if kind in (32, 33):
                                    maximum = (
                                        (nal[3] >> 1) if kind == 32 else (nal[2] >> 1)
                                    ) & 7
                                    layers.setdefault(
                                        "vps" if kind == 32 else "sps", []
                                    ).append(maximum + 1)
                                offset += 2 + length
                        entry["actual_layers"] = layers
                entries.append(entry)
        return {
            "path": file.name,
            "fragmented": bool(
                children(stream, moov, b"mvex") or children(stream, top, b"moof")
            ),
            "entries": entries,
        }


if __name__ == "__main__":
    corpus, manifest = map(Path, sys.argv[1:])
    records = json.loads(manifest.read_text())["records"]
    for path in sorted({row["path"] for row in records if row["kind"] == "video"}):
        print(json.dumps(inspect_video(corpus / path)))
