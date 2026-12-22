# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Inventory in-band HEVC parameter sets and NAL layers in pinned MP4 videos."""

import argparse
import json
import mmap
import subprocess
from collections import Counter
from pathlib import Path
from time import perf_counter

PARAMETER_SETS = {32, 33, 34}


def probe(path, *options):
    return json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                *options,
                "-of",
                "json",
                str(path),
            ]
        )
    )


def hvcc(path):
    (stream,) = probe(
        path,
        "-show_streams",
        "-show_data",
        "-show_entries",
        "stream=codec_name,codec_tag_string,extradata,extradata_size",
    )["streams"]
    if stream["codec_name"] != "hevc" or stream["codec_tag_string"] not in {
        "hvc1",
        "hev1",
    }:
        raise ValueError(f"Unexpected selected sample codec: {path}")
    data = bytes.fromhex(
        " ".join(
            line.partition(":")[2].strip().split("  ", 1)[0]
            for line in stream["extradata"].splitlines()
            if ":" in line
        )
    )
    if (
        len(data) != stream.get("extradata_size", len(data))
        or len(data) < 23
        or data[0] != 1
    ):
        raise ValueError(f"Invalid configuration record: {path}")
    length_size = (data[21] & 3) + 1
    offset = 23
    sets = {kind: set() for kind in PARAMETER_SETS}
    complete = {}
    for _ in range(data[22]):
        if offset + 3 > len(data):
            raise ValueError(f"Truncated configuration array: {path}")
        header = data[offset]
        kind = header & 63
        count = int.from_bytes(data[offset + 1 : offset + 3], "big")
        offset += 3
        if kind in PARAMETER_SETS:
            complete[kind] = bool(header & 128) and complete.get(kind, True)
        for _ in range(count):
            length = int.from_bytes(data[offset : offset + 2], "big")
            offset += 2
            if length < 2 or offset + length > len(data):
                raise ValueError(f"Invalid configuration NAL length: {path}")
            unit = data[offset : offset + length]
            if (unit[0] >> 1) & 63 != kind:
                raise ValueError(f"Inconsistent configuration NAL type: {path}")
            if kind in PARAMETER_SETS:
                sets[kind].add(unit)
            offset += length
    if offset != len(data):
        raise ValueError(f"Trailing bytes in configuration record: {path}")
    return stream["codec_tag_string"], length_size, sets, complete


def audit(path):
    started = perf_counter()
    tag, length_size, known, complete = hvcc(path)
    entries = probe(path, "-show_packets", "-show_entries", "packet=pos,size,flags")[
        "packets"
    ]
    demuxed = perf_counter()
    types = Counter()
    inband = Counter()
    missing_from_hvcc = Counter()
    missing_by_kind = {kind: set() for kind in PARAMETER_SETS}
    nonbase_vcl = 0
    nonbase_parameter_sets = 0
    invalid_nal_headers = 0
    packets_with_parameter_sets = 0
    with (
        path.open("rb") as file,
        mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as source,
    ):
        for entry in entries:
            pos = int(entry["pos"])
            stop = pos + int(entry["size"])
            if not 0 <= pos < stop <= len(source):
                raise ValueError(f"Packet outside the file: {path}, {entry}")
            packet_has_parameter_sets = False
            while pos < stop:
                if stop - pos < length_size + 2:
                    raise ValueError(
                        f"Truncated NAL length/header: {path}, offset={pos}"
                    )
                length = int.from_bytes(source[pos : pos + length_size], "big")
                pos += length_size
                if length < 2 or pos + length > stop:
                    raise ValueError(f"Invalid NAL length: {path}, offset={pos}")
                first, second = source[pos : pos + 2]
                kind = (first >> 1) & 63
                layer_id = ((first & 1) << 5) | (second >> 3)
                temporal_plus_one = second & 7
                invalid_nal_headers += bool(first & 128) or temporal_plus_one == 0
                types[kind] += 1
                if kind < 32:
                    nonbase_vcl += layer_id != 0 or temporal_plus_one != 1
                if kind in PARAMETER_SETS:
                    packet_has_parameter_sets = True
                    inband[kind] += 1
                    nonbase_parameter_sets += layer_id != 0 or temporal_plus_one != 1
                    unit = source[pos : pos + length]
                    if unit not in known[kind]:
                        missing_from_hvcc[kind] += 1
                        missing_by_kind[kind].add(unit)
                pos += length
            packets_with_parameter_sets += packet_has_parameter_sets
    if not entries or sum(count for kind, count in types.items() if kind < 32) == 0:
        raise ValueError(f"No coded pictures: {path}")
    return {
        "path": path.name,
        "tag": tag,
        "packets": len(entries),
        "nal_types": dict(types),
        "configuration_sets": {
            kind: len(values) for kind, values in sorted(known.items())
        },
        "configuration_complete": complete,
        "inband": dict(inband),
        "packets_with_parameter_sets": packets_with_parameter_sets,
        "inband_outside_configuration": dict(missing_from_hvcc),
        "unique_inband_outside_configuration": {
            kind: len(values) for kind, values in sorted(missing_by_kind.items())
        },
        "nonbase_vcl": nonbase_vcl,
        "nonbase_parameter_sets": nonbase_parameter_sets,
        "invalid_nal_headers": invalid_nal_headers,
        "demux_wall_s": demuxed - started,
        "scan_wall_s": perf_counter() - demuxed,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("names", type=Path, help="one relative MP4 path per line")
    args = parser.parse_args()
    names = args.names.read_text().splitlines()
    if not names or len(names) != len(set(names)):
        raise ValueError("Empty or duplicate path list")
    for name in names:
        print(
            json.dumps(audit((args.root / name).resolve()), sort_keys=True), flush=True
        )
