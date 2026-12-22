# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Offline inspection of the active HEVC parameter-set chain on pinned media."""

import argparse
import hashlib
import json
import mmap
from collections import Counter
from pathlib import Path
from time import perf_counter

from audit_hev1_payloads import hvcc, probe
from inspect_sample_entries import inspect_video


class Prefix:
    def __init__(self, nal):
        data = bytearray()
        zeros = 0
        for index in range(2, min(len(nal), 66)):
            byte = nal[index]
            if zeros == 2 and byte == 3:
                if index + 1 >= len(nal) or nal[index + 1] > 3:
                    raise ValueError("Malformed HEVC emulation prevention")
                zeros = 0
                continue
            data.append(byte)
            zeros = zeros + 1 if byte == 0 else 0
        self.length = len(data) * 8
        self.value = int.from_bytes(data, "big")

    def take(self, count):
        self.length -= count
        if self.length < 0:
            raise ValueError("Truncated HEVC header")
        return (self.value >> self.length) & ((1 << count) - 1)

    def ue(self, maximum):
        width = 0
        while not self.take(1):
            width += 1
            if (1 << width) - 1 > maximum:
                raise ValueError("Out-of-range HEVC ID")
        result = (1 << width) - 1 + self.take(width)
        if result > maximum:
            raise ValueError("Out-of-range HEVC ID")
        return result


def configured_chain(config):
    vps, sps, pps = (Prefix(next(iter(config[kind]))) for kind in (32, 33, 34))
    vps_id = vps.take(4)
    vps.take(2)
    if vps.take(6) or vps.take(3):
        raise ValueError("Not a single-layer, single-sublayer VPS")
    if sps.take(4) != vps_id or sps.take(3):
        raise ValueError("SPS does not use the canonical single-layer VPS")
    sps.take(1)
    sps.take(96)
    sps_id = sps.ue(15)
    pps_id = pps.ue(63)
    if pps.ue(15) != sps_id:
        raise ValueError("PPS does not use the canonical SPS")
    return vps_id, sps_id, pps_id


def slice_pps_id(nal, kind):
    prefix = Prefix(nal)
    prefix.take(1)
    if 16 <= kind <= 23:
        prefix.take(1)
    return prefix.ue(63)


def scan(path, packets=None):
    start = perf_counter()
    container = inspect_video(path)
    tag, length_size, known, _ = hvcc(path)
    entries = [entry for entry in container["entries"] if entry["tag"] == tag]
    if (
        tag != "hev1"
        or container["fragmented"]
        or len(entries) != 1
        or entries[0]["entry_count"] != 1
        or entries[0]["configurations"] != 1
        or length_size not in (1, 2, 4)
        or any(len(items) != 1 for items in known.values())
    ):
        raise ValueError("Expected one nonfragmented hev1 configuration and one chain")
    for kind, items in known.items():
        (nal,) = items
        if nal[:2] != bytes((kind << 1, 1)):
            raise ValueError("Noncanonical parameter-set header")
    chain = configured_chain(known)
    if packets is None:
        packets = probe(path, "-show_packets", "-show_entries", "packet=pos,size")[
            "packets"
        ]
    counters = Counter()
    with (
        path.open("rb") as source,
        mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as content,
        memoryview(content) as data,
    ):
        source_hash = hashlib.sha256(data).hexdigest()
        for packet in packets:
            pos = int(packet["pos"])
            end = pos + int(packet["size"])
            if not 0 <= pos < end <= len(data):
                raise ValueError("HEVC packet outside source")
            while pos < end:
                if end - pos < length_size + 2:
                    raise ValueError("Truncated HEVC packet")
                length = int.from_bytes(data[pos : pos + length_size], "big")
                pos += length_size
                if length < 2 or length > end - pos:
                    raise ValueError("Invalid HEVC NAL extent")
                first, second = data[pos], data[pos + 1]
                kind = first >> 1 & 63
                if first & 128 or not second & 7:
                    raise ValueError("Invalid HEVC NAL header")
                if kind < 32:
                    if (
                        first & 1
                        or second != 1
                        or kind
                        not in {
                            0,
                            1,
                            2,
                            3,
                            4,
                            5,
                            6,
                            7,
                            8,
                            9,
                            16,
                            17,
                            18,
                            19,
                            20,
                            21,
                        }
                    ):
                        raise ValueError("Unsupported VCL NAL layer or type")
                    if (
                        slice_pps_id(data[pos : pos + min(length, 12)], kind)
                        != chain[2]
                    ):
                        raise ValueError(
                            "Slice references a PPS outside the configuration"
                        )
                    counters["vcl"] += 1
                    counters["trail_n"] += int(kind == 0)
                elif kind in known:
                    if bytes(data[pos : pos + length]) not in known[kind]:
                        raise ValueError(
                            "In-band definition changed or added a parameter set"
                        )
                    counters["identical_repeats"] += 1
                pos += length
    if not counters["vcl"]:
        raise ValueError("No VCL NALs")
    return {
        "path": path.name,
        "sha256": source_hash,
        "validator": "fixed-chain-v1-audit",
        "canonical_chain": dict(zip(("vps", "sps", "pps"), chain, strict=True)),
        "packets": len(packets),
        "slice_headers": counters["vcl"],
        "trail_n": counters["trail_n"],
        "identical_repeats": counters["identical_repeats"],
        "offline_seconds": perf_counter() - start,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("audit", type=Path)
    args = parser.parse_args()
    for row in map(json.loads, args.audit.read_text().splitlines()):
        print(json.dumps(scan(args.corpus / row["path"])), flush=True)
