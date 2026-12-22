# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import argparse
import hashlib
import json
import random
from pathlib import Path

import pyarrow.parquet as pq

REVISION = "6e4bebb03202e1ddbf3d37703e560e51c5aa2d64"
PARQUET_SHA256 = "8dc7f8c8830aa49dd08a82592f8276899472a145155dde3bea5dd6914a65a9b4"
PROMPT = (
    "Select the best answer to the following multiple-choice question based on the "
    "video. "
    "Respond with only the letter of the correct option.\n{question}\n{options}\n"
    "The best answer is:"
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--list-videos", action="store_true")
    args = parser.parse_args()
    parquet = args.corpus / "test.parquet"
    if hashlib.sha256(parquet.read_bytes()).hexdigest() != PARQUET_SHA256:
        raise ValueError("Unexpected Video-MME-v2 parquet checksum")
    groups = {}
    for row in pq.read_table(parquet).to_pylist():
        groups.setdefault(row["video_id"], []).append(row)
    video_ids = sorted(groups)
    random.Random(0).shuffle(video_ids)
    ordered = [row for video_id in video_ids[:24] for row in groups[video_id]]
    random.Random(1).shuffle(ordered)
    if len(ordered) != 96:
        raise ValueError("Expected 96 source questions")
    files = sorted({f"{row['video_id']}.mp4" for row in ordered[:25]})
    if args.list_videos:
        print("\n".join(files))
        return
    checksums = {}
    for name in files:
        with (args.corpus / "vmme2-videos" / name).open("rb") as video:
            checksums[name] = hashlib.file_digest(video, "sha256").hexdigest()
    records = []
    for position, row in enumerate(ordered[:25]):
        filename = f"{row['video_id']}.mp4"
        options = "\n".join(
            option for option in row["options"].splitlines() if option.strip()
        )
        records.append(
            {
                "id": row["question_id"],
                "kind": "video",
                "phase": "measured" if position else "warmup",
                "path": f"vmme2-videos/{filename}",
                "sha256": checksums[filename],
                "prompt": PROMPT.format(question=row["question"], options=options),
            }
        )
    with (args.corpus / "manifest.json").open("x") as manifest:
        json.dump({"revision": REVISION, "records": records}, manifest, indent=2)
        manifest.write("\n")


if __name__ == "__main__":
    main()
