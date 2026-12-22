# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Rebuild the pinned request order without redistributing dataset annotations."""

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
from build_video_manifest import PARQUET_SHA256, PROMPT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if hashlib.sha256(args.parquet.read_bytes()).hexdigest() != PARQUET_SHA256:
        raise ValueError("Unexpected Video-MME-v2 parquet checksum")

    question_ids = (
        Path(__file__).with_name("question-order.txt").read_text().splitlines()
    )
    source = {
        row["question_id"]: row for row in pq.read_table(args.parquet).to_pylist()
    }
    with args.output.open("x") as stream:
        for position, question_id in enumerate(question_ids, 1):
            row = source[question_id]
            options = "\n".join(
                option for option in row["options"].splitlines() if option.strip()
            )
            record = {
                "kind": "video",
                "line": position,
                "question_id": question_id,
                "video": f"{row['video_id']}.mp4",
                "prompt": PROMPT.format(question=row["question"], options=options),
            }
            stream.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
