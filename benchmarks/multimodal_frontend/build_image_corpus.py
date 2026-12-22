# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import argparse
import ast
import hashlib
import json
from collections import Counter
from io import BytesIO
from pathlib import Path

import pyarrow.parquet as pq
import regex as re
from PIL import Image, ImageOps

REVISION = "0d7426df4ccb3d8704a992fe6850abee7c262127"
SHARDS = {
    "test-00000-of-00002.parquet": (
        "1a4e66a232e89fd3f3b4cb8090ca429c046b0cd00c8171a8c38b31ad518ea957"
    ),
    "test-00001-of-00002.parquet": (
        "cdb73c3bfbfc79401c354e50e8f9baf245c5520e7d035f10574452645c37c751"
    ),
}
MAX_PIXELS = 3840 * 2160
SEED = "gb300-mmmu-pro-v1"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def eligible(data):
    with Image.open(BytesIO(data)) as image:
        image.verify()
    with Image.open(BytesIO(data)) as image:
        orientation = image.getexif().get(274, 1)
        width, height = image.size
        if orientation in {5, 6, 7, 8}:
            width, height = height, width
        if (
            getattr(image, "n_frames", 1) != 1
            or width <= 4
            or width * height > MAX_PIXELS
        ):
            return None
        return width, height


def jpeg_bytes(source):
    with Image.open(BytesIO(source)) as original:
        source_format = original.format
        original.load()
        if (
            source_format == "JPEG"
            and original.mode == "RGB"
            and "exif" not in original.info
            and source.endswith(b"\xff\xd9")
        ):
            return source, source_format, False
        image = ImageOps.exif_transpose(original)
        rgba = image.convert("RGBA")
        matte = Image.new("RGBA", image.size, "white")
        rgb = Image.alpha_composite(matte, rgba).convert("RGB")
        output = BytesIO()
        rgb.save(output, format="JPEG", quality=95, subsampling=0, progressive=False)
        return output.getvalue(), source_format, True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    candidates, skipped, seen = [], Counter(), set()
    image_keys = [f"image_{index}" for index in range(1, 8)]
    for name, checksum in SHARDS.items():
        path = args.data / name
        if file_digest(path) != checksum:
            raise ValueError(f"Wrong dataset shard: {path}")
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(
            batch_size=32, columns=["id", "subject", "question", "options", *image_keys]
        ):
            for row in batch.to_pylist():
                keys = [key for key in image_keys if row[key] and row[key]["bytes"]]
                if keys != ["image_1"] or re.findall(
                    r"<image\s+\d+>", row["question"]
                ) != ["<image 1>"]:
                    skipped["not_one_positioned_image"] += 1
                    continue
                options = ast.literal_eval(row["options"])
                if len(options) != 10 or not all(
                    isinstance(item, str) for item in options
                ):
                    skipped["not_ten_text_choices"] += 1
                    continue
                source = row["image_1"]["bytes"]
                try:
                    dimensions = eligible(source)
                except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
                    dimensions = None
                if dimensions is None:
                    skipped["image_limits_or_invalid"] += 1
                    continue
                source_digest = digest(source)
                if source_digest in seen:
                    skipped["duplicate_source_image"] += 1
                    continue
                seen.add(source_digest)
                rank = digest(f"{SEED}:{row['id']}".encode())
                candidates.append(
                    (dimensions[0] * dimensions[1], rank, row, options, source_digest)
                )

    candidates.sort(key=lambda item: item[:2])
    selected = {"warmup": [], "measured": []}
    strata = []
    for index in range(4):
        start, end = (index * len(candidates) // 4, (index + 1) * len(candidates) // 4)
        stratum = candidates[start:end]
        if len(stratum) < 7:
            raise ValueError("Too few eligible images")
        strata.append(
            {
                "index": index,
                "eligible": len(stratum),
                "min_pixels": stratum[0][0],
                "max_pixels": stratum[-1][0],
            }
        )
        ranked = sorted(stratum, key=lambda item: item[1])[:7]
        selected["warmup"].append((index, ranked[0]))
        selected["measured"].extend((index, item) for item in ranked[1:])

    args.out.mkdir()
    (args.out / "images").mkdir()
    records = []
    encoded_digests = set()
    for phase, items in selected.items():
        for stratum, (_, rank, row, options, source_digest) in sorted(
            items, key=lambda item: item[1][1]
        ):
            encoded, source_format, reencoded = jpeg_bytes(row["image_1"]["bytes"])
            width, height = eligible(encoded)
            checksum = digest(encoded)
            if checksum in encoded_digests:
                raise ValueError(f"Duplicate final image: {row['id']}")
            encoded_digests.add(checksum)
            relpath = f"images/{rank[:16]}.jpg"
            (args.out / relpath).write_bytes(encoded)
            before, after = row["question"].split("<image 1>")
            choices = "\n".join(
                f"{letter}. {option}" for letter, option in zip("ABCDEFGHIJ", options)
            )
            records.append(
                {
                    "id": row["id"],
                    "subject": row["subject"],
                    "phase": phase,
                    "quartile": stratum,
                    "path": relpath,
                    "width": width,
                    "height": height,
                    "source_sha256": source_digest,
                    "jpeg_sha256": checksum,
                    "source_format": source_format,
                    "reencoded": reencoded,
                    "bytes": len(encoded),
                    "before_image": before,
                    "after_image": (
                        f"{after}\n\n{choices}\n\nAnswer with the option letter."
                    ),
                }
            )
    manifest = {
        "dataset": "MMMU/MMMU_Pro",
        "revision": REVISION,
        "configuration": "standard (10 options)",
        "split": "test",
        "seed": SEED,
        "source_shards": SHARDS,
        "eligibility_exclusions": skipped,
        "pixel_quartiles": strata,
        "records": records,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        json.dumps(
            {
                "eligible": len(candidates),
                "selected": len(records),
                "excluded": skipped,
                "source_mix": Counter(row["source_format"] for row in records),
                "reencoded": sum(row["reencoded"] for row in records),
            }
        )
    )


if __name__ == "__main__":
    main()
