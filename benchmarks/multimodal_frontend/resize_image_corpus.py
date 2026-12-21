# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import argparse
import json
from io import BytesIO
from pathlib import Path

import pyarrow.parquet as pq
from build_image_corpus import REVISION, SHARDS, digest, file_digest
from PIL import Image, ImageOps

RESOLUTIONS = {"4k": (3840, 2160), "1080p": (1920, 1080)}


def render_jpeg(source, size):
    with Image.open(BytesIO(source)) as original:
        image = ImageOps.exif_transpose(original).convert("RGBA")
        matte = Image.new("RGBA", image.size, "white")
        rgb = Image.alpha_composite(matte, image).convert("RGB")
        content = ImageOps.contain(rgb, size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, "white")
    canvas.paste(
        content,
        tuple(
            (edge - length) // 2
            for edge, length in zip(size, content.size, strict=True)
        ),
    )
    output = BytesIO()
    canvas.save(output, format="JPEG", quality=95, subsampling=0, progressive=False)
    return output.getvalue(), content.size


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("original_corpus", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--resolution", choices=RESOLUTIONS, default="4k")
    args = parser.parse_args()
    size = RESOLUTIONS[args.resolution]
    original_manifest = (args.original_corpus / "manifest.json").read_bytes()
    manifest = json.loads(original_manifest)
    if manifest["revision"] != REVISION or manifest["source_shards"] != SHARDS:
        raise ValueError("Original corpus does not match the pinned dataset")
    selected = {record["id"]: record for record in manifest["records"]}
    source_images = {}
    for name, checksum in SHARDS.items():
        path = args.data / name
        if file_digest(path) != checksum:
            raise ValueError(f"Wrong dataset shard: {path}")
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=32, columns=["id", "image_1"]
        ):
            for row in batch.to_pylist():
                row_id = row["id"]
                if row_id not in selected:
                    continue
                source = row["image_1"]["bytes"]
                if (
                    row_id in source_images
                    or digest(source) != selected[row_id]["source_sha256"]
                ):
                    raise ValueError(f"Source identity mismatch: {row_id}")
                source_images[row_id] = source
    if source_images.keys() != selected.keys():
        raise ValueError(f"Missing sources: {selected.keys() - source_images.keys()}")

    args.out.mkdir()
    (args.out / "images").mkdir()
    records = []
    for row_id, record in selected.items():
        image, content_size = render_jpeg(source_images[row_id], size)
        checksum = digest(image)
        relative = f"images/{checksum[:16]}.jpg"
        with (args.out / relative).open("xb") as file:
            file.write(image)
        records.append(
            dict(
                record,
                path=relative,
                width=size[0],
                height=size[1],
                bytes=len(image),
                jpeg_sha256=checksum,
                reencoded=True,
                original_jpeg_sha256=record["jpeg_sha256"],
                original_size=[record["width"], record["height"]],
                content_size=content_size,
            )
        )
    manifest["records"] = records
    manifest["rendering"] = {
        "original_manifest_sha256": digest(original_manifest),
        "canvas": size,
        "method": "Lanczos aspect-ratio fit, centered on a white canvas; "
        "EXIF orientation and white alpha matte",
        "jpeg": {"quality": 95, "subsampling": "4:4:4", "progressive": False},
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
