# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import argparse
import hashlib
import http.client
import json
import os
import statistics
import subprocess
import time
from contextlib import closing
from pathlib import Path
from urllib.parse import quote


def request_one(connection, body):
    payload = json.dumps(body, separators=(",", ":")).encode()
    token_ids = []
    usage = None
    started = time.perf_counter_ns()
    connection.request(
        "POST", "/v1/chat/completions", payload, {"Content-Type": "application/json"}
    )
    first = None
    done = False
    with connection.getresponse() as response:
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {response.read(2048)!r}")
        for line in response:
            arrived = time.perf_counter_ns()
            if not line.startswith(b"data:"):
                continue
            part = line[5:].strip()
            if part == b"[DONE]":
                done = True
                continue
            chunk = json.loads(part)
            if "error" in chunk:
                raise RuntimeError(chunk["error"])
            for choice in chunk["choices"]:
                if ids := choice.get("token_ids"):
                    first = first or arrived
                    token_ids.extend(ids)
            usage = chunk.get("usage") or usage
    if not (
        done
        and first
        and usage
        and 1 <= len(token_ids) <= body["max_completion_tokens"]
        and usage["completion_tokens"] == len(token_ids)
    ):
        raise RuntimeError(f"Incomplete token stream: {done=}, {token_ids=}, {usage=}")
    return {
        "ttft_ms": (first - started) / 1e6,
        "output_token_ids": token_ids,
        "usage": usage,
        "request_sha256": hashlib.sha256(payload).hexdigest(),
    }


def request_body(row, model, server_root, max_completion_tokens=1):
    kind = row.get("kind", "image")
    url = f"file://{server_root}/{quote(row['path'])}"
    content = []
    if before := row.get("before_image"):
        content.append({"type": "text", "text": before})
    content.append({"type": f"{kind}_url", f"{kind}_url": {"url": url}})
    content.append({"type": "text", "text": row.get("after_image", row.get("prompt"))})
    return {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "return_token_ids": True,
        "include_reasoning": True,
        "max_completion_tokens": max_completion_tokens,
        "temperature": 0,
        "seed": 0,
    }


def peer_pid(connection, port):
    remote_port = connection.sock.getsockname()[1]
    for _ in range(30):
        result = subprocess.run(
            [
                "sudo",
                "-n",
                "ss",
                "-Htnp",
                f"sport = :{port} and dport = :{remote_port}",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        pids = {field.partition(",")[0] for field in result.stdout.split(",pid=")[1:]}
        if len(pids) == 1:
            return int(pids.pop())
        time.sleep(0.03)
    raise RuntimeError(f"Cannot identify API worker for {remote_port=}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--laps", type=int, default=3)
    parser.add_argument("--api-workers", type=int, default=4)
    parser.add_argument("--server-root", default="/corpus")
    parser.add_argument("--media-root", type=Path)
    parser.add_argument("--max-completion-tokens", type=int, default=1)
    args = parser.parse_args()
    if args.max_completion_tokens < 1:
        parser.error("--max-completion-tokens must be positive")
    manifest = args.manifest.read_bytes()
    rows = json.loads(manifest)["records"]
    if len({row["id"] for row in rows}) != len(rows):
        parser.error("Manifest record IDs must be unique")
    root = (args.media_root or args.manifest.parent).resolve()
    for row in rows:
        path = (root / row["path"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Outside corpus: {row['path']}")
        with path.open("rb") as media:
            digest = hashlib.file_digest(media, "sha256").hexdigest()
        if digest != (row.get("jpeg_sha256") or row["sha256"]):
            raise ValueError(f"Media checksum mismatch: {row['path']}")

    warmups = [row for row in rows if row["phase"] == "warmup"]
    measured = [row for row in rows if row["phase"] == "measured"]
    if not warmups or not measured or args.laps < 1 or args.api_workers < 1:
        parser.error(
            "Need warmup and measured records, a positive lap and worker count"
        )
    samples = []
    workers = set()
    body_args = (args.model, args.server_root, args.max_completion_tokens)
    with args.output.open("x", buffering=1) as output:
        discovery_deadline = time.monotonic() + 120
        while len(workers) < args.api_workers and time.monotonic() < discovery_deadline:
            with closing(
                http.client.HTTPConnection("127.0.0.1", args.port, timeout=240)
            ) as connection:
                connection.connect()
                worker = peer_pid(connection, args.port)
                if worker in workers:
                    time.sleep(0.05)
                    continue
                sock = connection.sock
                for row in warmups:
                    result = request_one(
                        connection,
                        request_body(row, *body_args),
                    )
                    if connection.sock is not sock:
                        raise RuntimeError("Warmup connection closed by API worker")
                    output.write(
                        json.dumps(
                            {"id": row["id"], "lap": -1, "api_pid": worker, **result}
                        )
                        + "\n"
                    )
                workers.add(worker)
                discovery_deadline = time.monotonic() + 120
        if len(workers) != args.api_workers:
            raise RuntimeError(f"Only warmed API workers {sorted(workers)}")
        for lap in range(args.laps):
            for row in measured:
                with closing(
                    http.client.HTTPConnection("127.0.0.1", args.port, timeout=240)
                ) as connection:
                    result = request_one(
                        connection,
                        request_body(row, *body_args),
                    )
                output.write(json.dumps({"id": row["id"], "lap": lap, **result}) + "\n")
                samples.append(result["ttft_ms"])
    print(
        json.dumps(
            {
                "samples": len(samples),
                "client_cpus": sorted(os.sched_getaffinity(0)),
                "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
                "warmed_api_workers": sorted(workers),
                "mean_ms": statistics.mean(samples),
                "median_ms": statistics.median(samples),
            }
        )
    )


if __name__ == "__main__":
    main()
