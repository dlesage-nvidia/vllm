# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import argparse
import hashlib
import http.client
import json
import math
import os
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from pathlib import Path

from replay import peer_pid, request_body, request_one


def run_one(port, request_index, row, body):
    started = time.perf_counter_ns()
    with closing(
        http.client.HTTPConnection("127.0.0.1", port, timeout=900)
    ) as connection:
        result = request_one(connection, body)
    return {
        "index": request_index,
        "id": row["id"],
        "started_ns": started,
        "finished_ns": time.perf_counter_ns(),
        **result,
    }


def warm_api_workers(port, rows, model, api_workers):
    workers = set()
    deadline = time.monotonic() + 120
    while len(workers) < api_workers:
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Only warmed API workers {sorted(workers)}")
        with closing(
            http.client.HTTPConnection("127.0.0.1", port, timeout=900)
        ) as connection:
            connection.connect()
            worker = peer_pid(connection, port)
            if worker in workers:
                time.sleep(0.05)
                continue
            sock = connection.sock
            for row in rows:
                request_one(connection, request_body(row, model, "/corpus"))
                if connection.sock is not sock:
                    raise RuntimeError("Warmup connection closed by API worker")
            workers.add(worker)
            deadline = time.monotonic() + 120
    return sorted(workers)


def run_batch(port, rows, model, concurrency, count, output):
    completed = []
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = []
        for request_index in range(count):
            row = rows[request_index % len(rows)]
            futures.append(
                executor.submit(
                    run_one,
                    port,
                    request_index,
                    row,
                    request_body(row, model, "/corpus"),
                )
            )
        try:
            for future in as_completed(futures):
                result = future.result()
                completed.append(result)
                if output is not None:
                    output.write(json.dumps(result) + "\n")
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    return completed


def summarize(results):
    started = min(result["started_ns"] for result in results)
    finished = max(result["finished_ns"] for result in results)
    duration = (finished - started) / 1e9
    ttft = sorted(result["ttft_ms"] for result in results)
    e2e = sorted(
        (result["finished_ns"] - result["started_ns"]) / 1e6 for result in results
    )
    events = sorted(
        (timestamp, change)
        for result in results
        for timestamp, change in [
            (result["started_ns"], 1),
            (result["finished_ns"], -1),
        ]
    )
    inflight = peak = 0
    for _, change in events:
        inflight += change
        peak = max(peak, inflight)
    return {
        "samples": len(results),
        "peak_in_flight": peak,
        "duration_s": duration,
        "requests_per_second": len(results) / duration,
        "prompt_tokens_per_second": sum(
            result["usage"]["prompt_tokens"] for result in results
        )
        / duration,
        "ttft_mean_ms": statistics.mean(ttft),
        "ttft_median_ms": statistics.median(ttft),
        "ttft_p95_ms": ttft[math.ceil(len(ttft) * 0.95) - 1],
        "e2e_p95_ms": e2e[math.ceil(len(e2e) * 0.95) - 1],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", default="nemotron")
    parser.add_argument("--api-workers", type=int, default=4)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--requests", type=int, required=True)
    args = parser.parse_args()
    if not 1 <= args.concurrency <= args.requests or args.api_workers < 1:
        parser.error("Require a positive worker count and 1 <= concurrency <= requests")
    manifest = args.manifest.read_bytes()
    rows = json.loads(manifest)["records"]
    warmup = [row for row in rows if row["phase"] == "warmup"]
    measured = [row for row in rows if row["phase"] == "measured"]
    if len(measured) != 24 or not warmup:
        raise RuntimeError("Expected 24 measured records and at least one warmup")
    workers = warm_api_workers(args.port, warmup, args.model, args.api_workers)
    print(
        f"Warmed API workers: {workers}; "
        f"warming {args.concurrency} concurrent requests",
        file=sys.stderr,
        flush=True,
    )
    run_batch(args.port, measured, args.model, args.concurrency, args.concurrency, None)
    print(
        f"Timing {args.requests} requests at concurrency {args.concurrency}",
        file=sys.stderr,
        flush=True,
    )
    with args.output.open("x", buffering=1) as output:
        results = run_batch(
            args.port, measured, args.model, args.concurrency, args.requests, output
        )
    summary = summarize(results)
    if summary["peak_in_flight"] != args.concurrency:
        raise RuntimeError(f"Expected peak concurrency {args.concurrency}: {summary}")
    print(
        json.dumps(
            {
                **summary,
                "client_cpus": sorted(os.sched_getaffinity(0)),
                "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
                "warmed_api_workers": workers,
                "max_completion_tokens": 1,
            }
        )
    )


if __name__ == "__main__":
    main()
