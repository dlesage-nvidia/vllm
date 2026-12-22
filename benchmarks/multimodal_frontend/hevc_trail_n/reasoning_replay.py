# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import argparse
import hashlib
import itertools
import json
import math
import os
import statistics
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from replay import request_body
from throughput_replay import run_batch, run_one, summarize, warm_api_workers


def load_questions(index):
    records = [json.loads(line) for line in index.splitlines()]
    questions = [entry for entry in records if entry["kind"] == "video"]
    if len(questions) != 96 or len({entry["question_id"] for entry in questions}) != 96:
        raise ValueError("Expected 96 distinct Video-MME-v2 questions")
    if [entry["line"] for entry in questions] != list(range(1, 97)):
        raise ValueError("Expected the artifact's original question order")
    clip_counts = Counter(entry["video"] for entry in questions)
    if len(clip_counts) != 24 or set(clip_counts.values()) != {4}:
        raise ValueError("Expected four questions for each of 24 videos")

    rows = []
    for entry in questions:
        filename = entry["video"]
        if not (filename.endswith(".mp4") and filename[:-4].isdigit()):
            raise ValueError(f"Unexpected video basename: {filename}")
        rows.append(
            {
                "id": entry["question_id"],
                "kind": "video",
                "path": f"vmme2-videos/{filename}",
                "prompt": entry["prompt"],
            }
        )
    return rows


def reasoning_body(row, model):
    body = request_body(row, model, "/corpus", max_completion_tokens=20480)
    body.update(temperature=1.0, top_p=0.95, thinking_token_budget=16384)
    return body


def run_reasoning(port, rows, model, output):
    completed = []
    with ThreadPoolExecutor(max_workers=32) as executor:
        futures = [
            executor.submit(run_one, port, index, row, reasoning_body(row, model))
            for index, row in enumerate(rows)
        ]
        try:
            for future in as_completed(futures):
                result = future.result()
                completed.append(result)
                output.write(json.dumps(result) + "\n")
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    return completed


def summarize_reasoning(results):
    summary = summarize(results)
    by_start = sorted(results, key=lambda result: result["started_ns"])
    tail = sorted(result["ttft_ms"] for result in by_start[32:])
    tokens = sum(result["usage"]["completion_tokens"] for result in results)
    return {
        **summary,
        "completion_tokens_per_second": tokens / summary["duration_s"],
        "mean_completion_tokens": tokens / len(results),
        "ttft_p99_ms": sorted(result["ttft_ms"] for result in results)[-1],
        "ttft_after_first_32": {
            "samples": len(tail),
            "mean_ms": statistics.mean(tail),
            "median_ms": statistics.median(tail),
            "p95_ms": tail[math.ceil(len(tail) * 0.95) - 1],
            "p99_ms": tail[math.ceil(len(tail) * 0.99) - 1],
            "over_60s": sum(value > 60000 for value in tail),
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("index", type=Path)
    parser.add_argument("prefill_manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", default="nemotron")
    args = parser.parse_args()

    index = args.index.read_bytes()
    prefill = args.prefill_manifest.read_bytes()
    rows = load_questions(index)
    prefill_rows = json.loads(prefill)["records"]
    warmup_rows = [row for row in prefill_rows if row["phase"] == "warmup"]
    measured_rows = [row for row in prefill_rows if row["phase"] == "measured"]
    if not warmup_rows or not measured_rows:
        raise ValueError("Missing prefill warmup data")

    workers = warm_api_workers(args.port, warmup_rows, args.model, 4)
    first_wave = list(itertools.islice(itertools.cycle(measured_rows), 32))
    run_batch(args.port, first_wave, args.model, 32, 32, None)
    print(
        f"Warmed workers {workers}; timing 96 reasoning requests at C32",
        file=sys.stderr,
    )
    with args.output.open("x", buffering=1) as output:
        results = run_reasoning(args.port, rows, args.model, output)
    summary = summarize_reasoning(results)
    if summary["peak_in_flight"] != 32 or summary["samples"] != 96:
        raise RuntimeError(f"Incomplete C32 reasoning measurement: {summary}")
    print(
        json.dumps(
            {
                **summary,
                "index_sha256": hashlib.sha256(index).hexdigest(),
                "prefill_manifest_sha256": hashlib.sha256(prefill).hexdigest(),
                "client_cpus": sorted(os.sched_getaffinity(0)),
                "warmed_api_workers": workers,
                "max_completion_tokens": 20480,
                "thinking_token_budget": 16384,
                "temperature": 1.0,
                "top_p": 0.95,
                "seed": 0,
            }
        )
    )


if __name__ == "__main__":
    main()
