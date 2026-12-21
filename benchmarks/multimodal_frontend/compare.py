# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import argparse
import json
import math
from pathlib import Path
from statistics import mean, median


def load_samples(path):
    samples = []
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row.get("phase") == "warmup" or row.get("lap", 0) < 0:
            continue
        latency = row["ttft_ms"]
        if not math.isfinite(latency) or latency <= 0:
            raise ValueError(f"Invalid latency in {path}: {row['id']}")
        samples.append(row)
    if not samples:
        raise ValueError(f"No measured samples in {path}")
    return samples


def token_signature(row):
    return row["id"], row["usage"]["prompt_tokens"], row.get("output_token_ids")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("worker", type=Path)
    parser.add_argument("frontend", type=Path)
    cpu_args = parser.add_mutually_exclusive_group()
    cpu_args.add_argument("--cpu", type=Path)
    cpu_args.add_argument("--historical-cpu", type=Path)
    parser.add_argument("--parity-only", action="store_true")
    args = parser.parse_args()
    cpu_path = args.cpu or args.historical_cpu
    if args.parity_only and cpu_path:
        parser.error("--parity-only compares the two GPU arms without a CPU reference")
    worker, frontend = map(load_samples, (args.worker, args.frontend))
    for baseline, candidate in zip(worker, frontend, strict=True):
        keys = ("lap", "request_sha256")
        if token_signature(baseline) != token_signature(candidate) or any(
            baseline[key] != candidate[key] for key in keys
        ):
            raise ValueError(f"Payload or token parity failed: {baseline['id']}")
    if args.parity_only:
        lengths = [len(row["output_token_ids"]) for row in worker]
        if max(lengths) < 2:
            raise ValueError("No multi-token completions to compare")
        print(
            json.dumps(
                {
                    "matched_requests": len(worker),
                    "matched_output_tokens": sum(lengths),
                },
                indent=2,
            )
        )
        return

    worker_ms, frontend_ms = (
        [row["ttft_ms"] for row in arm] for arm in (worker, frontend)
    )
    savings = mean(worker_ms) - mean(frontend_ms)
    report = {
        "matched_requests": len(worker),
        "worker_mean_ms": mean(worker_ms),
        "frontend_mean_ms": mean(frontend_ms),
        "worker_median_ms": median(worker_ms),
        "frontend_median_ms": median(frontend_ms),
        "worker_max_ms": max(worker_ms),
        "frontend_max_ms": max(frontend_ms),
        "mean_worker_to_frontend_savings_ms": savings,
        "frontend_regression": savings < 0,
    }
    if cpu_path:
        cpu = load_samples(cpu_path)
        if len(worker) % len(cpu):
            raise ValueError("Saved CPU sample count does not match the lap size")
        token_mismatches = set()
        unavailable_tokens = set()
        for index, comparable in enumerate(worker):
            cpu_index = index % len(cpu)
            ref_id, ref_prompt, ref_tokens = token_signature(cpu[cpu_index])
            got_id, got_prompt, got_tokens = token_signature(comparable)
            if (ref_id, ref_prompt) != (got_id, got_prompt):
                raise ValueError(
                    f"Saved CPU row order or prompt length differs: {ref_id}"
                )
            if ref_tokens is None:
                unavailable_tokens.add(cpu_index)
            elif ref_tokens != got_tokens:
                if not args.historical_cpu:
                    raise ValueError(f"Saved CPU output tokens differ: {ref_id}")
                token_mismatches.add(cpu_index)
        cpu_mean = mean(row["ttft_ms"] for row in cpu)
        report.update(
            cpu_mean_ms=cpu_mean, incremental_savings_pp=100 * savings / cpu_mean
        )
        if args.historical_cpu:
            report.update(
                historical_cpu_samples=len(cpu),
                historical_cpu_token_mismatches=len(token_mismatches),
                historical_cpu_missing_tokens=len(unavailable_tokens),
            )
    print(json.dumps(report, indent=2))
    if savings < 0:
        raise SystemExit(
            "Frontend is slower than worker; investigate before proceeding"
        )


if __name__ == "__main__":
    main()
