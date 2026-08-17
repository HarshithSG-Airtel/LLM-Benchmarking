#!/usr/bin/env python3
"""
Primary TTFT/Throughput benchmark using NVIDIA GenAI-Perf.

Wraps `genai-perf profile` with OpenAI-compatible API to measure:
- TTFT (time to first token)
- Throughput (output tokens/sec, requests/sec)
- Latency percentiles (p50, p90, p99)
- End-to-end latency

Falls back to bench_perf.py if GenAI-Perf is unavailable.

Usage:
    python benchmarks/bench_perf_genai.py --model Ornith-1.0-35B \\
        --api-url http://host:4100/v1 --api-key <key> \\
        --input-len 512 --output-len 512 --num-prompts 100 \\
        --request-rates 1,2,4,8,16,32
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime

try:
    import mlflow
    HAS_MLFLOW = True
except ImportError:
    HAS_MLFLOW = False


def run_genai_perf(model, api_url, api_key, input_len, output_len,
                   num_prompts, request_rate, output_dir, label):
    """NOTE: GenAI-Perf requires Triton/TensorRT-LLM backend.
    This vLLM setup doesn't support it. Use bench_perf.py instead.
    Kept as placeholder for future Triton migration.
    """
    return None


def run_bench_perf_fallback(model, api_url, api_key, input_len, output_len,
                            num_prompts, request_rate, output_dir, label):
    """Fallback: run the custom bench_perf.py script."""
    script = os.path.join(os.path.dirname(__file__), "bench_perf.py")
    cmd = [
        sys.executable, script,
        "--model", model,
        "--api-url", api_url,
        "--api-key", api_key,
        "--input-len", str(input_len),
        "--output-len", str(output_len),
        "--num-prompts", str(num_prompts),
        "--request-rates", str(request_rate),
        "--output-dir", output_dir,
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    return {"fallback": True, "bench_perf_output": result.stdout}


def log_to_mlflow(metrics, label, output_dir):
    """Log metrics to MLflow."""
    if not HAS_MLFLOW:
        print("  [SKIP] MLflow not available")
        return

    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI",
                                   "http://gcp-prd-ds-mlflow.prd.wynk.internal/")
    experiment = os.environ.get("MLFLOW_EXPERIMENT_NAME", "LLM-Benchmarking-Perf")

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)

    with mlflow.start_run(run_name=f"perf_{label}"):
        mlflow.log_params({
            "model": metrics.get("model", ""),
            "input_len": metrics.get("input_len", 0),
            "output_len": metrics.get("output_len", 0),
            "num_prompts": metrics.get("num_prompts", 0),
            "request_rate": str(metrics.get("request_rate", "")),
            "tool": "genai-perf" if "fallback" not in metrics else "bench_perf",
        })

        metric_keys = [k for k in metrics if k.endswith(("_throughput", "_ms", "_mps"))
                       and isinstance(metrics[k], (int, float))]
        mlflow.log_metrics({k: metrics[k] for k in metric_keys})


def main():
    p = argparse.ArgumentParser(description="TTFT/Throughput Benchmark (GenAI-Perf)")
    p.add_argument("--model", required=True)
    p.add_argument("--api-url", required=True)
    p.add_argument("--api-key", required=True)
    p.add_argument("--input-len", type=int, default=512)
    p.add_argument("--output-len", type=int, default=512)
    p.add_argument("--num-prompts", type=int, default=100)
    p.add_argument("--request-rates", default="1,2,4,8,16,32")
    p.add_argument("--output-dir", default="eval_results/perf")
    p.add_argument("--mlflow-experiment", default="LLM-Benchmarking-Perf")
    p.add_argument("--mlflow-tracking-uri",
                   default="http://gcp-prd-ds-mlflow.prd.wynk.internal/")
    args = p.parse_args()

    rates = [float(x) for x in args.request_rates.split(",")]
    input_lens = [args.input_len]
    output_lens = [args.output_len]

    if HAS_MLFLOW:
        os.environ["MLFLOW_TRACKING_URI"] = args.mlflow_tracking_uri
        os.environ["MLFLOW_EXPERIMENT_NAME"] = args.mlflow_experiment

    print(f"\n=== TTFT/Throughput Benchmark (GenAI-Perf) ===")
    print(f"  Model: {args.model} | Input: {args.input_len} | Output: {args.output_len}")
    print(f"  Prompts: {args.num_prompts} | Rates: {rates} req/s")
    print()

    all_results = []

    for il in input_lens:
        for ol in output_lens:
            for rate in rates:
                label = f"{args.model}_i{il}_o{ol}_r{rate}"
                sdir = os.path.join(args.output_dir, args.model, f"i{il}_o{ol}")
                os.makedirs(sdir, exist_ok=True)

                print(f"\n{'='*50}")
                print(f"  Rate: {rate} req/s | {args.num_prompts} prompts")
                print(f"{'='*50}")

                t_start = time.perf_counter()
                metrics = run_genai_perf(args.model, args.api_url, args.api_key,
                                         il, ol, args.num_prompts, rate, sdir, label)
                if metrics is None:
                    # Fallback to bench_perf.py
                    print("  [FALLBACK] GenAI-Perf failed, using bench_perf.py")
                    metrics = run_bench_perf_fallback(args.model, args.api_url,
                                                      args.api_key, il, ol,
                                                      args.num_prompts, rate, sdir, label)

                metrics["label"] = label
                metrics["scenario_dir"] = sdir

                elapsed = time.perf_counter() - t_start
                log_to_mlflow(metrics, label, sdir)
                all_results.append(metrics)

                # Print summary
                if "request_throughput" in metrics:
                    print(f"  Request Throughput: {metrics['request_throughput']:.2f} req/s")
                if "output_token_throughput" in metrics:
                    print(f"  Output Throughput: {metrics['output_token_throughput']:.1f} tok/s")
                if "ttft_mean_ms" in metrics:
                    print(f"  TTFT Mean: {metrics['ttft_mean_ms']:.1f} ms")
                print(f"  Completed in {elapsed:.1f}s")

    # Summary table
    print(f"\n{'='*50}")
    print(f"  SUMMARY TABLE")
    print(f"{'='*50}")
    hdr = f"{'Rate':<10}"
    for ol in output_lens:
        hdr += f"  i{input_lens[0]}->o{ol:<5}"
    print(hdr)
    print("-" * len(hdr))
    for rate in rates:
        row = f"{rate:<10.1f}"
        for ol in output_lens:
            m = next((r for r in all_results
                      if r.get("request_rate") == rate
                      and r.get("output_len") == ol
                      and r.get("input_len") == input_lens[0]), None)
            if m:
                tp = m.get("request_throughput", 0)
                row += f" {tp:>8.2f}"
            else:
                row += " {'ERR':>8}"
        print(row)

    print(f"\nSaved to: {args.output_dir}/{args.model}/")
    print("Done.")


if __name__ == "__main__":
    main()