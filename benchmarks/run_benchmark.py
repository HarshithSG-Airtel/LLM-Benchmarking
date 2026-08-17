#!/usr/bin/env python3
"""
Benchmark runner using lm-eval (RULER tasks).

Outputs results to eval_results/RULER/{model}/{timestamp}/

Usage:
    python benchmarks/run_benchmark.py --model openai-completions \\
        --model_args "base_url=...,api_key=...,model=..." \\
        --tasks ruler_qa_squad \\
        --output_path eval_results/ \\
        --model_name Ornith-1.0-35B
"""

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime

import lm_eval

# Redirect stdout to file for metadata capture
class TeeLogger:
    """Capture stdout to both console and file."""
    def __init__(self, filepath):
        self.terminal = sys.stdout
        self.log = open(filepath, "w")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()


def parse_args():
    parser = argparse.ArgumentParser(description="Run lm-eval benchmarks")
    parser.add_argument("--model", type=str, default="openai-completions")
    parser.add_argument("--model_args", type=str, required=True)
    parser.add_argument("--tokenizer", type=str, default=None)
    parser.add_argument("--hf_token", type=str, default=None)
    parser.add_argument("--tasks", type=str, required=True, help="Comma-separated list of tasks")
    parser.add_argument("--output_path", type=str, default="eval_results/")
    parser.add_argument("--benchmark_name", type=str, default="RULER")
    parser.add_argument("--model_name", type=str, default="default")
    parser.add_argument("--timestamp", type=str, default=None, help="timestamp for output directory (optional, uses datetime.now() if not provided)")
    parser.add_argument("--batch_size", type=str, default="auto")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num_fewshot", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--max_gen_toks", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()

    # Standard output directory: eval_results/RULER/{model}/{timestamp}/
    timestamp = args.timestamp if args.timestamp else datetime.now().strftime("%Y%m%d_%H%M%S")
    benchmark_dir = os.path.join(args.output_path, "RULER", args.model_name, timestamp)
    os.makedirs(benchmark_dir, exist_ok=True)

    # Capture console output to metadata file
    log_path = os.path.join(benchmark_dir, "console_output.log")
    sys.stdout = TeeLogger(log_path)

    t_start = time.time()
    print(f"Running benchmarks: {args.tasks}")
    print(f"Model: {args.model} ({args.model_args})")
    print(f"Output: {benchmark_dir}")
    print()

    # Set HF token for gated datasets
    if args.hf_token:
        os.environ["HF_TOKEN"] = args.hf_token

    # Build model_args with tokenizer setting
    model_args = args.model_args
    if args.tokenizer is not None and "tokenizer_backend" not in model_args:
        model_args = f"{model_args},tokenizer_backend={args.tokenizer}" if model_args else f"tokenizer_backend={args.tokenizer}"
    elif args.tokenizer is None and "tokenizer_backend" not in model_args:
        model_args = f"{model_args},tokenizer_backend=None" if model_args else "tokenizer_backend=None"

    # Run evaluation
    results = lm_eval.simple_evaluate(
        model=args.model,
        model_args=model_args,
        tasks=args.tasks.split(","),
        batch_size=args.batch_size,
        limit=args.limit,
        random_seed=args.seed,
        num_fewshot=args.num_fewshot,
        verbosity="WARNING",  # Reduce logging noise
    )

    # Save results
    result_path = os.path.join(benchmark_dir, "lm_eval_results.json")
    with open(result_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to: {result_path}")

    # Print summary
    if "results" in results:
        print("\n=== Results Summary ===")
        for task_name, task_results in results["results"].items():
            if "acc,none" in task_results:
                acc = task_results["acc,none"]
                print(f"  {task_name}: {acc*100:.2f}%")
            elif "acc_norm,none" in task_results:
                acc = task_results["acc_norm,none"]
                print(f"  {task_name}: {acc*100:.2f}%")

    # Collect console logs (read from log file)
    console_logs = []
    if os.path.exists(log_path):
        with open(log_path) as f:
            console_logs = f.read().strip().split("\n")

    # Create metadata
    from shared_utils import create_metadata
    params = {
        "model": args.model,
        "model_args": args.model_args,
        "tasks": args.tasks,
        "batch_size": args.batch_size,
        "limit": str(args.limit),
        "seed": str(args.seed),
        "num_fewshot": str(args.num_fewshot),
        "benchmark": args.benchmark_name,
        "timestamp": timestamp,
    }
    if args.temperature:
        params["temperature"] = str(args.temperature)
    if args.max_gen_toks:
        params["max_gen_toks"] = str(args.max_gen_toks)

    create_metadata(benchmark_dir, args.benchmark_name, params,
                    results=results.get("results", {}),
                    console_logs=console_logs)
    print(f"Metadata saved to: {os.path.join(benchmark_dir, 'benchmark_metadata.txt')}")

    # Restore stdout
    sys.stdout = sys.stdout.terminal
    
    # Calculate elapsed time
    elapsed = time.time() - t_start
    minutes, seconds = divmod(int(elapsed), 60)
    print(f"\nTotal time: {minutes}m {seconds}s")

    # Update metadata with timing
    from shared_utils import create_metadata
    params = {
        "model": args.model,
        "model_args": args.model_args,
        "tasks": args.tasks,
        "batch_size": args.batch_size,
        "limit": str(args.limit),
        "seed": str(args.seed),
        "num_fewshot": str(args.num_fewshot),
        "benchmark": args.benchmark_name,
        "timestamp": timestamp,
        "elapsed_time_s": f"{elapsed:.1f}",
        "elapsed_time": f"{minutes}m {seconds}s",
    }
    if args.temperature:
        params["temperature"] = str(args.temperature)
    if args.max_gen_toks:
        params["max_gen_toks"] = str(args.max_gen_toks)

    create_metadata(benchmark_dir, args.benchmark_name, params,
                    results=results.get("results", {}),
                    console_logs=console_logs)
    print(f"Metadata saved to: {os.path.join(benchmark_dir, 'benchmark_metadata.txt')}")

if __name__ == "__main__":
    main()
