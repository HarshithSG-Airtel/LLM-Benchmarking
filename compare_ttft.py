#!/usr/bin/env python3
"""
Comparison script for TTFT/Throughput profiling results.

Scans eval_results/TTFT/Throughput Profiling/ for model directories,
aggregates metrics across request rates, logs to MLflow,
and prints a comparison table.

Usage:
    python compare_ttft.py [results_dir]   # defaults to eval_results/TTFT/Throughput Profiling/
"""

import glob
import json
import os
import sys
from datetime import datetime

try:
    import mlflow
    HAS_MLFLOW = True
except ImportError:
    HAS_MLFLOW = False

DEFAULT_RESULTS_DIR = "eval_results/TTFT/Throughput Profiling/"

MLFLOW_TRACKING_URI = os.environ.get(
    "MLFLOW_TRACKING_URI",
    "http://gcp-prd-ds-mlflow.prd.wynk.internal/",
)
EXPERIMENT_NAME = os.environ.get("MLFLOW_EXPERIMENT_NAME", "LLM-Benchmarking")


def load_perf_results(model_dir):
    """Load all JSON result files for a model.
    
    Returns list of metric dicts.
    """
    json_files = sorted(glob.glob(os.path.join(model_dir, "**/*.json"), recursive=True))
    results = []
    for jf in json_files:
        with open(jf) as f:
            data = json.load(f)
        if isinstance(data, dict) and "mean_ttft_ms" in data:
            results.append(data)
    return results


def aggregate_by_rate(results):
    """Aggregate metrics by request rate.
    
    Returns dict of rate -> aggregated metrics (mean across all input/output combos).
    """
    by_rate = {}
    for r in results:
        rate = r.get("request_rate", 0)
        if rate == "inf":
            rate = float("inf")
        rate = float(rate)
        
        if rate not in by_rate:
            by_rate[rate] = {
                "count": 0,
                "mean_ttft_ms": 0,
                "median_ttft_ms": 0,
                "output_throughput": 0,
                "request_throughput": 0,
                "total_token_throughput": 0,
                "mean_tpot_ms": 0,
                "mean_itl_ms": 0,
                "mean_e2el_ms": 0,
                "completed": 0,
                "failed": 0,
            }
        
        b = by_rate[rate]
        if r.get("completed", 0) > 0:
            b["count"] += 1
            b["mean_ttft_ms"] += r.get("mean_ttft_ms", 0)
            b["median_ttft_ms"] += r.get("median_ttft_ms", 0)
            b["output_throughput"] += r.get("output_throughput", 0)
            b["request_throughput"] += r.get("request_throughput", 0)
            b["total_token_throughput"] += r.get("total_token_throughput", 0)
            b["mean_tpot_ms"] += r.get("mean_tpot_ms", 0)
            b["mean_itl_ms"] += r.get("mean_itl_ms", 0)
            b["mean_e2el_ms"] += r.get("mean_e2el_ms", 0)
            b["completed"] += r.get("completed", 0)
            b["failed"] += r.get("failed", 0)
    
    # Average
    for b in by_rate.values():
        if b["count"] > 0:
            for key in ["mean_ttft_ms", "median_ttft_ms", "output_throughput",
                         "request_throughput", "total_token_throughput",
                         "mean_tpot_ms", "mean_itl_ms", "mean_e2el_ms"]:
                b[key] /= b["count"]
    
    return by_rate


def log_to_mlflow(model_name, aggregated, rates):
    """Log aggregated results to MLflow."""
    if not HAS_MLFLOW:
        print(f"  [SKIP] MLflow not available")
        return
    
    metrics = {}
    for rate in sorted(aggregated.keys()):
        a = aggregated[rate]
        prefix = f"rate_{rate}"
        metrics[f"{prefix}_ttft_ms"] = a["mean_ttft_ms"]
        metrics[f"{prefix}_throughput_tok_s"] = a["output_throughput"]
        metrics[f"{prefix}_throughput_req_s"] = a["request_throughput"]
        metrics[f"{prefix}_completed"] = a["completed"]
    
    params = {
        "model_name": model_name,
        "benchmark": "ttft_throughput",
        "num_rates": str(len(rates)),
    }
    
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    
    with mlflow.start_run(run_name=f"perf_{model_name}"):
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
    
    print(f"  [MLflow] Logged run 'perf_{model_name}'")


def build_comparison_table(models_agg):
    """Build comparison table.
    
    models_agg: dict of model -> {rate: {mean_ttft_ms, output_throughput, ...}}
    Returns table_str
    """
    if not models_agg:
        return "No results found."
    
    all_rates = sorted(set(
        r for ma in models_agg.values() for r in ma.keys()
    ))
    model_names = sorted(models_agg.keys())
    
    header = f"{'Model':<30}"
    for rate in all_rates:
        header += f"  {'TTFT@%s' % rate:>12} {'Thru@%s' % rate:>12}"
    
    lines = [header, "-" * len(header)]
    
    for model in model_names:
        row = f"{model:<30}"
        for rate in all_rates:
            a = models_agg[model].get(rate, {})
            ttft = a.get("mean_ttft_ms", 0)
            thru = a.get("output_throughput", 0)
            if ttft > 0:
                row += f"  {ttft:>11.1f}ms {thru:>11.1f}tok/s"
            else:
                row += f"  {'N/A':>12} {'N/A':>12}"
        lines.append(row)
    
    return "\n".join(lines)


def main():
    results_dir = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_RESULTS_DIR
    
    if not os.path.isdir(results_dir):
        print(f"Results directory not found: {results_dir}")
        sys.exit(1)
    
    # Discover model subdirectories
    model_dirs = sorted([
        d for d in os.listdir(results_dir)
        if os.path.isdir(os.path.join(results_dir, d))
    ])
    
    if not model_dirs:
        print(f"No model subdirectories found in {results_dir}")
        sys.exit(1)
    
    print(f"Found {len(model_dirs)} model(s): {', '.join(model_dirs)}\n")
    
    models_agg = {}
    
    for model in model_dirs:
        model_path = os.path.join(results_dir, model)
        print(f"Loading results for: {model}")
        
        all_results = load_perf_results(model_path)
        if not all_results:
            print(f"  WARNING: No result files found in {model_path}")
            continue
        
        aggregated = aggregate_by_rate(all_results)
        models_agg[model] = aggregated
        
        rates_with_data = [r for r in sorted(aggregated.keys()) if aggregated[r]["count"] > 0]
        print(f"  Rates with data: {rates_with_data}")
        for rate in rates_with_data:
            a = aggregated[rate]
            print(f"    Rate {rate}: TTFT={a['mean_ttft_ms']:.1f}ms "
                  f"Throughput={a['output_throughput']:.1f} tok/s "
                  f"Completed={a['completed']}")
        print()
    
    if not models_agg:
        print("No valid results to compare.")
        sys.exit(1)
    
    # Comparison table
    table_str = build_comparison_table(models_agg)
    print("\n=== TTFT/Throughput Comparison ===\n")
    print(table_str)
    print()
    
    # MLflow logging
    if HAS_MLFLOW:
        print("=== Logging to MLflow ===\n")
        for model in sorted(models_agg.keys()):
            print(f"Logging {model}...")
            log_to_mlflow(model, models_agg[model],
                          sorted(models_agg[model].keys()))
        print()
        print(f"MLflow experiment: {EXPERIMENT_NAME}")
        print(f"Tracking URI: {MLFLOW_TRACKING_URI}")
    
    print("Done.")


if __name__ == "__main__":
    main()