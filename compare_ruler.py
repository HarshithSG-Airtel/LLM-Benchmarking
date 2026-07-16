#!/usr/bin/env python3
"""
Comparison script for RULER (lm-eval) benchmark results.

Scans eval_results/RULER/ for model+timestamp subdirectories,
computes accuracy, logs to MLflow, and prints a comparison table.

Usage:
    python compare_ruler.py [results_dir]   # defaults to eval_results/RULER/
"""

import glob
import json
import os
import sys

try:
    import mlflow
    HAS_MLFLOW = True
except ImportError:
    HAS_MLFLOW = False

DEFAULT_RESULTS_DIR = "eval_results/RULER/"

MLFLOW_TRACKING_URI = os.environ.get(
    "MLFLOW_TRACKING_URI",
    "http://gcp-prd-ds-mlflow.prd.wynk.internal/",
)
EXPERIMENT_NAME = os.environ.get("MLFLOW_EXPERIMENT_NAME", "LLM-Benchmarking")


def load_results(results_dir):
    """Load lm-eval results from a timestamp directory.
    
    Returns dict of task_name -> accuracy.
    """
    json_files = sorted(glob.glob(os.path.join(results_dir, "*_results.json")))
    if not json_files:
        return None
    
    all_metrics = {}
    for jf in json_files:
        with open(jf) as f:
            data = json.load(f)
        
        results = data.get("results", {})
        for task_name, task_results in results.items():
            if "acc,none" in task_results:
                all_metrics[task_name] = task_results["acc,none"]
            elif "acc_norm,none" in task_results:
                all_metrics[task_name] = task_results["acc_norm,none"]
    
    return all_metrics if all_metrics else None


def compute_overall_accuracy(task_metrics):
    """Compute overall accuracy from per-task accuracies."""
    values = list(task_metrics.values())
    return sum(values) / len(values) if values else 0.0


def log_to_mlflow(model_name, run_name, task_metrics, overall_acc, timestamp_dir, results_dir):
    """Log results to MLflow."""
    if not HAS_MLFLOW:
        print(f"  [SKIP] MLflow not available")
        return
    
    metrics = {"accuracy/overall": overall_acc}
    for task, acc in sorted(task_metrics.items()):
        metrics[f"accuracy/{task}"] = acc
    
    params = {
        "model_name": model_name,
        "benchmark": "ruler",
        "timestamp_dir": os.path.basename(timestamp_dir),
    }
    
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        if os.path.isdir(timestamp_dir):
            mlflow.log_artifacts(timestamp_dir)
    
    print(f"  [MLflow] Logged run '{run_name}'")


def build_comparison_table(models_data):
    """Build comparison table.
    
    models_data: dict of model_name -> {task: accuracy, ...}
    Returns (table_str, csv_str)
    """
    if not models_data:
        return "No results found.", ""
    
    all_tasks = sorted(set(
        t for md in models_data.values() for t in md.keys()
    ))
    # Deduplicate preserving order
    seen = set()
    all_tasks = [t for t in all_tasks if not (t in seen or seen.add(t))]
    
    model_names = sorted(models_data.keys())
    
    header = f"{'Model':<35} {'Overall':>10}"
    for t in all_tasks:
        header += f"  {t[:15]:>15}"
    header += f"  {'Num Tasks':>10}"
    
    lines = [header, "-" * len(header)]
    
    for model in model_names:
        md = models_data[model]
        row = f"{model:<35} {md.get('_overall', 0)*100:>9.2f}%"
        for t in all_tasks:
            acc = md.get(t, None)
            if acc is not None:
                row += f"  {acc*100:>14.2f}%"
            else:
                row += f"  {'N/A':>15}"
        row += f"  {len([k for k in md if not k.startswith('_')]):>10}"
        lines.append(row)
    
    return "\n".join(lines), ""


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
    
    models_data = {}
    
    for model in model_dirs:
        model_path = os.path.join(results_dir, model)
        # Find timestamp subdirectories
        ts_dirs = sorted([
            d for d in os.listdir(model_path)
            if os.path.isdir(os.path.join(model_path, d))
        ])
        
        if not ts_dirs:
            print(f"  WARNING: No timestamp dirs in {model_path}")
            continue
        
        # Use the latest run
        latest_ts = ts_dirs[-1]
        latest_dir = os.path.join(model_path, latest_ts)
        
        print(f"Loading results for: {model} (latest: {latest_ts})")
        metrics = load_results(latest_dir)
        
        if metrics:
            overall = compute_overall_accuracy(metrics)
            metrics['_overall'] = overall
            models_data[model] = metrics
            print(f"  Overall accuracy: {overall*100:.2f}%")
            print(f"  Tasks: {', '.join(sorted(metrics.keys()))}")
        else:
            print(f"  WARNING: No valid results in {latest_dir}")
        
        print()
    
    if not models_data:
        print("No valid results to compare.")
        sys.exit(1)
    
    # Comparison table
    table_str, _ = build_comparison_table(models_data)
    print("\n=== RULER Comparison Table ===\n")
    print(table_str)
    print()
    
    # Save CSV
    csv_lines = ["model,overall" + "".join(f",{t}" for t in sorted(
        set(t for md in models_data.values() for t in md if not t.startswith('_"))
    ))]
    for model in sorted(models_data.keys()):
        md = models_data[model]
        csv_row = f"{model},{md.get('_overall', 0)*100:.4f}"
        for t in sorted(set(t for t in md if not t.startswith('_'))):
            csv_row += f",{md.get(t, 0)*100:.4f}"
        csv_lines.append(csv_row)
    
    csv_path = os.path.join(results_dir, "comparison_table.csv")
    with open(csv_path, "w") as f:
        f.write("\n".join(csv_lines))
    print(f"CSV saved to: {csv_path}")
    
    # MLflow logging
    if HAS_MLFLOW:
        print("\n=== Logging to MLflow ===\n")
        for model, md in sorted(models_data.items()):
            print(f"Logging {model}...")
            log_to_mlflow(
                model_name=model,
                run_name=f"ruler_{model}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                task_metrics={k: v for k, v in md.items() if not k.startswith('_')},
                overall_acc=md.get('_overall', 0),
                timestamp_dir=os.path.join(results_dir, model, sorted(os.listdir(os.path.join(results_dir, model)))[-1]),
                results_dir=results_dir,
            )
        print()
        print(f"MLflow experiment: {EXPERIMENT_NAME}")
        print(f"Tracking URI: {MLFLOW_TRACKING_URI}")
    
    print("Done.")


if __name__ == "__main__":
    from datetime import datetime
    main()