#!/usr/bin/env python3
"""
Comparison script for GPQA benchmark results.

Scans gpqa/logs/ for CSV result files, computes accuracy,
logs to MLflow, and prints a comparison table.

Usage:
    python compare_gpqa.py [logs_dir]   # defaults to gpqa/logs/
"""

import csv
import glob
import os
import sys

try:
    import mlflow
    HAS_MLFLOW = True
except ImportError:
    HAS_MLFLOW = False


def parse_gpqa_csv(csv_path):
    """Parse a GPQA CSV log and return (accuracy, total, correct, refusals)."""
    correct = 0
    total = 0
    refusals = 0
    
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            is_correct = row.get('Correct', '').strip().lower() in ('true', '1', 'yes')
            model_answer = row.get('Model answer', '').strip()
            
            if model_answer == "Couldn't find an answer choice!":
                refusals += 1
                total += 1
                continue
            
            if is_correct:
                correct += 1
            total += 1
    
    accuracy = correct / total if total > 0 else 0.0
    refusal_rate = refusals / total if total > 0 else 0.0
    return accuracy, total, correct, refusals, refusal_rate


def log_to_mlflow(run_name, accuracy, total, correct, refusals, refusal_rate, csv_path, log_path=None):
    """Log GPQA results to MLflow."""
    if not HAS_MLFLOW:
        print(f"  [SKIP] MLflow not available. Install with: pip install mlflow")
        return
    
    metrics = {
        "accuracy": accuracy,
        "total_questions": total,
        "correct": correct,
        "refusals": refusals,
        "refusal_rate": refusal_rate,
    }
    
    params = {
        "benchmark": "gpqa",
        "csv_file": os.path.basename(csv_path),
    }
    
    if log_path and os.path.exists(log_path):
        params["log_file"] = os.path.basename(log_path)
    
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://gcp-prd-ds-mlflow.prd.wynk.internal/"))
    mlflow.set_experiment(os.environ.get("MLFLOW_EXPERIMENT_NAME", "LLM-Benchmarking"))
    
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        if os.path.exists(csv_path):
            mlflow.log_artifact(csv_path)
        if log_path and os.path.exists(log_path):
            mlflow.log_artifact(log_path)
    
    print(f"  [MLflow] Logged run '{run_name}'")


def build_comparison_table(results):
    """Build a formatted comparison table.
    
    Args:
        results: list of dicts with keys: run_name, accuracy, total, correct, refusals, prompt_type, dataset
    
    Returns: (table_str, csv_str)
    """
    if not results:
        return "No results found.", ""
    
    # Header
    header = f"{'Run':<45} {'Prompt':<12} {'Dataset':<12} {'Accuracy':>8} {'Correct':>7} {'Total':>6}"
    lines = [header, "-" * len(header)]
    
    for r in results:
        row = (
            f"{r['run_name']:<45} "
            f"{r['prompt_type']:<12} "
            f"{r['dataset']:<12} "
            f"{r['accuracy']*100:>7.2f}% "
            f"{r['correct']:>7} "
            f"{r['total']:>6}"
        )
        lines.append(row)
    
    table_str = "\n".join(lines)
    
    # CSV
    csv_lines = ["run_name,prompt_type,dataset,accuracy,total,correct,refusals"]
    for r in results:
        csv_lines.append(
            f"{r['run_name']},{r['prompt_type']},{r['dataset']},"
            f"{r['accuracy']*100:.4f},{r['total']},{r['correct']},{r['refusals']}"
        )
    csv_str = "\n".join(csv_lines)
    
    return table_str, csv_str


def main():
    logs_dir = sys.argv[1] if len(sys.argv) > 1 else "eval_results/GPQA/"
    
    if not os.path.isdir(logs_dir):
        print(f"Logs directory not found: {logs_dir}")
        sys.exit(1)
    
    # Find all CSV files in logs dir
    csv_files = sorted(glob.glob(os.path.join(logs_dir, "*_result.csv")))
    # Also match the timestamped pattern
    csv_files += sorted(glob.glob(os.path.join(logs_dir, "*_Ornith*.csv")))
    csv_files = sorted(set(csv_files))
    
    if not csv_files:
        print(f"No CSV result files found in {logs_dir}")
        sys.exit(1)
    
    print(f"Found {len(csv_files)} result file(s):\n")
    
    results = []
    for csv_path in csv_files:
        filename = os.path.basename(csv_path)
        # Parse run name from filename: zero_shot_Ornith-1.0-35B_2026-07-13_10-30-00.csv
        # or: zero_shot_Ornith-1.0-35B_5_shot_2026-07-13_10-30-00.csv
        name_part = filename.replace(".csv", "")
        
        # Extract prompt_type and model_name
        parts = name_part.split("_")
        if len(parts) >= 2:
            prompt_type = parts[0]
            # model is everything between prompt_type and the timestamp
            # timestamp is the last 2 parts (date_time)
            model_name = "_".join(parts[1:-2]) if len(parts) > 3 else parts[1]
        else:
            prompt_type = "unknown"
            model_name = name_part
        
        # Determine dataset from prompt_type or filename
        dataset = "gpqa_main"
        if "diamond" in name_part.lower():
            dataset = "gpqa_diamond"
        elif "experts" in name_part.lower():
            dataset = "gpqa_experts"
        elif "extended" in name_part.lower():
            dataset = "gpqa_extended"
        
        run_name = f"{prompt_type}_{model_name}"
        
        print(f"Processing: {filename}")
        accuracy, total, correct, refusals, refusal_rate = parse_gpqa_csv(csv_path)
        
        results.append({
            "run_name": run_name,
            "prompt_type": prompt_type,
            "model_name": model_name,
            "dataset": dataset,
            "accuracy": accuracy,
            "total": total,
            "correct": correct,
            "refusals": refusals,
            "refusal_rate": refusal_rate,
        })
        
        print(f"  Accuracy: {accuracy*100:.2f}% ({correct}/{total}), Refusals: {refusals}")
        
        # Log to MLflow
        log_path = csv_path.replace(".csv", ".log")
        if HAS_MLFLOW:
            log_to_mlflow(run_name, accuracy, total, correct, refusals, refusal_rate, csv_path, log_path)
        print()
    
    if not results:
        print("No valid results to compare.")
        sys.exit(1)
    
    # Comparison table
    table_str, csv_str = build_comparison_table(results)
    print("\n=== GPQA Comparison Table ===\n")
    print(table_str)
    print()
    
    # Save outputs
    csv_path_out = os.path.join(logs_dir, "comparison_table.csv")
    md_path_out = os.path.join(logs_dir, "comparison_table.md")
    
    with open(csv_path_out, "w") as f:
        f.write(csv_str)
    with open(md_path_out, "w") as f:
        f.write("# GPQA Comparison\n\n")
        f.write("Generated by compare_gpqa.py\n\n")
        f.write("```\n")
        f.write(table_str)
        f.write("\n```\n")
    
    print(f"CSV saved to: {csv_path_out}")
    print(f"Markdown saved to: {md_path_out}")
    
    if HAS_MLFLOW:
        tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://gcp-prd-ds-mlflow.prd.wynk.internal/")
        experiment = os.environ.get("MLFLOW_EXPERIMENT_NAME", "LLM-Benchmarking-GPQA")
        print(f"\nMLflow experiment: {experiment}")
        print(f"Tracking URI: {tracking_uri}")
    
    print("Done.")


if __name__ == "__main__":
    main()