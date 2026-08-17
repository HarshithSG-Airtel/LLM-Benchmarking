#!/usr/bin/env python3
"""
Comparison script for MM-TelcoBench benchmark results.

Scans eval_results/MM-TelcoBench/ for model directories,
aggregates metrics across tasks, logs to MLflow,
and prints a comparison table.

Usage:
    python compare_mm_telco.py [results_dir]   # defaults to eval_results/MM-TelcoBench/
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

DEFAULT_RESULTS_DIR = "eval_results/MM-TelcoBench/"

MLFLOW_TRACKING_URI = os.environ.get(
    "MLFLOW_TRACKING_URI",
    "http://gcp-prd-ds-mlflow.prd.wynk.internal/",
)
EXPERIMENT_NAME = os.environ.get("MLFLOW_EXPERIMENT_NAME", "LLM-Benchmarking")

TASK_GROUPS = {
    "mcq": ["mcq", "5g_faults_mcq", "image_mcq"],
    "open_ended": ["long_qa", "long_qa_v2", "blog_qa", "pcap_filter", "image_qa", "image_caption"],
    "classification": ["ner_type", "ner_span", "intent_classification", "domain_classification",
                        "sentiment_analysis", "image_classification"],
    "image": ["image_mcq", "image_qa", "image_caption", "image_classification", "image_retrieval"],
}


def load_task_results(task_dir):
    """Load metrics from a task directory."""
    json_files = glob.glob(os.path.join(task_dir, "*_results.json"))
    if not json_files:
        return None
    
    all_metrics = {}
    for jf in json_files:
        with open(jf) as f:
            data = json.load(f)
        metrics = data.get("metrics", {})
        task_key = metrics.get("task", os.path.basename(task_dir))
        # Only keep numeric metrics
        numeric = {k: v for k, v in metrics.items() if isinstance(v, (int, float)) and k not in ("task",)}
        all_metrics[task_key] = numeric
    return all_metrics


def aggregate_model_results(model_dir):
    """Aggregate all task results for a model."""
    task_dirs = sorted([
        d for d in os.listdir(model_dir)
        if os.path.isdir(os.path.join(model_dir, d))
    ])
    
    model_metrics = {}
    for td in task_dirs:
        td_path = os.path.join(model_dir, td)
        metrics = load_task_results(td_path)
        if metrics:
            model_metrics[td] = metrics
    return model_metrics


def compute_group_accuracy(model_metrics, group_name, task_keys):
    """Compute average accuracy for a group of tasks."""
    values = []
    for tk in task_keys:
        if tk in model_metrics:
            m = model_metrics[tk]
            if "accuracy" in m:
                values.append(m["accuracy"])
    return sum(values) / len(values) if values else 0.0


def log_to_mlflow(model_name, model_metrics):
    """Log results to MLflow."""
    if not HAS_MLFLOW:
        print(f"  [SKIP] MLflow not available")
        return
    
    metrics = {}
    params = {"model_name": model_name, "benchmark": "mm_telco", "num_tasks": str(len(model_metrics))}
    
    for task, task_metrics in sorted(model_metrics.items()):
        for k, v in task_metrics.items():
            if isinstance(v, (int, float)):
                metrics[f"{task}/{k}"] = v
    
    # Group averages
    for group_name, task_keys in TASK_GROUPS.items():
        acc = compute_group_accuracy(model_metrics, group_name, task_keys)
        if acc > 0:
            metrics[f"group/{group_name}"] = acc
    
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    
    with mlflow.start_run(run_name=f"mm_telco_{model_name}"):
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
    
    print(f"  [MLflow] Logged run 'mm_telco_{model_name}'")


def build_comparison_table(models_metrics):
    """Build comparison table."""
    if not models_metrics:
        return "No results found.", ""
    
    model_names = sorted(models_metrics.keys())
    
    # Header
    header = f"{'Model':<30}"
    for group_name in ["mcq", "open_ended", "classification", "image"]:
        header += f"  {group_name[:12]:>12}"
    header += f"  {'Total Tasks':>12}"
    
    lines = [header, "-" * len(header)]
    
    for model in model_names:
        mm = models_metrics[model]
        row = f"{model:<30}"
        for group_name, task_keys in TASK_GROUPS.items():
            acc = compute_group_accuracy(mm, group_name, task_keys)
            if acc > 0:
                row += f"  {acc*100:>11.2f}%"
            else:
                row += f"  {'N/A':>12}"
        row += f"  {len(mm):>12}"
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
    
    models_metrics = {}
    
    for model in model_dirs:
        model_path = os.path.join(results_dir, model)
        print(f"Loading results for: {model}")
        
        model_metrics = aggregate_model_results(model_path)
        if not model_metrics:
            print(f"  WARNING: No task results found in {model_path}")
            continue
        
        models_metrics[model] = model_metrics
        
        # Print summary
        for task, task_metrics in sorted(model_metrics.items()):
            acc = task_metrics.get("accuracy", 0)
            bleu = task_metrics.get("bleu", 0)
            rouge = task_metrics.get("rouge", 0)
            bert = task_metrics.get("bert_score", 0)
            print(f"  {task:<25} | Acc: {acc*100:>6.2f}% | BLEU: {bleu:.4f} | ROUGE: {rouge:.4f} | BERT: {bert:.4f}")
        print()
    
    if not models_metrics:
        print("No valid results to compare.")
        sys.exit(1)
    
    # Comparison table
    table_str, _ = build_comparison_table(models_metrics)
    print("\n=== MM-TelcoBench Comparison ===\n")
    print(table_str)
    print()
    
    # Save CSV
    csv_lines = ["model" + "".join(f",{g}" for g in ["mcq", "open_ended", "classification", "image", "total_tasks"])]
    for model in sorted(models_metrics.keys()):
        mm = models_metrics[model]
        csv_row = f"{model}"
        for group_name, task_keys in TASK_GROUPS.items():
            acc = compute_group_accuracy(mm, group_name, task_keys)
            csv_row += f",{acc*100:.4f}"
        csv_row += f",{len(mm)}"
        csv_lines.append(csv_row)
    
    csv_path = os.path.join(results_dir, "comparison_table.csv")
    with open(csv_path, "w") as f:
        f.write("\n".join(csv_lines))
    print(f"CSV saved to: {csv_path}")
    
    # MLflow logging
    if HAS_MLFLOW:
        print("\n=== Logging to MLflow ===\n")
        for model in sorted(models_metrics.keys()):
            print(f"Logging {model}...")
            log_to_mlflow(model, models_metrics[model])
        print()
        print(f"MLflow experiment: {EXPERIMENT_NAME}")
        print(f"Tracking URI: {MLFLOW_TRACKING_URI}")
    
    print("Done.")


if __name__ == "__main__":
    main()