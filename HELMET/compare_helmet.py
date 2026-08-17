#!/usr/bin/env python3
"""
HELMET Benchmark Comparison Script

Compares results across multiple models and generates:
- Table format (human-readable)
- JSON format (machine-readable)
- Writes to MLflow (one run per model)

Usage:
    python compare_helmet.py <results_dir> [output_dir]
    
    Example:
        python compare_helmet.py eval_results/helmet/Ornith-1.0-35B
        python compare_helmet.py eval_results/helmet/
"""

import json
import os
import sys
from pathlib import Path
from datetime import datetime

try:
    import mlflow
    HAS_MLFLOW = True
except ImportError:
    HAS_MLFLOW = False

# Task names
TASK_NAMES = ['citation', 'longqa', 'summ', 'icl', 'rag', 'rerank', 'recall', 'niah']

# Metric display names
METRIC_NAMES = {
    'em': 'Exact Match',
    'f1': 'F1 Score',
    'citation_accuracy': 'Citation Accuracy',
    'input_len': 'Input Length',
    'output_len': 'Output Length',
    'accuracy': 'Accuracy',
    'precision': 'Precision',
    'recall': 'Recall',
    'roger': 'ROGER',
    'rouge2': 'ROUGE-2',
    'bertscore_f1': 'BERTScore F1',
}


def load_model_results(results_dir):
    """Load all model results from the directory."""
    models_data = {}
    
    if not os.path.exists(results_dir):
        print(f"Error: Directory {results_dir} does not exist")
        return models_data
    
    # Get all model directories
    for item in os.listdir(results_dir):
        model_dir = os.path.join(results_dir, item)
        if not os.path.isdir(model_dir):
            continue
        
        model_name = os.path.basename(model_dir)
        models_data[model_name] = {}
        
        # Load each task
        for task in TASK_NAMES:
            task_dir = os.path.join(model_dir, task)
            if os.path.exists(task_dir):
                score_file = os.path.join(task_dir, f"{task}_results.json.score")
                if os.path.exists(score_file):
                    try:
                        with open(score_file) as f:
                            data = json.load(f)
                        models_data[model_name][task] = data.get('metrics', {})
                    except Exception as e:
                        print(f"Warning: Could not load {score_file}: {e}")
                        models_data[model_name][task] = {}
    
    return models_data


def generate_table_comparison(models_data):
    """Generate a table comparison of all models."""
    print("\n" + "=" * 100)
    print("HELMET BENCHMARK COMPARISON")
    print("=" * 100)
    print(f"\nModels: {', '.join(models_data.keys())}")
    print()
    
    # Group by task
    for task in TASK_NAMES:
        if not any(task in model_data for model_data in models_data.values()):
            continue
        
        print(f"\n{'=' * 100}")
        print(f"Task: {task.upper()}")
        print(f"{'=' * 100}")
        
        # Get all metrics for this task
        all_metrics = set()
        for model_data in models_data.values():
            if task in model_data:
                all_metrics.update(model_data[task].keys())
        
        # Filter to relevant metrics
        relevant_metrics = {m: METRIC_NAMES.get(m, m) for m in all_metrics if m in METRIC_NAMES}
        other_metrics = {m: m for m in all_metrics if m not in METRIC_NAMES}
        
        # Print header
        header = f"{'Model':<25}"
        for metric in relevant_metrics.values():
            header += f"| {metric:<15}"
        for metric in other_metrics.values():
            header += f"| {metric:<15}"
        print(header)
        print("-" * len(header))
        
        # Print rows
        for model_name, model_data in models_data.items():
            row = f"{model_name:<25}"
            if task in model_data:
                for metric in relevant_metrics.values():
                    metric_key = [k for k, v in METRIC_NAMES.items() if v == metric]
                    if metric_key and metric_key[0] in model_data[task]:
                        value = model_data[task][metric_key[0]]
                        if isinstance(value, (int, float)):
                            row += f"| {value:<15.4f}"
                        else:
                            row += f"| {str(value):<15}"
                    else:
                        row += f"| {'N/A':<15}"
                for metric in other_metrics.values():
                    if metric in model_data[task]:
                        value = model_data[task][metric]
                        if isinstance(value, (int, float)):
                            row += f"| {value:<15.4f}"
                        else:
                            row += f"| {str(value):<15}"
                    else:
                        row += f"| {'N/A':<15}"
            else:
                num_cols = len(relevant_metrics) + len(other_metrics)
                row += "| " + " | ".join(["N/A"] * num_cols)
            print(row)
        
        print()
    
    return models_data


def generate_json_comparison(models_data, output_path):
    """Generate JSON comparison file."""
    comparison = {
        'timestamp': datetime.now().isoformat(),
        'models': list(models_data.keys()),
        'tasks': TASK_NAMES,
        'results': models_data
    }
    
    with open(output_path, 'w') as f:
        json.dump(comparison, f, indent=2)
    
    print(f"\nJSON comparison saved to: {output_path}")
    return comparison


def log_to_mlflow(models_data, run_name):
    """Log comparison results to MLflow (one run per model)."""
    if not HAS_MLFLOW:
        print("Warning: mlflow not installed. Install with: pip install mlflow")
        return
    
    try:
        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://gcp-prd-ds-mlflow.prd.wynk.internal/"))
        mlflow.set_experiment(os.environ.get("MLFLOW_EXPERIMENT_NAME", "LLM-Benchmarking"))
        
        for model_name, model_data in models_data.items():
            run = mlflow.start_run(run_name=f"{model_name}_helmet")
            
            # Log params
            mlflow.log_params({
                "model": model_name,
                "benchmark": "helmet",
                "num_tasks": len([t for t in TASK_NAMES if t in model_data]),
            })
            
            # Log metrics for each task
            for task, metrics in model_data.items():
                for metric_name, metric_value in metrics.items():
                    if isinstance(metric_value, (int, float)):
                        mlflow.log_metric(f"{task}/{metric_name}", metric_value)
            
            mlflow.end_run()
            print(f"MLflow run created: {model_name}")
            
    except Exception as e:
        print(f"Warning: Failed to log to MLflow: {e}")


def main():
    if len(sys.argv) < 2:
        print("Usage: python compare_helmet.py <results_dir> [output_dir]")
        print("  Example: python compare_helmet.py eval_results/helmet/Ornith-1.0-35B")
        print("           python compare_helmet.py eval_results/helmet/")
        sys.exit(1)
    
    results_dir = sys.argv[1] if len(sys.argv) > 1 else "eval_results/HELMET/"
    output_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(results_dir)
    
    # Load results
    print(f"Loading results from: {results_dir}")
    models_data = load_model_results(results_dir)
    
    if not models_data:
        print("No results found!")
        sys.exit(1)
    
    print(f"Found {len(models_data)} model(s): {', '.join(models_data.keys())}")
    
    # Generate table comparison
    generate_table_comparison(models_data)
    
    # Generate JSON comparison
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_output = os.path.join(output_dir, f"helmet_comparison_{timestamp}.json")
    generate_json_comparison(models_data, json_output)
    
    # Log to MLflow
    if HAS_MLFLOW:
        print("\nLogging to MLflow...")
        log_to_mlflow(models_data, f"helmet_comparison_{timestamp}")
    
    print("\nDone!")


if __name__ == "__main__":
    main()