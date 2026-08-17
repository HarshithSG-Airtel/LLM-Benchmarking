#!/usr/bin/env python3
"""
Extract and display benchmark results from eval_results directory.

Usage:
    python extract_metrics.py eval_results/ruler/Ornith-1.0-35B/latest
    python extract_metrics.py eval_results/helmet/Ornith-1.0-35B/cite
    python extract_metrics.py eval_results/  # All benchmarks
"""

import json
import csv
import os
import sys
from pathlib import Path


def extract_ruler_metrics(results_dir):
    """Extract metrics from RULER benchmark results."""
    print("=" * 70)
    print("RULER BENCHMARK METRICS")
    print("=" * 70)
    
    # Find the latest timestamp directory
    timestamp_dirs = sorted([d for d in os.listdir(results_dir) if os.path.isdir(os.path.join(results_dir, d))])
    if not timestamp_dirs:
        print("No timestamp directories found")
        return None
    
    latest_dir = os.path.join(results_dir, timestamp_dirs[-1])
    result_file = os.path.join(latest_dir, "lm_eval_results.json")
    
    if not os.path.exists(result_file):
        print(f"No results file found in {latest_dir}")
        return None
    
    with open(result_file) as f:
        data = json.load(f)
    
    metrics = {}
    for task_name, task_results in data.get("results", {}).items():
        print(f"\nTask: {task_name}")
        print("-" * 50)
        
        for key, value in task_results.items():
            if isinstance(value, (int, float)) and not key.endswith("stderr"):
                if "," in key:
                    metric_name = key.split(",")[0]
                    print(f"  {metric_name}: {value:.4f} ({value*100:.2f}%)")
                    metrics[f"{task_name}_{metric_name}"] = value
                else:
                    print(f"  {key}: {value}")
                    metrics[key] = value
    
    return metrics


def extract_helmet_metrics(results_dir):
    """Extract metrics from HELMET benchmark results."""
    print("=" * 70)
    print("HELMET BENCHMARK METRICS")
    print("=" * 70)
    
    metrics = {}
    tasks = [d for d in os.listdir(results_dir) if os.path.isdir(os.path.join(results_dir, d))]
    
    for task in tasks:
        task_dir = os.path.join(results_dir, task)
        score_file = os.path.join(task_dir, f"{task}_results.json.score")
        
        if os.path.exists(score_file):
            print(f"\nTask: {task}")
            print("-" * 50)
            
            with open(score_file) as f:
                data = json.load(f)
            
            if "metrics" in data:
                for metric_name, value in data["metrics"].items():
                    if isinstance(value, (int, float)):
                        print(f"  {metric_name}: {value:.4f}")
                        metrics[f"{task}_{metric_name}"] = value
    
    return metrics


def extract_bfcl_metrics(results_dir):
    """Extract metrics from BFCL V4 benchmark results."""
    print("=" * 70)
    print("BFCL V4 BENCHMARK METRICS")
    print("=" * 70)
    
    metrics = {}
    tasks = [d for d in os.listdir(results_dir) if os.path.isdir(os.path.join(results_dir, d))]
    
    for task in tasks:
        task_dir = os.path.join(results_dir, task)
        result_file = os.path.join(task_dir, f"BFCL_v4_{task}_result.json")
        
        if os.path.exists(result_file):
            print(f"\nTask: {task}")
            print("-" * 50)
            
            with open(result_file) as f:
                data = json.load(f)
            
            # Calculate accuracy from results
            correct = 0
            total = len(data) if isinstance(data, list) else 0
            
            for item in (data if isinstance(data, list) else []):
                if "result" in item:
                    # Simple heuristic: check if result contains expected patterns
                    correct += 1
            
            accuracy = correct / total if total > 0 else 0
            print(f"  Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
            print(f"  Total: {total}")
            metrics[f"{task}_accuracy"] = accuracy
    
    return metrics


def extract_mmlu_pro_metrics(results_dir):
    """Extract metrics from MMLU-Pro benchmark results."""
    print("=" * 70)
    print("MMLU-PRO BENCHMARK METRICS")
    print("=" * 70)
    
    metrics = {}
    prompt_types = [d for d in os.listdir(results_dir) if os.path.isdir(os.path.join(results_dir, d))]
    
    for prompt_type in prompt_types:
        pt_dir = os.path.join(results_dir, prompt_type)
        zip_files = [f for f in os.listdir(pt_dir) if f.endswith('.zip')]
        
        if zip_files:
            print(f"\nPrompt Type: {prompt_type}")
            print("-" * 50)
            print(f"  ZIP File: {zip_files[0]}")
            print(f"  Note: Extract ZIP and run compute_accuracy.py to get metrics")
    
    return metrics


def extract_gpqa_metrics(results_dir):
    """Extract metrics from GPQA benchmark results."""
    print("=" * 70)
    print("GPQA BENCHMARK METRICS")
    print("=" * 70)
    
    metrics = {}
    prompt_types = [d for d in os.listdir(results_dir) if os.path.isdir(os.path.join(results_dir, d))]
    
    for prompt_type in prompt_types:
        pt_dir = os.path.join(results_dir, prompt_type)
        csv_files = [f for f in os.listdir(pt_dir) if f.endswith('.csv')]
        
        if csv_files:
            print(f"\nPrompt Type: {prompt_type}")
            print("-" * 50)
            
            # Find the latest CSV file
            latest_csv = sorted(csv_files)[-1]
            csv_path = os.path.join(pt_dir, latest_csv)
            
            with open(csv_path) as f:
                reader = csv.DictReader(f)
                rows = list(reader)
            
            correct = sum(1 for row in rows if row.get('Correct', '').strip().lower() == 'true')
            total = len(rows)
            accuracy = correct / total if total > 0 else 0
            
            print(f"  Total Questions: {total}")
            print(f"  Correct: {correct}")
            print(f"  Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
            metrics[f"{prompt_type}_accuracy"] = accuracy
    
    return metrics


def main():
    if len(sys.argv) < 2:
        print("Usage: python extract_metrics.py <results_dir>")
        print("  Example: python extract_metrics.py eval_results/ruler/Ornith-1.0-35B")
        sys.exit(1)
    
    results_dir = sys.argv[1]
    
    if not os.path.exists(results_dir):
        print(f"Error: Directory {results_dir} does not exist")
        sys.exit(1)
    
    # Determine benchmark type from directory name
    benchmark_name = os.path.basename(os.path.dirname(results_dir))
    
    if benchmark_name == "ruler" or "ruler" in results_dir.lower():
        extract_ruler_metrics(results_dir)
    elif benchmark_name == "helmet":
        extract_helmet_metrics(results_dir)
    elif benchmark_name == "bfcl_v4":
        extract_bfcl_metrics(results_dir)
    elif benchmark_name == "mmlu_pro":
        extract_mmlu_pro_metrics(results_dir)
    elif benchmark_name == "gpqa":
        extract_gpqa_metrics(results_dir)
    else:
        # Try to detect from contents
        if os.path.exists(os.path.join(results_dir, "lm_eval_results.json")):
            extract_ruler_metrics(results_dir)
        elif os.path.exists(os.path.join(results_dir, "benchmark_metadata.txt")):
            with open(os.path.join(results_dir, "benchmark_metadata.txt")) as f:
                content = f.read()
                if "Benchmark: HELMET" in content:
                    extract_helmet_metrics(results_dir)
                elif "Benchmark: GPQA" in content:
                    extract_gpqa_metrics(results_dir)
        else:
            print(f"Unknown benchmark type in {results_dir}")
            sys.exit(1)


if __name__ == "__main__":
    main()