#!/usr/bin/env python3
"""
Comparison script for MMLU-Pro benchmark results.

Scans eval_results/ for model subdirectories, computes accuracy,
logs to MLflow, and prints a comparison table.

Usage:
    python compare.py [results_dir]   # defaults to eval_results/
"""

import glob
import json
import os
import re
import random
import subprocess
import sys

import mlflow

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
random.seed(12345)
DEFAULT_RESULTS_DIR = "eval_results/MMLU-Pro/"

MLFLOW_TRACKING_URI = os.environ.get(
    "MLFLOW_TRACKING_URI",
    "http://gcp-prd-ds-mlflow.prd.wynk.internal/",
)
EXPERIMENT_NAME = os.environ.get("EXPERIMENT_NAME", "LLM-Benchmarking")


# ---------------------------------------------------------------------------
# Answer extraction (mirrors compute_accuracy.py)
# ---------------------------------------------------------------------------
def extract_answer_l1(text):
    match = re.search(r"answer is \(?([A-J])\)?", text)
    if match:
        return match.group(1)
    return None


def extract_answer_l2(text):
    match = re.search(r"answer is \(?([A-J])\)?", text)
    if match:
        return match.group(1)
    match = re.search(r".*[aA]nswer:\s*([A-J])", text)
    if match:
        return match.group(1)
    match = re.search(r"\b[A-J]\b(?!.*\b[A-J]\b)", text, re.DOTALL)
    if match:
        return match.group(0)
    return None


# ---------------------------------------------------------------------------
# Accuracy computation
# ---------------------------------------------------------------------------
def compute_accuracy(data, level="l1"):
    """Compute accuracy for a list of question dicts.

    Returns (correct, total, accuracy).
    """
    correct = 0
    total = 0
    for entry in data:
        pred = extract_answer_l1(entry["model_outputs"]) if level == "l1" else extract_answer_l2(entry["model_outputs"])
        if pred is None:
            pred = random.choice(["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"])
        if pred == entry["answer"]:
            correct += 1
        total += 1
    accuracy = correct / total if total > 0 else 0.0
    return correct, total, accuracy


def compute_model_accuracy(model_dir):
    """Compute per-subject and overall accuracy for a model directory.

    Returns dict:
        {
            "overall": {l1: acc, l2: acc},
            "business": {l1: acc, l2: acc},
            ...
        }
    """
    result_files = sorted(glob.glob(os.path.join(model_dir, "*_result.json")))
    if not result_files:
        return None

    model_data = {}  # subject -> list of entries
    for fpath in result_files:
        with open(fpath) as f:
            entries = json.load(f)
        if not entries:
            continue
        subject = entries[0].get("category", os.path.basename(fpath).replace("_result.json", ""))
        model_data.setdefault(subject, []).extend(entries)

    subjects = sorted(model_data.keys())
    result = {"overall": {}, "subjects": {}}

    for subject in subjects:
        data = model_data[subject]
        c1, t1, a1 = compute_accuracy(data, "l1")
        c2, t2, a2 = compute_accuracy(data, "l2")
        result["subjects"][subject] = {"l1": a1, "l2": a2, "correct_l1": c1, "total_l1": t1}

    # Overall
    all_entries = []
    for data in model_data.values():
        all_entries.extend(data)
    c1, t1, a1 = compute_accuracy(all_entries, "l1")
    c2, t2, a2 = compute_accuracy(all_entries, "l2")
    result["overall"] = {"l1": a1, "l2": a2, "correct_l1": c1, "total_l1": t1}

    return result


# ---------------------------------------------------------------------------
# MLflow logging
# ---------------------------------------------------------------------------
def log_to_mlflow(model_name, accuracy, model_dir, base_output_dir):
    """Log model results to MLflow as one run."""
    metrics = {f"accuracy/overall_l1": accuracy["overall"]["l1"]}
    if "l2" in accuracy["overall"]:
        metrics[f"accuracy/overall_l2"] = accuracy["overall"]["l2"]
    for subject, stats in sorted(accuracy["subjects"].items()):
        metrics[f"accuracy/{subject}_l1"] = stats["l1"]
        if "l2" in stats:
            metrics[f"accuracy/{subject}_l2"] = stats["l2"]

    params = {"model_name": model_name}
    artifact_rel = os.path.relpath(model_dir, base_output_dir)
    # Upload relative path so MLflow artifact URI is portable
    if os.path.isdir(model_dir):
        artifact_path = model_dir
    else:
        artifact_path = None

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name=model_name):
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        if artifact_path and os.path.isdir(artifact_path):
            mlflow.log_artifacts(artifact_path)

    print(f"  [MLflow] Logged run '{model_name}'")


# ---------------------------------------------------------------------------
# Comparison table
# ---------------------------------------------------------------------------
SUBJECT_LABELS = [
    "business", "law", "psychology", "biology", "chemistry", "history",
    "other", "health", "economics", "math", "physics", "computer science",
    "philosophy", "engineering",
]


def build_comparison_table(models_accuracy):
    """Build a formatted comparison table.

    Args:
        models_accuracy: dict of model_name -> accuracy dict

    Returns: (table_str, csv_str)
    """
    if not models_accuracy:
        return "No results found.", ""

    model_names = sorted(models_accuracy.keys())
    subjects = sorted(set(
        s for acc in models_accuracy.values() for s in acc.get("subjects", {})
    ))
    # Deduplicate while preserving order
    seen = set()
    subjects = [s for s in subjects if not (s in seen or seen.add(s))]

    # Header
    header = f"{'Model':<30} {'Overall (L1)':>12}"
    for subj in subjects:
        header += f"  {subj[:12]:>12}"
    header += f"  {'Overall (L2)':>12}"

    lines = [header, "-" * len(header)]

    for model in model_names:
        acc = models_accuracy[model]
        row = f"{model:<30} {acc['overall']['l1'] * 100:>11.2f}%"
        for subj in subjects:
            subj_acc = acc["subjects"].get(subj, {})
            l1_acc = subj_acc.get("l1", 0.0)
            row += f"  {l1_acc * 100:>11.2f}%"
        row += f"  {acc['overall'].get('l2', 0.0) * 100:>11.2f}%"
        lines.append(row)

    table_str = "\n".join(lines)

    # CSV
    csv_lines = ["model,overall_l1" + "".join(f",{s}_l1" for s in subjects) + ",overall_l2"]
    for model in model_names:
        acc = models_accuracy[model]
        csv_lines.append(
            f"{model},{acc['overall']['l1'] * 100:.4f}"
            + "".join(
                f",{acc['subjects'].get(s, {}).get('l1', 0.0) * 100:.4f}"
                for s in subjects
            )
            + f",{acc['overall'].get('l2', 0.0) * 100:.4f}"
        )
    csv_str = "\n".join(csv_lines)

    return table_str, csv_str


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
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

    models_accuracy = {}
    for model in model_dirs:
        model_dir = os.path.join(results_dir, model)
        print(f"Computing accuracy for: {model}")
        acc = compute_model_accuracy(model_dir)
        if acc is None:
            print(f"  WARNING: No result files found in {model_dir}")
            continue
        models_accuracy[model] = acc
        print(f"  Overall (L1): {acc['overall']['l1'] * 100:.2f}%")
        print(f"  Overall (L2): {acc['overall']['l2'] * 100:.2f}%")
        print()

    if not models_accuracy:
        print("No valid results to compare.")
        sys.exit(1)

    # Comparison table
    table_str, csv_str = build_comparison_table(models_accuracy)
    print("\n=== Comparison Table ===\n")
    print(table_str)
    print()

    # Save CSV and MD
    csv_path = os.path.join(results_dir, "comparison_table.csv")
    md_path = os.path.join(results_dir, "comparison_table.md")
    with open(csv_path, "w") as f:
        f.write(csv_str)
    with open(md_path, "w") as f:
        f.write("# MMLU-Pro Comparison\n\n")
        f.write("Generated by compare.py\n\n")
        f.write("```\n")
        f.write(table_str)
        f.write("\n```\n")

    print(f"CSV saved to: {csv_path}")
    print(f"Markdown saved to: {md_path}\n")

    # MLflow logging
    print("=== Logging to MLflow ===\n")
    for model in models_accuracy:
        print(f"Logging {model}...")
        log_to_mlflow(model, models_accuracy[model], os.path.join(results_dir, model), results_dir)
    print()
    print(f"MLflow experiment: {EXPERIMENT_NAME}")
    print(f"Tracking URI: {MLFLOW_TRACKING_URI}")
    print("Done.")


if __name__ == "__main__":
    main()