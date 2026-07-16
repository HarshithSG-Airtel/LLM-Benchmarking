#!/usr/bin/env python3
"""
Comparison script for BFCL V4 benchmark results.

Scans eval_results/bfcl_v4/ for model subdirectories, reads custom evaluator
score files (BFCL_v4_*_score.json), computes accuracy, logs to MLflow,
and prints a comparison table.

Usage:
    python compare_bfcl.py [results_dir]   # defaults to eval_results/bfcl_v4/

Result file format (from bfcl_eval_custom_evaluator.py):
    eval_results/bfcl_v4/{MODEL_NAME}/
        simple_python/
            BFCL_v4_simple_python_result.json
        parallel/
            BFCL_v4_parallel_result.json
        ...
        BFCL_v4_*_score.json          # Per-category scores
        BFCL_v4_overall_leaderboard.json
        data_overall.csv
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

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DEFAULT_RESULTS_DIR = "eval_results/BFCL V4/"

MLFLOW_TRACKING_URI = os.environ.get(
    "MLFLOW_TRACKING_URI",
    "http://gcp-prd-ds-mlflow.prd.wynk.internal/",
)
EXPERIMENT_NAME = os.environ.get("MLFLOW_EXPERIMENT_NAME", "LLM-Benchmarking")

# BFCL V4 category groups and their display names
CATEGORY_GROUPS = {
    "simple_python": "Simple Python",
    "simple_java": "Simple Java",
    "simple_javascript": "Simple JavaScript",
    "parallel": "Parallel",
    "multiple": "Multiple",
    "parallel_multiple": "Parallel-Multiple",
    "irrelevance": "Irrelevance",
    "live_simple": "Live Simple",
    "live_parallel": "Live Parallel",
    "live_multiple": "Live Multiple",
    "live_parallel_multiple": "Live Parallel-Multiple",
    "live_relevance": "Live Relevance",
    "live_irrelevance": "Live Irrelevance",
    "multi_turn_base": "Multi-Turn Base",
    "multi_turn_miss_func": "Multi-Turn Miss Func",
    "multi_turn_miss_param": "Multi-Turn Miss Param",
    "multi_turn_long_context": "Multi-Turn Long Context",
    "web_search_base": "Web Search Base",
    "web_search_no_snippet": "Web Search No Snippet",
    "memory_kv": "Memory KV",
    "memory_vector": "Memory Vector",
    "memory_rec_sum": "Memory Rec Sum",
}

# Order for display
CATEGORY_ORDER = [
    "simple_python", "simple_java", "simple_javascript",
    "parallel", "multiple", "parallel_multiple",
    "irrelevance",
    "live_simple", "live_parallel", "live_multiple", "live_parallel_multiple",
    "live_relevance", "live_irrelevance",
    "multi_turn_base", "multi_turn_miss_func", "multi_turn_miss_param", "multi_turn_long_context",
    "web_search_base", "web_search_no_snippet",
    "memory_kv", "memory_vector", "memory_rec_sum",
]

# Group names for aggregated view
GROUP_DEFINITIONS = {
    "non_live": ["simple_python", "simple_java", "simple_javascript", "parallel", "multiple", "parallel_multiple"],
    "live": ["live_simple", "live_parallel", "live_multiple", "live_parallel_multiple", "live_relevance", "live_irrelevance"],
    "irrelevance": ["irrelevance", "live_irrelevance"],
    "multi_turn": ["multi_turn_base", "multi_turn_miss_func", "multi_turn_miss_param", "multi_turn_long_context"],
    "agentic": ["web_search_base", "web_search_no_snippet", "memory_kv", "memory_vector", "memory_rec_sum"],
}


# ---------------------------------------------------------------------------
# Score loading
# ---------------------------------------------------------------------------

def load_score_file(filepath: str) -> dict:
    """Load a BFCL V4 score JSON file."""
    try:
        with open(filepath, "r") as f:
            return json.load(f)
    except (json.JSONDecodeError, FileNotFoundError) as e:
        return {"accuracy": 0.0, "correct_count": 0, "total_count": 0, "errors": []}


def load_leaderboard(filepath: str) -> dict:
    """Load the overall leaderboard JSON file."""
    try:
        with open(filepath, "r") as f:
            return json.load(f)
    except (json.JSONDecodeError, FileNotFoundError):
        return {"overall": {"accuracy": 0.0, "correct_count": 0, "total_count": 0}, "groups": {}}


# ---------------------------------------------------------------------------
# Model result extraction
# ---------------------------------------------------------------------------

def compute_model_results(model_dir: str) -> dict:
    """
    Compute results for a model directory.

    Returns dict:
        {
            "overall_accuracy": float,
            "overall_correct": int,
            "overall_total": int,
            "categories": {cat_name: {"accuracy": float, "correct": int, "total": int}},
            "groups": {group_name: {"accuracy": float, "correct": int, "total": int}},
        }
    """
    categories = {}
    all_correct = 0
    all_total = 0

    for cat in CATEGORY_ORDER:
        # Look for score file: BFCL_v4_{cat}_score.json
        score_file = os.path.join(model_dir, f"BFCL_v4_{cat}_score.json")
        score = load_score_file(score_file)

        if score.get("total_count", 0) > 0:
            categories[cat] = {
                "accuracy": score.get("accuracy", 0.0),
                "correct": score.get("correct_count", 0),
                "total": score.get("total_count", 0),
            }
            all_correct += score.get("correct_count", 0)
            all_total += score.get("total_count", 0)

    # Load overall leaderboard if available
    leaderboard = load_leaderboard(os.path.join(model_dir, "BFCL_v4_overall_leaderboard.json"))
    overall_acc = leaderboard.get("overall", {}).get("accuracy", 0.0)
    overall_correct = leaderboard.get("overall", {}).get("correct_count", all_correct)
    overall_total = leaderboard.get("overall", {}).get("total_count", all_total)

    # Compute group accuracies
    groups = {}
    for group_name, member_cats in GROUP_DEFINITIONS.items():
        group_correct = sum(categories.get(c, {}).get("correct", 0) for c in member_cats)
        group_total = sum(categories.get(c, {}).get("total", 0) for c in member_cats)
        group_acc = (group_correct / group_total * 100) if group_total > 0 else 0.0
        groups[group_name] = {
            "accuracy": round(group_acc, 2),
            "correct": group_correct,
            "total": group_total,
        }

    return {
        "overall_accuracy": round(overall_acc, 2),
        "overall_correct": overall_correct,
        "overall_total": overall_total,
        "categories": categories,
        "groups": groups,
    }


# ---------------------------------------------------------------------------
# MLflow logging
# ---------------------------------------------------------------------------

def log_to_mlflow(model_name: str, results: dict):
    """Log BFCL V4 results to MLflow."""
    if not HAS_MLFLOW:
        print(f"  [SKIP] MLflow not available. Install with: pip install mlflow")
        return

    metrics = {
        "accuracy/overall": results["overall_accuracy"] / 100.0,
        "accuracy/overall_correct": results["overall_correct"],
        "accuracy/overall_total": results["overall_total"],
    }

    # Add category metrics
    for cat, cat_data in sorted(results["categories"].items()):
        if cat_data["total"] > 0:
            metrics[f"accuracy/{cat}"] = cat_data["accuracy"] / 100.0

    # Add group metrics
    for group, group_data in sorted(results["groups"].items()):
        if group_data["total"] > 0:
            metrics[f"accuracy/group_{group}"] = group_data["accuracy"] / 100.0

    params = {"model_name": model_name, "benchmark": "bfcl_v4"}

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name=f"bfcl_v4_{model_name}"):
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)

    print(f"  [MLflow] Logged run 'bfcl_v4_{model_name}'")


# ---------------------------------------------------------------------------
# Comparison table
# ---------------------------------------------------------------------------

def build_comparison_table(models_results: dict) -> tuple[str, str]:
    """
    Build a formatted comparison table.

    Args:
        models_results: dict of model_name -> results dict

    Returns: (table_str, csv_str)
    """
    if not models_results:
        return "No results found.", ""

    model_names = sorted(models_results.keys())

    # Header
    header = f"{'Model':<30} {'Overall':>8}"
    for cat in CATEGORY_ORDER:
        label = CATEGORY_GROUPS.get(cat, cat[:12])
        header += f"  {label:>10}"
    header += f"  {'Non-Live':>10} {'Live':>8} {'Multi':>8} {'Agent':>8}"

    lines = [header, "-" * len(header)]

    for model in model_names:
        res = models_results[model]
        row = f"{model:<30} {res['overall_accuracy']:>7.1f}%"

        for cat in CATEGORY_ORDER:
            cat_data = res["categories"].get(cat, {})
            if cat_data.get("total", 0) > 0:
                row += f"  {cat_data['accuracy']:>9.1f}%"
            else:
                row += f"  {'N/A':>10}"

        # Group accuracies
        for group in ["non_live", "live", "multi_turn", "agentic"]:
            group_data = res["groups"].get(group, {})
            if group_data.get("total", 0) > 0:
                row += f"  {group_data['accuracy']:>9.1f}%"
            else:
                row += f"  {'N/A':>10}"

        lines.append(row)

    table_str = "\n".join(lines)

    # CSV
    csv_header = "model,overall" + "".join(f",{c}" for c in CATEGORY_ORDER)
    csv_header += ",non_live,live,multi_turn,agentic"
    csv_lines = [csv_header]

    for model in model_names:
        res = models_results[model]
        csv_row = f"{model},{res['overall_accuracy']:.2f}"
        for cat in CATEGORY_ORDER:
            cat_data = res["categories"].get(cat, {})
            csv_row += f",{cat_data.get('accuracy', 0.0):.2f}"
        for group in ["non_live", "live", "multi_turn", "agentic"]:
            group_data = res["groups"].get(group, {})
            csv_row += f",{group_data.get('accuracy', 0.0):.2f}"
        csv_lines.append(csv_row)

    csv_str = "\n".join(csv_lines)

    return table_str, csv_str


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    results_dir = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_RESULTS_DIR

    if not os.path.isdir(results_dir):
        print(f"Results directory not found: {results_dir}")
        print(f"Run BFCL V4 benchmark first, then compare.")
        sys.exit(1)

    # Discover model subdirectories
    model_dirs = sorted([
        d for d in os.listdir(results_dir)
        if os.path.isdir(os.path.join(results_dir, d))
    ])

    if not model_dirs:
        print(f"No model subdirectories found in {results_dir}")
        print(f"Expected structure: {results_dir}{{model_name}}/")
        sys.exit(1)

    print(f"Found {len(model_dirs)} model(s): {', '.join(model_dirs)}\n")

    models_results = {}
    for model in model_dirs:
        model_dir = os.path.join(results_dir, model)
        print(f"Computing results for: {model}")
        res = compute_model_results(model_dir)

        if res["overall_total"] == 0 and not res["categories"]:
            print(f"  WARNING: No BFCL V4 results found in {model_dir}")
            print(f"  Expected: BFCL_v4_*_score.json files in {model_dir}/")
            continue

        models_results[model] = res
        print(f"  Overall: {res['overall_accuracy']:.1f}% ({res['overall_correct']}/{res['overall_total']})")
        cats_with_data = len(res["categories"])
        print(f"  Categories evaluated: {cats_with_data}")
        print()

    if not models_results:
        print("No valid results to compare.")
        sys.exit(1)

    # Comparison table
    table_str, csv_str = build_comparison_table(models_results)
    print("\n=== BFCL V4 Comparison Table ===\n")
    print(table_str)
    print()

    # Save CSV and Markdown
    csv_path = os.path.join(results_dir, "bfcl_v4_comparison.csv")
    md_path = os.path.join(results_dir, "bfcl_v4_comparison.md")

    with open(csv_path, "w") as f:
        f.write(csv_str)

    with open(md_path, "w") as f:
        f.write("# BFCL V4 Comparison\n\n")
        f.write("Generated by compare_bfcl.py\n\n")
        f.write("## Results\n\n")
        f.write("```\n")
        f.write(table_str)
        f.write("\n```\n")

    print(f"CSV saved to: {csv_path}")
    print(f"Markdown saved to: {md_path}\n")

    # MLflow logging
    if HAS_MLFLOW:
        print("=== Logging to MLflow ===\n")
        for model, res in models_results.items():
            print(f"Logging {model}...")
            log_to_mlflow(model, res)
        print()
        print(f"MLflow experiment: {EXPERIMENT_NAME}")
        print(f"Tracking URI: {MLFLOW_TRACKING_URI}")

    print("Done.")


if __name__ == "__main__":
    main()