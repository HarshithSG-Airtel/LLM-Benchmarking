#!/usr/bin/env python3
"""
Shared utilities for LLM Benchmarking project.

Provides:
- mlflow_utils: MLflow logging (only used by compare scripts)
- metadata_utils: benchmark_metadata.txt generation
"""

import json
import os
import sys
from datetime import datetime

MLFLOW_TRACKING_URI = os.environ.get(
    "MLFLOW_TRACKING_URI",
    "http://gcp-prd-ds-mlflow.prd.wynk.internal/",
)

EXPERIMENT_NAME = os.environ.get("MLFLOW_EXPERIMENT_NAME", "LLM-Benchmarking")


def log_to_mlflow(model_name, metrics, params=None, benchmark=None,
                  artifact_dir=None, experiment_name=None, run_name=None):
    """Log results to MLflow. Used only by compare scripts."""
    try:
        import mlflow
    except ImportError:
        print("  [WARN] mlflow not available, skipping MLflow logging")
        return

    exp = experiment_name or EXPERIMENT_NAME
    os.environ.setdefault("MLFLOW_TRACKING_URI", MLFLOW_TRACKING_URI)
    os.environ.setdefault("MLFLOW_EXPERIMENT_NAME", exp)
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    mlflow.set_experiment(exp)

    if run_name is None:
        run_name = f"{benchmark}_{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    with mlflow.start_run(run_name=run_name):
        if params:
            mlflow.log_params(params)
        if metrics:
            mlflow.log_metrics(metrics)
        if artifact_dir and os.path.isdir(artifact_dir):
            mlflow.log_artifacts(artifact_dir)

    print(f"  [MLflow] Logged run '{run_name}'")


def create_metadata(output_dir, benchmark_name, params, results=None,
                    console_logs=None, extra=None):
    """Create benchmark_metadata.txt with params, results, and console logs.

    Args:
        output_dir: Directory to write the metadata file into
        benchmark_name: Name of the benchmark (e.g., "RULER", "GPQA")
        params: dict of parameters passed to the benchmark
        results: optional dict of computed metrics
        console_logs: optional list of strings to include (stdout messages)
        extra: optional dict of additional info to include
    """
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "benchmark_metadata.txt")

    lines = []
    lines.append("=" * 70)
    lines.append(f"BENCHMARK METADATA — {benchmark_name}")
    lines.append("=" * 70)
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Output Dir: {os.path.abspath(output_dir)}")
    lines.append("")

    lines.append("-" * 70)
    lines.append("PARAMETERS")
    lines.append("-" * 70)
    for k, v in sorted(params.items()):
        lines.append(f"  {k}: {v}")
    lines.append("")

    if console_logs:
        lines.append("-" * 70)
        lines.append("CONSOLE LOGS")
        lines.append("-" * 70)
        for log_line in console_logs:
            lines.append(f"  {log_line}")
        lines.append("")

    if results:
        lines.append("-" * 70)
        lines.append("RESULTS")
        lines.append("-" * 70)
        if isinstance(results, dict):
            for k, v in sorted(results.items()):
                if isinstance(v, float):
                    lines.append(f"  {k}: {v:.6f} ({v*100:.2f}%)")
                else:
                    lines.append(f"  {k}: {v}")
        else:
            lines.append(f"  {results}")
        lines.append("")

    if extra:
        lines.append("-" * 70)
        lines.append("ADDITIONAL INFO")
        lines.append("-" * 70)
        for k, v in sorted(extra.items()):
            lines.append(f"  {k}: {v}")
        lines.append("")

    lines.append("=" * 70)
    lines.append("END")
    lines.append("=" * 70)

    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")

    return path