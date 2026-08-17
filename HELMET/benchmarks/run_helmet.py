#!/usr/bin/env python3
"""
HELMET benchmark runner.

Outputs results to eval_results/HELMET/{model}/{task}/

Usage:
    python benchmarks/run_helmet.py --config configs/cite.yaml \\
        --model_name_or_path Ornith-1.0-35B \\
        --base_output_dir eval_results/ \\
        --use_vllm_serving \\
        --endpoint_url http://ds-poc-debian-core-04.prd.adl.internal:4100/v1 \\
        --api_key YOUR_API_KEY
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime

# Add HELMET benchmarks directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# Add HELMET parent directory
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
# Add parent project's benchmarks directory for shared_utils (use absolute path)
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'benchmarks'))

from arguments import parse_arguments
from model_utils import load_LLM
from data import load_data
from eval import run_test
from shared_utils import create_metadata


def evaluate_dataset(args, model, dataset, test_file, demo_file):
    """Wrapper to call run_test with proper arguments."""
    args.datasets = dataset
    args.test_files = test_file
    args.demo_files = demo_file
    return run_test(args, model, dataset, test_file, demo_file)


def main():
    args = parse_arguments()

    # Standard output directory: eval_results/HELMET/{timestamp}/{task}/
    # timestamp is the full bench name (e.g., run_helmet_citation_Ornith-1.0-35B_20260727_081757)
    timestamp = args.timestamp if args.timestamp else datetime.now().strftime("%Y%m%d_%H%M%S")
    task_name = os.path.basename(args.config).replace('.yaml', '')
    
    # Always use absolute path for base_output_dir
    if hasattr(args, 'base_output_dir') and args.base_output_dir:
        output_dir = os.path.join(os.path.abspath(args.base_output_dir), "HELMET", timestamp, task_name)
    else:
        output_dir = os.path.join(os.path.abspath("eval_results"), "HELMET", timestamp, task_name)

    args.output_dir = output_dir
    os.makedirs(output_dir, exist_ok=True)

    t_start = time.time()
    console_logs = []
    console_logs.append(f"Model: {args.model_name_or_path}")
    console_logs.append(f"Task: {task_name}")
    console_logs.append(f"Config: {args.config}")
    console_logs.append(f"Input max length: {args.input_max_length}")
    console_logs.append(f"Generation max length: {args.generation_max_length}")
    console_logs.append(f"Temperature: {args.temperature}")
    console_logs.append(f"Use chat template: {args.use_chat_template}")

    print(f"Running HELMET evaluation: {task_name}")
    print(f"Model: {args.model_name_or_path}")
    print(f"Config: {args.config}")
    print(f"Output: {output_dir}")
    print()

    # Load model
    print("Loading model...")
    model = load_LLM(args)

    # Parse config for datasets, test_files, demo_files
    import yaml
    with open(args.config) as f:
        config = yaml.safe_load(f)

    datasets = config.get('datasets', '').split(',')
    test_files = config.get('test_files', '').split(',')
    demo_files = config.get('demo_files', '').split(',')

    # Evaluate each dataset
    print("Evaluating...")
    all_metrics = {}
    
    # Get HELMET directory for resolving relative paths
    helmet_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    for i, (dataset, test_file, demo_file) in enumerate(zip(datasets, test_files, demo_files)):
        dataset = dataset.strip()
        test_file = test_file.strip()
        demo_file = demo_file.strip()
        
        # Resolve relative paths relative to HELMET directory
        if test_file and not os.path.isabs(test_file):
            test_file = os.path.join(helmet_dir, test_file)
        if demo_file and not os.path.isabs(demo_file) and demo_file != ',':
            demo_file = os.path.join(helmet_dir, demo_file)

        if not dataset or dataset == '':
            continue

        print(f"\nEvaluating dataset: {dataset}")
        console_logs.append(f"\n--- Dataset: {dataset} ---")

        # Set individual dataset args
        args.datasets = dataset
        args.test_files = test_file
        args.demo_files = demo_file

        # Parse max lengths
        max_lengths = ([int(args.input_max_length)] * len(datasets)) if isinstance(args.input_max_length, int) or len(str(args.input_max_length).split(",")) == 1 else [int(l) for l in str(args.input_max_length).split(",")]
        gen_lengths = ([int(args.generation_max_length)] * len(datasets)) if isinstance(args.generation_max_length, int) or len(str(args.generation_max_length).split(",")) == 1 else [int(l) for l in str(args.generation_max_length).split(",")]

        if i < len(max_lengths):
            args.input_max_length = max_lengths[i]
            args.generation_max_length = gen_lengths[i]
            model.max_length = args.input_max_length
            model.generation_max_length = args.generation_max_length

        try:
            output_path = run_test(args, model, dataset, test_file, demo_file)

            # Load metrics from output
            if output_path and os.path.exists(output_path):
                with open(output_path) as f:
                    result = json.load(f)
                all_metrics[dataset] = result.get('averaged_metrics', {})
                print(f"  Metrics: {result.get('averaged_metrics', {})}")
                console_logs.append(f"Metrics: {result.get('averaged_metrics', {})}")
            else:
                print(f"  No results generated for {dataset}")
                all_metrics[dataset] = {}
                console_logs.append(f"No results for {dataset}")

        except Exception as e:
            print(f"  Error evaluating {dataset}: {e}")
            all_metrics[dataset] = {"error": str(e)}
            console_logs.append(f"ERROR: {e}")

    # Results summary
    print(f"\n=== Results Summary ===")
    for dataset_name, metrics in all_metrics.items():
        print(f"\n{dataset_name}:")
        if "error" not in metrics:
            for metric_name, metric_value in metrics.items():
                print(f"  {metric_name}: {metric_value}")
        else:
            print(f"  Error: {metrics['error']}")

    # Create metadata
    params = {
        "model": args.model_name_or_path,
        "task": task_name,
        "config": args.config,
        "use_vllm_serving": str(args.use_vllm_serving),
        "endpoint_url": args.endpoint_url,
        "input_max_length": str(args.input_max_length),
        "generation_max_length": str(args.generation_max_length),
        "temperature": str(args.temperature),
        "top_p": str(args.top_p),
        "use_chat_template": str(args.use_chat_template),
        "timestamp": args.timestamp,
    }

    create_metadata(output_dir, "HELMET", params,
                    results=all_metrics,
                    console_logs=console_logs)

    # Calculate and display total elapsed time
    elapsed_total = time.time() - t_start
    minutes, seconds = divmod(int(elapsed_total), 60)
    print(f"\nTotal time: {minutes}m {seconds}s")
    print(f"\nResults saved to: {output_dir}")
    print(f"Metadata: {os.path.join(output_dir, 'benchmark_metadata.txt')}")


if __name__ == "__main__":
    main()