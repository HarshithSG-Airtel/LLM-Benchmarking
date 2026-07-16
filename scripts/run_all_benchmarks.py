#!/usr/bin/env python3
"""
Run All LLM Benchmarks - Master Script

Runs all 7 benchmarks sequentially with error handling and comprehensive logging.

Usage:
    python scripts/run_all_benchmarks.py [--model Ornith-1.0-35B] [--output-dir eval_results]

Example:
    python scripts/run_all_benchmarks.py
    python scripts/run_all_benchmarks.py --model Qwen/Qwen3.5-9B
"""

import argparse
import logging
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def setup_logging(output_dir, model_name):
    """Setup logging to file and console."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = Path(output_dir) / "run_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    
    log_file = log_dir / f"run_all_{model_name}_{timestamp}.log"
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # File handler
    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(formatter)
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    
    # Root logger
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger, log_file


def run_benchmark(name, command, logger):
    """
    Run a single benchmark with error handling.
    
    Returns:
        tuple: (success: bool, error_message: str or None)
    """
    logger.info(f"{'='*70}")
    logger.info(f"Starting {name}")
    logger.info(f"{'='*70}")
    logger.info(f"Command: {command}")
    logger.info("")
    
    try:
        # Run the command with streaming output
        import subprocess
        process = subprocess.Popen(
            command,
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1  # Line buffered
        )
        
        # Stream stdout and stderr in real-time
        for line in process.stdout:
            logger.info(line.rstrip())
        
        # Capture stderr
        stderr_output = process.stderr.read()
        if stderr_output:
            logger.warning("STDERR:")
            logger.warning(stderr_output)
        
        process.wait()
        
        if process.returncode == 0:
            logger.info(f"✓ {name} completed successfully")
            return True, None
        else:
            error_msg = f"{name} failed with return code {process.returncode}"
            logger.error(error_msg)
            return False, error_msg
            
    except subprocess.TimeoutExpired:
        error_msg = f"{name} timed out (no timeout set)"
        logger.error(error_msg)
        return False, error_msg
        
    except Exception as e:
        error_msg = f"{name} failed with exception: {str(e)}"
        logger.error(error_msg)
        return False, error_msg


def main():
    parser = argparse.ArgumentParser(description="Run All LLM Benchmarks")
    parser.add_argument(
        "--model",
        type=str,
        default="Ornith-1.0-35B",
        help="Model name (default: Ornith-1.0-35B)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="eval_results",
        help="Base output directory (default: eval_results)"
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        default=True,
        help="Continue with next benchmark if one fails (default: True)"
    )
    parser.add_argument(
        "--skip-benchmarks",
        nargs="+",
        default=[],
        help="Benchmarks to skip (e.g., --skip-benchmarks gpqa ttft)"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    logger, log_file = setup_logging(args.output_dir, args.model)
    
    logger.info("="*70)
    logger.info("LLM Benchmark Suite - Master Run Script")
    logger.info("="*70)
    logger.info(f"Model: {args.model}")
    logger.info(f"Output Directory: {args.output_dir}")
    logger.info(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"Log File: {log_file}")
    logger.info("")
    
    # Define benchmarks (order matters - runs from quickest to longest)
    benchmarks = [
        {
            "name": "MM-TelcoBench",
            "estimated_time": "~30 min",
            "command": f"make run-mm-telco MODEL={args.model} BASE_OUTPUT={args.output_dir}/",
            "enabled": True
        },
        {
            "name": "TTFT/Throughput",
            "estimated_time": "~1 hour",
            "command": f"make run-ttft MODEL={args.model} BASE_OUTPUT={args.output_dir}/",
            "enabled": True
        },
        {
            "name": "MMLU-Pro",
            "estimated_time": "~2 hours",
            "command": f"make run-mmlu MODEL={args.model} BASE_OUTPUT={args.output_dir}/",
            "enabled": True
        },
        {
            "name": "GPQA",
            "estimated_time": "~3 hours",
            "command": f"make run-gpqa MODEL={args.model} BASE_OUTPUT={args.output_dir}/",
            "enabled": True
        },
        {
            "name": "RULER",
            "estimated_time": "~4 hours",
            "command": f"make run-ruler MODEL={args.model} BASE_OUTPUT={args.output_dir}/",
            "enabled": True
        },
        {
            "name": "BFCL V4",
            "estimated_time": "~6 hours",
            "command": f"make run-bfcl MODEL={args.model} BASE_OUTPUT={args.output_dir}/",
            "enabled": True
        },
        {
            "name": "HELMET",
            "estimated_time": "~8-10 hours",
            "command": f"make run-helmet MODEL={args.model} BASE_OUTPUT={args.output_dir}/",
            "enabled": True
        },
    ]
    
    # Skip specified benchmarks
    skip_set = set(b.lower() for b in args.skip_benchmarks)
    for bench in benchmarks:
        if bench["name"].lower() in skip_set:
            bench["enabled"] = False
            logger.info(f"Skipping {bench['name']} (specified in --skip-benchmarks)")
    
    # Run benchmarks
    results = {}
    t_start = datetime.now()
    
    for i, bench in enumerate(benchmarks, 1):
        if not bench["enabled"]:
            continue
        
        bench_start = datetime.now()
        logger.info("")
        logger.info(f"[{i}/{len([b for b in benchmarks if b['enabled']])}] Starting {bench['name']}")
        logger.info(f"  Estimated time: {bench.get('estimated_time', 'unknown')}")
        logger.info(f"  Start time: {bench_start.strftime('%H:%M:%S')}")
        logger.info(f"  Command: {bench['command']}")
        logger.info("")
        
        success, error_msg = run_benchmark(bench["name"], bench["command"], logger)
        results[bench["name"]] = {"success": success, "error": error_msg}
        
        bench_end = datetime.now()
        bench_elapsed = bench_end - bench_start
        logger.info(f"  Completed: {bench_end.strftime('%H:%M:%S')}")
        logger.info(f"  Duration: {bench_elapsed}")
        logger.info("")
        
        if not success and not args.continue_on_error:
            logger.error(f"Stopping due to error in {bench['name']}. Use --continue-on-error to skip failures.")
            break
    
    # Summary
    t_end = datetime.now()
    elapsed = t_end - t_start
    
    logger.info("")
    logger.info("="*70)
    logger.info("BENCHMARK SUITE COMPLETED")
    logger.info("="*70)
    logger.info(f"Total Time: {elapsed}")
    logger.info(f"Start: {t_start.strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"End: {t_end.strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("")
    
    # Results summary
    logger.info("Results Summary:")
    logger.info("-"*70)
    
    for bench in benchmarks:
        if not bench["enabled"]:
            continue
        
        result = results.get(bench["name"], {"success": False, "error": "Not run"})
        status = "✓ SUCCESS" if result["success"] else "✗ FAILED"
        logger.info(f"  {bench['name']:20s}: {status}")
        
        if not result["success"] and result["error"]:
            logger.info(f"    Error: {result['error']}")
    
    logger.info("")
    logger.info(f"Full Log: {log_file}")
    logger.info(f"Output Directory: {args.output_dir}/")
    
    # Check if all succeeded
    all_success = all(r["success"] for r in results.values())
    if all_success:
        logger.info("✓ All benchmarks completed successfully!")
    else:
        failed = [name for name, r in results.items() if not r["success"]]
        logger.warning(f"✗ {len(failed)} benchmark(s) failed: {', '.join(failed)}")
    
    logger.info("="*70)
    
    # Exit with error code if any benchmark failed
    if not all_success:
        sys.exit(1)


if __name__ == "__main__":
    main()