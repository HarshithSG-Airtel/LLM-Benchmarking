#!/usr/bin/env python3
"""
Run All LLM Benchmarks - Master Script (Sub-Benchmark Level Orchestration)

Runs all 38 sub-benchmarks sequentially with:
- Stuck detection (kill if no output for N seconds)
- Real-time logging to master log file + console
- Sync-safe output capture (no threads, no race conditions)
- Resume support for failed/stuck sub-benchmarks

Usage:
    python scripts/run_all_benchmarks.py [--model Ornith-1.0-35B] [--output-dir eval_results]
    python scripts/run_all_benchmarks.py --resume  # re-run only failed/stuck

Example:
    python scripts/run_all_benchmarks.py
    python scripts/run_all_benchmarks.py --model Qwen/Qwen3.5-9B --skip bfclv4
"""

import argparse
import logging
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


def redact_secrets(text):
    """Replace API keys and sensitive values with ***REDACTED***."""
    if not text:
        return text
    # Match sk-* patterns (OpenAI-style keys)
    text = re.sub(r'sk-[a-zA-Z0-9]+', '***REDACTED***', text)
    # Match api_key=... in model_args
    text = re.sub(r'api_key=[a-zA-Z0-9]+', 'api_key=***REDACTED***', text)
    # Match API_KEY=sk-* or VLLM_API_KEY=sk-*
    text = re.sub(r'(API_KEY|APIKEY|SECRET)=[^\s]+', r'\1=***REDACTED***', text, flags=re.IGNORECASE)
    return text

# Add scripts directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from progress_logger import ProgressLogger


def setup_logging(output_dir, model_name):
    """
    Setup logging: dual output to file + console.
    File is the master log; console is for real-time terminal output.
    Returns: logger, log_file, timestamp
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = Path(output_dir) / "run_logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    safe_model = re.sub(r'[\\/ :]', '_', model_name)
    log_file = log_dir / f"{timestamp}_run_all_benchmarks_{safe_model}.log"

    # Formatter
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # File handler (master log)
    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(formatter)

    # Console handler (real-time terminal)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)

    # Root logger
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger, log_file, timestamp


def format_progress_info(name, elapsed_time, it_per_sec, total_items=None, current_item=None):
    """Format progress information for logging."""
    # Calculate percentage and ETA
    if total_items and current_item and it_per_sec > 0:
        percentage = (current_item / total_items) * 100
        eta_seconds = (total_items - current_item) / it_per_sec
        
        # Format elapsed time
        if elapsed_time < 3600:
            elapsed_str = f"{int(elapsed_time // 60)}m {int(elapsed_time % 60)}s"
        else:
            elapsed_str = f"{int(elapsed_time // 3600)}h {int((elapsed_time % 3600) // 60)}m"
        
        # Format ETA
        if eta_seconds < 3600:
            eta_str = f"{int(eta_seconds // 60)}m {int(eta_seconds % 60)}s"
        else:
            eta_str = f"{int(eta_seconds // 3600)}h {int((eta_seconds % 3600) // 60)}m"
        
        # Format speed
        if it_per_sec >= 1:
            speed_str = f"{it_per_sec:.2f}it/s"
        else:
            speed_str = f"{1/it_per_sec:.2f}s/it"
        
        return f"[{name}] {percentage:.0f}% | {current_item}/{total_items} | Elapsed: {elapsed_str} | ETA: {eta_str} | Speed: {speed_str}"
    else:
        # Fallback if no totals available
        if elapsed_time < 3600:
            elapsed_str = f"{int(elapsed_time // 60)}m {int(elapsed_time % 60)}s"
        else:
            elapsed_str = f"{int(elapsed_time // 3600)}h {int((elapsed_time % 3600) // 60)}m"
        
        if it_per_sec >= 1:
            speed_str = f"{it_per_sec:.2f}it/s"
        else:
            speed_str = f"{1/it_per_sec:.2f}s/it"
        
        return f"[{name}] Elapsed: {elapsed_str} | Speed: {speed_str}"

def run_sub_benchmark(sub, logger, python_mode=False):
    """
    Run a single sub-benchmark with non-blocking I/O and stuck detection.

    Args:
        sub: dict with keys: name, make_command, stuck_idle_timeout, progress_interval
        logger: logging.Logger instance
        python_mode: True if called from run_all_benchmarks (no Makefile tee)

    Returns:
        dict: result from ProgressLogger
    """
    import os
    
    name = sub["name"]
    command = sub["make_command"]
    stuck_idle_timeout = sub.get("stuck_idle_timeout", 1800)
    progress_interval = sub.get("progress_interval", 300)

    # Create progress logger
    progress = ProgressLogger(
        name=name,
        progress_interval=progress_interval,
    )
    progress.start()

    logger.info("")
    logger.info("=" * 70)
    logger.info(f"Starting: {name}")
    logger.info(f"Command: {redact_secrets(command)}")
    logger.info(f"Stuck idle timeout: {stuck_idle_timeout}s ({stuck_idle_timeout // 60} min)")
    logger.info("")

    # Start process with merged stdout/stderr
    proc = subprocess.Popen(
        command,
        shell=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    
    # Make output non-blocking
    os.set_blocking(proc.stdout.fileno(), False)
    
    start_time = time.time()
    last_output_time = time.time()
    last_progress_log = time.time()
    it_count = 0
    it_per_sec = 0.0
    last_progress_report = None

    try:
        # Main control loop: read available output and check for stuck
        while proc.poll() is None:
            try:
                line = proc.stdout.readline()
                if line:
                    # Remove ALL \r and \n characters to prevent line corruption
                    line = line.replace('\r', '').replace('\n', '')
                    logger.info(redact_secrets(line.strip()))
                    last_output_time = time.time()
                    it_count += 1
                    
                    # Parse PROGRESS lines from inner scripts for enriched logging
                    stripped = line.strip()
                    if stripped.startswith("PROGRESS "):
                        try:
                            parts = stripped.split()
                            current, total = int(parts[1]), int(parts[2])
                            accuracy, refusals = float(parts[3]), int(parts[4])
                            last_progress_report = {
                                "current": current,
                                "total": total,
                                "accuracy": accuracy,
                                "refusals": refusals,
                            }
                        except (IndexError, ValueError):
                            pass
                    
                    # Update speed calculation
                    current_time = time.time()
                    elapsed = current_time - start_time
                    if elapsed > 0:
                        it_per_sec = it_count / elapsed
                    
                    # Heartbeat: update progress to reset stuck timer
                    if time.time() - last_output_time >= 60:
                        progress.update()
                    
                    # Log formatted progress at progress_interval boundaries
                    if time.time() - last_progress_log >= progress_interval:
                        progress_info = format_progress_info(
                            name=name,
                            elapsed_time=elapsed,
                            it_per_sec=it_per_sec,
                        )
                        logger.info(progress_info)
                        if last_progress_report:
                            r = last_progress_report
                            logger.info(f"[{name}] Accuracy: {r['accuracy']:.4f} | Refusals: {r['refusals']}/{r['total']}")
                        last_progress_log = time.time()
                else:
                    time.sleep(0.1)
            except BlockingIOError:
                time.sleep(0.1)

            # Stuck detection: kill if no output for stuck_idle_timeout seconds
            if time.time() - last_output_time > stuck_idle_timeout:
                logger.error(f"✗ {name} STUCK — killed after {stuck_idle_timeout}s of inactivity")
                proc.kill()
                break

        # Flush any remaining output
        try:
            remaining = proc.stdout.read()
            if remaining and remaining.strip():
                for rline in remaining.strip().split('\n'):
                    if rline:
                        rline = rline.replace('\r', '').replace('\n', '')
                        logger.info(redact_secrets(rline))
                        it_count += 1
        except Exception:
            pass  # Pipe may be closed if process was killed

        proc.wait()

        if proc.returncode == 0:
            progress.stop(success=True)
            logger.info(f"✓ {name} completed successfully")
        else:
            progress.stop(success=False, error_message=f"Return code {proc.returncode}")
            logger.error(f"✗ {name} failed with return code {proc.returncode}")

    except Exception as e:
        progress.stop(success=False, error_message=str(e))
        logger.error(f"✗ {name} failed with exception: {e}")

    return progress.result()


def get_ttft_benchmarks(model, output_dir, timestamp, log_file_name_prefix):
    """Get TTFT/Throughput sub-benchmarks."""
    return [{
        "name": "TTFT/Throughput",
        "make_command": f"make run-ttft MODEL_ID={model} BASE_OUTPUT={output_dir}/ LOG_FILE_NAME={log_file_name_prefix} TIMESTAMP={timestamp} PYTHON_MODE=1",
        "progress_interval": 1200,
        "group": "TTFT",
        "enabled": True,
    }]

def get_ruler_benchmarks(model, output_dir, timestamp, log_file_name_prefix):
    """Get RULER sub-benchmarks."""
    return [{
        "name": "RULER",
        "make_command": f"make run-ruler MODEL_ID={model} BASE_OUTPUT={output_dir}/ LOG_FILE_NAME={log_file_name_prefix} TIMESTAMP={timestamp} PYTHON_MODE=1",
        "progress_interval": 300,
        "group": "RULER",
        "enabled": True,
    }]

def get_mmtelco_benchmarks(model, output_dir, timestamp, log_file_name_prefix):
    """Get MM-TelcoBench sub-benchmarks."""
    return [
        {
            "name": "MM-TelcoBench 5g_faults_mcq",
            "make_command": f"make run-mmtelco-5g-faults-mcq MODEL_ID={model} BASE_OUTPUT={output_dir}/ LOG_FILE_NAME={log_file_name_prefix} TIMESTAMP={timestamp} PYTHON_MODE=1",
            "progress_interval": 600,
            "group": "MM-TelcoBench",
            "enabled": True,
        },
        {
            "name": "MM-TelcoBench mcq",
            "make_command": f"make run-mmtelco-mcq MODEL_ID={model} BASE_OUTPUT={output_dir}/ LOG_FILE_NAME={log_file_name_prefix} TIMESTAMP={timestamp} PYTHON_MODE=1",
            "progress_interval": 600,
            "group": "MM-TelcoBench",
            "enabled": True,
        },
        {
            "name": "MM-TelcoBench long_qa",
            "make_command": f"make run-mmtelco-long-qa MODEL_ID={model} BASE_OUTPUT={output_dir}/ LOG_FILE_NAME={log_file_name_prefix} TIMESTAMP={timestamp} PYTHON_MODE=1",
            "progress_interval": 600,
            "group": "MM-TelcoBench",
            "enabled": True,
        },
        {
            "name": "MM-TelcoBench long_qa_v2",
            "make_command": f"make run-mmtelco-long-qa-v2 MODEL_ID={model} BASE_OUTPUT={output_dir}/ LOG_FILE_NAME={log_file_name_prefix} TIMESTAMP={timestamp} PYTHON_MODE=1",
            "progress_interval": 600,
            "group": "MM-TelcoBench",
            "enabled": True,
        },
        {
            "name": "MM-TelcoBench blog_qa",
            "make_command": f"make run-mmtelco-blog-qa MODEL_ID={model} BASE_OUTPUT={output_dir}/ LOG_FILE_NAME={log_file_name_prefix} TIMESTAMP={timestamp} PYTHON_MODE=1",
            "progress_interval": 600,
            "group": "MM-TelcoBench",
            "enabled": True,
        },
        {
            "name": "MM-TelcoBench ner_type",
            "make_command": f"make run-mmtelco-ner-type MODEL_ID={model} BASE_OUTPUT={output_dir}/ LOG_FILE_NAME={log_file_name_prefix} TIMESTAMP={timestamp} PYTHON_MODE=1",
            "progress_interval": 600,
            "group": "MM-TelcoBench",
            "enabled": True,
        },
        {
            "name": "MM-TelcoBench pcap_filter",
            "make_command": f"make run-mmtelco-pcap-filter MODEL_ID={model} BASE_OUTPUT={output_dir}/ LOG_FILE_NAME={log_file_name_prefix} TIMESTAMP={timestamp} PYTHON_MODE=1",
            "progress_interval": 600,
            "group": "MM-TelcoBench",
            "enabled": True,
        },
        {
            "name": "MM-TelcoBench image_mcq",
            "make_command": f"make run-mmtelco-image-mcq MODEL_ID={model} BASE_OUTPUT={output_dir}/ LOG_FILE_NAME={log_file_name_prefix} TIMESTAMP={timestamp} PYTHON_MODE=1",
            "progress_interval": 600,
            "group": "MM-TelcoBench",
            "enabled": True,
        },
        {
            "name": "MM-TelcoBench image_qa",
            "make_command": f"make run-mmtelco-image-qa MODEL_ID={model} BASE_OUTPUT={output_dir}/ LOG_FILE_NAME={log_file_name_prefix} TIMESTAMP={timestamp} PYTHON_MODE=1",
            "progress_interval": 600,
            "group": "MM-TelcoBench",
            "enabled": True,
        },
        {
            "name": "MM-TelcoBench image_caption",
            "make_command": f"make run-mmtelco-image-caption MODEL_ID={model} BASE_OUTPUT={output_dir}/ LOG_FILE_NAME={log_file_name_prefix} TIMESTAMP={timestamp} PYTHON_MODE=1",
            "progress_interval": 600,
            "group": "MM-TelcoBench",
            "enabled": True,
        },
    ]

def get_helmet_benchmarks(model, output_dir, timestamp, log_file_name_prefix):
    """Get HELMET sub-benchmarks."""
    return [
        {
            "name": "HELMET citation",
            "make_command": f"make run-helmet-citation MODEL_ID={model} BASE_OUTPUT={output_dir}/ LOG_FILE_NAME={log_file_name_prefix} TIMESTAMP={timestamp} PYTHON_MODE=1",
            "progress_interval": 600,
            "group": "HELMET",
            "enabled": True,
        },
        {
            "name": "HELMET longqa",
            "make_command": f"make run-helmet-longqa MODEL_ID={model} BASE_OUTPUT={output_dir}/ LOG_FILE_NAME={log_file_name_prefix} TIMESTAMP={timestamp} PYTHON_MODE=1",
            "progress_interval": 600,
            "group": "HELMET",
            "enabled": True,
        },
        {
            "name": "HELMET summ",
            "make_command": f"make run-helmet-summ MODEL_ID={model} BASE_OUTPUT={output_dir}/ LOG_FILE_NAME={log_file_name_prefix} TIMESTAMP={timestamp} PYTHON_MODE=1",
            "progress_interval": 600,
            "group": "HELMET",
            "enabled": True,
        },
        {
            "name": "HELMET icl",
            "make_command": f"make run-helmet-icl MODEL_ID={model} BASE_OUTPUT={output_dir}/ LOG_FILE_NAME={log_file_name_prefix} TIMESTAMP={timestamp} PYTHON_MODE=1",
            "progress_interval": 600,
            "group": "HELMET",
            "enabled": True,
        },
        {
            "name": "HELMET rag",
            "make_command": f"make run-helmet-rag MODEL_ID={model} BASE_OUTPUT={output_dir}/ LOG_FILE_NAME={log_file_name_prefix} TIMESTAMP={timestamp} PYTHON_MODE=1",
            "progress_interval": 600,
            "group": "HELMET",
            "enabled": True,
        },
        {
            "name": "HELMET rerank",
            "make_command": f"make run-helmet-rerank MODEL_ID={model} BASE_OUTPUT={output_dir}/ LOG_FILE_NAME={log_file_name_prefix} TIMESTAMP={timestamp} PYTHON_MODE=1",
            "progress_interval": 600,
            "group": "HELMET",
            "enabled": True,
        },
        {
            "name": "HELMET recall",
            "make_command": f"make run-helmet-recall MODEL_ID={model} BASE_OUTPUT={output_dir}/ LOG_FILE_NAME={log_file_name_prefix} TIMESTAMP={timestamp} PYTHON_MODE=1",
            "progress_interval": 600,
            "group": "HELMET",
            "enabled": True,
        },
        {
            "name": "HELMET niah",
            "make_command": f"make run-helmet-niah MODEL_ID={model} BASE_OUTPUT={output_dir}/ LOG_FILE_NAME={log_file_name_prefix} TIMESTAMP={timestamp} PYTHON_MODE=1",
            "progress_interval": 600,
            "group": "HELMET",
            "enabled": True,
        },
        {
            "name": "HELMET ruler",
            "make_command": f"make run-helmet-ruler MODEL_ID={model} BASE_OUTPUT={output_dir}/ LOG_FILE_NAME={log_file_name_prefix} TIMESTAMP={timestamp} PYTHON_MODE=1",
            "progress_interval": 600,
            "group": "HELMET",
            "enabled": True,
        },
    ]

def get_bfcl_benchmarks(model, output_dir, timestamp, log_file_name_prefix):
    """Get BFCL_V4 sub-benchmarks (grouped by category)."""
    return [
        {
            "name": "BFCL_V4 non_live",
            "make_command": f"make run-bfclv4-non-live MODEL_ID={model} BASE_OUTPUT={output_dir}/ LOG_FILE_NAME={log_file_name_prefix} TIMESTAMP={timestamp} PYTHON_MODE=1",
            "progress_interval": 600,
            "group": "BFCL_V4",
            "enabled": True,
        },
        {
            "name": "BFCL_V4 live",
            "make_command": f"make run-bfclv4-live MODEL_ID={model} BASE_OUTPUT={output_dir}/ LOG_FILE_NAME={log_file_name_prefix} TIMESTAMP={timestamp} PYTHON_MODE=1",
            "progress_interval": 600,
            "group": "BFCL_V4",
            "enabled": True,
        },
        {
            "name": "BFCL_V4 multi_turn",
            "make_command": f"make run-bfclv4-multi-turn MODEL_ID={model} BASE_OUTPUT={output_dir}/ LOG_FILE_NAME={log_file_name_prefix} TIMESTAMP={timestamp} PYTHON_MODE=1",
            "progress_interval": 600,
            "group": "BFCL_V4",
            "enabled": True,
        },
        {
            "name": "BFCL_V4 agentic",
            "make_command": f"make run-bfclv4-agentic MODEL_ID={model} BASE_OUTPUT={output_dir}/ LOG_FILE_NAME={log_file_name_prefix} TIMESTAMP={timestamp} PYTHON_MODE=1",
            "progress_interval": 600,
            "group": "BFCL_V4",
            "enabled": True,
        },
    ]

def get_gpqa_benchmarks(model, output_dir, timestamp, log_file_name_prefix):
    """Get GPQA sub-benchmarks."""
    return [
        {
            "name": "GPQA zero-shot",
            "make_command": f"make run-gpqa-zero-shot MODEL_ID={model} BASE_OUTPUT={output_dir}/ LOG_FILE_NAME={log_file_name_prefix} TIMESTAMP={timestamp} PYTHON_MODE=1",
            "progress_interval": 300,
            "group": "GPQA",
            "enabled": True,
        },
        {
            "name": "GPQA 5-shot",
            "make_command": f"make run-gpqa-5-shot MODEL_ID={model} BASE_OUTPUT={output_dir}/ LOG_FILE_NAME={log_file_name_prefix} TIMESTAMP={timestamp} PYTHON_MODE=1",
            "progress_interval": 300,
            "group": "GPQA",
            "enabled": True,
        },
        {
            "name": "GPQA self-consistency",
            "make_command": f"make run-gpqa-self-consistency MODEL_ID={model} BASE_OUTPUT={output_dir}/ LOG_FILE_NAME={log_file_name_prefix} TIMESTAMP={timestamp} PYTHON_MODE=1",
            "progress_interval": 600,
            "group": "GPQA",
            "enabled": True,
        },
        {
            "name": "GPQA zero-shot chain-of-thought",
            "make_command": f"make run-gpqa-zero-shot-chain-of-thought MODEL_ID={model} BASE_OUTPUT={output_dir}/ LOG_FILE_NAME={log_file_name_prefix} TIMESTAMP={timestamp} PYTHON_MODE=1",
            "progress_interval": 300,
            "group": "GPQA",
            "enabled": True,
        },
        {
            "name": "GPQA chain-of-thought",
            "make_command": f"make run-gpqa-chain-of-thought MODEL_ID={model} BASE_OUTPUT={output_dir}/ LOG_FILE_NAME={log_file_name_prefix} TIMESTAMP={timestamp} PYTHON_MODE=1",
            "progress_interval": 300,
            "group": "GPQA",
            "enabled": True,
        },
    ]

def get_mmlupro_benchmarks(model, output_dir, timestamp, log_file_name_prefix):
    """Get MMLU-Pro sub-benchmarks."""
    return [{
        "name": "MMLU-Pro",
        "make_command": f"make run-mmlupro MODEL_ID={model} BASE_OUTPUT={output_dir}/ LOG_FILE_NAME={log_file_name_prefix} TIMESTAMP={timestamp} PYTHON_MODE=1",
        "progress_interval": 1200,
        "group": "MMLU-Pro",
        "enabled": True,
    }]

def main():
    parser = argparse.ArgumentParser(description="Run All LLM Benchmarks")
    parser.add_argument(
        "--model",
        type=str,
        default="Ornith-1.0-35B",
        help="Model name (default: Ornith-1.0-35B)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="eval_results",
        help="Base output directory (default: eval_results)",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        default=True,
        help="Continue with next sub-benchmark if one fails (default: True)",
    )
    parser.add_argument(
        "--skip",
        nargs="+",
        default=[],
        help="Sub-benchmarks to skip (e.g., --skip bfclv4-simple-python gpqa-5-shot)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help="Re-run only failed/stuck sub-benchmarks from previous run",
    )
    parser.add_argument(
        "--progress-interval",
        type=int,
        default=300,
        help="Progress logging interval in seconds (default: 300)",
    )

    args = parser.parse_args()

    # Setup logging
    logger, log_file, timestamp = setup_logging(args.output_dir, args.model)

    logger.info("=" * 70)
    logger.info("LLM Benchmark Suite - Master Run Script (Sub-Benchmark Level)")
    logger.info("=" * 70)
    logger.info(f"Model: {args.model}")
    logger.info(f"Output Directory: {args.output_dir}")
    logger.info(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"Master Log: {log_file}")
    logger.info("")

    # Extract log file name from master log for consistent naming across sub-benchmarks
    # Master log: {TIMESTAMP}_run_all_benchmarks_{MODEL}.log
    # Sub-benchmarks should use the same LOG_FILE_NAME so BENCH_NAME matches
    master_log_name = log_file.stem  # e.g., "20260726_175217_run_all_benchmarks_Ornith-1.0-35B"
    safe_model = re.sub(r'[\\/ :]', '_', args.model)
    if 'run_all_benchmarks_' in master_log_name:
        log_file_name_prefix = 'run_all_benchmarks'
    else:
        log_file_name_prefix = master_log_name.split('_')[0]

    # Define all sub-benchmarks (38 total) - Groupwise functions for easy reordering
    sub_benchmarks = []
    # sub_benchmarks.extend(get_bfcl_benchmarks(args.model, args.output_dir, timestamp, log_file_name_prefix))
    sub_benchmarks.extend(get_ttft_benchmarks(args.model, args.output_dir, timestamp, log_file_name_prefix))
    # sub_benchmarks.extend(get_ruler_benchmarks(args.model, args.output_dir, timestamp, log_file_name_prefix))
    sub_benchmarks.extend(get_helmet_benchmarks(args.model, args.output_dir, timestamp, log_file_name_prefix))
    sub_benchmarks.extend(get_mmlupro_benchmarks(args.model, args.output_dir, timestamp, log_file_name_prefix))
    sub_benchmarks.extend(get_gpqa_benchmarks(args.model, args.output_dir, timestamp, log_file_name_prefix))
    sub_benchmarks.extend(get_mmtelco_benchmarks(args.model, args.output_dir, timestamp, log_file_name_prefix))
    

    # Apply skip filter
    skip_set = set(s.lower() for s in args.skip)
    for sub in sub_benchmarks:
        if sub["name"].lower() in skip_set:
            sub["enabled"] = False
            logger.info(f"Skipping: {sub['name']} (specified in --skip)")

    # Resume mode: only run failed/stuck sub-benchmarks
    if args.resume:
        logger.info("")
        logger.info("Resume mode: re-running only failed/stuck sub-benchmarks")
        logger.info("")
        for sub in sub_benchmarks:
            sub["enabled"] = False

    # Run sub-benchmarks
    results = {}
    t_start = datetime.now()

    enabled_count = sum(1 for s in sub_benchmarks if s["enabled"])
    current_group = None

    for i, sub in enumerate(sub_benchmarks, 1):
        if not sub["enabled"]:
            continue

        # Print group header when switching groups
        if sub["group"] != current_group:
            current_group = sub["group"]
            logger.info("")
            logger.info(f"{'='*70}")
            logger.info(f"Group: {current_group} ({enabled_count} sub-tasks)")
            logger.info(f"{'='*70}")

        sub_start = datetime.now()
        logger.info("")
        logger.info(f"[{i}/{enabled_count}] {sub['name']}")
        logger.info(f"  Group: {sub['group']}")
        logger.info(f"  Start: {sub_start.strftime('%H:%M:%S')}")

        result = run_sub_benchmark(sub, logger, python_mode=True)
        results[sub["name"]] = result

        sub_end = datetime.now()
        logger.info(f"  End: {sub_end.strftime('%H:%M:%S')}")
        logger.info(f"  Duration: {result['duration']}s")
        logger.info(f"  Status: {result['status']}")
        if result["error"]:
            logger.info(f"  Error: {result['error']}")

        # If not continuing on error and this failed, stop
        if not result["status"] in ("completed",) and not args.continue_on_error:
            logger.error(f"Stopping due to failure in {sub['name']}. Use --continue-on-error to skip.")
            break

    # Summary
    t_end = datetime.now()
    elapsed = t_end - t_start

    logger.info("")
    logger.info("=" * 70)
    logger.info("BENCHMARK SUITE COMPLETED")
    logger.info("=" * 70)
    logger.info(f"Total Time: {elapsed}")
    logger.info(f"Start: {t_start.strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"End: {t_end.strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("")

    # Results summary
    logger.info("Results Summary:")
    logger.info("-" * 70)

    group_results = {}
    for sub in sub_benchmarks:
        if not sub["enabled"]:
            continue
        result = results.get(sub["name"], {"status": "not_run"})
        status = "✓" if result["status"] == "completed" else "✗"
        logger.info(f"  {status} {sub['name']:45s} {result['duration']:>8.1f}s  [{result['status']}]")

    logger.info("")
    logger.info(f"Master Log: {log_file}")
    logger.info(f"Output Directory: {args.output_dir}/")

    # Check if all succeeded
    all_completed = all(
        r["status"] == "completed" for r in results.values()
    )
    if all_completed:
        logger.info("✓ All sub-benchmarks completed successfully!")
    else:
        failed = [
            name for name, r in results.items() if r["status"] != "completed"
        ]
        logger.warning(f"✗ {len(failed)} sub-benchmark(s) failed/stuck: {', '.join(failed)}")

    logger.info("=" * 70)

    # Exit with error code if any sub-benchmark failed
    if not all_completed:
        sys.exit(1)


if __name__ == "__main__":
    main()