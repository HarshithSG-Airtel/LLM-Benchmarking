#!/usr/bin/env python3
"""
BFCL V4 Debug Script - Comprehensive failure analysis.

Logs ALL failures with:
- Test ID
- User prompt (input)
- Model output (what the model predicted)
- Ground truth (expected output)
- Evaluation error message

Usage:
    python bfcl_debug.py [results_dir]

Example:
    python bfcl_debug.py eval_results/BFCL_V4/<model_name>/
"""

import json
import os
import sys
from pathlib import Path
from datetime import datetime


def load_test_data(category, data_dir):
    """Load test data (questions) for a category."""
    test_file = data_dir / f"BFCL_v4_{category}.json"
    if test_file.exists():
        data = {}
        with open(test_file) as f:
            for line in f:
                line = line.strip()
                if line:
                    entry = json.loads(line)
                    data[entry["id"]] = entry
        return data
    return {}


def load_ground_truth(category, data_dir):
    """Load ground truth (expected answers) for a category."""
    pa_dir = data_dir / "possible_answer"
    pa_file = pa_dir / f"BFCL_v4_{category}.json"
    if pa_file.exists():
        data = {}
        with open(pa_file) as f:
            for line in f:
                line = line.strip()
                if line:
                    entry = json.loads(line)
                    data[entry["id"]] = entry["ground_truth"]
        return data
    return {}


def load_model_output(category, group_dir, entry_id):
    """Load model output for a specific entry from result files."""
    result_file = group_dir / f"BFCL_v4_{category}_result.json"
    if not result_file.exists():
        return None
    
    with open(result_file) as f:
        for line in f:
            line = line.strip()
            if line:
                entry = json.loads(line)
                if entry["id"] == entry_id:
                    return entry.get("result", [])
    return None


def load_category_result(model, category, results_dir):
    """Load score results for a specific category."""
    score_file = Path(results_dir) / f"BFCL_v4_{category}_score.json"
    
    if score_file.exists():
        with open(score_file) as f:
            result_data = json.load(f)
        return result_data, score_file
    
    score_subdir = Path(results_dir) / "score"
    score_file = score_subdir / f"BFCL_v4_{category}_score.json"
    if score_file.exists():
        with open(score_file) as f:
            result_data = json.load(f)
        return result_data, score_file
    
    return None, None


def analyze_category_failures(model, category, result_data, results_dir, bfcl_dir):
    """Analyze ALL failures with comprehensive details."""
    if result_data is None:
        return {"category": category, "error": "No results found"}
    
    if not isinstance(result_data, dict) or "accuracy" not in result_data:
        return {"category": category, "error": "Invalid result format"}
    
    total = result_data.get("total_count", 0)
    correct = result_data.get("correct_count", 0)
    accuracy = result_data.get("accuracy", 0)
    failures = result_data.get("errors", [])
    
    # Load test data, ground truth, and model outputs
    data_dir = bfcl_dir / "data"
    test_data = load_test_data(category, data_dir)
    ground_truth = load_ground_truth(category, data_dir)
    
    # Determine group directory (non_live, multi_turn, agentic)
    # bfcl_dir is bfcl_eval, so result is at parent
    result_base = bfcl_dir.parent / "result"
    group_dirs = ["non_live", "multi_turn", "agentic"]
    result_file = None
    for group in group_dirs:
        group_dir = result_base / model / group
        if group_dir.exists():
            result_file = group_dir / f"BFCL_v4_{category}_result.json"
            if result_file.exists():
                break
    
    # Build comprehensive failure list
    detailed_failures = []
    for fail in failures:
        entry_id = fail.get("id", "unknown")
        error_msg = fail.get("error", "unknown error")
        
        # Get test data
        test_entry = test_data.get(entry_id, {})
        question = ""
        if isinstance(test_entry.get("question"), list) and len(test_entry["question"]) > 0:
            # Question is a list of [messages] or [message]
            q = test_entry["question"][0]
            if isinstance(q, list) and len(q) > 0:
                # List of messages
                question = q[-1].get("content", "") if isinstance(q[-1], dict) else ""
            elif isinstance(q, dict):
                # Single message
                question = q.get("content", "")
        
        # Get ground truth
        expected = ground_truth.get(entry_id, "N/A")
        
        # Get model output
        model_output = load_model_output(category, result_file.parent if result_file else Path(), entry_id)
        
        detailed_failures.append({
            "id": entry_id,
            "question": question[:500] if question else "N/A",  # Truncate long questions
            "model_output": str(model_output)[:500] if model_output else "N/A",  # Truncate
            "expected": str(expected)[:500] if expected else "N/A",  # Truncate
            "error": error_msg[:500],  # Truncate error message
        })
    
    return {
        "category": category,
        "total": total,
        "correct": correct,
        "accuracy": accuracy,
        "num_failures": len(failures),
        "num_correct": total - len(failures),
        "detailed_failures": detailed_failures,  # ALL failures, not just sample
    }


def save_debug_metadata(debug_results, output_dir):
    """Save comprehensive debug metadata."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Save JSON with all details
    json_file = output_path / "bfcl_debug_results.json"
    with open(json_file, "w") as f:
        json.dump(debug_results, f, indent=2, default=str)
    print(f"Saved JSON: {json_file}")
    
    # Save TXT summary (human-readable)
    txt_file = output_path / "bfcl_debug_summary.txt"
    with open(txt_file, "w") as f:
        f.write("=" * 70 + "\n")
        f.write("BFCL V4 Debug Summary\n")
        f.write("=" * 70 + "\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        overall_correct = sum(r.get("correct", 0) for r in debug_results if "correct" in r)
        overall_total = sum(r.get("total", 0) for r in debug_results if "total" in r)
        overall_accuracy = (overall_correct / overall_total * 100) if overall_total > 0 else 0
        
        f.write(f"Overall: {overall_accuracy:.2f}% ({overall_correct}/{overall_total})\n\n")
        
        for result in debug_results:
            if "error" in result:
                f.write(f"Category: {result['category']}\n")
                f.write(f"  Error: {result['error']}\n\n")
                continue
            
            f.write("=" * 70 + "\n")
            f.write(f"Category: {result['category']}\n")
            f.write(f"Total: {result['total']}, Correct: {result.get('correct', 0)}, "
                   f"Accuracy: {result['accuracy']:.2f}%\n")
            f.write(f"Failures: {result['num_failures']}, Successes: {result.get('num_correct', 0)}\n")
            f.write("=" * 70 + "\n\n")
            
            if result.get("detailed_failures"):
                f.write(f"ALL {len(result['detailed_failures'])} FAILURES:\n\n")
                for i, fail in enumerate(result["detailed_failures"]):
                    f.write(f"[{i+1}] Entry ID: {fail['id']}\n")
                    f.write(f"    Question: {fail['question'][:200]}...\n" if len(fail['question']) > 200 
                           else f"    Question: {fail['question']}\n")
                    f.write(f"    Model Output: {fail['model_output'][:200]}...\n" if len(fail['model_output']) > 200
                           else f"    Model Output: {fail['model_output']}\n")
                    f.write(f"    Expected: {fail['expected'][:200]}...\n" if len(fail['expected']) > 200
                           else f"    Expected: {fail['expected']}\n")
                    f.write(f"    Error: {fail['error'][:200]}\n")
                    f.write("\n")
            f.write("\n")
    
    print(f"Saved TXT: {txt_file}")
    
    # Save per-category JSON files for easy programmatic access
    for result in debug_results:
        if "category" in result and "detailed_failures" in result:
            cat_file = output_path / f"debug_{result['category']}.json"
            with open(cat_file, "w") as f:
                json.dump(result, f, indent=2, default=str)
            print(f"Saved: {cat_file}")


def main():
    if len(sys.argv) < 2:
        print("Usage: python bfcl_debug.py [results_dir]")
        print("Example: python bfcl_debug.py eval_results/BFCL_V4/<model_name>/")
        sys.exit(1)
    
    results_dir = sys.argv[1]
    
    # Save debug info in a 'debug' subfolder within the model's results directory
    output_dir = os.path.join(results_dir, "debug")
    
    if not os.path.isdir(results_dir):
        print(f"Results directory not found: {results_dir}")
        print(f"Looking for results in: gorilla/berkeley-function-call-leaderboard/result/")
        default_results = "gorilla/berkeley-function-call-leaderboard/result"
        if os.path.isdir(default_results):
            results_dir = default_results
            output_dir = os.path.join(results_dir, "debug")
        else:
            sys.exit(1)
    
    # BFCL directory (for test data)
    bfcl_dir = Path("/home/B0336827/GitWork/LLM-Benchmarking/gorilla/berkeley-function-call-leaderboard/bfcl_eval")
    if not bfcl_dir.exists():
        # Try to find it relative to results_dir
        bfcl_dir = Path(results_dir).parent.parent.parent / "gorilla" / "berkeley-function-call-leaderboard" / "bfcl_eval"
    
    print(f"BFCL data directory: {bfcl_dir}")
    if not bfcl_dir.exists():
        print(f"Warning: BFCL data directory not found! Test data will not be available.")
    print()
    
    # Get model name from directory
    model = os.path.basename(results_dir.rstrip("/"))
    # Normalize model name: try original case, lowercase, and mixed case
    model_names_to_try = [model, model.lower(), "Ornith-1.0-35B", "ornith-1.0-35b"]
    actual_model = model
    for m in model_names_to_try:
        test_dir = bfcl_dir.parent / "result" / m
        if test_dir.exists():
            actual_model = m
            break
    print(f"Analyzing results for model: {actual_model}")
    print(f"Results directory: {results_dir}")
    print(f"Output directory: {output_dir}")
    print()
    
    # Categories to debug
    categories = [
        "simple_python", "parallel", "multiple",
        "multi_turn_base", "multi_turn_miss_func", "multi_turn_miss_param", "multi_turn_long_context",
    ]
    
    debug_results = []
    
    for cat in categories:
        print(f"Analyzing {cat}...")
        result_data, _ = load_category_result(actual_model, cat, results_dir)
        debug_info = analyze_category_failures(actual_model, cat, result_data, results_dir, bfcl_dir)
        debug_results.append(debug_info)
        
        if "accuracy" in debug_info:
            print(f"  Total: {debug_info['total']}, Correct: {debug_info['correct']}, "
                  f"Accuracy: {debug_info['accuracy']:.2f}%")
            print(f"  Failures: {debug_info['num_failures']} (all logged)")
        elif "error" in debug_info:
            print(f"  Error: {debug_info['error']}")
        print()
    
    # Save debug metadata
    save_debug_metadata(debug_results, output_dir)
    
    print("\nDone! All failures logged with full details.")


if __name__ == "__main__":
    main()