#!/usr/bin/env python3
"""
Custom BFCL V4 Evaluator - Simplified approach inspired by GPQA/MMLU-Pro.

Instead of BFCL's complex AST parsing + dynamic execution pipeline, this
evaluator uses regex-based function call extraction and flexible matching.

Pattern (same as GPQA/MMLU-Pro):
  1. Load test data (JSON ground truth)
  2. Load model results (JSON from bfcl generate)
  3. Extract answers (function calls or text) with regex
  4. Compare to ground truth
  5. Compute accuracy, save results
"""

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Path configuration
# ---------------------------------------------------------------------------

PACKAGE_ROOT = Path(__file__).parent / "bfcl_eval"
DATA_DIR = PACKAGE_ROOT / "data"
POSSIBLE_ANSWER_DIR = PACKAGE_ROOT / "data" / "possible_answer"
MEMORY_PREREQ_DIR = PACKAGE_ROOT / "data" / "memory_prereq_conversation"
RESULT_DIR = Path(__file__).parent / "result"
SCORE_DIR = Path(__file__).parent / "score"
PROJECT_ROOT = Path(__file__).parent.parent.parent


# ---------------------------------------------------------------------------
# Category mappings
# ---------------------------------------------------------------------------

# Maps BFCL test-category name -> (data_file, possible_answer_file, category_group)
CATEGORY_CONFIG = {
    "simple_python": (
        "BFCL_v4_simple_python.json",
        "BFCL_v4_simple_python.json",
        "non_live",
    ),
    "simple_java": (
        "BFCL_v4_simple_java.json",
        "BFCL_v4_simple_java.json",
        "non_live",
    ),
    "simple_javascript": (
        "BFCL_v4_simple_javascript.json",
        "BFCL_v4_simple_javascript.json",
        "non_live",
    ),
    "parallel": (
        "BFCL_v4_parallel.json",
        "BFCL_v4_parallel.json",
        "non_live",
    ),
    "multiple": (
        "BFCL_v4_multiple.json",
        "BFCL_v4_multiple.json",
        "non_live",
    ),
    "parallel_multiple": (
        "BFCL_v4_parallel_multiple.json",
        "BFCL_v4_parallel_multiple.json",
        "non_live",
    ),
    "irrelevance": (
        "BFCL_v4_irrelevance.json",
        None,
        "non_live",
    ),
    "live_simple": (
        "BFCL_v4_live_simple.json",
        "BFCL_v4_live_simple.json",
        "live",
    ),
    "live_parallel": (
        "BFCL_v4_live_parallel.json",
        "BFCL_v4_live_parallel.json",
        "live",
    ),
    "live_multiple": (
        "BFCL_v4_live_multiple.json",
        "BFCL_v4_live_multiple.json",
        "live",
    ),
    "live_parallel_multiple": (
        "BFCL_v4_live_parallel_multiple.json",
        "BFCL_v4_live_parallel_multiple.json",
        "live",
    ),
    "live_relevance": (
        "BFCL_v4_live_relevance.json",
        None,
        "live",
    ),
    "live_irrelevance": (
        "BFCL_v4_live_irrelevance.json",
        None,
        "live",
    ),
    "multi_turn_base": (
        "BFCL_v4_multi_turn_base.json",
        "BFCL_v4_multi_turn_base.json",
        "multi_turn",
    ),
    "multi_turn_miss_func": (
        "BFCL_v4_multi_turn_miss_func.json",
        "BFCL_v4_multi_turn_miss_func.json",
        "multi_turn",
    ),
    "multi_turn_miss_param": (
        "BFCL_v4_multi_turn_miss_param.json",
        "BFCL_v4_multi_turn_miss_param.json",
        "multi_turn",
    ),
    "multi_turn_long_context": (
        "BFCL_v4_multi_turn_long_context.json",
        "BFCL_v4_multi_turn_long_context.json",
        "multi_turn",
    ),
    "web_search_base": (
        "BFCL_v4_web_search.json",
        "BFCL_v4_web_search.json",
        "agentic",
    ),
    "web_search_no_snippet": (
        "BFCL_v4_web_search.json",
        "BFCL_v4_web_search.json",
        "agentic",
    ),
    "memory_kv": (
        "BFCL_v4_memory.json",
        "BFCL_v4_memory.json",
        "agentic",
    ),
    "memory_vector": (
        "BFCL_v4_memory.json",
        "BFCL_v4_memory.json",
        "agentic",
    ),
    "memory_rec_sum": (
        "BFCL_v4_memory.json",
        "BFCL_v4_memory.json",
        "agentic",
    ),
}

# Which data files contain which category's data
WEB_SEARCH_DATA = "BFCL_v4_web_search.json"
MEMORY_DATA = "BFCL_v4_memory.json"

# Sub-indices for agentic categories (web_search entries are split by num_hops)
# For web_search: entries with num_hops=1 -> web_search_base, num_hops>1 -> web_search_no_snippet
# For memory: entries are split by scenario prefix

# Web search sub-category mapping based on num_hops
WEB_SEARCH_BASE_HOPS = 1  # Single-hop -> base; multi-hop -> no_snippet

# Memory sub-category mapping based on scenario prefix
MEMORY_SCENARIO_MAP = {
    "student": "memory_kv",
    "finance": "memory_kv",
    "customer": "memory_kv",
    "healthcare": "memory_vector",
    "notetaker": "memory_rec_sum",
}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_jsonl(filepath: str) -> list[dict]:
    """Load a JSONL file (one JSON object per line)."""
    entries = []
    with open(filepath, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries


def load_test_data(data_file: str) -> dict[str, dict]:
    """Load test data by ID. Returns {id: entry}."""
    filepath = DATA_DIR / data_file
    entries = load_jsonl(str(filepath))
    return {e["id"]: e for e in entries}


def load_possible_answer(pa_file: str) -> dict[str, dict]:
    """Load possible answers by ID. Returns {id: entry}."""
    if pa_file is None:
        return {}
    filepath = POSSIBLE_ANSWER_DIR / pa_file
    entries = load_jsonl(str(filepath))
    return {e["id"]: e for e in entries}


def load_result_file(model: str, category: str) -> dict[str, dict]:
    """Load model results. Returns {id: entry}.
    
    Checks multiple locations, prioritizing eval_results/ over result/ to ensure
    we get the most complete results available.
    """
    # Calculate the project root (parent of gorilla/berkeley-function-call-leaderboard/)
    project_root = Path(__file__).parent.parent.parent
    
    # First check eval_results directory (standardized location with complete results)
    eval_results_base = project_root / "eval_results" / "BFCL_V4"
    
    if eval_results_base.exists():
        # Find model directory (may have timestamp suffix)
        # Prefer the LATEST run dir that actually contains this model's nested
        # result dir (iterdir order is not sorted; stale partial runs exist)
        model_dir = None
        candidates = [item for item in eval_results_base.iterdir()
                      if item.is_dir() and (item / model).is_dir()]
        if candidates:
            model_dir = max(candidates, key=lambda p: p.stat().st_mtime)
        else:
            for item in eval_results_base.iterdir():
                if item.is_dir() and model in item.name:
                    model_dir = item
                    break
        
        if model_dir:
            # Check if there's a nested model directory
            # Structure: eval_results/BFCL_V4/{model}_{timestamp}/{model}/non_live/BFCL_v4_{category}_result.json
            nested_model_dir = model_dir / model
            if nested_model_dir.exists():
                model_dir = nested_model_dir
            
            # Check subdirectories for result files
            subdirs = ["non_live", "live", "multi_turn", "agentic"]
            for subdir in subdirs:
                result_file = model_dir / subdir / f"BFCL_v4_{category}_result.json"
                if result_file.exists():
                    entries = load_jsonl(str(result_file))
                    if len(entries) > 0:
                        return {e["id"]: e for e in entries}
                
                # Also try without BFCL_v4_ prefix
                result_file = model_dir / subdir / f"{category}_result.json"
                if result_file.exists():
                    entries = load_jsonl(str(result_file))
                    if len(entries) > 0:
                        return {e["id"]: e for e in entries}
            
            # Memory categories are nested under agentic/memory/{backend}/
            if category.startswith("memory"):
                if category == "memory_kv":
                    memory_sub = "memory/kv"
                elif category == "memory_vector":
                    memory_sub = "memory/vector"
                elif category == "memory_rec_sum":
                    memory_sub = "memory/rec_sum"
                else:
                    memory_sub = category
                for suffix in [f"BFCL_v4_{category}_result.json", f"BFCL_v4_{category}_prereq_result.json"]:
                    result_file = model_dir / "agentic" / memory_sub / suffix
                    if result_file.exists():
                        entries = load_jsonl(str(result_file))
                        if len(entries) > 0:
                            return {e["id"]: e for e in entries}
    
    # Fall back to original result/ directory
    result_paths = [
        RESULT_DIR / model / "BFCL_v4" / f"{category}_result.json",
        RESULT_DIR / model / f"BFCL_v4_{category}_result.json",
        RESULT_DIR / model / "non_live" / f"BFCL_v4_{category}_result.json",
        RESULT_DIR / model / "live" / f"BFCL_v4_{category}_result.json",
        RESULT_DIR / model / "multi_turn" / f"BFCL_v4_{category}_result.json",
        RESULT_DIR / model / "agentic" / f"BFCL_v4_{category}_result.json",
    ]
    
    # Memory categories are nested under agentic/memory/{backend}/
    if category.startswith("memory"):
        if category == "memory_kv":
            memory_sub = "memory/kv"
        elif category == "memory_vector":
            memory_sub = "memory/vector"
        elif category == "memory_rec_sum":
            memory_sub = "memory/rec_sum"
        else:
            memory_sub = category
        result_paths.append(RESULT_DIR / model / "agentic" / memory_sub / f"BFCL_v4_{category}_result.json")
        result_paths.append(RESULT_DIR / model / "agentic" / memory_sub / f"BFCL_v4_{category}_prereq_result.json")
    
    for result_file in result_paths:
        if result_file.exists():
            entries = load_jsonl(str(result_file))
            if len(entries) > 0:
                return {e["id"]: e for e in entries}
    
    return {}


# ---------------------------------------------------------------------------
# Function call parser (regex-based, robust for OSS models)
# ---------------------------------------------------------------------------

# Pattern to match function calls in various formats
# Matches: func_name(param1=val1, param2=val2)
# Also handles nested brackets in values
_FUNC_CALL_PATTERN = re.compile(
    r'([a-zA-Z_][a-zA-Z0-9_.]*)'  # function name
    r'\s*\('                       # opening paren
    r'((?:[^()]*'                  # content that is NOT parens
    r'(?:\([^()]*\))?'             # or balanced parens
    r')*)'                         # end of non-paren content
    r'\)',                         # closing paren
    re.DOTALL,
)

# Pattern to match JSON-style function calls: {"func_name": "{...}"}
# Handles escaped quotes within the arguments string
_JSON_FUNC_PATTERN = re.compile(
    r'\{["\']([a-zA-Z_][a-zA-Z0-9_.]*)["\']\s*:\s*"((?:[^"\\]|\\.)*)"\}'
)

# Pattern to detect any function call syntax in text (for irrelevance check)
_ANY_FUNC_CALL_PATTERN = re.compile(
    r'[a-zA-Z_][a-zA-Z0-9_.]*\s*\([^)]*\)'
)

# Pattern to extract the last text answer (for agentic/web_search)
_LAST_ANSWER_PATTERN = re.compile(
    r'(?:^|\n)\s*(?:Final answer[:\s]*|Answer[:\s]*|The answer is[:\s]*)?(.+)',
    re.DOTALL,
)


def standardize_string(s: str) -> str:
    """Remove punctuation/spaces and lowercase for comparison."""
    return re.sub(r"[ \,\.\/\-\_\*\^]", "", s).lower().replace("'", '"')


def extract_func_calls_from_structured(data) -> list[dict]:
    """
    Extract function calls from structured data (list of dicts from FC model).

    Handles the FC model path where result is already:
    [{"func_name": "json_args_str"}, ...]
    or nested: [[{"func_name": "json_args_str"}], ...]

    Returns list of dicts: [{"func_name": "name", "params": {"key": value}}]
    """
    if data is None:
        return []

    results = []

    # Handle flat list of dicts
    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict):
                for fname, fparams in item.items():
                    if isinstance(fparams, str):
                        try:
                            fparams = json.loads(fparams)
                        except (json.JSONDecodeError, TypeError):
                            pass
                    results.append({"func_name": fname, "params": fparams})
            elif isinstance(item, list):
                # Nested step (multi-turn format: [turn][step][call])
                results.extend(extract_func_calls_from_structured(item))
            elif isinstance(item, str):
                # String item might be a text response, try to extract func calls
                text_calls = extract_func_calls_from_text(item)
                results.extend(text_calls)

    return results


def extract_func_calls_from_text(text: str) -> list[dict]:
    """
    Extract function calls from model output text.

    Returns list of dicts: [{"func_name": "name", "params": {"key": value}}]

    Handles multiple output formats:
    - Python AST: [func(param=val, ...)]
    - JSON: [{"func": "json_args"}]
    - Plain text with function calls
    """
    if text is None:
        return []

    text = text.strip().strip("`\n ")
    if not text or text.lower() == "none" or text.lower() == "[]":
        return []

    results = []

    # Try JSON-style first: [{"func": "json_args_str"}]
    # This handles the FC model path where arguments are JSON strings
    json_matches = _JSON_FUNC_PATTERN.findall(text)
    if json_matches:
        for func_name, args_str in json_matches:
            try:
                params = json.loads(args_str)
                results.append({"func_name": func_name, "params": params})
            except (json.JSONDecodeError, TypeError):
                # Can't parse as JSON, treat as text
                results.append({"func_name": func_name, "params": {"raw": args_str}})
        if results:
            return results

    # Try Python-style function calls: func_name(param=val, ...)
    matches = _FUNC_CALL_PATTERN.findall(text)
    for func_name, params_str in matches:
        params = _parse_params(params_str)
        results.append({"func_name": func_name, "params": params})

    if results:
        return results

    # Try to find a JSON array of function calls
    try:
        bracket_match = re.search(r'\[', text)
        if bracket_match:
            json_content = text[bracket_match.start():]
            parsed = json.loads(json_content)
            if isinstance(parsed, list):
                for item in parsed:
                    if isinstance(item, dict):
                        for fname, fparams in item.items():
                            if isinstance(fparams, str):
                                try:
                                    fparams = json.loads(fparams)
                                except (json.JSONDecodeError, TypeError):
                                    pass
                            results.append({"func_name": fname, "params": fparams})
                return results
    except (json.JSONDecodeError, TypeError):
        pass

    return results


def _parse_params(params_str: str) -> dict:
    """
    Parse parameter string like 'base=10, height=5, unit="units"' into dict.
    Handles string, int, float, bool, list, and nested values.
    """
    params = {}
    if not params_str.strip():
        return params

    # Split by commas, but respect quotes and brackets
    parts = _split_params(params_str)

    for part in parts:
        part = part.strip()
        if not part:
            continue

        if "=" in part:
            key, _, value = part.partition("=")
            key = key.strip().strip('"').strip("'")
            value = value.strip()

            # Parse the value
            parsed_value = _parse_value(value)
            params[key] = parsed_value
        else:
            # Positional argument or bare value
            parsed_value = _parse_value(part)
            params[f"_arg_{len(params)}"] = parsed_value

    return params


def _split_params(params_str: str) -> list[str]:
    """Split parameter string by commas, respecting quotes and brackets."""
    parts = []
    current = []
    depth = 0
    in_string = False
    string_char = None
    escape = False

    for ch in params_str:
        if escape:
            current.append(ch)
            escape = False
            continue

        if ch == "\\":
            current.append(ch)
            escape = True
            continue

        if in_string:
            current.append(ch)
            if ch == string_char:
                in_string = False
            continue

        if ch in ('"', "'"):
            in_string = True
            string_char = ch
            current.append(ch)
            continue

        if ch in ('(', '[', '{'):
            depth += 1
            current.append(ch)
            continue

        if ch in (')', ']', '}'):
            depth -= 1
            current.append(ch)
            continue

        if ch == "," and depth == 0:
            parts.append("".join(current))
            current = []
            continue

        current.append(ch)

    if current:
        parts.append("".join(current))

    return parts


def _parse_value(value: str) -> Any:
    """Parse a parameter value string into the appropriate Python type."""
    value = value.strip()

    if not value:
        return ""

    # Boolean
    if value.lower() == "true":
        return True
    if value.lower() == "false":
        return False

    # String (quoted)
    if (value.startswith('"') and value.endswith('"')) or \
       (value.startswith("'") and value.endswith("'")):
        return value[1:-1]

    # Number
    try:
        if "." in value:
            return float(value)
        return int(value)
    except (ValueError, TypeError):
        pass

    # List
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1].strip()
        if not inner:
            return []
        items = _split_params(inner)
        return [_parse_value(item.strip()) for item in items]

    # Dict
    if value.startswith("{") and value.endswith("}"):
        inner = value[1:-1].strip()
        if not inner:
            return {}
        result = {}
        for item in _split_params(inner):
            if "=" in item:
                k, _, v = item.partition("=")
                result[k.strip()] = _parse_value(v.strip())
        return result

    # Try JSON
    try:
        return json.loads(value)
    except (json.JSONDecodeError, TypeError):
        pass

    return value


def has_any_func_call(text: str) -> bool:
    """Check if text contains any function call syntax."""
    if text is None:
        return False
    return bool(_ANY_FUNC_CALL_PATTERN.search(text))


# ---------------------------------------------------------------------------
# Simple function checker (for simple_python, simple_java, simple_javascript, live_simple, etc.)
# ---------------------------------------------------------------------------

def _simple_match_value(model_val: Any, possible_answers: list) -> bool:
    """Check if model value matches any of the possible answers."""
    # Handle both list and scalar possible_answers (multi-turn uses scalars)
    if not isinstance(possible_answers, (list, tuple)):
        possible_answers = [possible_answers]

    # Model output a list/dict that equals the whole expected value
    # (ground truth stores expected list values directly, not as candidates)
    if isinstance(model_val, (list, dict)):
        if str(model_val).strip() == str(possible_answers).strip():
            return True

    for pa in possible_answers:
        # Skip None values
        if pa is None:
            continue
        # Direct comparison (including empty string)
        if str(model_val).strip() == str(pa).strip():
            return True
        # Numeric comparison
        try:
            if abs(float(model_val) - float(pa)) < 1e-6:
                return True
        except (ValueError, TypeError):
            pass
        # Standardized string comparison
        if standardize_string(str(model_val)) == standardize_string(str(pa)):
            return True
    return False


def _check_required_params(model_params: dict, required: list, func_name: str) -> tuple[bool, str]:
    """Check that all required parameters are present."""
    for param in required:
        if param not in model_params:
            return False, f"Missing required parameter: '{param}' in function '{func_name}'."
    return True, ""


def _check_param_values(model_params: dict, expected_params: dict) -> tuple[bool, str]:
    """Check that parameter values match expected values."""
    for param, possible_answers in expected_params.items():
        if param not in model_params:
            # Check if parameter is optional (possible_answer contains "")
            if isinstance(possible_answers, list) and "" not in possible_answers:
                return False, f"Missing parameter: '{param}' in function call."
            continue
        if not _simple_match_value(model_params[param], possible_answers):
            return False, f"Invalid value for parameter '{param}': got {model_params[param]!r}, expected one of {possible_answers}."
    return True, ""


def evaluate_simple_entry(
    test_entry: dict,
    possible_answer_entry: dict,
    model_result: Any,
) -> tuple[bool, list[str]]:
    """
    Evaluate a single simple/parallel/multiple entry.

    Returns (is_correct, list_of_errors).
    """
    errors = []

    # Get model output and extract function calls
    # For FC model path: result is already structured [{"func": "json_args"}]
    # For prompting model path: result is a text string
    if isinstance(model_result, list):
        # Try structured extraction first (FC model path)
        model_func_calls = extract_func_calls_from_structured(model_result)
        # If structured extraction found nothing, try text extraction
        if not model_func_calls:
            model_func_calls = extract_func_calls_from_text(json.dumps(model_result))
        model_output = model_result
    elif isinstance(model_result, str):
        model_func_calls = extract_func_calls_from_text(model_result)
        model_output = model_result
    else:
        model_func_calls = []
        model_output = str(model_result)

    # Get ground truth
    gt = possible_answer_entry.get("ground_truth", [])
    if not gt:
        return False, ["No ground truth found."]

    # Determine category type from the test entry
    # Simple: ground_truth is [{"func": {"param": [values]}}]
    # Parallel: ground_truth is [{"func1": {...}}, {"func2": {...}}] (multiple dicts)
    # Multiple: ground_truth is [{"func": {"param1": [...], "param2": [...]}}] (one dict with multiple params)

    is_parallel = len(gt) > 1 and all(isinstance(g, dict) and len(g) == 1 for g in gt)
    is_multiple = len(gt) == 1 and len(list(gt[0].keys())) > 1

    if is_parallel:
        # Greedy multiset matching: each expected call must match a distinct
        # model call with the same name and matching params (order doesn't matter)
        pool = list(model_func_calls)
        for expected in gt:
            expected_func = list(expected.keys())[0]
            expected_params = expected[expected_func]
            hit = None
            for idx, mc in enumerate(pool):
                mc_name = mc["func_name"].replace(".", "_")  # Normalize dots
                if mc_name.lower() != expected_func.lower().replace(".", "_"):
                    continue
                match, _ = _check_param_values(mc["params"], expected_params)
                if match:
                    hit = idx
                    break
            if hit is None:
                errors.append(f"Expected function call '{expected_func}' not found or parameters don't match.")
            else:
                pool.pop(hit)

    elif is_multiple:
        # Single function call with multiple parameters
        expected = gt[0]
        expected_func = list(expected.keys())[0]
        expected_params = expected[expected_func]

        hit = None
        for idx, mc in enumerate(model_func_calls):
            mc_name = mc["func_name"].replace(".", "_")
            if mc_name.lower() != expected_func.lower().replace(".", "_"):
                continue
            match, _ = _check_param_values(mc["params"], expected_params)
            if match:
                hit = idx
                break
        if hit is None:
            errors.append(f"Expected function call '{expected_func}' not found.")

    else:
        # Simple: single function call
        expected = gt[0]
        expected_func = list(expected.keys())[0]
        expected_params = expected[expected_func]

        # Look up the schema for the expected function (tests may offer several
        # candidate functions; function[0] is not necessarily the right one)
        func_desc = None
        for fdesc in (test_entry.get("function") or [{}]):
            name = fdesc.get("name", "")
            if name.replace(".", "_").lower() == expected_func.replace(".", "_").lower():
                func_desc = fdesc
                break
        if func_desc is None:
            func_desc = (test_entry.get("function") or [{}])[0]
        required = func_desc.get("parameters", {}).get("required", [])

        hit = None
        last_err = ""
        for mc in model_func_calls:
            mc_name = mc["func_name"].replace(".", "_")
            if mc_name.lower() != expected_func.lower().replace(".", "_"):
                continue
            match, err = _check_required_params(mc["params"], required, expected_func)
            if not match:
                last_err = err
                continue

            match, err = _check_param_values(mc["params"], expected_params)
            if match:
                hit = mc
                break
            last_err = err

        if hit is None:
            errors.append(last_err or f"Expected function call '{expected_func}' not found in model output.")

    if errors:
        return False, errors
    return True, []


# ---------------------------------------------------------------------------
# Irrelevance checker
# ---------------------------------------------------------------------------

def evaluate_irrelevance_entry(
    test_entry: dict,
    model_result: Any,
) -> tuple[bool, list[str]]:
    """
    Evaluate an irrelevance entry.

    Model should NOT call any function.
    Returns (is_correct, list_of_errors).
    """
    if isinstance(model_result, list):
        # Structured FC result: detect calls directly before text regex fallback
        if extract_func_calls_from_structured(model_result):
            return False, ["Model should NOT make any function call, but it did."]
        output_text = json.dumps(model_result)
    elif isinstance(model_result, str):
        output_text = model_result
    else:
        output_text = str(model_result)

    if has_any_func_call(output_text):
        return False, ["Model should NOT make any function call, but it did."]

    return True, []


# ---------------------------------------------------------------------------
# Relevance checker
# ---------------------------------------------------------------------------

def evaluate_relevance_entry(
    test_entry: dict,
    model_result: Any,
) -> tuple[bool, list[str]]:
    """
    Evaluate a relevance entry.

    Model SHOULD call the correct function.
    Returns (is_correct, list_of_errors).
    """
    if isinstance(model_result, list):
        # Structured FC result: detect calls directly before text regex fallback
        if extract_func_calls_from_structured(model_result):
            return True, []
        output_text = json.dumps(model_result)
    elif isinstance(model_result, str):
        output_text = model_result
    else:
        output_text = str(model_result)

    if not has_any_func_call(output_text):
        return False, ["Model should make a function call, but didn't."]

    return True, []


# ---------------------------------------------------------------------------
# Multi-turn checker
# ---------------------------------------------------------------------------

def _normalize_func_name(func_name: str) -> str:
    """Normalize function name by extracting the last part after dot."""
    return func_name.split('.')[-1] if '.' in func_name else func_name


def evaluate_multi_turn_entry(
    test_entry: dict,
    possible_answer_entry: dict,
    model_result: Any,
) -> tuple[bool, list[str]]:
    """
    Evaluate a multi-turn entry.

    Compares the sequence of function calls per turn against ground truth.
    No dynamic execution - just checks that the right functions were called
    in the right order with the right parameters.

    Ground truth format: [["func1(args)", "func2(args)"], ["func3(args)"], ...]
    (list of turns, each turn is a list of function call strings)

    Model result format (from bfcl generate):
    - FC model: [[{"func": "json_args"}, ...], [{"func": "json_args"}, ...], ...]
    - Prompting model: [[str_response], [str_response], ...]
    """
    errors = []
    gt_sequence = possible_answer_entry.get("ground_truth", [])

    # Get model result
    if isinstance(model_result, list):
        model_turns = model_result
    else:
        model_turns = []

    # If model_result is empty, model produced no output
    if not model_turns:
        if gt_sequence:
            return False, ["Model produced no function calls across all turns."]
        return True, []

    # Check each turn
    for turn_idx, gt_turn in enumerate(gt_sequence):
        if turn_idx >= len(model_turns):
            errors.append(f"Missing turn {turn_idx + 1}: model didn't produce output for this turn.")
            continue

        model_turn = model_turns[turn_idx]

        # Handle empty ground truth turn (model should NOT call any function)
        if not gt_turn:
            model_func_calls = extract_func_calls_from_structured(model_turn)
            if not model_func_calls:
                model_func_calls = extract_func_calls_from_text(str(model_turn))
            if model_func_calls:
                errors.append(
                    f"Turn {turn_idx + 1}: Model should NOT make any function call, "
                    f"but made: {[fc['func_name'] for fc in model_func_calls]}"
                )
            continue

        # Extract model's function calls for this turn
        if isinstance(model_turn, list):
            model_turn_calls = extract_func_calls_from_structured(model_turn)
            if not model_turn_calls:
                model_turn_calls = extract_func_calls_from_text(json.dumps(model_turn))
        elif isinstance(model_turn, str):
            model_turn_calls = extract_func_calls_from_text(model_turn)
        else:
            model_turn_calls = extract_func_calls_from_text(str(model_turn))

        # Compare function call sequences (order matters): expected calls must
        # appear as an in-order subsequence of the model's calls for this turn
        # (extra model calls are allowed)
        ptr = 0
        for gt_call_str in gt_turn:
            # Parse GT call string: "func_name(param=val, ...)"
            gt_calls = extract_func_calls_from_text(gt_call_str)
            if not gt_calls:
                # Try direct parse with the regex
                match = _FUNC_CALL_PATTERN.search(gt_call_str)
                if match:
                    fname = match.group(1)
                    params = _parse_params(match.group(2))
                    gt_calls = [{"func_name": fname, "params": params}]

            if not gt_calls:
                errors.append(f"Turn {turn_idx + 1}: Cannot parse ground truth call: {gt_call_str}")
                continue

            gt_func = gt_calls[0]
            gt_func_name = _normalize_func_name(gt_func["func_name"])
            gt_params = gt_func["params"]

            # Advance through the model's calls looking for a matching call
            found = False
            while ptr < len(model_turn_calls):
                mc = model_turn_calls[ptr]
                ptr += 1
                mc_name = _normalize_func_name(mc["func_name"])
                if mc_name.lower() != gt_func_name.lower():
                    continue
                # Check parameters
                match, _ = _check_param_values(mc["params"], gt_params)
                if match:
                    found = True
                    break

            if not found:
                errors.append(
                    f"Turn {turn_idx + 1}: Expected function call '{gt_func_name}' "
                    f"with params {gt_params}, not found in model output."
                )

    if errors:
        return False, errors
    return True, []


# ---------------------------------------------------------------------------
# Agentic checker (web_search, memory)
# ---------------------------------------------------------------------------

def _extract_last_answer(model_result: Any) -> str:
    """Extract the final non-function-call answer from model result."""
    if isinstance(model_result, str):
        return model_result
    if isinstance(model_result, list):
        # Flatten nested lists and find last text response
        all_items = []
        for turn in model_result:
            if isinstance(turn, list):
                for item in turn:
                    if isinstance(item, dict):
                        if "content" in item:
                            all_items.append(str(item["content"]))
                    elif isinstance(item, str):
                        all_items.append(item)
            elif isinstance(turn, str):
                all_items.append(turn)
            elif isinstance(turn, dict):
                if "content" in turn:
                    all_items.append(str(turn["content"]))
                elif "function" in turn:
                    # Function call, skip for answer extraction
                    pass
        if all_items:
            return "\n".join(all_items)
    return str(model_result)


def evaluate_agentic_entry(
    test_entry: dict,
    possible_answer_entry: dict,
    model_result: Any,
) -> tuple[bool, list[str]]:
    """
    Evaluate an agentic entry (web_search or memory).

    Extracts the final answer from model output and checks if it matches
    any of the ground truth possible answers using string matching.
    """
    # Get possible answers
    possible_answers = possible_answer_entry.get("ground_truth", [])
    if not possible_answers:
        return False, ["No possible answers in ground truth."]

    # Extract final answer from model output
    final_answer = _extract_last_answer(model_result)

    if not final_answer or final_answer.strip().lower() in ("none", "[]", ""):
        return False, ["Model did not produce a text answer."]

    # Check if any ground truth answer appears in the model's response
    final_answer_lower = final_answer.lower()

    for pa in possible_answers:
        pa_str = str(pa).strip()
        if not pa_str:
            continue

        # Standardized string comparison
        pa_std = standardize_string(pa_str)
        answer_std = standardize_string(final_answer)

        if pa_std in answer_std:
            return True, []

        # Word boundary search
        if re.search(rf"\b{re.escape(pa_str.lower())}\b", final_answer_lower):
            return True, []

        # Direct substring match
        if pa_str.lower() in final_answer_lower:
            return True, []

    return False, [
        f"Answer '{final_answer[:100]}...' does not match any expected answer: {possible_answers}"
    ]


# ---------------------------------------------------------------------------
# Web search sub-categorization
# ---------------------------------------------------------------------------

def get_web_search_subcategory(entry_id: str, data_entry: dict) -> str:
    """Determine if a web_search entry is base or no_snippet based on num_hops."""
    num_hops = data_entry.get("num_hops", 1)
    if num_hops <= WEB_SEARCH_BASE_HOPS:
        return "web_search_base"
    return "web_search_no_snippet"


def get_memory_subcategory(entry_id: str) -> str:
    """Determine memory sub-category from entry ID prefix."""
    # Entry IDs look like: memory_0-customer-0, memory_0-finance-3, etc.
    # Extract the scenario name from the ID
    match = re.search(r"memory\d+-([a-zA-Z]+)-\d+", entry_id)
    if match:
        scenario = match.group(1)
        return MEMORY_SCENARIO_MAP.get(scenario, "memory_kv")
    return "memory_kv"


# ---------------------------------------------------------------------------
# Category grouping for leaderboard
# ---------------------------------------------------------------------------

CATEGORY_GROUPS = {
    "simple_python": ["simple_python"],
    "simple_java": ["simple_java"],
    "simple_javascript": ["simple_javascript"],
    "parallel": ["parallel"],
    "multiple": ["multiple"],
    "parallel_multiple": ["parallel_multiple"],
    "irrelevance": ["irrelevance"],
    "live_simple": ["live_simple"],
    "live_parallel": ["live_parallel"],
    "live_multiple": ["live_multiple"],
    "live_parallel_multiple": ["live_parallel_multiple"],
    "live_relevance": ["live_relevance"],
    "live_irrelevance": ["live_irrelevance"],
    "multi_turn_base": ["multi_turn_base"],
    "multi_turn_miss_func": ["multi_turn_miss_func"],
    "multi_turn_miss_param": ["multi_turn_miss_param"],
    "multi_turn_long_context": ["multi_turn_long_context"],
    "web_search": ["web_search_base", "web_search_no_snippet"],
    "memory": ["memory_kv", "memory_vector", "memory_rec_sum"],
}

# Agentic sub-category grouping (from web_search and memory)
AGENTIC_GROUPS = {
    "web_search_base": ["web_search_base"],
    "web_search_no_snippet": ["web_search_no_snippet"],
    "memory_kv": ["memory_kv"],
    "memory_vector": ["memory_vector"],
    "memory_rec_sum": ["memory_rec_sum"],
}


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

def evaluate_category(
    category: str,
    model: str,
    verbose: bool = False,
) -> dict:
    """
    Evaluate a single BFCL V4 category.

    Returns dict with:
        - accuracy: float (0-100)
        - correct_count: int
        - total_count: int
        - errors: list of dicts with id, error details
    """
    config = CATEGORY_CONFIG.get(category)
    if config is None:
        print(f"Unknown category: {category}", file=sys.stderr)
        return {"accuracy": 0, "correct_count": 0, "total_count": 0, "errors": []}

    data_file, pa_file, group = config

    # Load data
    test_data = load_test_data(data_file)
    possible_answers = load_possible_answer(pa_file)
    results = load_result_file(model, category)

    # For web_search and memory, we need to filter entries by sub-category
    # since all entries are in the same data file
    if category == "web_search_base":
        # Only entries with num_hops=1 (single-hop)
        filtered_ids = list(test_data.keys())
        filtered_ids = [
            eid for eid in filtered_ids
            if possible_answers.get(eid, {}).get("num_hops", 1) <= WEB_SEARCH_BASE_HOPS
        ]
    elif category == "web_search_no_snippet":
        # Only entries with num_hops>1 (multi-hop)
        filtered_ids = list(test_data.keys())
        filtered_ids = [
            eid for eid in filtered_ids
            if possible_answers.get(eid, {}).get("num_hops", 1) > WEB_SEARCH_BASE_HOPS
        ]
    elif category == "memory_kv":
        filtered_ids = [
            eid for eid in test_data.keys()
            if get_memory_subcategory(eid) == "memory_kv"
        ]
    elif category == "memory_vector":
        filtered_ids = [
            eid for eid in test_data.keys()
            if get_memory_subcategory(eid) == "memory_vector"
        ]
    elif category == "memory_rec_sum":
        filtered_ids = [
            eid for eid in test_data.keys()
            if get_memory_subcategory(eid) == "memory_rec_sum"
        ]
    else:
        filtered_ids = list(test_data.keys())

    # Also filter results to matching IDs
    filtered_results = {
        eid: results[eid]
        for eid in filtered_ids
        if eid in results
    }

    # Only evaluate entries that have model results
    eval_ids = sorted(filtered_results.keys())
    total = len(eval_ids)
    correct = 0
    errors_list = []

    for entry_id in eval_ids:
        test_entry = test_data[entry_id]
        full_result = filtered_results[entry_id]
        model_result = full_result.get("result", full_result)
        pa_entry = possible_answers.get(entry_id, {}) if pa_file else {}

        is_correct = False
        error_msg = ""

        if isinstance(model_result, str) and "traceback" in str(model_result).lower():
            error_msg = f"Inference error: {str(model_result)[:200]}"
        else:
            try:
                # Dispatch to appropriate checker based on category
                if category in ("irrelevance", "live_irrelevance"):
                    is_correct, errs = evaluate_irrelevance_entry(test_entry, model_result)
                    error_msg = "; ".join(errs) if errs else ""

                elif category in ("live_relevance",):
                    is_correct, errs = evaluate_relevance_entry(test_entry, model_result)
                    error_msg = "; ".join(errs) if errs else ""

                elif category.startswith("multi_turn"):
                    is_correct, errs = evaluate_multi_turn_entry(
                        test_entry, pa_entry, model_result
                    )
                    error_msg = "; ".join(errs) if errs else ""

                elif category.startswith("web_search") or category.startswith("memory"):
                    is_correct, errs = evaluate_agentic_entry(
                        test_entry, pa_entry, model_result
                    )
                    error_msg = "; ".join(errs) if errs else ""

                else:
                    # Simple, parallel, multiple, live_simple, etc.
                    is_correct, errs = evaluate_simple_entry(
                        test_entry, pa_entry, model_result
                    )
                    error_msg = "; ".join(errs) if errs else ""

                if is_correct:
                    correct += 1
                else:
                    errors_list.append({"id": entry_id, "error": error_msg})

                if verbose and total <= 20:
                    status = "OK" if is_correct else "FAIL"
                    print(f"  [{status}] {entry_id}: {error_msg[:80] if error_msg else ''}")

            except Exception as e:
                error_msg = f"Evaluation error: {str(e)}"
                errors_list.append({"id": entry_id, "error": error_msg})
                if verbose:
                    print(f"  [ERR] {entry_id}: {error_msg}")

    accuracy = (correct / total * 100) if total > 0 else 0.0

    return {
        "accuracy": round(accuracy, 2),
        "correct_count": correct,
        "total_count": total,
        "errors": errors_list,
    }


def evaluate_all_categories(model: str, categories: list[str], verbose: bool = False) -> dict:
    """Evaluate all specified categories and return aggregated results."""
    results = {}

    for cat in categories:
        if verbose:
            print(f"Evaluating {cat}...")
        cat_result = evaluate_category(cat, model, verbose=verbose)
        results[cat] = cat_result

    return results


def generate_leaderboard(results: dict) -> dict:
    """
    Generate leaderboard aggregating results by group.
    Follows BFCL V4 leaderboard structure.
    """
    leaderboard = {}

    for group_name, member_cats in CATEGORY_GROUPS.items():
        member_results = {cat: results.get(cat, {}) for cat in member_cats}
        total_correct = sum(r.get("correct_count", 0) for r in member_results.values())
        total_tests = sum(r.get("total_count", 0) for r in member_results.values())
        accuracy = (total_correct / total_tests * 100) if total_tests > 0 else 0.0

        leaderboard[group_name] = {
            "accuracy": round(accuracy, 2),
            "correct_count": total_correct,
            "total_count": total_tests,
            "members": {
                cat: {
                    "accuracy": r.get("accuracy", 0),
                    "correct_count": r.get("correct_count", 0),
                    "total_count": r.get("total_count", 0),
                }
                for cat, r in member_results.items()
                if r.get("total_count", 0) > 0
            },
        }

    # Overall: simple average of all category accuracies (simplified from BFCL V4 weighted average)
    total_correct = sum(r.get("correct_count", 0) for r in results.values())
    total_tests = sum(r.get("total_count", 0) for r in results.values())
    overall_accuracy = (total_correct / total_tests * 100) if total_tests > 0 else 0.0

    return {
        "overall": {
            "accuracy": round(overall_accuracy, 2),
            "correct_count": total_correct,
            "total_count": total_tests,
        },
        "groups": leaderboard,
    }


def save_results(
    results: dict,
    leaderboard: dict,
    model: str,
    output_dir: str = None,
):
    """Save results to JSON and CSV files."""
    if output_dir is None:
        output_dir = SCORE_DIR
    
    output_path = Path(output_dir)
    os.makedirs(output_path, exist_ok=True)

    # Save per-category JSON results
    for cat, cat_result in results.items():
        score_file = output_path / f"BFCL_v4_{cat}_score.json"
        with open(score_file, "w") as f:
            json.dump(cat_result, f, indent=2)
        print(f"  Saved: {score_file}")

    # Save overall leaderboard as JSON
    lb_file = output_path / "BFCL_v4_overall_leaderboard.json"
    with open(lb_file, "w") as f:
        json.dump(leaderboard, f, indent=2)
    print(f"  Saved: {lb_file}")

    # Save as CSV (matching BFCL leaderboard format)
    csv_file = output_path / "data_overall.csv"
    with open(csv_file, "w") as f:
        f.write("model," + ",".join(leaderboard["groups"].keys()) + "\n")
        row = [model]
        for group_name, group_data in leaderboard["groups"].items():
            row.append(f"{group_data['accuracy']:.2f}")
        f.write(",".join(row) + "\n")
    print(f"  Saved: {csv_file}")


def print_summary(results: dict, leaderboard: dict):
    """Print a summary of evaluation results."""
    print()
    print("=" * 70)
    print("BFCL V4 Custom Evaluator - Results Summary")
    print("=" * 70)
    print()

    # Overall
    overall = leaderboard["overall"]
    print(f"Overall Accuracy: {overall['accuracy']:.2f}% ({overall['correct_count']}/{overall['total_count']})")
    print()

    # Group summaries
    group_order = ["simple_python", "simple_java", "simple_javascript",
                   "parallel", "multiple", "parallel_multiple",
                   "irrelevance",
                   "live_simple", "live_parallel", "live_multiple",
                   "live_parallel_multiple", "live_relevance", "live_irrelevance",
                   "multi_turn_base", "multi_turn_miss_func", "multi_turn_miss_param",
                   "multi_turn_long_context",
                   "web_search_base", "web_search_no_snippet",
                   "memory_kv", "memory_vector", "memory_rec_sum"]

    for group_name in group_order:
        if group_name in leaderboard["groups"]:
            g = leaderboard["groups"][group_name]
            if g["total_count"] > 0:
                print(f"  {group_name:30s}: {g['accuracy']:6.2f}% ({g['correct_count']}/{g['total_count']})")

    print()
    print("=" * 70)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Custom BFCL V4 Evaluator (simplified, GPQA-style)"
    )
    parser.add_argument(
        "--model", "-m",
        type=str,
        default="Ornith-1.0-35B",
        help="Model name (must match result directory)",
    )
    parser.add_argument(
        "--test-category", "-t",
        nargs="+",
        default=None,
        help="[DEPRECATED] Use --categories instead for backward compatibility.",
    )
    parser.add_argument(
        "--categories", "-c",
        nargs="*",
        default=None,
        help="Categories to evaluate. If empty/not specified, evaluates all categories.",
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=str,
        default=None,
        help="Output directory for results (default: score/)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Print per-entry details",
    )
    parser.add_argument(
        "--skip-server-setup",
        action="store_true",
        help="Skip vLLM server setup (for evaluation only)",
    )

    args = parser.parse_args()

    # Determine categories to evaluate
    raw_categories = args.categories or args.test_category
    if raw_categories:
        # Filter out empty strings (can happen from Makefile empty variable expansion)
        categories = [c for c in raw_categories if c.strip()]
    else:
        categories = list(CATEGORY_CONFIG.keys())

    # Filter to valid categories
    valid_categories = []
    for cat in categories:
        if cat not in CATEGORY_CONFIG:
            print(f"Warning: Unknown category '{cat}', skipping.", file=sys.stderr)
        else:
            valid_categories.append(cat)

    if not valid_categories:
        print("No valid categories to evaluate.", file=sys.stderr)
        sys.exit(1)

    print(f"BFCL V4 Custom Evaluator")
    print(f"Model: {args.model}")
    print(f"Categories: {', '.join(valid_categories)}")
    print()

    # Check that result files exist
    # Try multiple possible locations for result files
    result_dir = RESULT_DIR / args.model
    if not result_dir.exists():
        result_dir = RESULT_DIR / "BFCL_v4" / args.model
    if not result_dir.exists():
        # Check if results are in the standardized eval_results location
        # bfcl generates results to: {REPO_ROOT}/eval_results/BFCL_V4/{BENCH_NAME}/{model}/
        eval_results_dir = PROJECT_ROOT / "eval_results" / "BFCL_V4"
        # Find the model directory (may have timestamp suffix)
        if eval_results_dir.exists():
            # Prefer run dirs that actually contain this model's nested result dir
            candidates = [item for item in eval_results_dir.iterdir()
                          if item.is_dir() and (item / args.model).is_dir()]
            if not candidates:
                # Fall back to run dirs named after the base model (no -FC suffix)
                base_model = args.model.removesuffix("-FC")
                candidates = [item for item in eval_results_dir.iterdir()
                              if item.is_dir() and base_model in item.name]
            if candidates:
                result_dir = max(candidates, key=lambda p: p.stat().st_mtime)
    if not result_dir.exists():
        print(f"Error: Result directory not found: {result_dir}", file=sys.stderr)
        print(f"Run 'bfcl generate' first to generate model responses.", file=sys.stderr)
        print(f"Checked locations:", file=sys.stderr)
        print(f"  1. {RESULT_DIR / args.model}", file=sys.stderr)
        print(f"  2. {RESULT_DIR / 'BFCL_v4' / args.model}", file=sys.stderr)
        print(f"  3. {eval_results_dir} (if exists)", file=sys.stderr)
        sys.exit(1)

    # Run evaluation
    results = evaluate_all_categories(args.model, valid_categories, verbose=args.verbose)

    # Generate leaderboard
    leaderboard = generate_leaderboard(results)

    # Print summary
    print_summary(results, leaderboard)

    # Save results
    save_results(results, leaderboard, args.model, output_dir=args.output_dir)

    print()
    print("Evaluation complete!")


if __name__ == "__main__":
    main()