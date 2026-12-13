#!/usr/bin/env python3
"""
MM-TelcoBench benchmark runner.

Outputs results to eval_results/MM-TelcoBench/{model}/{task}/

Usage:
    python benchmarks/bench_mm_telco.py --model Ornith-1.0-35B \\
        --api-url http://host:4100/v1 --api-key <key> \\
        --tasks all --num-prompts 100 --request-rate 1
"""

import argparse
import ast
import asyncio
import csv
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

try:
    import aiohttp
except ImportError:
    raise ImportError("aiohttp required: pip install aiohttp")

try:
    from bert_score import score as bert_score
    HAS_BERT_SCORE = True
except ImportError:
    HAS_BERT_SCORE = False

# Suppress noisy library logs (transformers/model loading reports, torch warnings)
# These are INFO-level diagnostic messages with no actionable content for the benchmark
import logging
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("torch").setLevel(logging.ERROR)

try:
    import nltk
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    HAS_BLEU = True
except ImportError:
    HAS_BLEU = False

try:
    from rouge_score import rouge_scorer
    HAS_ROUGE = True
except ImportError:
    HAS_ROUGE = False

# Task configurations
TASKS = {
    "5g_faults_mcq": {
        "name": "5G Faults Multi-Correct MCQ",
        "path": "5G_Faults_Multi_Correct_MCQs/5G Faults Multi_Correct MCQ Benchmark .csv",
        "type": "mcq_multi",
        "metrics": ["accuracy"],
    },
    "mcq": {
        "name": "Multiple-Choice Telecom QA",
        "path": "Multiple_Choice_Telecom_Question_Answering/MCQ_TelcoBench_V2_10k.csv",
        "type": "mcq_single",
        "metrics": ["accuracy"],
    },
    "long_qa": {
        "name": "Long Telecom QA",
        "path": "Long_Telecom_Question_Answering/LONG_TelcoBench.csv",
        "type": "open_ended",
        "metrics": ["bleu", "rouge", "bert_score"],
    },
    "long_qa_v2": {
        "name": "Long Telecom QA V2",
        "path": "Long_Telecom_Question_Answering/LONG_TelcoBench_V2.csv",
        "type": "open_ended",
        "metrics": ["bleu", "rouge", "bert_score"],
    },
    "blog_qa": {
        "name": "Long-Form Telecom Blog QA",
        "path": "Long_Telecom_Blog_Question_Answering/Telecom_blog_long_bench.csv",
        "type": "open_ended",
        "metrics": ["bleu", "rouge", "bert_score"],
    },
    "info_retrieval": {
        "name": "Telecom Information Retrieval",
        "path": "Telecom_Information_Retrieval",
        "type": "retrieval",
        "metrics": ["top_k_accuracy"],
    },
    "ner_type": {
        "name": "Named Entity Type Classification",
        "path": "Named_Entity_TypeClassification/clean_1000_entities.csv",
        "type": "classification",
        "metrics": ["accuracy"],
    },
    "pcap_filter": {
        "name": "Scenario-Based PCAP Filter QA",
        "path": "Scenario_Based_PCAP_Filter_QA/pcap_Bench_500.csv",
        "type": "open_ended",
        "metrics": ["bleu", "rouge", "bert_score"],
    },
    "image_mcq": {
        "name": "Image Multiple Choice QA",
        "path": "Image_Multiple_Choice/Image_2k_mcqs.csv",
        "type": "image_mcq",
        "metrics": ["accuracy"],
    },
    "image_qa": {
        "name": "Image Question Answering",
        "path": "Image_Question_Answering/3GPP_Image_Question_Answering.csv",
        "type": "image_open_ended",
        "metrics": ["bleu", "rouge", "bert_score"],
    },
    "image_caption": {
        "name": "Image Caption Generation",
        "path": "Image_Question_Answering/3GPP_image_caption_Generation.csv",
        "type": "image_open_ended",
        "metrics": ["bleu", "rouge", "bert_score"],
    },
    "image_classification": {
        "name": "Image Classification",
        "path": "Image_Classification/Image_Classification.csv",
        "type": "image_classification",
        "metrics": ["accuracy"],
    },
    "image_retrieval": {
        "name": "Image Retrieval",
        "path": "Image_Retrieval/Image_Retrieval.csv",
        "type": "image_retrieval",
        "metrics": ["top_k_accuracy"],
    },
}


def parse_answer_list(answer_raw):
    """Parse an Answer cell that may be JSON ('["Option 1", "Option 2"]')
    or a Python-style list ("['Option 1', 'Option 2']")."""
    for parser in (json.loads, ast.literal_eval):
        try:
            value = parser(answer_raw)
            if isinstance(value, (list, tuple)):
                return list(value)
        except (ValueError, SyntaxError, TypeError):
            continue
    # Last resort: pull out "Option N" tokens
    return re.findall(r"Option\s+\d+", answer_raw)


def parse_mcq_multi_row(row):
    """Parse multi-correct MCQ row."""
    question = row.get("Question", "")
    options = {
        "A": row.get("Option 1", ""),
        "B": row.get("Option 2", ""),
        "C": row.get("Option 3", ""),
        "D": row.get("Option 4", ""),
        "E": row.get("Option 5", ""),
        "F": row.get("Option 6", ""),
    }
    answer_raw = (row.get("Answer") or "[]").strip()
    answer_list = parse_answer_list(answer_raw)
    if not answer_list:
        print(f"  [WARN] Could not parse Answer value: {answer_raw[:80]!r}", flush=True)
    # Map "Option 1" -> "A", "Option 2" -> "B", etc.
    letter_map = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E", "6": "F"}
    correct_answers = [letter_map.get(str(a).replace("Option ", "").strip(), str(a)) for a in answer_list]
    return question, options, correct_answers


def parse_mcq_single_row(row):
    """Parse single-correct MCQ row."""
    question = row.get("Question", "")
    options = {
        "A": row.get("Option 1", ""),
        "B": row.get("Option 2", ""),
        "C": row.get("Option 3", ""),
        "D": row.get("Option 4", ""),
    }
    answer_raw = row.get("Answer", "")
    # Handle both "Option 1" and '["Option 1"]' formats
    if answer_raw.startswith("["):
        try:
            import json
            ans_list = json.loads(answer_raw)
            answer_raw = ans_list[0]
        except:
            pass
    answer = answer_raw.replace("Option ", "")
    # Map "1" -> "A", "2" -> "B", etc.
    letter_map = {"1": "A", "2": "B", "3": "C", "4": "D"}
    answer = letter_map.get(answer, answer)
    return question, options, answer


def parse_open_ended_row(row):
    """Parse open-ended QA row."""
    question = row.get("Question", "")
    answers = []
    for i in range(1, 10):
        ans = row.get(f"Candidate Answer {i}", "")
        if ans:
            answers.append(ans)
    if not answers:
        answers = [row.get("Answer", "")]
    return question, answers


def parse_classification_row(row):
    """Parse entity classification row."""
    entity = row.get("name", "")
    entity_type = row.get("entity_type", "")
    context = row.get("context", "")
    return f"Classify the entity '{entity}' ({context}) into its type.", entity_type


def format_mcq_prompt(question, options):
    """Format MCQ prompt."""
    prompt = f"Question: {question}\n\nChoices:\n"
    for letter, opt in options.items():
        prompt += f"({letter}) {opt}\n"
    prompt += "\nProvide only the correct answer letter(s), e.g., A, B, C. No explanation needed."
    return prompt


def format_open_ended_prompt(question):
    """Format open-ended QA prompt."""
    return f"Question: {question}\n\nProvide a detailed answer:"


def format_classification_prompt(question_context):
    """Format entity classification prompt."""
    return f"{question_context}\n\nProvide only the entity type."


def extract_mcq_answer(model_response):
    """Extract MCQ answer(s) from model response. Returns list of letters for multi-correct, single letter for single-correct."""
    if not model_response:
        return []
    resp = model_response.strip()
    resp_upper = resp.upper()
    
    # Exact single match
    if resp_upper in ['A', 'B', 'C', 'D', 'E', 'F']:
        return [resp_upper]
    if resp_upper in ['(A)', '(B)', '(C)', '(D)', '(E)', '(F)']:
        return [resp_upper[1]]
    if resp_upper.startswith('OPTION '):
        letter_map = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E", "6": "F"}
        return [letter_map.get(resp_upper[7], resp_upper[7])]
    
    # Look for comma/space separated letters after "answer:" (multi-correct)
    multi_match = re.search(r'answer[:\s]+([A-F][,\s]*[A-F].*)', resp_upper, re.IGNORECASE)
    if multi_match:
        letters = re.findall(r'[A-F]', multi_match.group(1))
        if len(letters) > 1:
            return letters

    # Bare multi-letter response with no "answer:" prefix, e.g. "B, D, F"
    if re.fullmatch(r"[\s(),;/&A-F]*[A-F][\s(),;/&A-F]*", resp_upper):
        letters = re.findall(r'[A-F]', resp_upper)
        if len(set(letters)) > 1:
            return letters
    
    # Look for explicit single answer patterns
    answer_patterns = [
        r'answer[:\s]+([A-F])\b',
        r'correct[:\s]+([A-F])\b',
        r'selection[:\s]+([A-F])\b',
        r'choice[:\s]+([A-F])\b',
        r'recommend[:\s]+([A-F])\b',
        r'should[:\s]+be\s+([A-F])\b',
        r'option[:\s]+([A-F])\b',
        r'therefore[:\s]+([A-F])\b',
        r'so[:\s]+([A-F])\b',
        r'thus[:\s]+([A-F])\b',
        r'finally[:\s]+([A-F])\b',
        r'in\s+conclusion[:\s]+([A-F])\b',
    ]
    for pat in answer_patterns:
        match = re.search(pat, resp_upper)
        if match:
            return [match.group(1)]
    
    # Look for parenthesized letters
    parens = re.findall(r'\(([A-F])\)', resp_upper)
    if parens:
        return parens
    
    # Look for "X." or "X)" patterns at start of lines
    dots = re.findall(r'^([A-F])[\.\)]', resp_upper, re.MULTILINE)
    if dots:
        return dots
    
    # Look for "Option X" patterns
    option_refs = re.findall(r'option[:\s]+([A-F])\b', resp_upper)
    if option_refs:
        return option_refs
    
    # Fallback: find first standalone letter
    match = re.search(r'\b([A-F])\b', resp_upper)
    if match:
        return [match.group(1)]
    
    return []


def compute_bleu_score(hypothesis, references):
    """Compute BLEU score."""
    if not HAS_BLEU:
        return 0.0
    hypothesis_tokens = hypothesis.split()
    ref_tokens = [ref.split() for ref in references]
    if not hypothesis_tokens or not ref_tokens[0]:
        return 0.0
    return sentence_bleu(ref_tokens, hypothesis_tokens, smoothing_function=SmoothingFunction().method1)


def compute_rouge_score(hypothesis, references):
    """Compute ROUGE score."""
    if not HAS_ROUGE:
        return 0.0
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    scores = scorer.score(references[0], hypothesis)
    return scores['rouge1'].fmeasure


_BERT_SCORE_ERROR_REPORTED = {"done": False}


def compute_bert_score(hypothesis, references):
    """Compute BERTScore."""
    if not HAS_BERT_SCORE:
        return 0.0
    try:
        P, R, F1 = bert_score([hypothesis], references, lang="en", verbose=False)
        return F1[0].item()
    except Exception as e:
        if not _BERT_SCORE_ERROR_REPORTED["done"]:
            _BERT_SCORE_ERROR_REPORTED["done"] = True
            print(f"  [ERROR] BERTScore failed ({type(e).__name__}: {e}). "
                  f"bert_score will be 0.0 for this task — fix the environment "
                  f"(pip install bert-score, allow HuggingFace model download) and re-run.", flush=True)
        return 0.0


def strip_thinking_blocks(text):
    """Strip  blocks from a model response, returning only the final answer."""
    if not text:
        return text
    start = text.find("<")
    end = text.find("")
    if start != -1 and end != -1 and end > start:
        # Return everything after the last  block
        return text[end + 10:].strip()
    return text


async def send_request(session, api_url, api_key, model, prompt, output_len=32000, use_thinking=False):
    """Send a single request and return response."""
    url = f"{api_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": output_len,
        "temperature": 0.0,
    }
    if use_thinking:
        # Reasoning models need a larger token budget for thinking + response
        payload["max_completion_tokens"] = output_len + 16000

    try:
        async with session.post(url, json=payload, headers=headers,
                                timeout=aiohttp.ClientTimeout(total=300)) as resp:
            if resp.status != 200:
                return {"error": f"HTTP {resp.status}", "response": ""}
            data = await resp.json()
            message = data["choices"][0]["message"]
            response = message.get("content") or message.get("reasoning_content") or ""
            if use_thinking and response:
                response = strip_thinking_blocks(response)
            return {
                "response": response,
                "error": "",
            }
    except Exception as e:
        return {"error": str(e), "response": ""}


async def run_task(task_key, model, api_url, api_key, num_prompts, request_rate, output_dir, max_tokens=32000, use_thinking=False):
    """Run a single task and return metrics."""
    task_cfg = TASKS[task_key]
    task_dir = os.path.join(output_dir, task_key)
    os.makedirs(task_dir, exist_ok=True)

    print(f"\n{'='*60}", flush=True)
    print(f"  Task: {task_cfg['name']} ({task_key})", flush=True)
    print(f"{'='*60}", flush=True)

    # Load data
    data_path = os.path.join("mm_telco", task_cfg["path"])
    if not os.path.exists(data_path):
        print(f"  [SKIP] Data file not found: {data_path}", flush=True)
        return None

    # Warning: image tasks run text-only (no image data included)
    if task_key.startswith("image_qa") or task_key.startswith("image_caption"):
        print(f"  [NOTE] {task_key}: running text-only — images not included in prompts", flush=True)

    # Parse data based on task type
    if task_cfg["type"] in ["mcq_multi", "mcq_single"]:
        with open(data_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)[:num_prompts]
        if task_cfg["type"] == "mcq_multi":
            parsed = [parse_mcq_multi_row(r) for r in rows[:num_prompts]]
        else:
            parsed = [parse_mcq_single_row(r) for r in rows[:num_prompts]]
    elif task_cfg["type"] in ["open_ended", "image_open_ended"]:
        rows = list(csv.DictReader(open(data_path)))
        parsed = [parse_open_ended_row(r) for r in rows[:num_prompts]]
    elif task_cfg["type"] == "classification":
        rows = list(csv.DictReader(open(data_path)))
        parsed = [parse_classification_row(r) for r in rows[:num_prompts]]
    else:
        print(f"  [SKIP] Unsupported task type: {task_cfg['type']}")
        return None

    # Determine appropriate token budget per task type
    if task_cfg["type"] in ["mcq_multi", "mcq_single"]:
        task_max_tokens = min(max_tokens, 1024)  # MCQ needs short answers
    else:
        task_max_tokens = max_tokens  # Open-ended needs full answers

    # Send requests
    connector = aiohttp.TCPConnector(limit=64, limit_per_host=32)
    results = []
    interval = 1.0 / request_rate if request_rate > 0 else 0
    empty_count = 0

    async with aiohttp.ClientSession(connector=connector) as session:
        for i, item in enumerate(parsed):
            if request_rate > 0 and i > 0:
                await asyncio.sleep(interval)

            if task_cfg["type"] in ["mcq_multi", "mcq_single"]:
                question, options, correct_answers = item
                prompt = format_mcq_prompt(question, options)
            elif task_cfg["type"] in ["open_ended", "image_open_ended"]:
                question, ref_answers = item
                prompt = format_open_ended_prompt(question)
            elif task_cfg["type"] == "classification":
                question, entity_type = item
                prompt = format_classification_prompt(question)
            else:
                prompt = question

            result = await send_request(session, api_url, api_key, model, prompt,
                                        output_len=task_max_tokens, use_thinking=use_thinking)
            results.append({"question": question, "prediction": result["response"], "error": result["error"]})

            # Count empty predictions (model returned nothing — likely token limit hit)
            if not result["error"] and not (result["response"] or "").strip():
                empty_count += 1

            if (i + 1) % 10 == 0:
                print(f"  Processed {i+1}/{len(parsed)} requests...", flush=True)

    # Warn if many predictions are empty
    if empty_count > 0:
        pct = empty_count / len(results) * 100
        print(f"  [WARN] {empty_count}/{len(results)} predictions empty ({pct:.0f}%). "
              f"Consider increasing --max-tokens or adding --thinking flag for reasoning models.", flush=True)

    # Evaluate results
    metrics = {"task": task_key, "name": task_cfg["name"], "num_prompts": len(parsed)}

    if task_cfg["type"] in ["mcq_multi", "mcq_single"]:
        correct = 0
        scored = 0
        for i, r in enumerate(results):
            if r["error"] or not (r["prediction"] or "").strip():
                continue
            scored += 1
            pred = extract_mcq_answer(r["prediction"])
            if task_cfg["type"] == "mcq_multi":
                q, opts, correct_answers = parsed[i]
                # For multi-correct: predicted set must exactly match the correct set
                if sorted(set(pred)) == sorted(set(correct_answers)):
                    correct += 1
            else:
                q, opts, correct_answer = parsed[i]
                # For single-correct: pred should be list with one letter
                if pred and pred[0] == correct_answer:
                    correct += 1
        metrics["accuracy"] = correct / max(scored, 1)
        metrics["empty_predictions"] = empty_count
        print(f"  Accuracy: {metrics['accuracy']:.4f} ({correct}/{scored}), Empty: {empty_count}/{len(results)}", flush=True)

    elif task_cfg["type"] == "classification":
        correct = 0
        scored = 0
        for i, r in enumerate(results):
            if r["error"] or not (r["prediction"] or "").strip():
                continue
            scored += 1
            pred_type = r["prediction"].strip().lower()
            true_type = parsed[i][1].strip().lower()
            if pred_type == true_type:
                correct += 1
        metrics["accuracy"] = correct / max(scored, 1)
        metrics["empty_predictions"] = empty_count
        print(f"  Accuracy: {metrics['accuracy']:.4f} ({correct}/{scored}), Empty: {empty_count}/{len(results)}", flush=True)

    elif task_cfg["type"] == "open_ended":
        bleu_scores = []
        rouge_scores = []
        bert_scores = []
        for i, r in enumerate(results):
            if r["error"] or not r["prediction"]:
                continue
            question, ref_answers = parsed[i]
            hyp = r["prediction"]
            if HAS_BLEU:
                bleu_scores.append(compute_bleu_score(hyp, ref_answers))
            if HAS_ROUGE:
                rouge_scores.append(compute_rouge_score(hyp, ref_answers))
            if HAS_BERT_SCORE:
                # bert_score expects refs as nested list [[ref1, ref2, ...]] per candidate
                bert_scores.append(compute_bert_score(hyp, [ref_answers]))

        metrics["bleu"] = sum(bleu_scores) / len(bleu_scores) if bleu_scores else 0
        metrics["rouge"] = sum(rouge_scores) / len(rouge_scores) if rouge_scores else 0
        metrics["bert_score"] = sum(bert_scores) / len(bert_scores) if bert_scores else 0
        print(f"  BLEU: {metrics['bleu']:.4f}, ROUGE: {metrics['rouge']:.4f}, BERTScore: {metrics['bert_score']:.4f}", flush=True)

    # Save results
    result_path = os.path.join(task_dir, f"{task_key}_results.json")
    with open(result_path, "w") as f:
        json.dump({"metrics": metrics, "results": results}, f, indent=2)

    # Save CSV for reference
    csv_path = os.path.join(task_dir, f"{task_key}_results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["question", "prediction", "error"])
        for r in results:
            writer.writerow([r["question"], r["prediction"], r["error"]])

    return metrics


def main():
    parser = argparse.ArgumentParser(description="MM-TelcoBench Benchmark")
    parser.add_argument("--model", required=True)
    parser.add_argument("--api-url", required=True)
    parser.add_argument("--api-key", required=True)
    parser.add_argument("--tasks", default="all", help="Comma-separated task keys or 'all'")
    parser.add_argument("--num-prompts", type=int, default=100)
    parser.add_argument("--request-rate", type=float, default=1.0)
    parser.add_argument("--output-dir", default="eval_results/", help="Base output directory")
    parser.add_argument("--timestamp", type=str, default=None, help="timestamp for output directory (optional, uses datetime.now() if not provided)")
    parser.add_argument("--max-tokens", type=int, default=32000, help="Max generation tokens (default 32000, use 1024 for simple MCQ)")
    parser.add_argument("--thinking", action="store_true", help="Enable thinking mode for reasoning models (adds 32k budget, strips  blocks)")
    args = parser.parse_args()

    if args.tasks == "all":
        task_keys = list(TASKS.keys())
    else:
        task_keys = [t.strip() for t in args.tasks.split(",")]

    # Pre-warm BERTScore so a missing model download fails here (loudly) instead of
    # silently scoring every prompt 0.0 mid-run
    if HAS_BERT_SCORE and any("bert_score" in TASKS.get(t, {}).get("metrics", []) for t in task_keys):
        print(f"\n[SETUP] Pre-warming BERTScore (downloads roberta-large on first use)...", flush=True)
        try:
            bert_score(["warmup"], ["warmup"], lang="en", verbose=False)
            print(f"[SETUP] BERTScore ready.", flush=True)
        except Exception as e:
            print(f"[ERROR] BERTScore pre-warm failed ({type(e).__name__}: {e}). "
                  f"bert_score will be 0.0; BLEU/ROUGE are still computed.", flush=True)

    # Standard output directory: eval_results/MM-TelcoBench/{timestamp}/
    # timestamp is the full bench name (e.g., run_mmtelco_5g_faults_mcq_Ornith-1.0-35B_20260727_081757)
    timestamp = args.timestamp if args.timestamp else datetime.now().strftime("%Y%m%d_%H%M%S")
    benchmark_dir = os.path.join(args.output_dir, "MM-TelcoBench", timestamp)
    os.makedirs(benchmark_dir, exist_ok=True)

    t_start = time.time()
    print(f"\n=== MM-TelcoBench Benchmark ===", flush=True)
    print(f"  Model: {args.model}", flush=True)
    print(f"  Tasks: {task_keys}", flush=True)
    print(f"  Prompts: {args.num_prompts}, Rate: {args.request_rate} req/s", flush=True)
    print(f"  Output: {benchmark_dir}", flush=True)
    print(flush=True)

    all_metrics = {}
    console_logs = []
    console_logs.append(f"Model: {args.model}")
    console_logs.append(f"Tasks: {task_keys}")
    console_logs.append(f"Num prompts: {args.num_prompts}")
    console_logs.append(f"Request rate: {args.request_rate} req/s")

    for task_key in task_keys:
        if task_key not in TASKS:
            print(f"  [SKIP] Unknown task: {task_key}")
            continue
        try:
            metrics = asyncio.run(run_task(task_key, args.model, args.api_url, args.api_key,
                                            args.num_prompts, args.request_rate, benchmark_dir,
                                            max_tokens=args.max_tokens, use_thinking=args.thinking))
            if metrics:
                all_metrics[task_key] = metrics
                console_logs.append(f"{task_key}: accuracy={metrics.get('accuracy', 'N/A')} "
                                    f"bleu={metrics.get('bleu', 'N/A')} "
                                    f"rouge={metrics.get('rouge', 'N/A')} "
                                    f"bert_score={metrics.get('bert_score', 'N/A')}")
        except Exception as e:
            print(f"  [ERROR] Task {task_key}: {e}")
            import traceback
            traceback.print_exc()
            console_logs.append(f"{task_key}: ERROR - {e}")

    # Summary
    print(f"\n{'='*60}")
    print(f"  SUMMARY — MM-TelcoBench Results")
    print(f"{'='*60}")
    for task_key, metrics in all_metrics.items():
        name = metrics.get("name", task_key)
        if "accuracy" in metrics:
            print(f"  {name:<35} | Acc: {metrics['accuracy']:.4f}")
        else:
            parts = []
            if "bleu" in metrics:
                parts.append(f"BLEU: {metrics['bleu']:.4f}")
            if "rouge" in metrics:
                parts.append(f"ROUGE: {metrics['rouge']:.4f}")
            if "bert_score" in metrics:
                parts.append(f"BERT: {metrics['bert_score']:.4f}")
            print(f"  {name:<35} | {' | '.join(parts)}")

    # Create metadata
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from shared_utils import create_metadata
    params = {
        "model": args.model,
        "api_url": args.api_url,
        "tasks": args.tasks,
        "num_prompts": str(args.num_prompts),
        "request_rate": str(args.request_rate),
        "timestamp": args.timestamp,
    }

    create_metadata(benchmark_dir, "MM-TelcoBench", params,
                    results=all_metrics,
                    console_logs=console_logs)

    # Calculate and display total elapsed time
    elapsed_total = time.time() - t_start
    minutes, seconds = divmod(int(elapsed_total), 60)
    print(f"\nTotal time: {minutes}m {seconds}s")
    print(f"\nResults saved to: {benchmark_dir}/")
    print(f"Metadata: {os.path.join(benchmark_dir, 'benchmark_metadata.txt')}")
    print("Done.")


if __name__ == "__main__":
    main()