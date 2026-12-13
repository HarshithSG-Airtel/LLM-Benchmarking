import pickle
import numpy as np
import csv
import logging
import os
import platform
import re
import subprocess
import sys
import time
import random
from datetime import datetime
from collections import Counter

import fire
from tqdm import tqdm
from utils import call_model_with_retries, create_prompts, get_api_type, load_examples, load_difficulties, CHAT_MODELS, VLLM_MODELS

# Only import open_book for retrieval prompt types
try:
    from open_book import answer_single_question
    OPEN_BOOK_AVAILABLE = True
except ImportError:
    OPEN_BOOK_AVAILABLE = False
    answer_single_question = None

SELF_CONSISTENCY_SAMPLES = 5

def _sanitize_model_name(name: str) -> str:
    return re.sub(r'[^A-Za-z0-9._-]', '_', name)

class AnswerPredictor:

    LETTER_TO_INDEX = {'A': 0, 'B': 1, 'C': 2, 'D': 3}

    def __init__(self, data_filename: str, model_name: str, prompt_type: str = 'zero_shot',
                 few_shot_n: str = None, call_type: str = 'sample', max_examples: int = None,
                 verbose: bool = False, seed: int = 0, overwrite_cache: bool = False,
                 base_output_dir: str = None, timestamp: str = None):
        self.model_name = model_name
        self.safe_model_name = _sanitize_model_name(model_name)
        self.data_filename = data_filename
        self.prompt_type = prompt_type
        self.few_shot_n = few_shot_n
        self.call_type = call_type
        self.max_examples = max_examples
        self.verbose = verbose
        self.seed = seed
        self.base_output_dir = base_output_dir
        self.bench_timestamp = timestamp
        self.cache_filename = f"cache_{self.safe_model_name}.pkl"
        self.overwrite_cache = overwrite_cache
        if os.path.exists(self.cache_filename):
            try:
                with open(self.cache_filename, 'rb') as file:
                    self.cache = pickle.load(file)
            except (EOFError, pickle.UnpicklingError, Exception) as e:
                logging.warning(f"Cache file {self.cache_filename} is corrupted: {e}. Starting fresh.")
                self.cache = {}
        else:
            self.cache = {}
        if self.prompt_type == 'few_shot':
            raise ValueError('Few-shot deprecated - use `5_shot` instead')

    def save_cache(self):
        with open(self.cache_filename, 'wb') as file:
            pickle.dump(self.cache, file)

    def get_response_from_cache_or_model(self, prompt, call_type='sample', temperature=0.0):
        key = (self.model_name, self.prompt_type, prompt)
        if self.prompt_type == "self_consistency":
            if key in self.cache and len(self.cache[key]) >= SELF_CONSISTENCY_SAMPLES and not self.overwrite_cache:
                return self.cache[key]
        else:
            if key in self.cache and not self.overwrite_cache:
                return self.cache[key]

        if self.prompt_type not in ["retrieval", "retrieval_content"]:
            resp = call_model_with_retries(prompt, self.model_name, call_type=call_type, temperature=temperature)
        else:
            if not OPEN_BOOK_AVAILABLE:
                raise ImportError("open_book module not available. BING_SEARCH_V7_SUBSCRIPTION_KEY required for retrieval prompt types.")
            use_url_content = self.prompt_type == "retrieval_content"
            resp = answer_single_question(prompt, self.model_name, verbose=self.verbose, use_url_content=use_url_content, output_file=self.outputs_file)

        if self.prompt_type == "self_consistency":
            if key not in self.cache:
                self.cache[key] = []
            self.cache[key].append(resp)
        else:
            self.cache[key] = resp

        self.save_cache()
        return resp

    def get_open_book_answer(self, prompt):
        answer = self.get_response_from_cache_or_model(prompt)
        return self.parse_sampled_answer(answer), answer


    def get_highest_likelihood_answer(self, prompt):
        raise NotImplementedError

    @staticmethod
    def parse_sampled_answer(answer):
        cleaned = answer.strip()
        patterns = [
            r'The correct answer is\s+([A-D])',
            r'The correct answer is\s*\((.)\)',
            r'The correct answer is (.)',
            r'answer is\s+([A-D])',
            r'answer is\s*\((.)\)',
            r'answer:\s*([A-D])',
            r'answer:\s*\((.)\)',
            r'answer\s+([A-D])',
            r'answer\s*\((.)\)',
            r'Answer:\s*([A-D])',
            r'Answer:\s*\((.)\)',
            r'\bOption\s+([A-D])',
            r'\((.)\)',
        ]
        for pattern in patterns:
            match = re.search(pattern, cleaned, re.IGNORECASE)
            if match and match.group(1) in AnswerPredictor.LETTER_TO_INDEX:
                return match.group(1)
        fallback = re.search(r'\b([A-D])\b', cleaned[-200:])
        if fallback and fallback.group(1) in AnswerPredictor.LETTER_TO_INDEX:
            return fallback.group(1)
        return None

    def sample_answer(self, prompt, temperature=0.0, response_index=0):
        resp = self.get_response_from_cache_or_model(prompt, call_type='sample', temperature=temperature)
        if type(resp) == list:
            resp = resp[response_index]
        api_type = get_api_type(self.model_name)
        if api_type == 'openai':
            if hasattr(resp.choices[0], 'message') and resp.choices[0].message:
                answer = resp.choices[0].message.content
                if answer is None:
                    answer = getattr(resp.choices[0].message, 'reasoning_content', None) or getattr(resp.choices[0].message, 'reasoning', None)
            else:
                answer = resp.choices[0].text
        elif api_type == 'anthropic':
            answer = resp.completion
        import json as json_mod
        self.outputs_file.write(json_mod.dumps({
            "prompt": prompt,
            "answer": answer,
            "temperature": temperature,
            "response_index": response_index
        }) + "\n")
        self.outputs_file.flush()
        return self.parse_sampled_answer(answer), answer

    def sample_consistent_answer(self, prompt):
        count_dictionary = Counter()
        for i in range(SELF_CONSISTENCY_SAMPLES):
            answer, _ = self.sample_answer(prompt, temperature=0.7, response_index=i)
            if answer is None:
                continue
            count_dictionary[answer] += 1
        if len(count_dictionary) == 0:
            return None
        return count_dictionary.most_common(1)[0][0]

    def main(self):
        timestamp = getattr(self, 'bench_timestamp', None)
        orchestrated = timestamp is not None
        if not timestamp:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        if self.base_output_dir:
            output_dir = os.path.join(self.base_output_dir, "gpqa", timestamp, self.prompt_type)
        else:
            output_dir = os.path.join("logs", timestamp, self.prompt_type)

        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        # In orchestrated runs the timestamp is the full BENCH_NAME
        # (TIMESTAMP_command_MODEL) and already contains the model, so the
        # model tag is only added for standalone runs.
        model_tag = "" if orchestrated else f"{self.safe_model_name}_"

        if self.few_shot_n is None:
            csv_filename = os.path.join(output_dir, f"{self.prompt_type}_{model_tag}{timestamp}.csv")
            log_filename = os.path.join(output_dir, f"{self.prompt_type}_{model_tag}{timestamp}.log")
            outputs_filename = os.path.join(output_dir, f"{self.prompt_type}_{model_tag}{timestamp}_outputs.jsonl")
        else:
            csv_filename = os.path.join(output_dir, f"{self.prompt_type}_{model_tag}{self.few_shot_n}_{timestamp}.csv")
            log_filename = os.path.join(output_dir, f"{self.prompt_type}_{model_tag}{self.few_shot_n}_{timestamp}.log")
            outputs_filename = os.path.join(output_dir, f"{self.prompt_type}_{model_tag}{self.few_shot_n}_{timestamp}_outputs.jsonl")

        if not os.path.exists(os.path.dirname(log_filename)):
            os.makedirs(os.path.dirname(log_filename))
        logging.basicConfig(filename=log_filename, level=logging.INFO)

        self.outputs_file = open(outputs_filename, 'w', encoding='utf-8')

        examples = load_examples(self.data_filename, seed=self.seed)
        if self.max_examples:
            examples = examples[:self.max_examples]

        difficulties = load_difficulties(self.data_filename)
        if self.max_examples:
            difficulties = difficulties[:self.max_examples]

        api_url = os.environ.get("VLLM_API_URL", os.environ.get("OPENAI_BASE_URL", "unknown"))

        # ---- Run Banner ----
        sep = "=" * 70
        print(f"\n{sep}")
        print(f"  GPQA Benchmark")
        print(f"{sep}")
        print(f"  Model:                {self.model_name}")
        print(f"  Prompt type:          {self.prompt_type}")
        print(f"  API endpoint:         {api_url}")
        print(f"  Dataset:              {self.data_filename} ({len(examples)} questions)")
        print(f"  Seed:                 {self.seed}")
        print(f"  Timestamp:            {timestamp}")
        print(f"  Output dir:           {output_dir}")
        print(f"{sep}\n")

        # ---- Difficulty Breakdown Header ----
        diff_counts = Counter(difficulties)
        if diff_counts:
            print("  Difficulty tiers:")
            for tier in ['Easy', 'Medium', 'Hard']:
                if tier in diff_counts:
                    print(f"    {tier}: {diff_counts[tier]}")
            print()

        system_info = self._get_system_info()

        console_logs = []
        console_logs.append(f"Model: {self.model_name}")
        console_logs.append(f"Prompt type: {self.prompt_type}")
        console_logs.append(f"Data: {self.data_filename}")
        console_logs.append(f"Seed: {self.seed}")
        console_logs.append(f"Call type: {self.call_type}")
        console_logs.append(f"Max examples: {self.max_examples or 'all'}")

        # ---- Progress Marker ----
        print(f"--- Evaluating {self.prompt_type} ({len(examples)} questions) ---\n", flush=True)

        prompts, examples = create_prompts(examples, self.prompt_type, self.few_shot_n, self.model_name)

        correct = 0
        refusals = 0

        diff_correct = Counter()
        diff_total = Counter()

        t_start = time.time()

        # Throughput tracking
        total_api_time = 0.0
        total_api_calls = 0
        throughput_last_print = time.time()
        t_start_inference = time.time()

        with open(csv_filename, 'w', newline='') as csvfile:
            csvwriter = csv.writer(csvfile)
            csvwriter.writerow(['Question id', 'Question', 'Correct answer', 'Model answer', 'Correct', 'Model response'])

            from benchmark_progress import BenchmarkProgress
            progress = BenchmarkProgress("GPQA", total=len(examples), interval=120)

            for question_id, (prompt, example) in tqdm(enumerate(zip(prompts, examples)), total=len(examples), mininterval=120):
                progress.update()
                q_t0 = time.time()

                if question_id == 69:
                    csvwriter.writerow([question_id, example.question, example[example.correct_index + 1], "Couldn't find an answer choice!", False, ""])
                    continue

                if self.call_type == 'logprobs':
                    highest_likelihood_index = self.get_highest_likelihood_answer(prompt)
                    if highest_likelihood_index is None:
                        logging.info("Couldn't find an answer choice!")
                        continue
                    is_correct = highest_likelihood_index == example.correct_index
                    if is_correct:
                        correct += 1
                    csvwriter.writerow([question_id, example.question, example[example.correct_index + 1], example[highest_likelihood_index + 1], is_correct, ""])
                elif self.call_type == 'sample':
                    if self.prompt_type == "self_consistency":
                        sampled_answer = self.sample_consistent_answer(prompt)
                        model_response = ""
                    elif self.prompt_type == "retrieval" or self.prompt_type == "retrieval_content":
                        sampled_answer, model_response = self.get_open_book_answer(prompt)
                    else:
                        sampled_answer, model_response = self.sample_answer(prompt)
                    if sampled_answer is None:
                        logging.info("Couldn't find an answer choice!")
                        refusals += 1
                        csvwriter.writerow([question_id, example.question, example[example.correct_index + 1], "Couldn't find an answer choice!", False, model_response])
                    else:
                        is_correct = self.LETTER_TO_INDEX[sampled_answer] == example.correct_index
                        if is_correct:
                            correct += 1
                        csvwriter.writerow([question_id, example.question, example[example.correct_index + 1], example[self.LETTER_TO_INDEX[sampled_answer] + 1], is_correct, model_response])

                # Track difficulty
                tier = difficulties[question_id] if question_id < len(difficulties) and difficulties[question_id] else None
                is_resolved = question_id != 69 and tier is not None
                if is_resolved:
                    diff_total[tier] += 1
                    if sampled_answer is not None:
                        parsed = self.LETTER_TO_INDEX.get(sampled_answer)
                        if parsed is not None and parsed == example.correct_index:
                            diff_correct[tier] += 1

                # Track throughput (every 2 minutes)
                q_elapsed = time.time() - q_t0
                total_api_time += q_elapsed
                total_api_calls += 1

                now = time.time()
                if now - throughput_last_print >= 120:
                    elapsed = now - t_start_inference
                    req_per_sec = total_api_calls / elapsed if elapsed > 0 else 0
                    avg_latency = total_api_time / total_api_calls if total_api_calls > 0 else 0
                    minutes, seconds = divmod(int(elapsed), 60)
                    print(f"\n  [Throughput @ {minutes}m{seconds}s] {question_id+1}/{len(examples)} | "
                          f"{req_per_sec:.2f} req/s | avg latency: {avg_latency:.2f}s/req", flush=True)
                    throughput_last_print = now

                # Progress every 5%
                n_progress = max(1, len(examples) // 20)
                if (question_id + 1) % n_progress == 0 or question_id == len(examples) - 1:
                    accuracy = correct / (question_id + 1) if (question_id + 1) > 0 else 0
                    print(f"PROGRESS {question_id+1}/{len(examples)} {accuracy:.4f} {refusals}", flush=True)

        # Close the outputs file
        self.outputs_file.close()

        elapsed_total = time.time() - t_start
        final_accuracy = correct / len(examples)
        final_refusal_rate = refusals / len(examples)

        console_logs.append(f"\nFinal accuracy: {final_accuracy:.4f} ({final_accuracy*100:.2f}%)")
        console_logs.append(f"Final refusal rate: {final_refusal_rate:.4f}")

        # ---- Final Summary ----
        sep2 = "-" * 70
        print(f"\n{sep2}")
        print(f"  Accuracy: {final_accuracy:.4f} ({final_accuracy*100:.2f}%)")
        print(f"  Refusal rate: {final_refusal_rate:.4f}")

        mins, secs = divmod(int(elapsed_total), 60)
        hrs, mins = divmod(mins, 60)
        print(f"  Total time: {hrs}h {mins}m {secs}s")
        print(sep2)

        # ---- Difficulty Breakdown ----
        if diff_total:
            print(f"\n  Accuracy by difficulty:")
            for tier in ['Easy', 'Medium', 'Hard']:
                if tier in diff_total and diff_total[tier] > 0:
                    tier_acc = diff_correct[tier] / diff_total[tier]
                    marker = "✓" if tier_acc > 0.5 else "✗"
                    print(f"    {marker} {tier:6s} ({diff_total[tier]:3d}): {diff_correct[tier]:2d}/{diff_total[tier]} ({tier_acc*100:5.1f}%)")
            print(sep2)

        # ---- Throughput Summary ----
        req_per_sec = total_api_calls / elapsed_total if elapsed_total > 0 else 0
        avg_latency = total_api_time / total_api_calls if total_api_calls > 0 else 0
        print(f"\n  Throughput:")
        print(f"    Requests:      {total_api_calls}")
        print(f"    Avg latency:   {avg_latency:.2f}s")
        print(f"    Rate:          {req_per_sec:.2f} req/s")
        print(sep2)

        # ---- Response Sampling (5 random) ----
        if os.path.exists(csv_filename):
            rows = []
            with open(csv_filename, 'r') as csvfile:
                reader = csv.reader(csvfile)
                header = next(reader)
                for row in reader:
                    if len(row) >= 6:
                        rows.append(row)
            # Filter out question 69 (skipped) and refusals
            valid_rows = [r for r in rows if r[0] != '69' and r[3] != "Couldn't find an answer choice!"]
            num_samples = min(5, len(valid_rows))
            if num_samples > 0:
                sampled = random.sample(valid_rows, num_samples)
                sampled.sort(key=lambda r: int(r[0]))
                print(f"\n  Sample responses ({num_samples}):")
                for r in sampled:
                    q_text = r[1][:80] + "..." if len(r[1]) > 80 else r[1]
                    status = "✓" if r[4] == 'True' else "✗"
                    print(f"    Q{r[0]} [{status}] Correct: {r[2]} | Model: {r[3]}")
                    print(f"      Question: {q_text}")
                print(sep2)

        # ---- Footer: file paths ----
        metadata_path = os.path.join(output_dir, "benchmark_metadata.txt")
        print(f"\n  Output files:")
        print(f"    CSV:      {csv_filename}")
        print(f"    Log:      {os.path.join(output_dir, os.path.basename(log_filename))}")
        print(f"    Outputs:  {os.path.join(output_dir, os.path.basename(outputs_filename))}")
        print(f"    Metadata: {os.path.join(output_dir, 'benchmark_metadata.txt')}")
        print(sep2)

        # Create metadata file
        self._create_metadata_file(output_dir, timestamp, system_info, final_accuracy, final_refusal_rate,
                                   len(examples), correct, refusals,
                                   diff_correct=diff_correct, diff_total=diff_total,
                                   console_logs=console_logs)

        return final_accuracy

    def _get_system_info(self):
        info = {
            "os": f"{platform.system()} {platform.version()}",
            "cpu": platform.processor(),
            "python": sys.version.split()[0],
        }
        try:
            result = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                                   capture_output=True, text=True, timeout=5)
            if result.returncode == 0:
                info["gpu"] = result.stdout.strip().split(",")[0]
                info["gpu_driver"] = result.stdout.strip().split(",")[1].strip()
        except (subprocess.TimeoutExpired, FileNotFoundError):
            info["gpu"] = "N/A"

        try:
            import torch
            info["pytorch"] = torch.__version__
        except ImportError:
            info["pytorch"] = "N/A"

        return info

    def _create_metadata_file(self, output_dir, timestamp, system_info, accuracy, refusal_rate, total, correct, refusals,
                              console_logs=None, diff_correct=None, diff_total=None):
        metadata_path = os.path.join(output_dir, "benchmark_metadata.txt")

        lines = []
        lines.append("=" * 70)
        lines.append(f"BENCHMARK METADATA — GPQA")
        lines.append("=" * 70)
        lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append(f"Output Dir: {os.path.abspath(output_dir)}")
        lines.append("")

        lines.append("-" * 70)
        lines.append("PARAMETERS")
        lines.append("-" * 70)
        lines.append(f"  model_name: {self.model_name}")
        lines.append(f"  prompt_type: {self.prompt_type}")
        lines.append(f"  data_filename: {self.data_filename}")
        lines.append(f"  seed: {self.seed}")
        lines.append(f"  max_examples: {self.max_examples or 'all'}")
        lines.append(f"  call_type: {self.call_type}")
        lines.append(f"  base_output_dir: {self.base_output_dir}")
        lines.append(f"  timestamp: {timestamp}")
        lines.append("")

        if console_logs:
            lines.append("-" * 70)
            lines.append("CONSOLE LOGS")
            lines.append("-" * 70)
            for log_line in console_logs:
                lines.append(f"  {log_line}")
            lines.append("")

        lines.append("-" * 70)
        lines.append("RESULTS")
        lines.append("-" * 70)
        lines.append(f"  total_questions: {total}")
        lines.append(f"  correct: {correct}")
        lines.append(f"  accuracy: {accuracy:.6f} ({accuracy*100:.2f}%)")
        lines.append(f"  refusals: {refusals}")
        lines.append(f"  refusal_rate: {refusal_rate:.6f}")
        lines.append("")

        if diff_total:
            lines.append("-" * 70)
            lines.append("ACCURACY BY DIFFICULTY")
            lines.append("-" * 70)
            for tier in ['Easy', 'Medium', 'Hard']:
                if tier in diff_total and diff_total[tier] > 0:
                    tier_acc = diff_correct[tier] / diff_total[tier]
                    lines.append(f"  {tier}: {diff_correct[tier]}/{diff_total[tier]} ({tier_acc*100:.1f}%)")
            lines.append("")

        lines.append("-" * 70)
        lines.append("SYSTEM INFORMATION")
        lines.append("-" * 70)
        for key, value in system_info.items():
            lines.append(f"  {key.upper()}: {value}")
        lines.append("")

        lines.append("=" * 70)
        lines.append("END")
        lines.append("=" * 70)

        with open(metadata_path, 'w') as f:
            f.write("\n".join(lines) + "\n")


if __name__ == '__main__':
    fire.Fire(AnswerPredictor)
