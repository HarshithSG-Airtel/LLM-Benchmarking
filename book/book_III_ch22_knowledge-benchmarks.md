# Chapter 22: Knowledge Benchmarks — MMLU-Pro, GPQA, and Reasoning

---

## Testing What the Model Knows

MMLU-Pro and GPQA test factual knowledge — can the model answer graduate-level questions correctly? These benchmarks measure the model's internal knowledge base, not its attention or reasoning.

If long-context benchmarks measure how much a model can hold (Chapter 21), knowledge benchmarks measure what it knows. If function calling benchmarks measure how a model can act, knowledge benchmarks measure what it remembers.

---

## MMLU-Pro

MMLU-Pro (Wang et al., 2024) is the upgraded version of the original MMLU benchmark. Key improvements:
- **10-choice format:** Original MMLU had 4 choices. MMLU-Pro has 10, making random guessing 10% instead of 25%.
- **12K questions:** Across 14 domains (math, science, social science, humanities).
- **Difficulty-calibrated:** Questions selected for higher discrimination.
- **Contamination-checked:** Questions vetted against pretraining data.

Our MMLU-Pro evaluation uses a custom API-based evaluator from `MMLU-Pro/evaluate_from_apiX.py`. It calls the vLLM server for each question, parses the response, and scores against expected answers.

The leaderboard (from `MMLU-Pro/README.md`) shows:
| Model | MMLU-Pro |
|-------|----------|
| Claude-3.5-Sonnet | 76.12% |
| GPT-4 | 70+ |
| Llama-3-70B | ~60 |

---

## GPQA

GPQA (Rein et al., 2023) tests graduate-level knowledge in physics, chemistry, and biology. The "Google-proof" designation means questions can't be answered by a simple web search — you need deep domain knowledge.

GPQA has 4 subsets:
- **Diamond:** 9.4K curated questions, graduate-level, official evaluation set.
- **Main:** 142 questions, expert-level.
- **Extended:** 26K questions.
- **Experts subset:** 9K questions.

Our GPQA setup runs zero-shot, 5-shot, self-consistency, and chain-of-thought baseline prompts. The results are tracked in MLflow under the `LLM-Benchmarking-GPQA` experiment.

GPQA has its own bugs (from BUGS.md):
- **#14:** Cache hit produced false results (completing in 4 seconds). Fixed by `--overwrite_cache True`.
- **#15:** Parser rejected 140/448 CoT responses ("Couldn't find an answer choice!"). Fixed by adding 13 regex patterns.
- **#16:** Corrupted pickle cache (`EOFError`). Fixed with try/except.

---

## BFCL V4: Function Calling

BFCL V4 (Function Call Leaderboard, Gorilla project) evaluates a model's ability to generate correct function calls. It's a functional capability benchmark, not a factual knowledge benchmark.

BFCL V4 has 13 categories:
- **Non-live (3):** simple_python, parallel, multiple
- **Live (6):** live_simple, live_parallel, live_multiple, etc.
- **Multi-turn (4):** multi_turn_base, multi_turn_miss_func, multi_turn_miss_param, long_context
- **Agentic (5):** web_search_base, memory_kv, memory_vector, etc.

Our setup uses a custom evaluator (`bfcl_eval_custom_evaluator.py`) with regex-based extraction instead of AST parsing, because oss model formats don't always produce valid Python function calls. The results go to `eval_results/BFCL_V4/`.

BUGS.md documents: live categories fail (no external API access, #6), low accuracy on parallel/multi-turn (format mismatch), and verbose log clutter (fixed, #6 in BUGS.md v2).

---

## Parser Challenges

Knowledge benchmarks with CoT (Chain-of-Thought) responses present a parsing challenge. The model generates 2000-4000 characters of reasoning before reaching the answer. The parser must extract the answer from this wall of text.

Our GPQA parser needed 13 regex patterns (BUGS.md #15):
1. `answer is (X)`
2. `Answer: (X)`
3. `answer: (X)`
4. `answer (X)`
5. `(X)`
6. `The correct answer is (X)`
7. `The correct answer is X` (no parens)
8. `Option X`
9. `answer: X`
10. Last 200-chars fallback (search final characters for single letter)
11. `(exocyclic double bond)` — multi-char content obscuring answers
12. `X.` (trailing period)
13. Fallback: first parenthesized single letter

The parser challenge is a real-world engineering problem. Benchmarks assume the model produces a clean answer. Real models produce messy, verbose, human-like responses. The parser is the bridge between the model's output and the benchmark's scoring function.

---

**📊 Real-World Numbers — Our Benchmark Timings**

From SESSION_CONTEXT.md:

| Benchmark | Est. Time | Samples | Per-Sample Time |
|-----------|-----------|---------|-----------------|
| RULER | 2-5 min | ~100 | 2-3s |
| GPQA | 15-30 min | ~447 | 2-4s |
| HELMET | 30-60 min | varies | varies |
| MMLU-Pro | 30-60 min | 12K | 1.5-3s |
| BFCL V4 | 60-90 min | ~700 | 5-8s |

**Note:** These are our estimates from the project setup. Actual times depend on server load and model throughput. The `--overwrite_cache True` fix (BUGS.md #14) was critical for GPQA — without it, cached results completed in 4 seconds instead of 20 minutes.

---

**🏛️ Historical Sidebar — The Original MMLU: The Benchmark Everyone Hates but Uses**

MMLU (Massive Multitask Language Understanding, Hendrycks et al., 2020) was created at UC Berkeley with 57 tasks covering high school to graduate level across STEM and humanities. It quickly became the standard benchmark because it was comprehensive, accessible, and well-documented.

The criticism is relentless. MMLU questions are too easy (many are trivia). Contamination is rampant (models memorize questions from pretraining data). The 4-choice format makes random guessing 25%. The scoring methodology is too forgiving.

Yet almost every model paper includes MMLU results. Why? Because it's the common reference point. You need MMLU numbers to compare your model to others. It's the "common test" that everyone takes, even if everyone complains about it.

MMLU-Pro fixes some of these issues (10 choices, contamination checked, difficult) while maintaining backward compatibility. It's the natural evolution: the benchmark gets harder as models get better.

---

**⚡ The Bug Connection — GPQA Cache Hit (BUGS.md #14)**

BUGS.md #14 documented a GPQA benchmark that completed in 4 seconds with "4749 it/s" throughput. The model should have taken 20 minutes (447 questions × 0.86s/question). The root cause: `run_baseline.py` loaded `cache_{model}.pkl` at startup and skipped all API calls when the cache was warm.

This is a caching bug — the benchmark reported correct-looking results because the cache contained results from a previous run. The model didn't generate anything. The scores were old. The 4-second "benchmark" was a 4-second dictionary lookup.

The fix: `--overwrite_cache True` in all GPQA Makefile targets. The benchmark now always calls the model, even if a cache file exists. The extra 20 minutes per run is worth the integrity.

This is another form of silent corruption — like the `pbar.update()` double-count and the chat template override. The benchmark produces valid-looking numbers, but the numbers are misleading. In all three cases, the system didn't crash. It just told a lie.

---

## What Comes Next

Chapter 23 examines the benchmarking arms race — how Goodhart's Law applies to AI benchmarks, contamination, and the rotation cycle. Chapter 24 covers RLHF. Chapter 25 covers cloud GPU economics. Chapter 26 covers open-source vs proprietary models.

---

## References

- MMLU-Pro — Wang, Ma, Zhang et al. (2024)
- GPQA — Rein, Hou, Stickland et al. (2023)
- MMLU — Hendrycks et al. (2020)
- BFCL V4 — gorilla/berkeley-function-call-leaderboard
- `MMLU-Pro/README.md` — leaderboard scores
- `gpqa/README.md` — GPQA dataset details
- SESSION_CONTEXT.md — benchmark timing table
- BUGS.md entries #14, #15, #16 — GPQA bugs and fixes
