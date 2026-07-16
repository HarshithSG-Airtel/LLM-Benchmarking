# Session Context: LLM Benchmarking Setup

## Date: 2026-07-13

## Comprehensive Notes

For detailed project notes, see **`PROJECT_NOTES.md`** which includes:
- Complete benchmark descriptions (RULER, HELMET, BFCL V4)
- Setup instructions and commands
- Output directory structures
- Known issues and fixes
- Next steps and future benchmarks

---

## What Was Done

### 1. Repository Structure
```
LLM-Benchmarking/
├── .env.local              # API key (VLLM_API_KEY)
├── PROJECT_NOTES.md        # Comprehensive project notes (NEW)
├── SESSION_CONTEXT.md      # This file
├── BUGS.md                 # Known issues
├── Makefile                # lm-eval entry point
├── benchmarks/
│   └── run_benchmark.py    # lm-eval wrapper with MLflow
├── eval_results/           # lm-eval output (RULER)
├── HELMET/                 # HELMET benchmark (setup complete)
│   ├── Makefile
│   ├── env/                # Python 3.11 venv
│   ├── output/             # Results: output/{model}/{task}/
│   └── data/               # Datasets (34GB, download required)
├── gorilla/                # BFCL V4 (cloned, setup complete)
│   └── berkeley-function-call-leaderboard/
│       ├── Makefile
│       ├── env/            # Python 3.11 venv
│       ├── result/         # Model responses
│       └── score/          # Evaluation scores
└── venv_bench/            # Python 3.11 venv (lm-eval)
```

### 2. Makefile Targets

**MMLU-Pro (existing):**
- `make run-ornith` — Run MMLU-Pro on Ornith-1.0-35B
- `make compare-mmlu` — Compare + log to MLflow
- `make view-results` — Browse wrong answers

**GPQA (existing):**
- `make run-gpqa-ornith-zs` — GPQA zero-shot
- `make run-gpqa-ornith-cot` — GPQA chain-of-thought
- `make compare-gpqa` — Compare + log to MLflow

**lm-eval benchmarks:**
- `make run-bench-mmlu` — MMLU
- `make run-bench-arc` — ARC Easy + Challenge
- `make run-bench-hellaswag` — HellaSwag
- `make run-bench-winogrande` — Winogrande
- `make run-bench-truthfulqa` — TruthfulQA
- `make run-bench-humaneval` — HumanEval
- `make run-bench-gsm8k` — GSM8K
- `make run-bench-math` — Hendrycks Math
- `make run-bench-bbh` — Big-Bench Hard
- `make run-bench-drop` — DROP
- `make run-bench-copa` — COPA
- `make run-bench-boolq` — BoolQ
- `make run-bench-gpqa-diamond` — GPQA Diamond (needs HF_TOKEN)
- `make run-bench-gpqa-main` — GPQA Main (needs HF_TOKEN)
- `make run-bench-ruler` — RULER

**Performance Profile (TTFT / Throughput):**
- `make profile-ttft-ornith` — Single config (512/512, rates 1-32 req/s)
- `make profile-ttft-ornith-sweep` — Multi config sweep (256-1024 input, 256-512 output)
- `make view-profile` — Browse results

### 3. Key Configuration

**API Key:**
```bash
# In .env.local
VLLM_API_KEY=sk-wiXjtW5QKPnsUDaRacZjtA
```

**vLLM Server:**
```
http://ds-poc-debian-core-04.prd.adl.internal:4100/v1
```

**Available Models:**
- `Ornith-1.0-35B`
- `qwen-3.6-27b`
- `qwen-3.6-27b-no-thinking`
- `Qwen/Qwen3.5-9B`

**MLflow:**
- Tracking URI: `http://gcp-prd-ds-mlflow.prd.wynk.internal/`
- Experiment (lm-eval): `LLM-Benchmarking`
- Experiment (GPQA): `LLM-Benchmarking-GPQA`

### 4. Known Issues (see BUGS.md)

1. **GPQA requires HF_TOKEN** — dataset is gated on HuggingFace. Set `HF_TOKEN` env var before running.
2. **Loglikelihood tasks incompatible** — Most MC tasks (MMLU, ARC, BoolQ, COPA) use loglikelihood which requires OpenAI's `/completions` endpoint. Your vLLM uses `/chat/completions`. Workaround: Use generate_until tasks (GSM8K, HumanEval) or patch task configs.
3. **Tokenizer compatibility** — Fixed with `tokenizer_backend=None`

### 5. Next Steps for New Session

1. **RULER working** — Tested successfully (58.3% accuracy on qa_squad at 4096 seq length)
2. **Provide HF_TOKEN** — unblock GPQA Diamond/Main
3. **Create custom task configs** for:
   - MMLU-Pro (10-choice, not in lm-eval)
   - BenchmarkMT, Bench-HiB, FCL v4, LiveCodeBench, v6, MM-Telco
   - TTFT/Throughput, ProfileRULER, HELMET, SWE-Bench Pro
4. **Fix loglikelihood tasks** — patch lm-eval or create custom configs

### 6. Commands to Start New Session

```bash
cd /home/B0336827/GitWork/LLM-Benchmarking

# Test RULER (should work)
make run-bench-ruler

# Test GPQA (needs HF token)
export HF_TOKEN="your-token"
make run-bench-gpqa-diamond

# Run any benchmark
make run-bench-mmlu
make run-bench-arc
```

### 7. Test Results (2026-07-13)

| Task | Status | Notes |
|---|---|---|
| `gpqa_diamond_zeroshot` | ❌ | Needs HF_TOKEN (gated dataset) |
| `ruler_qa_squad` | ✅ | Fixed tokenizer bug, 58.3% accuracy at 4096 seq |
| `mmlu_anatomy` | ❌ | Uses loglikelihood (incompatible) |
| `arc_easy` | ❌ | Uses loglikelihood (incompatible) |
| `copa` | ❌ | Uses loglikelihood (incompatible) |
| `gsm8k` | ❌ | API key issue with openai-completions |

**Conclusion:** Most lm-eval tasks are incompatible with chat-based vLLM without patching. Need to either:
1. Use `vllm` model type (requires installing vLLM in venv_bench)
2. Patch task configs to use `generate_until` instead of `loglikelihood`
3. Use custom task configs

### 8. TTFT/Throughput Profile Results (2026-07-14)

Ornith-1.0-35B on GPQA main (512 input / 512 output tokens):

| Rate (req/s) | TTFT (ms) | Throughput (tok/s) | TPOT (ms) | E2E (ms) |
|-------------|-----------|-------------------|-----------|----------|
| 1 | 114.5 | 6838.7 | 14.3 | 7487 |
| 2 | 282.8 | 4331.2 | 22.5 | 11821 |
| 4 | 4147.3 | 2720.2 | 28.6 | 18822 |
| 8 | 6885.3 | 2127.4 | 33.4 | 24067 |
| 16 | 9015.1 | 1911.7 | 34.6 | 26782 |
| 32 | 9818.2 | 1869.4 | 34.2 | 27389 |

**Notes:**
- TTFT scales linearly with request rate (114ms → 9.8s)
- Throughput drops ~3.7x under load (6839 → 1869 tok/s)
- TPOT/ITL degrades 2.4x under load (14ms → 34ms)
- 0 failures across all 600 requests
- GenAI-Perf (NVIDIA) not compatible with plain vLLM API — use `benchmarks/bench_perf.py` instead

### 9. Files to Review

- `BUGS.md` — All known issues
- `benchmarks/run_benchmark.py` — lm-eval wrapper
- `Makefile` — All benchmark targets
- `compare_mmlu.py` — MMLU-Pro comparison
- `compare_gpqa.py` — GPQA comparison
- `benchmarks/bench_perf.py` — TTFT/Throughput benchmark (async aiohttp)
- `benchmarks/bench_perf_genai.py` — GenAI-Perf wrapper (placeholder, not compatible with plain vLLM)

### 9. HELMET Benchmark (New!)

**Location:** `HELMET/` directory

**Setup:**
```bash
cd HELMET
make setup           # Install dependencies
make download-data   # Download 34GB dataset
```

**Run Benchmarks:**
```bash
make run-all         # Run all 8 tasks
make run-cite        # Specific task
make view-results    # View results
```

**Available Tasks:**
- `cite` - ALCE Citation (ASQA, QAMPARI)
- `longqa` - Long QA (NarrativeQA, QASPER, ELI5, QFSum)
- `summ` - Summarization (MultiLexSum, QASPER, ELI5)
- `icl` - In-Context Learning (2000MultiWOZ, CLUTRR, bAbI)
- `rag` - RAG (PopQA, TriviaQA, HotpotQA)
- `rerank` - Passage Re-ranking (MS MARCO)
- `recall` - Recall (Needle In A Haystack variants)
- `niah` - Needle In A Haystack

**Output:** `HELMET/output/{model_name}/{task}/` (separate dirs per task)

**MLflow:** Integrated, tracking at `http://gcp-prd-ds-mlflow.prd.wynk.internal/`

---

### 10. BFCL V4 Benchmark (New!)

**Location:** `gorilla/berkeley-function-call-leaderboard/`

**Status:** ✅ Working with custom evaluator

**Setup:**
```bash
cd gorilla/berkeley-function-call-leaderboard
make setup           # Install BFCL package
```

**Makefile Workflow:**
```bash
cd gorilla/berkeley-function-call-leaderboard

# Generate + evaluate all non-agentic categories (~700 entries, ~1h)
make run-all

# Run agentic categories (requires SerpAPI key)
make run-agentic

# Re-evaluate existing results
make evaluate-all

# Compare across models (from parent project)
make compare

# View results
make view-results
```

**Categories (13 total in run-all):**
- **Non-live (3):** simple_python, parallel, multiple
- **Live (6):** live_simple, live_parallel, live_multiple, live_parallel_multiple, live_relevance, live_irrelevance
- **Multi-turn (4):** multi_turn_base, multi_turn_miss_func, multi_turn_miss_param, multi_turn_long_context
- **Agentic (5, requires SerpAPI):** web_search_base, web_search_no_snippet, memory_kv, memory_vector, memory_rec_sum

**Custom Evaluator:**
- File: `bfcl_eval_custom_evaluator.py`
- Inspired by GPQA/MMLU-Pro pattern (regex extraction, flexible comparison)
- No AST parsing, no dynamic execution
- Handles OSS model output formats

**Output Structure:**
```
eval_results/bfcl_v4/Ornith-1.0-35B/
    BFCL_v4_simple_python_score.json
    BFCL_v4_parallel_score.json
    ...
    BFCL_v4_overall_leaderboard.json
    data_overall.csv
```

**How Results Are Generated:**
1. `bfcl generate` sends prompts to vLLM via OpenAI-compatible API
2. Model outputs function calls (structured as `[{"func": "json_args"}]`)
3. Custom evaluator reads BFCL test JSONs + model result JSONs
4. Extracts function calls using regex (no AST parsing)
5. Compares against ground truth (flexible matching)
6. Computes accuracy per category and overall

**MLflow:** Results logged via `compare_bfcl.py` to experiment `LLM-Benchmarking`

**Debug Targets (2026-07-14):**
- `make debug-run-simple-python` — Run + debug simple_python
- `make debug-run-parallel` — Run + debug parallel
- `make debug-run-multiple` — Run + debug multiple
- `make debug-run-multi-turn-base` — Run + debug multi_turn_base
- `make debug-run-multi-turn-miss-func` — Run + debug multi_turn_miss_func
- `make debug-run-multi-turn-miss-param` — Run + debug multi_turn_miss_param
- `make debug-run-multi-turn-long-context` — Run + debug multi_turn_long_context

Each debug target runs the benchmark and saves `bfcl_debug_results.json` + `bfcl_debug_summary.txt` to `eval_results/BFCL V4/ORNITH-1.0-35B/debug/` with sample failures showing model predictions vs expected answers.

**Known Issues:**
1. Live categories (`live_*`) require external API access (Uber, weather, etc.) — SKIPPED
2. Low accuracy on parallel/multi-turn tasks (1-4.5%) — likely due to output format mismatch
3. Custom evaluator bug fixed: `filtered_ids` UnboundLocalError in web_search/memory filtering

---

## Benchmark Ranking by Estimated Runtime

| Rank | Benchmark | Est. Time | Notes |
|------|-----------|-----------|-------|
| 1 | **RULER** | 2-5 min | Small dataset (~100 questions) |
| 2 | **TTFT/Throughput** | 5-10 min | 6 rates × ~100 prompts |
| 3 | **MM-TelcoBench** | 10-30 min | Depends on task (MCQ fast, open-ended slow) |
| 4 | **GPQA** | 15-30 min | ~500 questions |
| 5 | **HELMET** | 30-60 min | 6 working tasks (long_qa/summ broken) |
| 6 | **MMLU-Pro** | 30-60 min | 12k+ questions, 14 domains |
| 7 | **BFCL V4** | 60-90 min | ~700 function call entries |

**Quickest:** RULER (2-5 min) — good for quick sanity checks  
**Slowest:** BFCL V4 (60-90 min) — function calling evaluation takes time