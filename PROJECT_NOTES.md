# LLM Benchmarking Project - Comprehensive Notes

## Project Overview

This project establishes a comprehensive benchmarking infrastructure for evaluating Large Language Models (LLMs) across multiple capabilities:
- **Long-context understanding** (RULER, HELMET)
- **Function/tool calling** (BFCL V4 via Gorilla repo)
- **Reasoning and QA** (GPQA, MMLU-Pro)
- **Throughput/Performance** (TTFT)
- **Telecom QA** (MM-TelcoBench)

All benchmarks use a consistent vLLM endpoint for fair comparison and log results to MLflow for tracking.

---

## Consolidated Makefile Plan (2026-07-22)

### Overview
Consolidating all benchmark commands into a single parent Makefile with consistent naming scheme.

### Naming Convention
- **Terminal logs:** `eval_results/run_logs/<command>_<model>_<timestamp>.log`
- **Benchmark outputs:** `eval_results/<benchmark_name>/<command>_<model>_<timestamp>/`

### Command Structure

**Master Command:**
- `make run-all` — Runs all 7 benchmarks sequentially

**Individual Benchmarks:**
- `make run-bfclv4` — BFCL V4 (with sub-benchmarks)
- `make run-ttft` — TTFT/Throughput profiling (single command)
- `make run-gpqa` — GPQA (with sub-benchmarks)
- `make run-ruler` — RULER (with sub-benchmarks — blocked until stability fixed)
- `make run-mmtelco` — MM-TelcoBench (with sub-benchmarks)
- `make run-helmet` — HELMET (with sub-benchmarks)
- `make run-mmlupro` — MMLU-Pro (single command)

### Sub-Benchmark Commands

**BFCL V4 (7 sub-benchmarks):**
- `run-bfclv4-simple-python`
- `run-bfclv4-parallel`
- `run-bfclv4-multiple`
- `run-bfclv4-multi-turn-base`
- `run-bfclv4-multi-turn-miss-func`
- `run-bfclv4-multi-turn-miss-param`
- `run-bfclv4-multi-turn-long-context`

**GPQA (5 prompt types):**
- `run-gpqa-zero-shot` (currently used)
- `run-gpqa-few-shot`
- `run-gpqa-self-consistency`
- `run-gpqa-retrieval`
- `run-gpqa-retrieval-content`

**MM-TelcoBench (10 tasks — 3 skipped):**
- `run-mmtelco-5g-faults-mcq`
- `run-mmtelco-mcq`
- `run-mmtelco-long-qa`
- `run-mmtelco-long-qa-v2`
- `run-mmtelco-blog-qa`
- `run-mmtelco-ner-type`
- `run-mmtelco-pcap-filter`
- `run-mmtelco-image-mcq`
- `run-mmtelco-image-qa`
- `run-mmtelco-image-caption`
- **Skipped:** `info_retrieval`, `image_classification`, `image_retrieval`

**HELMET (8 sub-benchmarks):**
- `run-helmet-citation`
- `run-helmet-longqa`
- `run-helmet-summ`
- `run-helmet-icl`
- `run-helmet-rag`
- `run-helmet-rerank`
- `run-helmet-recall`
- `run-helmet-niah`

**MMLU-Pro (single command):**
- `run-mmlupro`
- Future: Could expand to 64 subjects

### Output Directory Issues
- **BFCL V4:** Currently outputs to `gorilla/berkeley-function-call-leaderboard/eval_results/` — needs to be `eval_results/`
- **HELMET:** Currently outputs to `HELMET/eval_results/` — needs to be `eval_results/`

### Known Issues
- **RULER:** Stability issues — needs fixing before sub-benchmark implementation
- **GPQA Diamond vs Main:** Need to verify which dataset is standard

---

## Infrastructure

### Virtual Environments

| Environment | Location | Python | Purpose |
|------------|----------|--------|---------|
| `venv_bench/` | `/home/B0336827/GitWork/LLM-Benchmarking/venv_bench/` | 3.11 | lm-eval framework (RULER) |
| `HELMET/env/` | `/home/B0336827/GitWork/LLM-Benchmarking/HELMET/env/` | 3.11 | HELMET benchmark |
| `gorilla/env/` | `/home/B0336827/GitWork/LLM-Benchmarking/gorilla/berkeley-function-call-leaderboard/env/` | 3.11 | BFCL V4 |
| `gpqa/venv/` | `/home/B0336827/GitWork/LLM-Benchmarking/gpqa/venv/` | 3.9 | GPQA baseline |

### MLflow Integration

- **Tracking URI:** `http://gcp-prd-ds-mlflow.prd.wynk.internal/`
- **Experiments:**
  - `LLM-Benchmarking` - lm-eval (RULER) results
  - `HELMET-Benchmarking` - HELMET results
  - (BFCL V4, MMLU-Pro, GPQA to be integrated)
- **Logs:** Model parameters, metrics, output artifacts, inference logs

### vLLM Configuration

**Endpoint:** `http://ds-poc-debian-core-04.prd.adl.internal:4100/v1`
**API Key:** From `.env.local` (`VLLM_API_KEY=<VLLM_API_KEY from .env.local>`)
**Primary Model:** `Ornith-1.0-35B`

---

## What is Gorilla?

**Gorilla** is a UC Berkeley project (https://github.com/ShishirPatil/gorilla) that focuses on enabling LLMs to use tools/APIs. It has multiple components:

| Component | Description | Location in Repo |
|-----------|-------------|------------------|
| **BFCL** | Berkeley Function Calling Leaderboard | `berkeley-function-call-leaderboard/` |
| **OpenFunctions** | Function calling models | `openfunctions/` |
| **Agent Arena** | Agent comparison platform | `agent-arena/` |
| **GoEx** | Execution engine for LLM actions | `goex/` |
| **RAFT** | Retrieval-Augmented Fine-tuning | `raft/` |
| **APIBench** | Large-scale API dataset | `data/` |

**We only need BFCL V4** for function calling evaluation. The rest of the Gorilla repo is not relevant to our current benchmarking needs.

---

## Benchmarks Implemented

### 1. RULER (lm-eval framework)

**What:** Tests long-context understanding with QA tasks at various sequence lengths.

**Repository:** Built into `venv_bench/lib/python3.11/site-packages/lm_eval/tasks/ruler/`

**Status:** ✅ Working

**Tasks:**
- `ruler_qa_squad` - SQuAD v2.0 QA
- `ruler_qa_hotpot` - HotpotQA
- `ruler_niah_*` - Needle In A Haystack variants (13 total)
- `ruler_vt` - Variation Tracing
- `ruler_cwe` - Common Word Extraction
- `ruler_fwe` - Frequent Word Extraction

**Command:**
```bash
make run-bench-ruler
# Or specifically:
venv_bench/bin/python benchmarks/run_benchmark.py --model openai-completions \
  --model_args "base_url=http://ds-poc-debian-core-04.prd.adl.internal:4100/v1/completions,model=Ornith-1.0-35B" \
  --tasks ruler_qa_squad --output_path eval_results/ --model_name Ornith-1.0-35B
```

**Output:** `eval_results/Ornith-1.0-35B_{timestamp}.json`

**Score:** 58.3% accuracy on `ruler_qa_squad` at 4096 sequence length (3 samples)

**Fixes Applied:**
1. Removed `@cache` decorator from `get_tokenizer()` in `common_utils.py` (couldn't hash dict args)
2. Added dict-extraction logic for `model_args` (lm-eval passes dict, not string)
3. Made tokenizer optional with character-based fallback in `qa_utils.py`
4. Updated nccl library from 2.21.5 → 2.30.7 (fixed `ncclCommWindowDeregister` symbol)
5. Fixed Makefile: `base_url` instead of `api_base`, correct URL path (`/v1/completions`)
6. Set `OPENAI_API_KEY` environment variable for vLLM authentication

**Why RULER:**
- Industry-standard for testing context window utilization
- Tests model's ability to retrieve information from long documents
- Crucial for real-world applications (document analysis, code understanding, research)
- Evaluates at multiple sequence lengths (4096 to 131072)

---

### 2. HELMET (Huang et al., 2024)

**What:** Comprehensive long-context evaluation across 7 diverse task categories.

**Repository:** `/home/B0336827/GitWork/LLM-Benchmarking/HELMET/`

**Status:** ✅ Setup complete, ready to run

**Paper:** https://arxiv.org/abs/2410.02694

**Tasks (8 categories):**
| Task | Description | Datasets |
|------|-------------|----------|
| `cite` | ALCE Citation | ASQA, QAMPARI |
| `longqa` | Long QA | NarrativeQA, QASPER, ELI5, QFSum |
| `summ` | Summarization | MultiLexSum, QASPER, ELI5 |
| `icl` | In-Context Learning | 2000MultiWOZ, CLUTRR, bAbI |
| `rag` | Retrieval-Augmented Generation | PopQA, TriviaQA, HotpotQA |
| `rerank` | Passage Re-ranking | MS MARCO |
| `recall` | Recall (Needle variants) | Multiple NIAH variants |
| `niah` | Needle In A Haystack | Standard NIAH |

**Commands:**
```bash
cd HELMET
make setup              # Install dependencies
make download-data      # Download 34GB dataset from HuggingFace
make run-all            # Run all 8 tasks
make run-cite           # Specific task: cite|longqa|summ|icl|rag|rerank|recall|niah
make view-results       # View aggregated results
```

**Output Structure:**
```
HELMET/output/Ornith-1.0-35B/
├── cite/
│   ├── cite.json              # Detailed per-sample results
│   └── cite.json.score        # Aggregated metrics
├── longqa/
├── summ/
├── icl/
├── rag/
├── rerank/
├── recall/
└── niah/
```

**Configuration:**
- Uses `--use_vllm_serving` flag
- Endpoint: `http://ds-poc-debian-core-04.prd.adl.internal:4100/v1`
- Chat template: Enabled (for instruction-tuned models)
- Temperature: 0.0 (greedy decoding)

**Why HELMET:**
- Most comprehensive long-context benchmark (7 task categories)
- Tests different lengths (8k to 128k tokens)
- Covers real-world scenarios (citation, RAG, summarization)
- Evaluates both retrieval and generation capabilities
- Application-centric design (not just synthetic tasks)

---

### 3. BFCL V4 (Berkeley Function Calling Leaderboard)

**What:** Industry-standard function/tool calling evaluation.

**Repository:** `/home/B0336827/GitWork/LLM-Benchmarking/gorilla/berkeley-function-call-leaderboard/`

**Status:** ✅ Working with custom evaluator

**Paper/Website:** https://gorilla.cs.berkeley.edu/leaderboard.html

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
```

**Test Categories (13 total in run-all):**

**Single-Turn (Non-Live):**
- `simple_python` - Simple Python function calls
- `parallel` - Multiple function calls in parallel
- `multiple` - Multiple function calls in sequence

**Single-Turn (Live):**
- `live_simple` - User-contributed simple calls
- `live_parallel` - User-contributed parallel calls
- `live_multiple` - User-contributed sequential calls
- `live_parallel_multiple` - Combined parallel/sequential
- `live_relevance` - Live API with relevant docs
- `live_irrelevance` - User-contributed irrelevance test

**Multi-Turn:**
- `multi_turn_base` - Base multi-turn conversations
- `multi_turn_miss_func` - Missing function detection
- `multi_turn_miss_param` - Missing parameter detection
- `multi_turn_long_context` - Multi-turn with long context

**Agentic (5, requires SerpAPI key):**
- `web_search_base` - Web search calls
- `web_search_no_snippet` - Web search without snippets
- `memory_kv` - Key-value memory backend
- `memory_vector` - Vector database memory backend
- `memory_rec_sum` - Recursive summarization memory backend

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
    BFCL_v4_multi_turn_base_score.json
    ...
    BFCL_v4_overall_leaderboard.json
    data_overall.csv
```

**Environment Variables:**
- `OPENAI_API_KEY` - vLLM API key (from `.env.local`)
- `OPENAI_BASE_URL` - vLLM endpoint (`http://ds-poc-debian-core-04.prd.adl.internal:4100/v1`)
- `SERPAPI_API_KEY` - Required for `web_search` agentic tests

**Known Issues:**
1. ✅ **Custom evaluator** - Use `bfcl_eval_custom_evaluator.py` instead of original BFCL eval
2. ⏳ **SerpAPI key** - Required for `web_search` agentic tests
3. ⏳ **Memory tasks** - Some models struggle with multi-turn memory (expected)
4. ✅ **MLflow integration** - Integrated via `compare_bfcl.py`

**How Results Are Generated:**
```
1. bfcl generate → sends prompts to vLLM, saves raw model output to result/
2. bfcl_eval_custom_evaluator.py → reads test JSONs + result JSONs
3. Regex extraction of function calls from model output
4. Flexible comparison against ground truth
5. Accuracy computed per category + overall leaderboard
6. compare_bfcl.py → aggregates results, logs to MLflow
```

---

### 4. MMLU-Pro (TIGER-Lab, 2024)

**What:** Enhanced multiple-choice benchmark with 10 answer choices (vs 4 in original MMLU).

**Repository:** `/home/B0336827/GitWork/LLM-Benchmarking/MMLU-Pro/`

**Status:** ⏳ Ready to run (needs setup)

**Paper:** https://arxiv.org/abs/2406.01574

**Description:**
- 12,000+ questions across 14 academic domains
- 10 answer choices per question (reduces random guess success from 25% to 10%)
- Domains: Biology, Business, Chemistry, CS, Economics, Engineering, Health, History, Law, Math, Philosophy, Physics, Psychology, Others
- Supports Chain-of-Thought (CoT) reasoning

**Commands:**
```bash
cd MMLU-Pro

# Using vLLM API (multi-threaded)
python evaluate_from_apiX.py \
  --url "http://ds-poc-debian-core-04.prd.adl.internal:4100/v1" \
  -m "Ornith-1.0-35B" \
  -n 8 \
  -o "eval_results/" \
  --retry 2 \
  --max_tokens 82000

# Using local model (requires GPU)
python evaluate_from_local.py --model_name "Ornith-1.0-35B"

# View wrong answers
python evalshowpro.py -r eval_results/
```

**Output:** `MMLU-Pro/eval_results/`

**Why MMLU-Pro:**
- **Academic Knowledge:** Tests broad knowledge across 14 domains
- **Reasoning:** 10 choices force deeper reasoning (not just pattern matching)
- **Robustness:** Less sensitive to prompt variations than original MMLU
- **Industry Standard:** Widely used for comparing model capabilities
- **Baseline:** Essential for understanding model knowledge breadth

**Next Steps:**
1. Run evaluation with vLLM endpoint
2. Compare accuracy across 14 domains
3. Test CoT vs direct answering
4. Log results to MLflow

---

### 5. GPQA (Rein et al., 2024)

**What:** Graduate-level Google-proof Q&A benchmark.

**Repository:** `/home/B0336827/GitWork/LLM-Benchmarking/gpqa/`

**Status:** ⚠️ Needs HF_TOKEN (gated dataset on HuggingFace)

**Paper:** https://arxiv.org/abs/2311.12022

**Description:**
- Graduate-level questions in Physics, Chemistry, Biology
- "Google-proof" - requires deep understanding, not just web search
- 4 answer choices per question
- Supports multiple prompt types: zero-shot, few-shot, chain-of-thought, retrieval

**Environment Setup:**
```bash
cd gpqa
source venv/bin/activate  # Python 3.9 venv
pip install -r requirements.txt
```

**Commands:**
```bash
cd gpqa

# Zero-shot evaluation (needs HF_TOKEN for dataset)
python baselines/run_baseline.py main \
  --model_name Ornith-1.0-35B \
  --data_filename dataset/gpqa_main.csv \
  --prompt_type zero_shot \
  --verbose

# Chain-of-thought
python baselines/run_baseline.py main \
  --model_name Ornith-1.0-35B \
  --data_filename dataset/gpqa_main.csv \
  --prompt_type chain_of_thought \
  --verbose

# All prompt types
for e in zero_shot 5_shot zero_shot_chain_of_thought chain_of_thought; do
  python baselines/run_baseline.py main \
    --model_name Ornith-1.0-35B \
    --data_filename dataset/gpqa_main.csv \
    --prompt_type $e \
    --verbose
done
```

**Output:** `eval_results/gpqa/{model}_{timestamp}/{prompt_type}/` (CSV, log, JSONL)

**Stuck Detection:**
- Python orchestrator kills process after 30 min of no output (stuck_idle_timeout)
- Wall-clock timeout is separate (e.g., 90000s for GPQA self-consistency, 1800s for others)
- Makefile no longer has a hard timeout — Python handles all process termination
- See `scripts/run_all_benchmarks.py:196` for stuck detection logic

**Progress Reporting:**
- Inner scripts emit `PROGRESS {current}/{total} {accuracy:.4f} {refusals}` to stdout every 5%
- Orchestrator parses these and includes accuracy/refusals in master log
- Format: `[GPQA 5-shot] 25% | 112/448 | Elapsed: 32m | ETA: 96m | Speed: 0.058it/s | Accuracy: 0.3013 | Refusals: 14/112`

**Known Issues:**
1. ⚠️ **HF_TOKEN Required:** Dataset is gated on HuggingFace
2. ⚠️ **Python 3.9:** Requires older Python version (venv already set up)
3. ⚠️ **OpenAI Model Names:** Scripts expect `gpt-4`, `gpt-3.5-turbo` (need to map to vLLM)

**Next Steps:**
1. Provide HF_TOKEN to unblock dataset download
2. Map OpenAI model names to vLLM endpoint
3. Run zero-shot and CoT evaluations
4. Compare accuracy across prompt types

---

## Project Structure

```
LLM-Benchmarking/
├── .env.local              # API keys (VLLM_API_KEY)
├── .gitignore
├── Makefile                # lm-eval entry point
├── SESSION_CONTEXT.md      # Session notes (old)
├── PROJECT_NOTES.md        # This file (comprehensive)
├── benchmarks/
│   └── run_benchmark.py    # lm-eval wrapper with MLflow
├── eval_results/           # lm-eval output (RULER)
│   └── Ornith-1.0-35B_*.json
├── MMLU-Pro/               # MMLU-Pro evaluation
│   ├── evaluate_from_apiX.py    # vLLM API evaluation
│   ├── evaluate_from_local.py   # Local model evaluation
│   ├── evalshowpro.py         # View wrong answers
│   ├── eval_results/          # Output directory
│   └── scripts/             # Example scripts
├── gpqa/                   # GPQA baseline
│   ├── venv/               # Python 3.9 venv
│   ├── dataset/            # GPQA datasets
│   ├── baselines/          # Evaluation scripts
│   └── baseline_results/   # Output directory
├── HELMET/                 # HELMET benchmark
│   ├── Makefile
│   ├── env/               # Python 3.11 venv
│   ├── output/            # Results: output/{model}/{task}/
│   ├── configs/           # Task configs (cite.yaml, etc.)
│   ├── data/              # Benchmark datasets (34GB, download)
│   ├── scripts/           # Download and eval scripts
│   ├── eval.py            # Main evaluation script
│   ├── model_utils.py     # Model handlers (VLLMModel, etc.)
│   ├── data.py            # Data loading
│   └── arguments.py       # CLI arguments
└── gorilla/                # BFCL V4 (cloned)
    └── berkeley-function-call-leaderboard/
        ├── Makefile
        ├── env/           # Python 3.11 venv
        ├── bfcl_eval/     # Main package
        │   ├── __main__.py        # CLI (bfcl generate/evaluate)
        │   ├── _llm_response_generation.py  # Generation logic
        │   ├── eval_checker/        # Evaluation logic
        │   │   ├── eval_runner.py   # Main runner
        │   │   ├── ast_eval/        # AST parsing & checking
        │   │   ├── multi_turn_eval/ # Multi-turn checking
        │   │   └── agentic_eval/    # Agentic checking
        │   ├── model_handler/       # Model handlers
        │   │   ├── base_handler.py  # Base class
        │   │   ├── api_inference/   # API models (OpenAI, Anthropic, etc.)
        │   │   └── local_inference/ # Local models (vLLM, SGLang)
        │   ├── data/              # Test datasets (JSON)
        │   │   ├── BFCL_v4_simple_python.json
        │   │   ├── BFCL_v4_parallel.json
        │   │   ├── BFCL_v4_multi_turn_base.json
        │   │   ├── BFCL_v4_web_search.json
        │   │   └── BFCL_v4_memory.json
        │   ├── constants/         # Configs
        │   │   ├── model_config.py    # Model definitions
        │   │   ├── category_mapping.py # Test categories
        │   │   └── eval_config.py     # Evaluation config
        │   └── utils.py         # Utilities
        ├── result/            # Model responses (generated)
        ├── score/             # Evaluation scores
        ├── README.md
        ├── TEST_CATEGORIES.md
        ├── SUPPORTED_MODELS.md
        ├── CHANGELOG.md
        └── pyproject.toml
└── venv_bench/             # lm-eval venv (Python 3.11)
```
│       │   ├── constants/         # Configs
│       │   │   ├── model_config.py    # Model definitions
│       │   │   ├── category_mapping.py # Test categories
│       │   │   └── eval_config.py     # Evaluation config
│       │   └── utils.py         # Utilities
│       ├── result/            # Model responses (generated)
│       ├── score/             # Evaluation scores
│       ├── README.md
│       ├── TEST_CATEGORIES.md
│       ├── SUPPORTED_MODELS.md
│       ├── CHANGELOG.md
│       └── pyproject.toml
└── venv_bench/             # lm-eval venv (Python 3.11)
```

---

## Commands Reference

### lm-eval (RULER)
```bash
cd /home/B0336827/GitWork/LLM-Benchmarking

make run-bench-ruler        # Run RULER benchmark
make view-results           # View results

# Or directly:
OPENAI_API_KEY=$(grep VLLM_API_KEY .env.local | cut -d= -f2) \
  venv_bench/bin/python benchmarks/run_benchmark.py \
  --model openai-completions \
  --model_args "base_url=http://ds-poc-debian-core-04.prd.adl.internal:4100/v1/completions,model=Ornith-1.0-35B" \
  --tasks ruler_qa_squad \
  --output_path eval_results/ \
  --model_name Ornith-1.0-35B \
  --limit 3
```

### HELMET
```bash
cd HELMET

make setup              # Install dependencies
make download-data      # Download 34GB dataset
make run-all            # Run all 8 tasks
make run-cite           # Specific task
make view-results       # View aggregated results

# Or directly:
source env/bin/activate
python eval.py \
  --config configs/cite.yaml \
  --model_name_or_path Ornith-1.0-35B \
  --output_dir output/Ornith-1.0-35B/cite \
  --use_vllm_serving \
  --endpoint_url http://ds-poc-debian-core-04.prd.adl.internal:4100/v1 \
  --api_key <VLLM_API_KEY from .env.local> \
  --use_chat_template true
```

### BFCL V4
```bash
cd gorilla/berkeley-function-call-leaderboard
source env/bin/activate

# Generate responses
bfcl generate --model ornith-1.0-35B \
  --test-category simple_python \
  --skip-server-setup

# Evaluate
bfcl evaluate --model ornith-1.0-35B \
  --test-category simple_python

# Run multiple categories
bfcl generate --model ornith-1.0-35B \
  --test-category simple_python parallel multi_turn web_search \
  --skip-server-setup
bfcl evaluate --model ornith-1.0-35B \
  --test-category simple_python parallel multi_turn web_search

# View leaderboard
bfcl scores

# List available models
bfcl models

# List test categories
bfcl test-categories
```

### MMLU-Pro
```bash
cd MMLU-Pro

# Using vLLM API (multi-threaded)
python evaluate_from_apiX.py \
  --url "http://ds-poc-debian-core-04.prd.adl.internal:4100/v1" \
  -m "Ornith-1.0-35B" \
  -n 8 \
  -o "eval_results/" \
  --retry 2 \
  --max_tokens 82000

# View wrong answers
python evalshowpro.py -r eval_results/
```

### GPQA
```bash
cd gpqa
source venv/bin/activate

# Zero-shot evaluation
python baselines/run_baseline.py main \
  --model_name Ornith-1.0-35B \
  --data_filename dataset/gpqa_main.csv \
  --prompt_type zero_shot \
  --verbose

# Chain-of-thought
python baselines/run_baseline.py main \
  --model_name Ornith-1.0-35B \
  --data_filename dataset/gpqa_main.csv \
  --prompt_type chain_of_thought \
  --verbose
```

---

## Known Issues & Fixes

### lm-eval (RULER)
1. ✅ **Tokenizer dict bug** - Fixed by removing `@cache` and adding dict-extraction
2. ✅ **nccl library** - Updated from 2.21.5 → 2.30.7
3. ✅ **API key parsing** - Fixed `api_base` → `base_url`, added `OPENAI_API_KEY` env var
4. ⚠️ **MLflow logging** - Minor error (missing `google.cloud.storage`), doesn't affect benchmark

### HELMET
1. ⏳ **Data download** - 34GB, requires network access to HuggingFace
2. ⏳ **vLLM compatibility** - Test with `--use_vllm_serving` flag
3. ⏳ **Model-based eval** - Requires GPT-4o API key for LongQA/Summ evaluation

### BFCL V4
1. ✅ **Custom evaluator** - Use `bfcl_eval_custom_evaluator.py` instead of original BFCL eval
2. ⏳ **SerpAPI key** - Required for `web_search` agentic tests (sign up at serpapi.com)
3. ⏳ **Memory tasks** - Some models struggle with multi-turn memory (expected, valid result)
4. ✅ **MLflow integration** - Integrated via `compare_bfcl.py`
5. ✅ **Makefile workflow** - `make run-all`, `make compare` from parent project
6. ✅ **Debug script field names** - Fixed `bfcl_debug.py` to use correct field names (`id`, `error`) from BFCL score format

**Known Bug #1: bfcl_debug.py Wrong Field Names** (Fixed 2026-07-15)

**Issue:** The debug script (`gorilla/berkeley-function-call-leaderboard/bfcl_debug.py`) was looking for non-existent fields `question`, `model_result`, `expected` in the failure samples. This caused all debug output to show "N/A" instead of actual error messages.

**Root Cause:** The BFCL custom evaluator saves errors in this format:
```python
{"id": entry_id, "error": error_msg}
```
Where `error_msg` is a human-readable message like:
```
"Invalid value for parameter 'artist': got 'Taylor Swift', expected one of ['Maroon 5']."
```

But `bfcl_debug.py:132-134` was looking for:
```python
fail.get('question', 'N/A')
fail.get('model_result', 'N/A')
fail.get('expected', 'N/A')
```

**Fix:** Changed to use actual field names:
```python
entry_id = fail.get("id", "unknown")
error_msg = fail.get("error", "unknown error")
f.write(f"    [{i+1}] Entry: {entry_id}\n")
f.write(f"        Error: {error_msg[:200]}\n\n")
```

**Why This Happened:** The debug script was written with assumptions about the error format that didn't match the actual BFCL score file structure. The evaluator doesn't store the original question or model prediction separately — it only stores the evaluation error message which contains both the expected and actual values.

**How Results Are Generated:**
```
1. bfcl generate → sends prompts to vLLM, saves raw model output to result/
2. bfcl_eval_custom_evaluator.py → reads test JSONs + result JSONs
3. Regex extraction of function calls from model output
4. Flexible comparison against ground truth
5. Accuracy computed per category + overall leaderboard
6. compare_bfcl.py → aggregates results, logs to MLflow
```

### MMLU-Pro
1. ⏳ **Multi-threading** - Uses `evaluate_from_apiX.py` for parallel evaluation
2. ⏳ **Max tokens** - Set `--max_tokens 82000` for CoT reasoning
3. ⏳ **MLflow integration** - Not yet integrated (to be done)

### GPQA
1. ⚠️ **HF_TOKEN Required** - Dataset is gated on HuggingFace (https://huggingface.co/datasets/idavidrein/gpqa)
2. ⚠️ **Python 3.9** - Requires older Python version (venv already set up at `gpqa/venv/`)
3. ⚠️ **Model name mapping** - Scripts expect `gpt-4`, `gpt-3.5-turbo` (need to map to vLLM)
4. ⚠️ **MLflow integration** - Not yet integrated (to be done)
5. ✅ **Self-Consistency Optimization** - Reduced `SELF_CONSISTENCY_SAMPLES` from 20→5 and `max_tokens` from 1000→500 in `baselines/utils.py` and `baselines/closed_book.py` and `baselines/run_baseline.py`. Runtime reduced from ~10 hours to ~2.5 hours. Self-consistency generates 5 samples per example with temperature=0.7, then uses majority voting to select the final answer.

---

## Next Steps

### Immediate (This Session)
1. ✅ Clone BFCL V4 repo
2. ✅ Set up venv and install package
3. ✅ Custom BFCL V4 evaluator (simplified, GPQA-style)
4. ✅ MLflow integration for BFCL V4 (`compare_bfcl.py`)
5. ✅ Dedicated BFCL Makefile (`gorilla/berkeley-function-call-leaderboard/Makefile`)
6. ⏳ Run `make run-all` in BFCL directory (non_live + live + multi_turn)
7. ⏳ Run `make run-agentic` if SerpAPI key available
8. ⏳ Compare results across models with `python compare_bfcl.py eval_results/bfcl_v4/`
9. ⏳ Run MMLU-Pro evaluation (12k+ questions, 14 domains)
10. ⏳ Provide HF_TOKEN for GPQA (gated dataset)

### Short-Term (Next Session)
1. ✅ Run full BFCL V4 evaluation (non_live + live + multi_turn) using `make run-all`
2. ⏳ Run agentic categories with `make run-agentic` (needs SerpAPI key)
3. ⏳ Compare BFCL V4 results across models using `python compare_bfcl.py eval_results/bfcl_v4/`
4. Run MMLU-Pro with vLLM endpoint
5. Run GPQA zero-shot and CoT evaluations (after HF_TOKEN)
6. Compare results across RULER, HELMET, BFCL, MMLU-Pro, GPQA
7. Identify model strengths/weaknesses across all benchmarks

### Medium-Term (Future)
1. **HELMET model-based eval** - GPT-4o evaluation for LongQA/Summ
2. **BenchmarkMT** - Multilingual tasks
3. **FCL v4** - Function Calling Leaderboard (different from BFCL)
4. **LiveCodeBench** - Code generation
5. **TTFT/Throughput profiling** - Latency benchmarks
6. **SWE-Bench Pro** - Software engineering tasks
7. **BenchmarkHiB** - Hindi benchmarks (if product need arises)

### Long-Term (If Product Needs Arise)
1. **BFCL-Hi** - Hindi-specific function calling
2. **Domain-specific benchmarks** - Custom tasks for product use cases
3. **Custom task configs** - MMLU-Pro, BenchmarkMT, etc.

---

## Why These Benchmarks?

### RULER
- **Purpose:** Test context window utilization
- **Why:** Long-context is crucial for real-world applications
- **Metric:** Accuracy at different sequence lengths (4096 to 131072)
- **Use Case:** Document analysis, code understanding, research papers

### HELMET
- **Purpose:** Comprehensive long-context evaluation
- **Why:** Covers 7 diverse task categories, tests different lengths (8k-128k)
- **Metrics:** Task-specific (EM, F1, ROUGE, citation accuracy, etc.)
- **Use Case:** Real-world applications requiring long-context understanding

### BFCL V4
- **Purpose:** Function/tool calling evaluation
- **Why:**
  - Foundation for agentic systems
  - Tests real-world API integration
  - Evaluates reliability (error handling, format sensitivity)
  - Industry standard (used by OpenAI, Anthropic, Mistral)
- **Metrics:** Accuracy, latency, cost
- **Use Case:** Building agents, API integration, tool use
- **Limitations:**
  - Live categories (`live_simple`, `live_multiple`, etc.) require external API access (Uber, weather, etc.)
  - These fail in isolated vLLM environments
  - Non-live and multi-turn categories work fine with mock APIs

### MMLU-Pro
- **Purpose:** Broad academic knowledge evaluation
- **Why:**
  - 10 answer choices (vs 4 in MMLU) - reduces random guess success
  - 14 academic domains - tests knowledge breadth
  - Less sensitive to prompt variations than original MMLU
  - Industry standard for comparing model knowledge
- **Metrics:** Accuracy per domain, overall accuracy
- **Use Case:** Understanding model knowledge across academic subjects

### GPQA
- **Purpose:** Graduate-level scientific reasoning
- **Why:**
  - Graduate-level questions in Physics, Chemistry, Biology
  - "Google-proof" - requires deep understanding, not retrieval
  - Hard even for strong models
  - Tests scientific reasoning capabilities
- **Metrics:** Accuracy across prompt types (zero-shot, CoT, retrieval)
- **Use Case:** Scientific applications, research assistance

---

## Session Notes: 2026-07-14 — Benchmark Standardization

### Objective
Standardize all 7 benchmarks to have:
1. Unified output directory structure (`eval_results/{BenchmarkName}/`)
2. Consistent `benchmark_metadata.txt` with params + console logs + timing
3. MLflow logging only in compare scripts (not in benchmark runners)
4. Parent Makefile with `run-<benchmark>` and `compare-<benchmark>` targets
5. Total elapsed time logging for each benchmark run

### Changes Made

#### 1. Output Directory Standardization
All benchmarks now output to:
```
eval_results/
├── RULER/
├── HELMET/
├── BFCL V4/
├── MMLU-Pro/
├── GPQA/
├── TTFT/Throughput Profiling/
└── MM-TelcoBench/
```

#### 2. Shared Utils Module
Created `benchmarks/shared_utils.py` with:
- `log_to_mlflow()` — MLflow logging (only used by compare scripts)
- `create_metadata()` — Generates `benchmark_metadata.txt`

#### 3. Benchmark Runner Refactoring
Removed MLflow from all runners:
- `benchmarks/run_benchmark.py` — RULER
- `benchmarks/bench_perf.py` — TTFT/Throughput
- `benchmarks/bench_mm_telco.py` — MM-TelcoBench
- `HELMET/benchmarks/run_helmet.py` — HELMET
- `gpqa/baselines/run_baseline.py` — GPQA
- `MMLU-Pro/evaluate_from_apiX.py` — MMLU-Pro

All runners now:
- Output to standardized directories
- Create `benchmark_metadata.txt` with params + console logs + timing
- Log total elapsed time (minutes + seconds)

#### 4. Compare Scripts with MLflow
Created/updated compare scripts (these handle MLflow):
- `compare_ruler.py` — RULER comparison
- `compare_helmet.py` — HELMET comparison (updated path)
- `compare_bfcl.py` — BFCL V4 comparison (updated path)
- `compare_mmlu.py` — MMLU-Pro comparison (updated path)
- `compare_gpqa.py` — GPQA comparison (updated path)
- `compare_ttft.py` — TTFT/Throughput comparison (new)
- `compare_mm_telco.py` — MM-TelcoBench comparison (new)

All use unified MLflow experiment: `LLM-Benchmarking`

#### 5. Parent Makefile Rewrite
Unified Makefile with clean targets:
```bash
make run-ruler          # Run RULER
make compare-ruler      # Compare + MLflow
make run-helmet         # Run HELMET
make compare-helmet     # Compare + MLflow
make run-bfcl           # Run BFCL V4
make compare-bfcl       # Compare + MLflow
make run-mmlu           # Run MMLU-Pro
make compare-mmlu       # Compare + MLflow
make run-gpqa           # Run GPQA
make compare-gpqa       # Compare + MLflow
make run-ttft           # Run TTFT/Throughput
make compare-ttft       # Compare + MLflow
make run-mm-telco       # Run MM-TelcoBench
make compare-mm-telco   # Compare + MLflow
make clean-results      # Remove all eval_results
```

#### 6. BUGS.md Update
Added known issues:
- Custom TTFT benchmark (not NVIDIA GenAI-Perf)
- GPQA uses Main dataset (not Diamond)
- HELMET long_qa / summ not working
- Loglikelihood tasks removed (incompatible with chat API)

### Timing Per Benchmark (Approximate)

| Benchmark | Est. Time (Ornith-1.0-35B) | Notes |
|-----------|---------------------------|-------|
| RULER | 2-5 min | Small dataset, fast |
| TTFT/Throughput | 5-10 min | 6 rates × ~50-100 prompts each |
| MM-TelcoBench | 10-30 min | Depends on task (MCQ fast, open-ended slow) |
| HELMET | 30-60 min | 6 working tasks (long_qa/summ broken) |
| GPQA | 15-30 min | ~500 questions, variable |
| MMLU-Pro | 30-60 min | 12k+ questions across 14 domains |
| BFCL V4 | 60-90 min | ~700 function call entries |

### Files Modified
- `Makefile` — Unified parent Makefile
- `benchmarks/shared_utils.py` — New shared utilities
- `benchmarks/run_benchmark.py` — RULER runner
- `benchmarks/bench_perf.py` — TTFT runner
- `benchmarks/bench_mm_telco.py` — MM-TelcoBench runner
- `HELMET/benchmarks/run_helmet.py` — HELMET runner
- `gpqa/baselines/run_baseline.py` — GPQA runner
- `MMLU-Pro/evaluate_from_apiX.py` — MMLU-Pro runner (added timing)
- `compare_ruler.py` — New
- `compare_ttft.py` — New
- `compare_mm_telco.py` — New
- `compare_helmet.py` — Updated path
- `compare_bfcl.py` — Updated path
- `compare_mmlu.py` — Updated path
- `compare_gpqa.py` — Updated path
- `BUGS.md` — Updated with new issues
- `HELMET/Makefile` — Updated output path
- `gorilla/berkeley-function-call-leaderboard/Makefile` — Updated output path

### Lessons Learned
1. **Don't mix MLflow in runners** — Keep benchmark runners clean, put MLflow in compare scripts
2. **Standardized directories** — Makes it easier to find results and run comparisons
3. **Metadata files are crucial** — `benchmark_metadata.txt` captures everything needed to reproduce a run
4. **Timing is important** — Knowing how long each benchmark takes helps with scheduling

---

## Resources & Contacts

- **HELMET Paper:** https://arxiv.org/abs/2410.02694
- **HELMET Website:** https://princeton-nlp.github.io/HELMET/
- **BFCL V4:** https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard
- **BFCL Leaderboard:** https://gorilla.cs.berkeley.edu/leaderboard.html
- **RULER Paper:** https://arxiv.org/abs/2404.06654
- **MMLU-Pro Paper:** https://arxiv.org/abs/2406.01574
- **MMLU-Pro Dataset:** https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro
- **MMLU-Pro Leaderboard:** https://huggingface.co/spaces/TIGER-Lab/MMLU-Pro
- **GPQA Paper:** https://arxiv.org/abs/2311.12022
- **GPQA Dataset:** https://huggingface.co/datasets/idavidrein/gpqa
- **MLflow UI:** http://gcp-prd-ds-mlflow.prd.wynk.internal/
- **BFCL Contact:** huanzhimao@eecs.berkeley.edu

---

## Notes

- All benchmarks use the same vLLM endpoint (`http://ds-poc-debian-core-04.prd.adl.internal:4100/v1`) for consistency
- Results logged to MLflow for tracking across sessions
- Separate output directories per model per benchmark
- BFCL-Hi (Hindi) skipped for now, add if product need arises
- SerpAPI key required for `web_search` agentic tests in BFCL V4
- Case sensitivity in BFCL grader may need patching for some models

---

## 2026-07-21 Bug Fix Session

### Server Migration
- Old server disk at 100% (472G/492G), migrated to new server via GCS
- Created `scripts/setup_project.sh` for one-command setup on new server
- Created `scripts/migrate_to_gcs.sh` for streaming tarball to GCS

### HELMET Fixes (4 bugs confirmed from running)
1. **ICL `trust_remote_code=True`** — Deprecated, removed from 5 dataset loaders
2. **multi_lexsum `.filter()` crash** — Fixed dict.filter usage
3. **infbench_choice_eng format error** — Fixed index out of range with variable options
4. **RAG F1=0.0** — Fixed by using `prompt_template` instead of `user_template` in OpenAIModel/AnthropicModel

### HELMET Additional Fixes (from code audit)
5. **multi_lexsum local JSONL crash** — `all_data` reassigned from DatasetDict to Dataset
6. **infbench split name extraction** — Extracted length number instead of subset name
7. **infbench choice_eng answer extraction** — Answer text not in options list
8. **Makefile `--use_chat_template True` override** — Overrode config values for 5 tasks

### MM-TelcoBench Bugs (from run log analysis)
9. **ModuleNotFoundError: shared_utils** — Wrong import path `from benchmarks.shared_utils`
10. **0% accuracy on MCQ tasks** — "Option 1" not mapped to "A"
11. **Missing data files** — 5 CSV files have different names than TASKS config
12. **Unsupported task types** — `info_retrieval` (retrieval) and `image_mcq` not implemented

### MMLU-Pro Issue
13. **Interactive terminal bug** — `evaluate_from_apiX.py` starts interactive mode when run directly

### Files Modified
- `HELMET/data.py` — multi_lexsum, infbench fixes
- `HELMET/model_utils.py` — TogetherModel/GeminiModel prompt_template fallback, tokenize warning
- `HELMET/Makefile` — Removed `--use_chat_template True` override
- `benchmarks/bench_mm_telco.py` — shared_utils import, TASKS config paths
- `BUGS.md` — Added issues #8-16
- `TODO.md` — Updated with current status
- `PROJECT_NOTES.md` — This file

### Verification Status
- HELMET fixes: Need to run `make run-summ` and `make run-longqa` to verify
- MM-TelcoBench fixes: Need to re-run benchmark to verify
- MMLU-Pro: Use `nohup ... < /dev/null` or `run_all_benchmarks.py` script

### Lessons Learned
1. **Log files tell the truth** — Always check the latest run log before claiming fixes work
2. **Don't trust "it's in place"** — Verify with actual run output
3. **Sub-repos have own .git** — HELMET/, MMLU-Pro/, gorilla/, gpqa/ are nested repos; changes there aren't in main repo
4. **Interactive scripts need stdin redirect** — Use `< /dev/null` or subprocess.PIPE for background execution
- **Gorilla repo** contains multiple components (BFCL, OpenFunctions, Agent Arena, GoEx, RAFT, APIBench) - we only use BFCL V4
---

## Session Date: 2026-07-21 — Master Fix Implementation

### Objective
Fix all benchmark logging, progress reporting, and consistency issues across all 7 benchmarks before running full evaluation suite.

### Changes Implemented

#### 1. Created `scripts/progress_logger.py` (NEW)
- Shared progress monitoring module for all benchmarks
- Forced progress updates every N minutes
- Stuck detection (no progress for X minutes → warn)
- Consistent logging format across all benchmarks

#### 2. Fixed `scripts/run_all_benchmarks.py`
- **Stderr streaming in real-time:** Added threaded stdout/stderr streaming to prevent log file from blocking
- **Benchmark order updated:** BFCL → TTFT → GPQA → RULER → MM-TelcoBench → HELMET → MMLU-Pro
- **Added `--progress-interval` argument:** Configurable progress logging interval (default: 300s)

#### 3. Updated `Makefile`
- Added `PROGRESS_INTERVAL ?= 300` variable (configurable via command line)
- Updated display text to reflect new benchmark order and timings

#### 4. Fixed `HELMET/model_utils.py`
- **Batch API polling:** Changed from 5s to 30s interval (reduces API calls by 75%)
- **Progress logging:** Logs batch status every 5 minutes instead of every 5 seconds
- **tqdm frequency:** Reduced to show only final progress bar (no intermediate updates)

#### 5. Fixed `HELMET/eval.py`
- **Suppress verbose output:** Only print first 5 examples, then every 50 examples
- Before: Every example printed with full question/answer/output details
- After: Only progress updates every 50 examples

#### 6. Fixed `gpqa/baselines/run_baseline.py`
- **Suppress verbose output:** Verbose mode already defaults to False
- **Added progress logging:** Logs progress every 10 examples

#### 7. Fixed `benchmarks/run_benchmark.py` (RULER)
- **Reduced lm-eval verbosity:** Set `verbosity="WARNING"` to reduce logging noise

#### 8. Fixed `benchmarks/bench_perf.py` (TTFT)
- **Added scenario counter:** Shows `[X/total]` progress in each scenario header
- **Consistent output format:** Simplified and standardized output

#### 9. Fixed `benchmarks/bench_mm_telco.py`
- **Added task progress counter:** Shows `[X/total]` for each task
- **Improved error handling:** Flushes console output for real-time visibility

#### 10. Fixed `gorilla/berkeley-function-call-leaderboard/bfcl_eval_custom_evaluator.py`
- **Multiple result directory support:** Checks multiple locations for result files
- **Standardized output:** Results saved to `eval_results/BFCL V4/{model}/`

#### 11. Fixed BFCL .env Configuration
- **Root cause:** bfcl tool was looking for `.env` file in `gorilla/berkeley-function-call-leaderboard/` but it was a broken symlink to `/proc/self/fd/0`
- **Fix:** Created proper `.env` file with VLLM_API_KEY, OPENAI_API_KEY, and OPENAI_BASE_URL
- **Fixed ROOT_DIR** in BFCL Makefile to point to project root

#### 12. Reduced BFCL Progress Bar Frequency
- **Issue:** tqdm progress bar updating every 0.2 seconds, cluttering logs
- **Fix:** Set `mininterval=30` and `minninterval=30` in `_llm_response_generation.py` and `eval_runner.py`
- **Result:** Progress updates now only every 30 seconds

#### 13. Fixed HELMET Output Directory
- **Issue:** HELMET was saving to local `HELMET/eval_results/` instead of parent's `eval_results/`
- **Fix:** Updated `HELMET/Makefile` and `HELMET/benchmarks/run_helmet.py` to always use absolute path to parent's eval_results
- **Result:** All results now correctly saved to `eval_results/HELMET/{model}/{timestamp}/{task}/`

### Key Decisions
1. **PROGRESS_INTERVAL:** 300 seconds (5 minutes)
2. **Stuck threshold:** 1800 seconds (30 minutes) for all benchmarks
3. **tqdm behavior:** Reduce frequency (30s mininterval), do NOT disable entirely
4. **Batch API polling:** 30 seconds with 5-minute progress logs
5. **Benchmark order:** BFCL → TTFT → GPQA → RULER → MM-TelcoBench → HELMET → MMLU-Pro
6. **Result location:** All benchmarks save to `eval_results/{benchmark_name}/` (parent folder)

### Files Modified (13 total)
1. `scripts/progress_logger.py` (NEW) — Shared progress monitoring module
2. `scripts/run_all_benchmarks.py` — Stderr streaming, benchmark order, --progress-interval arg
3. `Makefile` — PROGRESS_INTERVAL variable, benchmark order display
4. `HELMET/model_utils.py` — Batch API polling (30s), progress logging (5min)
5. `HELMET/eval.py` — Suppress verbose Example N printing
6. `HELMET/Makefile` — Always use parent's eval_results
7. `HELMET/benchmarks/run_helmet.py` — Always use absolute path
8. `gpqa/baselines/run_baseline.py` — Suppress question/answer printing
9. `benchmarks/run_benchmark.py` (RULER) — Set verbosity="WARNING"
10. `benchmarks/bench_perf.py` (TTFT) — Add scenario counter
11. `benchmarks/bench_mm_telco.py` — Add task progress counter
12. `gorilla/berkeley-function-call-leaderboard/bfcl_eval_custom_evaluator.py` — Multiple result dir support
13. `gorilla/berkeley-function-call-leaderboard/bfcl_eval/_llm_response_generation.py` — tqdm mininterval=30
14. `gorilla/berkeley-function-call-leaderboard/bfcl_eval/eval_checker/eval_runner.py` — tqdm mininterval=30
15. `gorilla/berkeley-function-call-leaderboard/Makefile` — Fixed ROOT_DIR to project root
16. `gorilla/berkeley-function-call-leaderboard/.env` (NEW) — API credentials for bfcl tool

### Verification Status
All modified files pass Python syntax validation. BFCL generation tested successfully.

### Next Steps
1. Test individual benchmarks to verify fixes
2. Run full benchmark suite with `make run-all PROGRESS_INTERVAL=300`
3. Monitor logs for any remaining issues
