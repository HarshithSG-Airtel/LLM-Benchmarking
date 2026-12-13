SHELL := /bin/bash

# Load API keys from .env.local if it exists (silent fail if not present)
-include .env.local

# ============================================================================
# LLM Benchmarking - Unified Makefile
# ============================================================================
# 7 Benchmarks: RULER, HELMET, BFCL_V4, MMLU-Pro, GPQA, TTFT/Throughput, MM-TelcoBench
# 31 Sub-Benchmarks total
# ============================================================================

.	PHONY: help \
	run-all-benchmarks \
	run-all \
	# BFCL_V4
	run-bfclv4 run-bfcl-all \
	run-bfclv4-non-live run-bfclv4-live run-bfclv4-multi-turn run-bfclv4-agentic \
	run-bfclv4-eval \
	run-bfclv4--simple_python run-bfclv4--simple_java run-bfclv4--simple_javascript \
	run-bfclv4--parallel run-bfclv4--multiple run-bfclv4--parallel_multiple \
	run-bfclv4--irrelevance \
	run-bfclv4--live_simple run-bfclv4--live_parallel run-bfclv4--live_multiple \
	run-bfclv4--live_parallel_multiple run-bfclv4--live_relevance run-bfclv4--live_irrelevance \
	run-bfclv4--multi_turn_base run-bfclv4--multi_turn_miss_func \
	run-bfclv4--multi_turn_miss_param run-bfclv4--multi_turn_long_context \
	run-bfclv4--web_search_base run-bfclv4--web_search_no_snippet \
	run-bfclv4--memory_kv run-bfclv4--memory_vector run-bfclv4--memory_rec_sum run-bfclv4--format_sensitivity \
	# GPQA sub-benchmarks
	run-gpqa run-gpqa-zero-shot run-gpqa-5-shot run-gpqa-self-consistency \
	run-gpqa-zero-shot-chain-of-thought run-gpqa-chain-of-thought \
	# RULER sub-benchmarks
	run-ruler \
	# MM-TelcoBench sub-benchmarks
	run-mmtelco run-mmtelco-5g-faults-mcq run-mmtelco-mcq run-mmtelco-long-qa \
	run-mmtelco-long-qa-v2 run-mmtelco-blog-qa run-mmtelco-ner-type \
	run-mmtelco-pcap-filter run-mmtelco-image-mcq run-mmtelco-image-qa \
	run-mmtelco-image-caption \
	# HELMET sub-benchmarks
	run-helmet run-helmet-all \
	run-helmet-citation run-helmet-longqa run-helmet-summ \
	run-helmet-icl run-helmet-rag run-helmet-rerank run-helmet-recall \
	run-helmet-niah run-helmet-ruler \
	# MMLU-Pro (single command)
	run-mmlupro \
	# Comparison commands
	compare-ruler compare-helmet compare-bfcl compare-mmlu compare-gpqa compare-ttft compare-mm-telco \
	# Utilities
	list-models clean-results check-envs

# vLLM Configuration
URL ?= http://ds-mcrn-rocinante.prd.adl.internal:8000/v1
API_KEY := $(shell grep VLLM_API_KEY .env.local | cut -d= -f2)

# Auto-detect model from vLLM server (fails if vLLM is unreachable)
# Requires EXACTLY ONE model served; with multiple models, pass MODEL_ID explicitly
ifeq ($(origin MODEL_ID),undefined)
  DETECTED_MODEL := $(shell curl -s -m 5 -H "Authorization: Bearer $(API_KEY)" $(URL)/models 2>/dev/null | python3 -c "import sys,json; data=sys.stdin.read().strip(); ids=[m.get('id') for m in (json.loads(data).get('data') or [])] if data else []; print(ids[0] if len(ids)==1 else ('MULTIPLE: '+', '.join(ids)) if ids else '')" 2>/dev/null)
  ifeq ($(DETECTED_MODEL),)
    $(error Cannot detect model from vLLM at $(URL). Is vLLM running with exactly one model?)
  else ifeq ($(findstring MULTIPLE:,$(DETECTED_MODEL)),MULTIPLE:)
    $(error vLLM at $(URL) serves multiple models: $(subst MULTIPLE: ,,$(DETECTED_MODEL)). Stop the extras or pass MODEL_ID= explicitly)
  endif
  MODEL_ID := $(DETECTED_MODEL)
endif

MODEL_NAME := $(shell echo $(MODEL_ID) | tr '/' '_' | tr ':' '_' | tr ' ' '_' )

# Detect reasoning models to enable --thinking flag (adds 32k token budget + strips <think> blocks)
# Hardcoded list: Ornith-1.0-35B, Qwen3.8-27B, Qwen3.6-35B-A3B, Qwen3.5-9B, DeepSeek-R1*
MODEL_LOWER := $(shell echo $(MODEL_ID) | tr '[:upper:]' '[:lower:]')
IS_REASONING := $(shell echo $(MODEL_LOWER) | grep -qE 'deepseek|qwen3\.6|qwen3\.8|ornith' && echo yes || echo no)
THINKING_FLAG := $(if $(filter yes,$(IS_REASONING)),--thinking,)

API_URL ?= $(URL)
BASE_OUTPUT := $(shell pwd)/eval_results/
WORKERS := 8
RETRY := 2
MAX_TOKENS := 82000
SAMPLE_FRACTION ?= 0.5
HF_TOKEN ?=

# PYTHONPATH for benchmark_progress module (shared across all benchmarks)
export PYTHONPATH := $(shell pwd)/scripts

# Disable Python output buffering for real-time log updates
export PYTHONUNBUFFERED := 1

# Timestamp for this run
TIMESTAMP := $(shell date +%Y%m%d_%H%M%S)

# Environment variables for GPQA (uses VLLM_API_KEY for VLLM models)
GPQA_ENV := VLLM_API_KEY=$(API_KEY) OPENAI_API_KEY=$(API_KEY) VLLM_API_URL=$(API_URL)

# Environment variables for BFCL (uses MAKEFILE URL, not localhost)
BFCL_ENV := OPENAI_API_KEY=$(API_KEY) OPENAI_BASE_URL=$(URL) PYTHONPATH=../../scripts

# Model name as registered in BFCL MODEL_CONFIG_MAPPING (may differ from vLLM served name).
# Models with a separate -FC config entry (native function-calling) default to it so
# `make run-bfcl` benchmarks tool-calling without extra flags; pass BFCL_MODEL= to override.
BFCL_FC_MODELS := Qwen3.8-27B Qwen3.6-27B
ifneq ($(filter $(MODEL_ID),$(BFCL_FC_MODELS)),)
  BFCL_MODEL ?= $(MODEL_ID)-FC
else
  BFCL_MODEL ?= $(MODEL_ID)
endif

# Concurrent API requests per bfcl generate (default 1 in BFCL is far too slow)
BFCL_THREADS ?= 8

# Default timeout for all benchmarks (90 min safety net)
DEFAULT_TIMEOUT := 5400

# Directory Paths (for moving from local Makefiles)
BFCL_DIR := gorilla/berkeley-function-call-leaderboard
BFCL_VENV := $(BFCL_DIR)/env/bin/activate
BFCL_ACTIVATE_REL := env/bin/activate
BFCL_PYTHON := $(BFCL_DIR)/env/bin/python

HELMET_DIR := HELMET
HELMET_VENV := $(HELMET_DIR)/env/bin/activate
HELMET_PYTHON := $(HELMET_DIR)/env/bin/python

BENCH_VENV := venv_bench/bin/python
GPQA_VENV := gpqa/venv/bin/python
GPQA_VENV_REL := venv/bin/python

SCRIPT_DIR := $(CURDIR)/scripts

# ============================================================================
# Logging: When PYTHON_MODE=1 (called from run_all_benchmarks.py), skip tee.
# When called individually from terminal, tee to log file.
# ============================================================================
LOG_DIR := $(BASE_OUTPUT)run_logs
LOG_FILE_NAME := $(shell echo "$(MAKECMDGOALS)" | tr '-' '_')
LOG_FILE := $(LOG_DIR)/$(TIMESTAMP)_$(LOG_FILE_NAME)_$(MODEL_NAME).log
# Consistent naming: log file name (without extension) matches output directory name
BENCH_NAME := $(TIMESTAMP)_$(LOG_FILE_NAME)_$(MODEL_NAME)

# Helper: run command with timeout. If PYTHON_MODE=1, no tee. Otherwise, tee to log.
# Usage: $(RUN_CMD) <command>
# Note: Environment variables must be exported BEFORE using RUN_CMD
# The Python orchestrator (run_all_benchmarks.py) handles stuck detection
# via non-blocking I/O (30 min idle timeout). Do NOT add a wall-clock timeout
# here — it kills the process before Python's stuck detection can react.
# 
# LOG_FILE is passed down from parent make targets to ensure sub-benchmarks
# append to the same log file (e.g., make run-helmet-all → all sub-benches go to run_helmet_all_*.log)
define RUN_CMD
	@mkdir -p $(LOG_DIR)
	@_CMD="$1"; \
	if [ "$(PYTHON_MODE)" = "1" ]; then \
		eval "$$_CMD"; \
	else \
		eval "$$_CMD" 2>&1 | tee -a $(LOG_FILE); \
	fi
endef

# ============================================================================
# Help
# ============================================================================
help:
	@echo "=== LLM Benchmarking ==="
	@echo ""
	@echo "Master Run:"
	@echo "  make run-all-benchmarks   Run ALL 31 sub-benchmarks sequentially"
	@echo "  make run-all              Alias for run-all-benchmarks"
	@echo ""
	@echo "  === BFCL_V4 (Function Calling) ==="
	@echo "  make run-bfclv4                Run all BFCL_V4 categories (alias = run-bfcl-all)"
	@echo "  make run-bfcl-all              Run all 23 sub-benchmarks, or specify CATEGORIES="
	@echo "                                 e.g. CATEGORIES=\"simple_python,parallel\" for specific sub-benchmarks"
	@echo "  make run-bfclv4-non-live       Run BFCL_V4 non_live (7: simple_python, simple_java, simple_javascript,)"
	@echo "                                 parallel, multiple, parallel_multiple, irrelevance)"
	@echo "  make run-bfclv4-live           Run BFCL_V4 live (6: live_simple, live_parallel, live_multiple,)"
	@echo "                                 live_parallel_multiple, live_relevance, live_irrelevance)"
	@echo "  make run-bfclv4-multi-turn     Run BFCL_V4 multi_turn (4: multi_turn_base, multi_turn_miss_func,)"
	@echo "                                 multi_turn_miss_param, multi_turn_long_context)"
	@echo "  make run-bfclv4-agentic        Run BFCL_V4 agentic (5: web_search_base, web_search_no_snippet,)"
	@echo "                                 memory_kv, memory_vector, memory_rec_sum)"
	@echo "  make run-bfclv4-eval           Run evaluator on existing BFCL results"
	@echo ""
	@echo "  === GPQA (Graduate QA) ==="
	@echo "  make run-gpqa                        Run GPQA (all 5 prompt types)"
	@echo "  make run-gpqa-zero-shot              Run GPQA zero-shot"
	@echo "  make run-gpqa-5-shot                 Run GPQA 5-shot"
	@echo "  make run-gpqa-self-consistency       Run GPQA self-consistency"
	@echo "  make run-gpqa-zero-shot-chain-of-thought  Run GPQA zero-shot chain-of-thought"
	@echo "  make run-gpqa-chain-of-thought       Run GPQA chain-of-thought"
	@echo "  # NOTE: retrieval and retrieval-content require OpenAI/Anthropic models"
	@echo ""
	@echo "  === RULER (Long-Context QA) ==="
	@echo "  make run-ruler   Run RULER (lm-eval)"
	@echo ""
	@echo "  === MM-TelcoBench (Telecom QA) ==="
	@echo "  make run-mmtelco              Run all MM-TelcoBench tasks"
	@echo "  make run-mmtelco-5g-faults-mcq  Run 5g_faults_mcq task"
	@echo "  make run-mmtelco-mcq            Run mcq task"
	@echo "  make run-mmtelco-long-qa        Run long_qa task"
	@echo "  make run-mmtelco-long-qa-v2     Run long_qa_v2 task"
	@echo "  make run-mmtelco-blog-qa        Run blog_qa task"
	@echo "  make run-mmtelco-ner-type       Run ner_type task"
	@echo "  make run-mmtelco-pcap-filter    Run pcap_filter task"
	@echo "  make run-mmtelco-image-mcq      Run image_mcq task"
	@echo "  make run-mmtelco-image-qa       Run image_qa task"
	@echo "  make run-mmtelco-image-caption  Run image_caption task"
	@echo ""
	@echo "  === HELMET (Long-Context Eval) ==="
	@echo "  make run-helmet          Run all HELMET tasks"
	@echo "  make run-helmet-citation  Run citation task"
	@echo "  make run-helmet-longqa    Run longqa task"
	@echo "  make run-helmet-summ      Run summ task"
	@echo "  make run-helmet-icl       Run icl task"
	@echo "  make run-helmet-rag       Run rag task"
	@echo "  make run-helmet-rerank    Run rerank task"
	@echo "  make run-helmet-recall    Run recall task"
	@echo "  make run-helmet-niah      Run niah task"
	@echo "  make run-helmet-ruler     Run ruler task (NIAH, CWE, FWE, VT, QA)"
	@echo ""
	@echo "  === MMLU-Pro (Academic Knowledge) ==="
	@echo "  make run-mmlupro   Run MMLU-Pro (single command)"
	@echo ""
	@echo "  === TTFT/Throughput Profiling ==="
	@echo "  make run-ttft   Run TTFT/Throughput profiling"
	@echo ""
	@echo "Comparison Commands:"
	@echo "  make compare-ruler      Compare RULER results + MLflow"
	@echo "  make compare-helmet     Compare HELMET results + MLflow"
	@echo "  make compare-bfcl       Compare BFCL_V4 results + MLflow"
	@echo "  make compare-mmlu       Compare MMLU-Pro results + MLflow"
	@echo "  make compare-gpqa       Compare GPQA results + MLflow"
	@echo "  make compare-ttft       Compare TTFT results + MLflow"
	@echo "  make compare-mm-telco   Compare MM-TelcoBench results + MLflow"
	@echo ""
	@echo "Utilities:"
	@echo "  make list-models        List models on vLLM server"
	@echo "  make check-envs         Preflight: vLLM + envs + paths + disk before a long run"
	@echo "  make clean-results      Remove all eval_results/"

# ============================================================================
# Run ALL Benchmarks (Master Script — Sub-Benchmark Level)
# ============================================================================
run-all-benchmarks: check-envs
	@echo "=== Running ALL 31 Sub-Benchmarks Sequentially ==="
	@echo "Model: $(MODEL_ID)"
	@echo "Output: $(BASE_OUTPUT)"
	@echo ""
	@echo "This will run all 31 sub-benchmarks in the following order:"
	@echo "  BFCL_V4 (4) → TTFT (1) → GPQA (5) → RULER (1) → MM-TelcoBench (10) → HELMET (9) → MMLU-Pro (1)"
	@echo ""
	@echo "Estimated total time: 6-8 hours"
	@echo "Master log: $(LOG_DIR)/$(TIMESTAMP)_run_all_benchmarks_$(MODEL_NAME).log"
	@echo ""
	@python scripts/run_all_benchmarks.py --model $(MODEL_ID) --output-dir $(BASE_OUTPUT)

# Alias for backward compatibility
run-all: run-all-benchmarks

# ============================================================================
# BFCL_V4 Sub-Benchmarks
# ============================================================================
# Each category target runs bfcl generate for all sub-benchmarks in that group.
# run-bfcl-all optionally accepts CATEGORIES= for specific sub-benchmark selection.
# All outputs go to $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/ via BFCL_PROJECT_ROOT.

run-bfclv4:
	@echo "=== Running BFCL_V4 Benchmark (all categories) ==="
	@$(MAKE) LOG_FILE=$(LOG_FILE) BENCH_NAME=$(BENCH_NAME) run-bfcl-all

run-bfcl-all:
	@echo "=== Running BFCL_V4 Benchmark ==="
	@if [ -n "$(CATEGORIES)" ]; then \
		echo "Running specific sub-categories: $(CATEGORIES)"; \
		CATS=$$(echo "$(CATEGORIES)" | tr ',' ' '); \
		for cat in $$CATS; do \
			$(MAKE) LOG_FILE=$(LOG_FILE) BENCH_NAME=$(BENCH_NAME) run-bfclv4--$$cat; \
		done; \
		$(MAKE) LOG_FILE=$(LOG_FILE) BENCH_NAME=$(BENCH_NAME) run-bfclv4-eval CATEGORIES="$$CATS"; \
	else \
		echo "Running all BFCL_V4 categories (non_live, live, multi_turn, agentic, format_sensitivity)"; \
		$(MAKE) LOG_FILE=$(LOG_FILE) BENCH_NAME=$(BENCH_NAME) run-bfclv4-non-live; \
		$(MAKE) LOG_FILE=$(LOG_FILE) BENCH_NAME=$(BENCH_NAME) run-bfclv4-live; \
		$(MAKE) LOG_FILE=$(LOG_FILE) BENCH_NAME=$(BENCH_NAME) run-bfclv4-multi-turn; \
		$(MAKE) LOG_FILE=$(LOG_FILE) BENCH_NAME=$(BENCH_NAME) run-bfclv4-agentic; \
		$(MAKE) LOG_FILE=$(LOG_FILE) BENCH_NAME=$(BENCH_NAME) run-bfclv4--format_sensitivity; \
		$(MAKE) LOG_FILE=$(LOG_FILE) BENCH_NAME=$(BENCH_NAME) run-bfclv4-eval; \
	fi
	@echo "Results: $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/"
	@python3 $(SCRIPT_DIR)/bfcl_error_guard.py --model-dir $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/$(BFCL_MODEL)

# --- Individual sub-benchmarks (called by run-bfcl-all with CATEGORIES) ---

run-bfclv4--simple_python:
	@echo "=== Running BFCL_V4 simple_python ==="
	$(call RUN_CMD,cd $(BFCL_DIR) && source $(BFCL_ACTIVATE_REL) && $(BFCL_ENV) \
		BFCL_PROJECT_ROOT=$(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/ \
		bfcl generate --model $(BFCL_MODEL) --num-threads $(BFCL_THREADS) --test-category simple_python --result-dir "./")
	@echo "Results: $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/"
	@python3 $(SCRIPT_DIR)/bfcl_error_guard.py --model-dir $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/$(BFCL_MODEL)

run-bfclv4--simple_java:
	@echo "=== Running BFCL_V4 simple_java ==="
	$(call RUN_CMD,cd $(BFCL_DIR) && source $(BFCL_ACTIVATE_REL) && $(BFCL_ENV) \
		BFCL_PROJECT_ROOT=$(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/ \
		bfcl generate --model $(BFCL_MODEL) --num-threads $(BFCL_THREADS) --test-category simple_java --result-dir "./")
	@echo "Results: $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/"
	@python3 $(SCRIPT_DIR)/bfcl_error_guard.py --model-dir $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/$(BFCL_MODEL)

run-bfclv4--simple_javascript:
	@echo "=== Running BFCL_V4 simple_javascript ==="
	$(call RUN_CMD,cd $(BFCL_DIR) && source $(BFCL_ACTIVATE_REL) && $(BFCL_ENV) \
		BFCL_PROJECT_ROOT=$(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/ \
		bfcl generate --model $(BFCL_MODEL) --num-threads $(BFCL_THREADS) --test-category simple_javascript --result-dir "./")
	@echo "Results: $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/"
	@python3 $(SCRIPT_DIR)/bfcl_error_guard.py --model-dir $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/$(BFCL_MODEL)

run-bfclv4--parallel:
	@echo "=== Running BFCL_V4 parallel ==="
	$(call RUN_CMD,cd $(BFCL_DIR) && source $(BFCL_ACTIVATE_REL) && $(BFCL_ENV) \
		BFCL_PROJECT_ROOT=$(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/ \
		bfcl generate --model $(BFCL_MODEL) --num-threads $(BFCL_THREADS) --test-category parallel --result-dir "./")
	@echo "Results: $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/"
	@python3 $(SCRIPT_DIR)/bfcl_error_guard.py --model-dir $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/$(BFCL_MODEL)

run-bfclv4--multiple:
	@echo "=== Running BFCL_V4 multiple ==="
	$(call RUN_CMD,cd $(BFCL_DIR) && source $(BFCL_ACTIVATE_REL) && $(BFCL_ENV) \
		BFCL_PROJECT_ROOT=$(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/ \
		bfcl generate --model $(BFCL_MODEL) --num-threads $(BFCL_THREADS) --test-category multiple --result-dir "./")
	@echo "Results: $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/"
	@python3 $(SCRIPT_DIR)/bfcl_error_guard.py --model-dir $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/$(BFCL_MODEL)

run-bfclv4--parallel_multiple:
	@echo "=== Running BFCL_V4 parallel_multiple ==="
	$(call RUN_CMD,cd $(BFCL_DIR) && source $(BFCL_ACTIVATE_REL) && $(BFCL_ENV) \
		BFCL_PROJECT_ROOT=$(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/ \
		bfcl generate --model $(BFCL_MODEL) --num-threads $(BFCL_THREADS) --test-category parallel_multiple --result-dir "./")
	@echo "Results: $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/"
	@python3 $(SCRIPT_DIR)/bfcl_error_guard.py --model-dir $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/$(BFCL_MODEL)

run-bfclv4--irrelevance:
	@echo "=== Running BFCL_V4 irrelevance ==="
	$(call RUN_CMD,cd $(BFCL_DIR) && source $(BFCL_ACTIVATE_REL) && $(BFCL_ENV) \
		BFCL_PROJECT_ROOT=$(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/ \
		bfcl generate --model $(BFCL_MODEL) --num-threads $(BFCL_THREADS) --test-category irrelevance --result-dir "./")
	@echo "Results: $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/"
	@python3 $(SCRIPT_DIR)/bfcl_error_guard.py --model-dir $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/$(BFCL_MODEL)

run-bfclv4--live_simple:
	@echo "=== Running BFCL_V4 live_simple ==="
	$(call RUN_CMD,cd $(BFCL_DIR) && source $(BFCL_ACTIVATE_REL) && $(BFCL_ENV) \
		BFCL_PROJECT_ROOT=$(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/ \
		bfcl generate --model $(BFCL_MODEL) --num-threads $(BFCL_THREADS) --test-category live_simple --result-dir "./")
	@echo "Results: $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/"
	@python3 $(SCRIPT_DIR)/bfcl_error_guard.py --model-dir $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/$(BFCL_MODEL)

run-bfclv4--live_parallel:
	@echo "=== Running BFCL_V4 live_parallel ==="
	$(call RUN_CMD,cd $(BFCL_DIR) && source $(BFCL_ACTIVATE_REL) && $(BFCL_ENV) \
		BFCL_PROJECT_ROOT=$(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/ \
		bfcl generate --model $(BFCL_MODEL) --num-threads $(BFCL_THREADS) --test-category live_parallel --result-dir "./")
	@echo "Results: $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/"
	@python3 $(SCRIPT_DIR)/bfcl_error_guard.py --model-dir $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/$(BFCL_MODEL)

run-bfclv4--live_multiple:
	@echo "=== Running BFCL_V4 live_multiple ==="
	$(call RUN_CMD,cd $(BFCL_DIR) && source $(BFCL_ACTIVATE_REL) && $(BFCL_ENV) \
		BFCL_PROJECT_ROOT=$(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/ \
		bfcl generate --model $(BFCL_MODEL) --num-threads $(BFCL_THREADS) --test-category live_multiple --result-dir "./")
	@echo "Results: $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/"
	@python3 $(SCRIPT_DIR)/bfcl_error_guard.py --model-dir $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/$(BFCL_MODEL)

run-bfclv4--live_parallel_multiple:
	@echo "=== Running BFCL_V4 live_parallel_multiple ==="
	$(call RUN_CMD,cd $(BFCL_DIR) && source $(BFCL_ACTIVATE_REL) && $(BFCL_ENV) \
		BFCL_PROJECT_ROOT=$(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/ \
		bfcl generate --model $(BFCL_MODEL) --num-threads $(BFCL_THREADS) --test-category live_parallel_multiple --result-dir "./")
	@echo "Results: $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/"
	@python3 $(SCRIPT_DIR)/bfcl_error_guard.py --model-dir $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/$(BFCL_MODEL)

run-bfclv4--live_relevance:
	@echo "=== Running BFCL_V4 live_relevance ==="
	$(call RUN_CMD,cd $(BFCL_DIR) && source $(BFCL_ACTIVATE_REL) && $(BFCL_ENV) \
		BFCL_PROJECT_ROOT=$(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/ \
		bfcl generate --model $(BFCL_MODEL) --num-threads $(BFCL_THREADS) --test-category live_relevance --result-dir "./")
	@echo "Results: $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/"
	@python3 $(SCRIPT_DIR)/bfcl_error_guard.py --model-dir $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/$(BFCL_MODEL)

run-bfclv4--live_irrelevance:
	@echo "=== Running BFCL_V4 live_irrelevance ==="
	$(call RUN_CMD,cd $(BFCL_DIR) && source $(BFCL_ACTIVATE_REL) && $(BFCL_ENV) \
		BFCL_PROJECT_ROOT=$(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/ \
		bfcl generate --model $(BFCL_MODEL) --num-threads $(BFCL_THREADS) --test-category live_irrelevance --result-dir "./")
	@echo "Results: $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/"
	@python3 $(SCRIPT_DIR)/bfcl_error_guard.py --model-dir $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/$(BFCL_MODEL)

run-bfclv4--multi_turn_base:
	@echo "=== Running BFCL_V4 multi_turn_base ==="
	$(call RUN_CMD,cd $(BFCL_DIR) && source $(BFCL_ACTIVATE_REL) && $(BFCL_ENV) \
		BFCL_PROJECT_ROOT=$(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/ \
		bfcl generate --model $(BFCL_MODEL) --num-threads $(BFCL_THREADS) --test-category multi_turn_base --result-dir "./")
	@echo "Results: $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/"
	@python3 $(SCRIPT_DIR)/bfcl_error_guard.py --model-dir $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/$(BFCL_MODEL)

run-bfclv4--multi_turn_miss_func:
	@echo "=== Running BFCL_V4 multi_turn_miss_func ==="
	$(call RUN_CMD,cd $(BFCL_DIR) && source $(BFCL_ACTIVATE_REL) && $(BFCL_ENV) \
		BFCL_PROJECT_ROOT=$(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/ \
		bfcl generate --model $(BFCL_MODEL) --num-threads $(BFCL_THREADS) --test-category multi_turn_miss_func --result-dir "./")
	@echo "Results: $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/"
	@python3 $(SCRIPT_DIR)/bfcl_error_guard.py --model-dir $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/$(BFCL_MODEL)

run-bfclv4--multi_turn_miss_param:
	@echo "=== Running BFCL_V4 multi_turn_miss_param ==="
	$(call RUN_CMD,cd $(BFCL_DIR) && source $(BFCL_ACTIVATE_REL) && $(BFCL_ENV) \
		BFCL_PROJECT_ROOT=$(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/ \
		bfcl generate --model $(BFCL_MODEL) --num-threads $(BFCL_THREADS) --test-category multi_turn_miss_param --result-dir "./")
	@echo "Results: $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/"
	@python3 $(SCRIPT_DIR)/bfcl_error_guard.py --model-dir $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/$(BFCL_MODEL)

run-bfclv4--multi_turn_long_context:
	@echo "=== Running BFCL_V4 multi_turn_long_context ==="
	$(call RUN_CMD,cd $(BFCL_DIR) && source $(BFCL_ACTIVATE_REL) && $(BFCL_ENV) \
		BFCL_PROJECT_ROOT=$(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/ \
		bfcl generate --model $(BFCL_MODEL) --num-threads $(BFCL_THREADS) --test-category multi_turn_long_context --result-dir "./")
	@echo "Results: $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/"
	@python3 $(SCRIPT_DIR)/bfcl_error_guard.py --model-dir $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/$(BFCL_MODEL)

run-bfclv4--web_search_base:
	@echo "=== Running BFCL_V4 web_search_base ==="
	$(call RUN_CMD,cd $(BFCL_DIR) && source $(BFCL_ACTIVATE_REL) && $(BFCL_ENV) \
		BFCL_PROJECT_ROOT=$(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/ \
		bfcl generate --model $(BFCL_MODEL) --num-threads $(BFCL_THREADS) --test-category web_search_base --result-dir "./")
	@echo "Results: $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/"
	@python3 $(SCRIPT_DIR)/bfcl_error_guard.py --model-dir $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/$(BFCL_MODEL)

run-bfclv4--web_search_no_snippet:
	@echo "=== Running BFCL_V4 web_search_no_snippet ==="
	$(call RUN_CMD,cd $(BFCL_DIR) && source $(BFCL_ACTIVATE_REL) && $(BFCL_ENV) \
		BFCL_PROJECT_ROOT=$(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/ \
		bfcl generate --model $(BFCL_MODEL) --num-threads $(BFCL_THREADS) --test-category web_search_no_snippet --result-dir "./")
	@echo "Results: $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/"
	@python3 $(SCRIPT_DIR)/bfcl_error_guard.py --model-dir $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/$(BFCL_MODEL)

run-bfclv4--memory_kv:
	@echo "=== Running BFCL_V4 memory_kv ==="
	$(call RUN_CMD,cd $(BFCL_DIR) && source $(BFCL_ACTIVATE_REL) && $(BFCL_ENV) \
		BFCL_PROJECT_ROOT=$(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/ \
		bfcl generate --model $(BFCL_MODEL) --num-threads $(BFCL_THREADS) --test-category memory_kv --result-dir "./")
	@echo "Results: $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/"
	@python3 $(SCRIPT_DIR)/bfcl_error_guard.py --model-dir $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/$(BFCL_MODEL)

run-bfclv4--memory_vector:
	@echo "=== Running BFCL_V4 memory_vector ==="
	$(call RUN_CMD,cd $(BFCL_DIR) && source $(BFCL_ACTIVATE_REL) && $(BFCL_ENV) \
		BFCL_PROJECT_ROOT=$(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/ \
		bfcl generate --model $(BFCL_MODEL) --num-threads $(BFCL_THREADS) --test-category memory_vector --result-dir "./")
	@echo "Results: $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/"
	@python3 $(SCRIPT_DIR)/bfcl_error_guard.py --model-dir $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/$(BFCL_MODEL)

run-bfclv4--memory_rec_sum:
	@echo "=== Running BFCL_V4 memory_rec_sum ==="
	$(call RUN_CMD,cd $(BFCL_DIR) && source $(BFCL_ACTIVATE_REL) && $(BFCL_ENV) \
		BFCL_PROJECT_ROOT=$(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/ \
		bfcl generate --model $(BFCL_MODEL) --num-threads $(BFCL_THREADS) --test-category memory_rec_sum --result-dir "./")
	@echo "Results: $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/"
	@python3 $(SCRIPT_DIR)/bfcl_error_guard.py --model-dir $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/$(BFCL_MODEL)

run-bfclv4--format_sensitivity:
	@echo "=== Running BFCL_V4 format_sensitivity ==="
	$(call RUN_CMD,cd $(BFCL_DIR) && source $(BFCL_ACTIVATE_REL) && $(BFCL_ENV) \
		BFCL_PROJECT_ROOT=$(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/ \
		bfcl generate --model $(BFCL_MODEL) --num-threads $(BFCL_THREADS) --test-category format_sensitivity --result-dir "./")
	@echo "Results: $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/"
	@python3 $(SCRIPT_DIR)/bfcl_error_guard.py --model-dir $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/$(BFCL_MODEL)

# --- Group-level targets (run all sub-benchmarks in a category group) ---

run-bfclv4-non-live:
	@echo "=== Running BFCL_V4 non_live (7 sub-benchmarks) ==="
	$(call RUN_CMD,cd $(BFCL_DIR) && source $(BFCL_ACTIVATE_REL) && $(BFCL_ENV) \
		BFCL_PROJECT_ROOT=$(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/ \
		bfcl generate --model $(BFCL_MODEL) --num-threads $(BFCL_THREADS) --test-category non_live --result-dir "./")
	@echo "Results: $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/"
	@python3 $(SCRIPT_DIR)/bfcl_error_guard.py --model-dir $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/$(BFCL_MODEL)

run-bfclv4-live:
	@echo "=== Running BFCL_V4 live (6 sub-benchmarks) ==="
	$(call RUN_CMD,cd $(BFCL_DIR) && source $(BFCL_ACTIVATE_REL) && $(BFCL_ENV) \
		BFCL_PROJECT_ROOT=$(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/ \
		bfcl generate --model $(BFCL_MODEL) --num-threads $(BFCL_THREADS) --test-category live --result-dir "./")
	@echo "Results: $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/"
	@python3 $(SCRIPT_DIR)/bfcl_error_guard.py --model-dir $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/$(BFCL_MODEL)

run-bfclv4-multi-turn:
	@echo "=== Running BFCL_V4 multi_turn (4 sub-benchmarks) ==="
	$(call RUN_CMD,cd $(BFCL_DIR) && source $(BFCL_ACTIVATE_REL) && $(BFCL_ENV) \
		BFCL_PROJECT_ROOT=$(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/ \
		bfcl generate --model $(BFCL_MODEL) --num-threads $(BFCL_THREADS) --test-category multi_turn --result-dir "./")
	@echo "Results: $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/"
	@python3 $(SCRIPT_DIR)/bfcl_error_guard.py --model-dir $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/$(BFCL_MODEL)

run-bfclv4-agentic:
	@echo "=== Running BFCL_V4 agentic (5 sub-benchmarks) ==="
	$(call RUN_CMD,cd $(BFCL_DIR) && source $(BFCL_ACTIVATE_REL) && $(BFCL_ENV) \
		BFCL_PROJECT_ROOT=$(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/ \
		bfcl generate --model $(BFCL_MODEL) --num-threads $(BFCL_THREADS) --test-category agentic --result-dir "./")
	@echo "Results: $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/"
	@python3 $(SCRIPT_DIR)/bfcl_error_guard.py --model-dir $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/$(BFCL_MODEL)

# ============================================================================
# BFCL_V4 Evaluator
# ============================================================================
run-bfclv4-eval:
	@echo "=== Evaluating BFCL V4 results ==="
	$(call RUN_CMD,cd $(BFCL_DIR) && source $(BFCL_ACTIVATE_REL) && \
		python bfcl_eval_custom_evaluator.py \
			--model $(BFCL_MODEL) \
			--output-dir $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/ \
			$(if $(CATEGORIES),--categories $(CATEGORIES),))
	@echo "Evaluation complete: $(BASE_OUTPUT)BFCL_V4/$(BENCH_NAME)/"

# ============================================================================
# GPQA Sub-Benchmarks
# ============================================================================
run-gpqa-zero-shot:
	@echo "=== Running GPQA zero-shot ==="
	$(call RUN_CMD,cd gpqa && $(GPQA_ENV) $(GPQA_VENV_REL) baselines/run_baseline.py main \
		--model_name $(MODEL_ID) \
		--data_filename dataset/gpqa_main.csv \
		--prompt_type zero_shot \
		--base_output_dir ../eval_results/ \
		--verbose \
		--overwrite_cache True \
		--timestamp $(BENCH_NAME))
	@echo "Results: $(BASE_OUTPUT)gpqa/$(BENCH_NAME)/zero_shot/"

run-gpqa-5-shot:
	@echo "=== Running GPQA 5-shot ==="
	$(call RUN_CMD,cd gpqa && $(GPQA_ENV) $(GPQA_VENV_REL) baselines/run_baseline.py main \
		--model_name $(MODEL_ID) \
		--data_filename dataset/gpqa_main.csv \
		--prompt_type 5_shot \
		--base_output_dir ../eval_results/ \
		--verbose \
		--overwrite_cache True \
		--timestamp $(BENCH_NAME))
	@echo "Results: $(BASE_OUTPUT)gpqa/$(BENCH_NAME)/5_shot/"

run-gpqa-self-consistency:
	@echo "=== Running GPQA self-consistency ==="
	$(call RUN_CMD,cd gpqa && $(GPQA_ENV) $(GPQA_VENV_REL) baselines/run_baseline.py main \
		--model_name $(MODEL_ID) \
		--data_filename dataset/gpqa_main.csv \
		--prompt_type self_consistency \
		--base_output_dir ../eval_results/ \
		--verbose \
		--overwrite_cache True \
		--timestamp $(BENCH_NAME))
	@echo "Results: $(BASE_OUTPUT)gpqa/$(BENCH_NAME)/self_consistency/"

run-gpqa-zero-shot-chain-of-thought:
	@echo "=== Running GPQA zero-shot chain-of-thought ==="
	$(call RUN_CMD,cd gpqa && $(GPQA_ENV) $(GPQA_VENV_REL) baselines/run_baseline.py main \
		--model_name $(MODEL_ID) \
		--data_filename dataset/gpqa_main.csv \
		--prompt_type zero_shot_chain_of_thought \
		--base_output_dir ../eval_results/ \
		--verbose \
		--overwrite_cache True \
		--timestamp $(BENCH_NAME))
	@echo "Results: $(BASE_OUTPUT)gpqa/$(BENCH_NAME)/zero_shot_chain_of_thought/"

run-gpqa-chain-of-thought:
	@echo "=== Running GPQA chain-of-thought ==="
	$(call RUN_CMD,cd gpqa && $(GPQA_ENV) $(GPQA_VENV_REL) baselines/run_baseline.py main \
		--model_name $(MODEL_ID) \
		--data_filename dataset/gpqa_main.csv \
		--prompt_type chain_of_thought \
		--base_output_dir ../eval_results/ \
		--verbose \
		--overwrite_cache True \
		--timestamp $(BENCH_NAME))
	@echo "Results: $(BASE_OUTPUT)gpqa/$(BENCH_NAME)/chain_of_thought/"

# NOTE: The following prompt types require OpenAI/Anthropic models and are NOT compatible with vLLM.
# Uncomment if you have API keys for these services:
#
# run-gpqa-retrieval:
# 	@echo "=== Running GPQA retrieval ==="
# 	$(call RUN_CMD,cd gpqa && $(GPQA_ENV) $(GPQA_VENV_REL) baselines/run_baseline.py main \
# 		--model_name $(MODEL_ID) \
# 		--data_filename dataset/gpqa_main.csv \
# 		--prompt_type retrieval \
# 		--base_output_dir ../eval_results/ \
# 		--verbose)
# 	@echo "Results: $(BASE_OUTPUT)gpqa/$(MODEL_ID)_$(TIMESTAMP)/retrieval/"
#
# run-gpqa-retrieval-content:
# 	@echo "=== Running GPQA retrieval-content ==="
# 	$(call RUN_CMD,cd gpqa && $(GPQA_ENV) $(GPQA_VENV_REL) baselines/run_baseline.py main \
# 		--model_name $(MODEL_ID) \
# 		--data_filename dataset/gpqa_main.csv \
# 		--prompt_type retrieval_content \
# 		--base_output_dir ../eval_results/ \
# 		--verbose)
# 	@echo "Results: $(BASE_OUTPUT)gpqa/$(MODEL_ID)_$(TIMESTAMP)/retrieval_content/"

# ============================================================================
# MM-TelcoBench Sub-Benchmarks
# ============================================================================
run-mmtelco-5g-faults-mcq:
	@echo "=== Running MM-TelcoBench 5g_faults_mcq ==="
	$(call RUN_CMD,$(BENCH_VENV) benchmarks/bench_mm_telco.py \
		--model $(MODEL_ID) \
		--api-url $(API_URL) \
		--api-key $(API_KEY) \
		--tasks 5g_faults_mcq \
		--num-prompts 200 \
		--request-rate 1 \
		--output-dir $(BASE_OUTPUT) \
		--timestamp $(BENCH_NAME) \
		$(THINKING_FLAG))
	@echo "Results: $(BASE_OUTPUT)MM-TelcoBench/$(BENCH_NAME)/5g_faults_mcq/"

run-mmtelco-mcq:
	@echo "=== Running MM-TelcoBench mcq ==="
	$(call RUN_CMD,$(BENCH_VENV) benchmarks/bench_mm_telco.py \
		--model $(MODEL_ID) \
		--api-url $(API_URL) \
		--api-key $(API_KEY) \
		--tasks mcq \
		--num-prompts 200 \
		--request-rate 1 \
		--output-dir $(BASE_OUTPUT) \
		--timestamp $(BENCH_NAME) \
		$(THINKING_FLAG))
	@echo "Results: $(BASE_OUTPUT)MM-TelcoBench/$(BENCH_NAME)/mcq/"

run-mmtelco-long-qa:
	@echo "=== Running MM-TelcoBench long_qa ==="
	$(call RUN_CMD,$(BENCH_VENV) benchmarks/bench_mm_telco.py \
		--model $(MODEL_ID) \
		--api-url $(API_URL) \
		--api-key $(API_KEY) \
		--tasks long_qa \
		--num-prompts 200 \
		--request-rate 1 \
		--output-dir $(BASE_OUTPUT) \
		--timestamp $(BENCH_NAME) \
		$(THINKING_FLAG))
	@echo "Results: $(BASE_OUTPUT)MM-TelcoBench/$(BENCH_NAME)/long_qa/"

run-mmtelco-long-qa-v2:
	@echo "=== Running MM-TelcoBench long_qa_v2 ==="
	$(call RUN_CMD,$(BENCH_VENV) benchmarks/bench_mm_telco.py \
		--model $(MODEL_ID) \
		--api-url $(API_URL) \
		--api-key $(API_KEY) \
		--tasks long_qa_v2 \
		--num-prompts 200 \
		--request-rate 1 \
		--output-dir $(BASE_OUTPUT) \
		--timestamp $(BENCH_NAME) \
		$(THINKING_FLAG))
	@echo "Results: $(BASE_OUTPUT)MM-TelcoBench/$(BENCH_NAME)/long_qa_v2/"

run-mmtelco-blog-qa:
	@echo "=== Running MM-TelcoBench blog_qa ==="
	$(call RUN_CMD,$(BENCH_VENV) benchmarks/bench_mm_telco.py \
		--model $(MODEL_ID) \
		--api-url $(API_URL) \
		--api-key $(API_KEY) \
		--tasks blog_qa \
		--num-prompts 200 \
		--request-rate 1 \
		--output-dir $(BASE_OUTPUT) \
		--timestamp $(BENCH_NAME) \
		$(THINKING_FLAG))
	@echo "Results: $(BASE_OUTPUT)MM-TelcoBench/$(BENCH_NAME)/blog_qa/"

run-mmtelco-ner-type:
	@echo "=== Running MM-TelcoBench ner_type ==="
	$(call RUN_CMD,$(BENCH_VENV) benchmarks/bench_mm_telco.py \
		--model $(MODEL_ID) \
		--api-url $(API_URL) \
		--api-key $(API_KEY) \
		--tasks ner_type \
		--num-prompts 200 \
		--request-rate 1 \
		--output-dir $(BASE_OUTPUT) \
		--timestamp $(BENCH_NAME) \
		$(THINKING_FLAG))
	@echo "Results: $(BASE_OUTPUT)MM-TelcoBench/$(BENCH_NAME)/ner_type/"

run-mmtelco-pcap-filter:
	@echo "=== Running MM-TelcoBench pcap_filter ==="
	$(call RUN_CMD,$(BENCH_VENV) benchmarks/bench_mm_telco.py \
		--model $(MODEL_ID) \
		--api-url $(API_URL) \
		--api-key $(API_KEY) \
		--tasks pcap_filter \
		--num-prompts 200 \
		--request-rate 1 \
		--output-dir $(BASE_OUTPUT) \
		--timestamp $(BENCH_NAME) \
		$(THINKING_FLAG))
	@echo "Results: $(BASE_OUTPUT)MM-TelcoBench/$(BENCH_NAME)/pcap_filter/"

run-mmtelco-image-mcq:
	@echo "=== Running MM-TelcoBench image_mcq ==="
	$(call RUN_CMD,$(BENCH_VENV) benchmarks/bench_mm_telco.py \
		--model $(MODEL_ID) \
		--api-url $(API_URL) \
		--api-key $(API_KEY) \
		--tasks image_mcq \
		--num-prompts 200 \
		--request-rate 1 \
		--output-dir $(BASE_OUTPUT) \
		--timestamp $(BENCH_NAME) \
		$(THINKING_FLAG))
	@echo "Results: $(BASE_OUTPUT)MM-TelcoBench/$(BENCH_NAME)/image_mcq/"

run-mmtelco-image-qa:
	@echo "=== Running MM-TelcoBench image_qa ==="
	$(call RUN_CMD,$(BENCH_VENV) benchmarks/bench_mm_telco.py \
		--model $(MODEL_ID) \
		--api-url $(API_URL) \
		--api-key $(API_KEY) \
		--tasks image_qa \
		--num-prompts 200 \
		--request-rate 1 \
		--output-dir $(BASE_OUTPUT) \
		--timestamp $(BENCH_NAME) \
		$(THINKING_FLAG))
	@echo "Results: $(BASE_OUTPUT)MM-TelcoBench/$(BENCH_NAME)/image_qa/"

run-mmtelco-image-caption:
	@echo "=== Running MM-TelcoBench image_caption ==="
	$(call RUN_CMD,$(BENCH_VENV) benchmarks/bench_mm_telco.py \
		--model $(MODEL_ID) \
		--api-url $(API_URL) \
		--api-key $(API_KEY) \
		--tasks image_caption \
		--num-prompts 200 \
		--request-rate 1 \
		--output-dir $(BASE_OUTPUT) \
		--timestamp $(BENCH_NAME) \
		$(THINKING_FLAG))
	@echo "Results: $(BASE_OUTPUT)MM-TelcoBench/$(BENCH_NAME)/image_caption/"

# ============================================================================
# 1. RULER (lm-eval)
# ============================================================================
RULER_MODEL_ARGS := base_url=$(API_URL)/completions,model=$(MODEL_ID)
run-ruler:
	@echo "=== Running RULER Benchmark ==="
	$(call RUN_CMD,cd $(shell pwd) && $(BENCH_VENV) benchmarks/run_benchmark.py --model openai-completions --model_args $(RULER_MODEL_ARGS) --tasks ruler_qa_squad --output_path $(BASE_OUTPUT) --model_name $(MODEL_NAME) --timestamp $(BENCH_NAME))
	@echo "Results: $(BASE_OUTPUT)RULER/$(MODEL_NAME)/$(BENCH_NAME)/"

compare-ruler:
	@echo "=== Comparing RULER Results ==="
	@python compare_ruler.py $(BASE_OUTPUT)RULER/

# ============================================================================
# 3. BFCL_V4 (Alias for backward compatibility)
# ============================================================================
run-bfcl:
	@echo "=== Running BFCL_V4 Benchmark (alias) ==="
	@$(MAKE) run-bfclv4

# ============================================================================
# 2. HELMET (Alias for backward compatibility)
# ============================================================================
run-helmet:
	@echo "=== Running HELMET Benchmark (alias) ==="
	@$(MAKE) run-helmet-all

compare-helmet:
	@echo "=== Comparing HELMET Results ==="
	@python HELMET/compare_helmet.py $(BASE_OUTPUT)HELMET/

# ============================================================================
# 4. MMLU-Pro (Alias for backward compatibility)
# ============================================================================
run-mmlu:
	@echo "=== Running MMLU-Pro Benchmark (alias) ==="
	@$(MAKE) run-mmlupro

# ============================================================================
# 5. GPQA (Alias for backward compatibility — runs all 5 prompt types)
# ============================================================================
run-gpqa:
	@echo "=== Running GPQA Benchmark (all prompt types) ==="
	@$(MAKE) LOG_FILE=$(LOG_FILE) BENCH_NAME=$(BENCH_NAME) run-gpqa-zero-shot
	@$(MAKE) LOG_FILE=$(LOG_FILE) BENCH_NAME=$(BENCH_NAME) run-gpqa-5-shot
	@$(MAKE) LOG_FILE=$(LOG_FILE) BENCH_NAME=$(BENCH_NAME) run-gpqa-self-consistency
	@$(MAKE) LOG_FILE=$(LOG_FILE) BENCH_NAME=$(BENCH_NAME) run-gpqa-zero-shot-chain-of-thought
	@$(MAKE) LOG_FILE=$(LOG_FILE) BENCH_NAME=$(BENCH_NAME) run-gpqa-chain-of-thought
	@echo "All GPQA prompt types complete!"

# ============================================================================
# 6. TTFT / Throughput Profiling
# ============================================================================
TTFT_CMD = $(BENCH_VENV) benchmarks/bench_perf.py \
	--model $(MODEL_ID) \
	--api-url $(API_URL) \
	--api-key $(API_KEY) \
	--input-len 512 \
	--output-len 512 \
	--num-prompts 100 \
	--request-rates 1,2,4,8,16,32,64,128,256,512 \
	--output-dir $(BASE_OUTPUT) \
	--timestamp $(BENCH_NAME)

run-ttft:
	@echo "=== Running TTFT/Throughput Profile ==="
	$(call RUN_CMD,$(TTFT_CMD))
	@echo "Results: $(BASE_OUTPUT)TTFT/Throughput Profiling/$(BENCH_NAME)/"

compare-ttft:
	@echo "=== Comparing TTFT Results ==="
	@python compare_ttft.py "$(BASE_OUTPUT)TTFT/Throughput Profiling/"

# ============================================================================
# 7. MM-TelcoBench (Alias for backward compatibility)
# ============================================================================
run-mm-telco:
	@echo "=== Running MM-TelcoBench (alias) ==="
	@$(MAKE) run-mmtelco

run-mmtelco:
	@echo "=== Running all MM-TelcoBench tasks ==="
	$(call RUN_CMD,$(BENCH_VENV) benchmarks/bench_mm_telco.py \
		--model $(MODEL_ID) \
		--api-url $(API_URL) \
		--api-key $(API_KEY) \
		--tasks all \
		--num-prompts 200 \
		--request-rate 1 \
		--output-dir $(BASE_OUTPUT) \
		--timestamp $(TIMESTAMP))
	@echo "Results: $(BASE_OUTPUT)MM-TelcoBench/$(TIMESTAMP)_$(MODEL_NAME)/"

# ============================================================================
# HELMET Sub-Benchmarks (Moved from local HELMET/Makefile)
# ============================================================================
# Helper variable for HELMET commands
HELMET_BENCH_CMD = HF_TOKEN=$(HF_TOKEN) source $(HELMET_VENV) && $(HELMET_PYTHON) $(HELMET_DIR)/benchmarks/run_helmet.py --base_output_dir $(BASE_OUTPUT) \
	--model_name_or_path $(MODEL_ID) \
	--use_vllm_serving \
	--endpoint_url $(API_URL) \
	--api_key $(API_KEY) \
	--timestamp $(BENCH_NAME)

run-helmet-citation:
	@echo "=== Running HELMET citation ==="
	$(call RUN_CMD,$(HELMET_BENCH_CMD) --config $(HELMET_DIR)/configs/cite.yaml $(THINKING_FLAG))
	@echo "Results: $(BASE_OUTPUT)HELMET/$(BENCH_NAME)/citation/"

run-helmet-longqa:
	@echo "=== Running HELMET longqa ==="
	$(call RUN_CMD,$(HELMET_BENCH_CMD) --config $(HELMET_DIR)/configs/longqa.yaml $(THINKING_FLAG))
	@echo "Results: $(BASE_OUTPUT)HELMET/$(BENCH_NAME)/longqa/"

run-helmet-summ:
	@echo "=== Running HELMET summ ==="
	$(call RUN_CMD,$(HELMET_BENCH_CMD) --config $(HELMET_DIR)/configs/summ.yaml $(THINKING_FLAG))
	@echo "Results: $(BASE_OUTPUT)HELMET/$(BENCH_NAME)/summ/"

run-helmet-icl:
	@echo "=== Running HELMET icl ==="
	$(call RUN_CMD,$(HELMET_BENCH_CMD) --config $(HELMET_DIR)/configs/icl.yaml $(THINKING_FLAG))
	@echo "Results: $(BASE_OUTPUT)HELMET/$(BENCH_NAME)/icl/"

run-helmet-rag:
	@echo "=== Running HELMET rag ==="
	$(call RUN_CMD,$(HELMET_BENCH_CMD) --config $(HELMET_DIR)/configs/rag.yaml --stop_new_line False --generation_max_length 3000 $(THINKING_FLAG))
	@echo "Results: $(BASE_OUTPUT)HELMET/$(BENCH_NAME)/rag/"

run-helmet-rerank:
	@echo "=== Running HELMET rerank ==="
	$(call RUN_CMD,$(HELMET_BENCH_CMD) --config $(HELMET_DIR)/configs/rerank.yaml --stop_new_line False --generation_max_length 3000 $(THINKING_FLAG))
	@echo "Results: $(BASE_OUTPUT)HELMET/$(BENCH_NAME)/rerank/"

run-helmet-recall:
	@echo "=== Running HELMET recall ==="
	$(call RUN_CMD,$(HELMET_BENCH_CMD) --config $(HELMET_DIR)/configs/recall.yaml $(THINKING_FLAG))
	@echo "Results: $(BASE_OUTPUT)HELMET/$(BENCH_NAME)/recall/"

run-helmet-niah:
	@echo "=== Running HELMET niah ==="
	$(call RUN_CMD,$(HELMET_BENCH_CMD) --config $(HELMET_DIR)/configs/niah.yaml $(THINKING_FLAG))
	@echo "Results: $(BASE_OUTPUT)HELMET/$(BENCH_NAME)/niah/"

run-helmet-ruler:
	@echo "=== Running HELMET ruler ==="
	$(call RUN_CMD,$(HELMET_BENCH_CMD) --config $(HELMET_DIR)/configs/ruler.yaml $(THINKING_FLAG))
	@echo "Results: $(BASE_OUTPUT)HELMET/$(BENCH_NAME)/ruler/"

run-helmet-all:
	@echo "=== Running all HELMET sub-benchmarks ==="
	@$(MAKE) LOG_FILE=$(LOG_FILE) BENCH_NAME=$(BENCH_NAME) run-helmet-citation
	@$(MAKE) LOG_FILE=$(LOG_FILE) BENCH_NAME=$(BENCH_NAME) run-helmet-longqa
	@$(MAKE) LOG_FILE=$(LOG_FILE) BENCH_NAME=$(BENCH_NAME) run-helmet-summ
	@$(MAKE) LOG_FILE=$(LOG_FILE) BENCH_NAME=$(BENCH_NAME) run-helmet-icl
	@$(MAKE) LOG_FILE=$(LOG_FILE) BENCH_NAME=$(BENCH_NAME) run-helmet-rag
	@$(MAKE) LOG_FILE=$(LOG_FILE) BENCH_NAME=$(BENCH_NAME) run-helmet-rerank
	@$(MAKE) LOG_FILE=$(LOG_FILE) BENCH_NAME=$(BENCH_NAME) run-helmet-recall
	@$(MAKE) LOG_FILE=$(LOG_FILE) BENCH_NAME=$(BENCH_NAME) run-helmet-niah
	@$(MAKE) LOG_FILE=$(LOG_FILE) BENCH_NAME=$(BENCH_NAME) run-helmet-ruler
	@echo "All HELMET sub-benchmarks complete!"

# ============================================================================
# MMLU-Pro-Sampled (Single Command — Future: Per-Subject Expansion)
# ============================================================================
SUBJECTS ?= all
# SUBJECTS ?= physics, computer science, philosophy, engineering
run-mmlupro:
	@echo "=== Running MMLU-Pro-Sampled Benchmark ==="
	@echo "Subjects: $(SUBJECTS)"
	@echo "Sample Fraction: $(SAMPLE_FRACTION)"
	$(call RUN_CMD,python MMLU-Pro/evaluate_from_apiX_sampled.py \
		--url "$(URL)" \
		-m $(MODEL_ID) \
		-n $(WORKERS) \
		-o "$(BASE_OUTPUT)MMLU-Pro-Sampled/$(BENCH_NAME)/" \
		--retry $(RETRY) \
		--max_tokens $(MAX_TOKENS) \
		--assigned_subjects $(SUBJECTS) \
		--sample-fraction $(SAMPLE_FRACTION) \
		--sample-seed 42)
	@echo "Results: $(BASE_OUTPUT)MMLU-Pro-Sampled/$(BENCH_NAME)/"

# ============================================================================
# Utilities
# ============================================================================
list-models:
	curl $(URL)/models -H "Authorization: Bearer $(API_KEY)"

# Preflight: verify vLLM (exactly one model), all python envs, required paths
# and disk space BEFORE starting a long run. run-all-benchmarks depends on this.
check-envs:
	@VLLM_URL=$(URL) VLLM_API_KEY=$(API_KEY) bash scripts/check_envs.sh

clean-results:
	@echo "Cleaning eval_results/..."
	rm -rf $(BASE_OUTPUT)RULER $(BASE_OUTPUT)HELMET $(BASE_OUTPUT)"BFCL_V4" \
		$(BASE_OUTPUT)MMLU-Pro $(BASE_OUTPUT)"MMLU-Pro-Sampled" $(BASE_OUTPUT)GPQA $(BASE_OUTPUT)"TTFT/Throughput Profiling" \
		$(BASE_OUTPUT)MM-TelcoBench
	@echo "Cleaned."
