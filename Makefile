SHELL := /bin/bash

# ============================================================================
# LLM Benchmarking - Unified Makefile
# ============================================================================
# 7 Benchmarks: RULER, HELMET, BFCL V4, MMLU-Pro, GPQA, TTFT/Throughput, MM-TelcoBench
# ============================================================================

.PHONY: help \
	run-all \
	run-ruler compare-ruler \
	run-helmet compare-helmet \
	run-bfcl compare-bfcl \
	run-mmlu compare-mmlu \
	run-gpqa compare-gpqa \
	run-ttft compare-ttft \
	run-mm-telco compare-mm-telco \
	list-models clean-results

# vLLM Configuration
URL ?= http://ds-poc-debian-core-04.prd.adl.internal:4100/v1
BASE_OUTPUT := eval_results/
MODEL ?= Ornith-1.0-35B
API_KEY := $(shell grep VLLM_API_KEY .env.local | cut -d= -f2)
API_URL ?= $(URL)
WORKERS := 8
RETRY := 2
MAX_TOKENS := 82000
HF_TOKEN ?=

# Timestamp for this run
TIMESTAMP := $(shell date +%Y%m%d_%H%M%S)

# Environment variables for GPQA (uses VLLM_API_KEY for VLLM models)
GPQA_ENV := VLLM_API_KEY=$(API_KEY) OPENAI_API_KEY=$(API_KEY)

# Venvs
BENCH_VENV := venv_bench/bin/python
GPQA_VENV := gpqa/venv/bin/python
HELMET_VENV := HELMET/env/bin/activate
BFCL_VENV := gorilla/berkeley-function-call-leaderboard/env/bin/activate

# ============================================================================
# Help
# ============================================================================
help:
	@echo "=== LLM Benchmarking ==="
	@echo ""
	@echo "Benchmarks:"
	@echo "  make run-all            Run ALL benchmarks sequentially (master script)"
	@echo "  make run-ruler          Run RULER (lm-eval long-context)"
	@echo "  make compare-ruler      Compare RULER results + MLflow"
	@echo ""
	@echo "  make run-helmet         Run HELMET (long-context eval)"
	@echo "  make compare-helmet     Compare HELMET results + MLflow"
	@echo ""
	@echo "  make run-bfcl           Run BFCL V4 (function calling)"
	@echo "  make compare-bfcl       Compare BFCL V4 results + MLflow"
	@echo ""
	@echo "  make run-mmlu           Run MMLU-Pro (academic knowledge)"
	@echo "  make compare-mmlu       Compare MMLU-Pro results + MLflow"
	@echo ""
	@echo "  make run-gpqa           Run GPQA (graduate QA)"
	@echo "  make compare-gpqa       Compare GPQA results + MLflow"
	@echo ""
	@echo "  make run-ttft           Run TTFT/Throughput profiling"
	@echo "  make compare-ttft       Compare TTFT results + MLflow"
	@echo ""
	@echo "  make run-mm-telco       Run MM-TelcoBench (telecom QA)"
	@echo "  make compare-mm-telco   Compare MM-TelcoBench results + MLflow"
	@echo ""
	@echo "Utilities:"
	@echo "  make list-models        List models on vLLM server"
	@echo "  make clean-results      Remove all eval_results/"

# ============================================================================
# Run ALL Benchmarks (Master Script)
# ============================================================================
run-all:
	@echo "=== Running ALL Benchmarks Sequentially ==="
	@echo "Model: $(MODEL)"
	@echo "Output: $(BASE_OUTPUT)"
	@echo ""
	@echo "This will run all 7 benchmarks from quickest to longest:"
	@echo "  1. MM-TelcoBench   (~30 min)"
	@echo "  2. TTFT/Throughput (~1 hour)"
	@echo "  3. MMLU-Pro        (~2 hours)"
	@echo "  4. GPQA            (~3 hours)"
	@echo "  5. RULER           (~4 hours)"
	@echo "  6. BFCL V4         (~6 hours)"
	@echo "  7. HELMET          (~8-10 hours)"
	@echo ""
	@echo "Estimated total time: 25-30 hours"
	@echo "Logs saved to: $(BASE_OUTPUT)/run_logs/"
	@echo ""
	@python scripts/run_all_benchmarks.py --model $(MODEL) --output-dir $(BASE_OUTPUT)

# ============================================================================
# 1. RULER (lm-eval)
# ============================================================================
run-ruler:
	@echo "=== Running RULER Benchmark ==="
	@export OPENAI_API_KEY=$(API_KEY); \
	$(BENCH_VENV) benchmarks/run_benchmark.py \
		--model openai-completions \
		--model_args "base_url=$(API_URL)/completions,api_key=$(API_KEY),model=Ornith-1.0-35B" \
		--tasks ruler_qa_squad \
		--output_path $(BASE_OUTPUT) \
		--model_name Ornith-1.0-35B_$(TIMESTAMP)
	@echo "Results: $(BASE_OUTPUT)RULER/Ornith-1.0-35B_$(TIMESTAMP)/"

compare-ruler:
	@echo "=== Comparing RULER Results ==="
	@python compare_ruler.py $(BASE_OUTPUT)RULER/

# ============================================================================
# 2. HELMET
# ============================================================================
run-helmet:
	@echo "=== Running HELMET Benchmark ==="
	$(MAKE) -C HELMET run-all BASE_OUTPUT=$(BASE_OUTPUT) TIMESTAMP=$(TIMESTAMP)
	@echo "Results: $(BASE_OUTPUT)HELMET/Ornith-1.0-35B_$(TIMESTAMP)/"

compare-helmet:
	@echo "=== Comparing HELMET Results ==="
	@python HELMET/compare_helmet.py $(BASE_OUTPUT)HELMET/

# ============================================================================
# 3. BFCL V4
# ============================================================================
run-bfcl:
	@echo "=== Running BFCL V4 Benchmark ==="
	cd gorilla/berkeley-function-call-leaderboard && \
		$(MAKE) run-all BASE_OUTPUT=$(BASE_OUTPUT)"BFCL V4/$(MODEL)_$(TIMESTAMP)/"
	@echo "Results: $(BASE_OUTPUT)BFCL V4/$(MODEL)_$(TIMESTAMP)/"

compare-bfcl:
	@echo "=== Comparing BFCL V4 Results ==="
	@python compare_bfcl.py "$(BASE_OUTPUT)BFCL V4/"

# ============================================================================
# 4. MMLU-Pro
# ============================================================================
run-mmlu:
	@echo "=== Running MMLU-Pro Benchmark ==="
	python MMLU-Pro/evaluate_from_apiX.py \
		--url "$(URL)" \
		-m Ornith-1.0-35B \
		-n $(WORKERS) \
		-o "$(BASE_OUTPUT)MMLU-Pro/Ornith-1.0-35B_$(TIMESTAMP)/" \
		--retry $(RETRY) \
		--max_tokens $(MAX_TOKENS)
	@echo "Results: $(BASE_OUTPUT)MMLU-Pro/Ornith-1.0-35B_$(TIMESTAMP)/"

compare-mmlu:
	@echo "=== Comparing MMLU-Pro Results ==="
	@python compare_mmlu.py "$(BASE_OUTPUT)MMLU-Pro/"

# ============================================================================
# 5. GPQA
# ============================================================================
run-gpqa:
	@echo "=== Running GPQA Benchmark ==="
	$(GPQA_ENV) $(GPQA_VENV) gpqa/baselines/run_baseline.py main \
		--model_name Ornith-1.0-35B \
		--data_filename gpqa/dataset/gpqa_main.csv \
		--prompt_type zero_shot \
		--base_output_dir $(BASE_OUTPUT) \
		--verbose
	@echo "Results: $(BASE_OUTPUT)GPQA/Ornith-1.0-35B_$(TIMESTAMP)/"

compare-gpqa:
	@echo "=== Comparing GPQA Results ==="
	@python compare_gpqa.py "$(BASE_OUTPUT)GPQA/"

# ============================================================================
# 6. TTFT / Throughput Profiling
# ============================================================================
run-ttft:
	@echo "=== Running TTFT/Throughput Profile ==="
	$(BENCH_VENV) benchmarks/bench_perf.py \
		--model Ornith-1.0-35B \
		--api-url $(API_URL) \
		--api-key $(API_KEY) \
		--input-len 512 \
		--output-len 512 \
		--num-prompts 100 \
		--request-rates 1,2,4,8,16,32 \
		--output-dir $(BASE_OUTPUT)
	@echo "Results: $(BASE_OUTPUT)TTFT/Throughput Profiling/Ornith-1.0-35B_$(TIMESTAMP)/"

compare-ttft:
	@echo "=== Comparing TTFT Results ==="
	@python compare_ttft.py "$(BASE_OUTPUT)TTFT/Throughput Profiling/"

# ============================================================================
# 7. MM-TelcoBench
# ============================================================================
run-mm-telco:
	@echo "=== Running MM-TelcoBench ==="
	$(BENCH_VENV) benchmarks/bench_mm_telco.py \
		--model Ornith-1.0-35B \
		--api-url $(API_URL) \
		--api-key $(API_KEY) \
		--tasks all \
		--num-prompts 200 \
		--request-rate 1 \
		--output-dir $(BASE_OUTPUT)
	@echo "Results: $(BASE_OUTPUT)MM-TelcoBench/Ornith-1.0-35B_$(TIMESTAMP)/"

compare-mm-telco:
	@echo "=== Comparing MM-TelcoBench Results ==="
	@python compare_mm_telco.py "$(BASE_OUTPUT)MM-TelcoBench/"

# ============================================================================
# Utilities
# ============================================================================
list-models:
	curl $(URL)/models -H "Authorization: Bearer $(API_KEY)"

clean-results:
	@echo "Cleaning eval_results/..."
	rm -rf $(BASE_OUTPUT)RULER $(BASE_OUTPUT)HELMET $(BASE_OUTPUT)"BFCL V4" \
		$(BASE_OUTPUT)MMLU-Pro $(BASE_OUTPUT)GPQA $(BASE_OUTPUT)"TTFT/Throughput Profiling" \
		$(BASE_OUTPUT)MM-TelcoBench
	@echo "Cleaned."