# Known Issues & Bugs

## Known Issues

### 1. Custom TTFT Benchmark (Not NVIDIA GenAI-Perf)
**Status:** Design Choice  
**Date:** 2026-07-14  
**Description:** We use a custom `bench_perf.py` for TTFT/throughput profiling instead of NVIDIA GenAI-Perf.  
**Reason:** GenAI-Perf requires Triton/TensorRT-LLM backend which is not compatible with our plain vLLM API.  
**Solution:** `benchmarks/bench_perf.py` uses async aiohttp + requests against vLLM's OpenAI-compatible API.

### 2. GPQA Uses Main Dataset (Not Diamond)
**Status:** Design Choice  
**Date:** 2026-07-14  
**Description:** The benchmark runner uses `gpqa_main.csv` instead of `gpqa_diamond.csv`.  
**Reason:** GPQA Diamond is strictly Google-proof and harder; Main is used for broader evaluation.  
**Note:** RULER also uses lm-eval tasks (not NVIDIA's RULER repo) for long-context evaluation.

### 3. HELMET long_qa / summ Not Working
**Status:** Open  
**Date:** 2026-07-14  
**Description:** HELMET `longqa` and `summ` tasks fail during evaluation.  
**Impact:** 2 out of 8 HELMET tasks cannot be run.  
**Workaround:** Run the other 6 tasks (cite, icl, rag, rerank, recall, niah) which work fine.

### 4. Loglikelihood Tasks Incompatible with Chat API
**Status:** Resolved (by removing)  
**Date:** 2026-07-13  
**Description:** Most lm-eval tasks (MMLU, ARC, BoolQ, COPA, etc.) use `loglikelihood` which requires OpenAI's `/completions` endpoint with logprobs.  
**Resolution:** These lm-eval targets have been removed from the Makefile. Only RULER (which uses `generate_until`) is kept.

### 6. BFCL V4 Live Categories Not Working
**Status:** Known Limitation  
**Date:** 2026-07-14  
**Description:** BFCL V4 `live_*` categories (live_simple, live_multiple, live_parallel, etc.) fail during evaluation.  
**Reason:** Live tests are user-contributed and test against real-world APIs (Uber, weather services, etc.). Our vLLM server doesn't have access to these external APIs, causing evaluation failures.  
**Workaround:** Skip live categories when running BFCL V4. Use only non-live and multi-turn categories which use simulated/mock APIs.  
**Note:** This is a known limitation of the BFCL V4 benchmark when running against isolated vLLM instances.

### 7. BFCL V4 Case Sensitivity
**Status:** Open  
**Date:** 2026-07-13  
**Description:** BFCL grader may reject function calls with different casing (e.g., `{"weather": "sunny"}` vs `{"Weather": "sunny"}`).  
**Impact:** May undercount correct function calls.  
**Fix Required:** Patch `ast_checker.py` in `gorilla/berkeley-function-call-leaderboard/bfcl_eval/eval_checker/ast_eval/` to be case-insensitive for function names and parameters.

### 6. BFCL V4 SerpAPI Key Required
**Status:** Open  
**Date:** 2026-07-13  
**Description:** `web_search` agentic tests require SerpAPI key.  
**Solution:** Sign up at https://serpapi.com/ and add `SERPAPI_API_KEY` to `.env` file.

## Environment Notes

- **venv_bench/** — Python 3.11, lm-eval 0.4.12, vllm 0.25.0, mlflow
- **HELMET/env/** — Python 3.11, HELMET benchmark
- **gorilla/env/** — Python 3.11, BFCL V4
- **gpqa/venv/** — Python 3.9, GPQA baseline code
- **API Key:** Read from `.env.local` at runtime via Makefile
- **MLflow Tracking URI:** `http://gcp-prd-ds-mlflow.prd.wynk.internal/`
- **MLflow Experiment:** `LLM-Benchmarking` (unified across all benchmarks)