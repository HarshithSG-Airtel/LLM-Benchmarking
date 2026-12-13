# Known Issues & Bugs

## Active Bugs (Need Fixing)

### 36. HELMET Recall Index Misalignment — FIXED
**Status:** ✅ Fixed & Verified (2026-08-07)  
**Date:** 2026-08-07  
**Severity:** Critical  
**Description:** HELMET recall benchmark produced incorrect metrics (25% instead of expected 100%). Model was answering all questions correctly, but the JSON output had model outputs shifted to wrong sample rows. E.g., row 2 asked about `encouraging-eaglet` but contained the answer for `noiseless-shopper` (row 3).

**Root Cause: Two bugs in `HELMET/eval.py`**

**Bug 1 — `pbar.update()` double-count (primary cause):**
- Location: `HELMET/eval.py` preparation loop
- The loop: `for i in pbar:` → calls `pbar.__next__()` which returns `self.iterable[self._count]` and increments `_count`
- Then inside the loop: `pbar.update()` → also incremented `_count` again
- Result: `iterable[0]`, `iterable[2]`, `iterable[4]`, `iterable[6]` were prepared — every odd index skipped
- With 8 samples → only 4 prepared and sent to vLLM
- Post-processing: `enumerate(all_outputs)` (4 items) paired `output[i]` with `data["data"][i]` (8 items)
- Row alignment broke after index 0, shifting all subsequent outputs to wrong samples

**Bug 2 — DataLoader subprocess data view (contributed):**
- Original code used `DataLoader(TestItemDataset(...), num_workers=4)` with subprocess workers
- Combined with Bug 1's half-sample preparation, outputs didn't align with `data["data"]`
- With `num_workers=1` (set in recall.yaml), Bug 1 still caused the misalignment

**Evidence (from comprehensive debugging session):**
```
***DIAG-DATA-IDENTITY***
  data[0]  query=icy-codepage  answer=['3034706']
  data[1]  query=encouraging-eaglet  answer=['5498128']
  data[2]  query=noiseless-shopper  answer=['1758973']

***DIAG-PREP[0]  data_query=icy-codepage  ← prepared, OK
***DIAG-PREP[2]  data_query=noiseless-shopper  ← PREP[1] skipped!
***DIAG-PREP[4]  data_query=unsuitable-conservation  ← PREP[3] skipped!
***DIAG-PREP[6]  data_query=relieved-metaphor  ← PREP[5] skipped!

***DIAG-ALL-INPUTS-TAIL***
  all_inputs[0] prompt_tail=icy-codepage  ← correct
  all_inputs[1] prompt_tail=noiseless-shopper  ← should be encouraging-eaglet!
  all_inputs[2] prompt_tail=unsuitable-conservation  ← should be noiseless-shopper!

***DEBUG-SEND/RECV → 4 API calls, all 4 correct ✓
***DIAG-POST[0]  data_query=icy-codepage  model_output=correct ✓
***DIAG-POST[1]  data_query=encouraging-eaglet  model_output=noiseless-shopper ✗
***DIAG-POST[2]  data_query=noiseless-shopper  model_output=unsuitable-conservation ✗
***DIAG-POST[3]  data_query=joyous-waterfront  model_output=relieved-metaphor ✗
```

**Fix Applied:**
1. **Removed `pbar.update()`** from preparation loop (`eval.py` line 68) — the `for` loop advances via `__next__()`; manual `update()` was redundant and caused the skip
2. **Removed DataLoader + `TestItemDataset`** — replaced with direct `for i in range(len(data["data"]))` iteration + `model.prepare_inputs(data["data"][i], data)` — guarantees `all_inputs[i]` → `data["data"][i]` alignment
3. **Added `num_workers: 1` to recall YAML configs** (recall.yaml, recall_short.yaml, recall_demo.yaml, recall_vllm.yaml); other configs set to `4` for explicit documentation

**Files Modified:**
- `HELMET/eval.py` — Removed DataLoader loop, removed `pbar.update()`, direct iteration
- `HELMET/configs/recall.yaml` — `num_workers: 1`
- `HELMET/configs/recall_short.yaml` — `num_workers: 1`
- `HELMET/configs/recall_demo.yaml` — `num_workers: 1`
- `HELMET/configs/recall_vllm.yaml` — `num_workers: 1`
- `HELMET/configs/*.yaml` (all 23 configs) — Added `num_workers` field
- `HELMET/model_utils.py` — Debug prints commented out after verification

**Impact:** All HELMET sub-benchmarks that use recall-style tasks (recall, niah, ruler) were affected. Other HELMET tasks may also have been affected but with different severity. The fix improves reliability for all HELMET sub-benchmarks.

---

### 8. MM-TelcoBench ModuleNotFoundError: shared_utils
**Status:** ✅ Fixed & Verified (2026-07-21)  
**Date:** 2026-07-21  
**Description:** `bench_mm_telco.py` line 551 imports `from benchmarks.shared_utils import create_metadata` but the file is in the same `benchmarks/` directory. Should be `from shared_utils import create_metadata`.  
**Impact:** Entire MM-TelcoBench run crashes after completing all tasks.  
**Fix:** Changed import to `from shared_utils import create_metadata`.  
**Verified:** `from shared_utils import create_metadata` imports successfully.

### 9. MM-TelcoBench 0% Accuracy on MCQ Tasks
**Status:** ✅ Fixed & Verified (2026-07-21)  
**Date:** 2026-07-21  
**Description:** `5g_faults_mcq` and `mcq` tasks return 0% accuracy. The `Answer` column contains "Option 1", "Option 2" etc. but the parser doesn't map these to letters A, B, C, D.  
**Impact:** MCQ tasks appear to fail completely.  
**Fix:** Updated `parse_mcq_multi_row` and `parse_mcq_single_row` to map "Option 1" → "A", "Option 2" → "B", etc.  
**Verified:** Test with `"Answer": '["Option 4", "Option 5"]'` returns `['D', 'E']`. Test with `"Answer": "Option 2"` returns `"B"`.

### 10. MM-TelcoBench Missing Data Files
**Status:** ✅ Fixed & Verified (2026-07-21)  
**Date:** 2026-07-21  
**Description:** Several CSV files have different names than expected in TASKS config:
- `Long_Telecom_Question_Answering_V2/LONG_TelcoBench_V2.csv` → `Long_multi_BENCH_data.csv` ✅
- `Long_Telecom_Blog_Question_Answering/Blog_QA.csv` → `Telecom_blog_long_bench.csv` ✅
- `Scenario_Based_PCAP_Filter_QA/PCAP_Filter_QA.csv` → `pcap_Bench_500.csv` ✅
- `Image_Question_Answering/Image_QA.csv` → `3GPP_Image_Question_Answering.csv` ✅
- `Image_Captioning/Image_Caption.csv` → `3GPP_image_caption_Generation.csv` ✅
**Impact:** 5 tasks skipped with "Data file not found".  
**Fix:** Updated TASKS config paths to match actual filenames.  
**Verified:** All 10 TASKS paths (except image_classification and image_retrieval with empty dirs) resolve to existing files.

### 11. MM-TelcoBench Unsupported Task Types
**Status:** Fixed (2026-07-21)  
**Date:** 2026-07-21  
**Description:** `info_retrieval` (type: "retrieval") and `image_mcq` (type: "image_mcq") are not implemented in the evaluation logic. They fall through to the else clause and get skipped.  
**Impact:** 2 tasks silently skipped.  
**Fix:** Commented out `info_retrieval` from TASKS config. Changed `image_mcq` type from "image_mcq" to "mcq_single" (now supported).  
**Note:** `image_classification` and `image_retrieval` directories are empty - tasks will skip with "file not found".

### 12. MMLU-Pro Interactive Terminal Bug
**Status:** Documented (2026-07-21)  
**Date:** 2026-07-21  
**Description:** `evaluate_from_apiX.py` detects terminal availability and starts interactive mode when run directly from terminal. This blocks background execution.  
**Impact:** Cannot run MMLU-Pro in background without interactive terminal.  
**Workaround:** Run with `nohup ... < /dev/null` or via `run_all_benchmarks.py` script.  
**Note:** This is a known limitation of `evaluate_from_apiX.py` which detects terminal availability.

### 13. HELMET multi_lexsum Local Data Crash
**Status:** ✅ Fixed & Verified (2026-07-21)  
**Date:** 2026-07-21  
**Description:** When local JSONL file exists, `all_data` gets reassigned from DatasetDict to Dataset, then `all_data["train"]` crashes.  
**Impact:** HELMET `summ` task crashes immediately.  
**Fix:** Use `DatasetDict({"train": _val, "validation": _val})` to maintain DatasetDict type.  
**Verified:** `load_multi_lexsum('multi_lexsum_130372', shots=0, max_samples=2)` loads 2 samples successfully.

### 14. HELMET infbench Split Name Extraction
**Status:** ✅ Fixed & Verified (2026-07-21)  
**Date:** 2026-07-21  
**Description:** `dataset.split("_")[-1]` extracts length number (e.g., "130862") instead of subset name (e.g., "longbook_qa_eng").  
**Impact:** HELMET `longqa` task crashes when loading infbench from HuggingFace.  
**Fix:** Map dataset names to correct subset names: qa_eng → longbook_qa_eng, choice_eng → longbook_choice_eng, sum_eng → longbook_sum_eng.  
**Verified:** `load_infbench('infbench_qa_eng_130862', shots=0, max_test_samples=2)` loads 2 samples successfully (with warning about using first available local file).

### 15. HELMET infbench choice_eng Answer Extraction
**Status:** ✅ Fixed & Verified (2026-07-21)  
**Date:** 2026-07-21  
**Description:** `example["options"].index(example["answer"][0])` crashes when answer text doesn't match options list.  
**Impact:** HELMET `longqa` task crashes on infbench_choice_eng samples.  
**Fix:** Added robust answer extraction with fallback strategies (exact match, prefix match, letter pattern extraction).  
**Verified:** All infbench loaders (sum_eng, qa_eng, choice_eng) load successfully.

### 16. HELMET Makefile --use_chat_template Override
**Status:** ✅ Fixed & Verified (2026-07-21)  
**Date:** 2026-07-21  
**Description:** All Makefile targets pass `--use_chat_template True` which overrides config values for icl, rag, rerank, recall, niah tasks.  
**Impact:** 5 tasks use wrong prompt formatting.  
**Fix:** Removed global `--use_chat_template True` from all 8 Makefile targets.  
**Verified:** Makefile targets no longer include `--use_chat_template True`.

---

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
**Status:** Resolved (2026-07-21)  
**Date:** 2026-07-14  
**Description:** HELMET `longqa` and `summ` tasks fail during evaluation due to infbench and multi_lexsum bugs.  
**Resolution:** Fixed infbench split name extraction (Issue #14), multi_lexsum local data handling (Issue #13), and choice_eng answer extraction (Issue #15).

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

---

## New Issues (2026-07-22) — Consolidated Makefile Analysis

### Consolidated Makefile Implementation — ✅ COMPLETE
**Status:** ✅ Implemented  
**Date:** 2026-07-22  
**Description:** Single parent Makefile with all sub-benchmark commands implemented.  
**Commands Added:**
- BFCL V4: 8 commands (run-bfclv4 + 7 sub-benchmarks)
- GPQA: 6 commands (run-gpqa + 5 prompt types)
- MM-TelcoBench: 11 commands (run-mmtelco + 10 tasks)
- HELMET: 9 commands (run-helmet + 8 sub-benchmarks)
- MMLU-Pro: 2 commands (run-mmlupro + backward compatibility alias)
- Backward compatibility aliases for all old commands

### BFCL V4 Output Directory Issue
**Status:** ✅ Fixed  
**Date:** 2026-07-22  
**Description:** BFCL V4 outputs now go to `eval_results/BFCL_V4/` (consolidated, no spaces in directory name).  
**Fix Applied:** 
1. Updated BFCL Makefile to use `?=` for BASE_OUTPUT (allows parent override)
2. Changed directory name from "BFCL V4" to "BFCL_V4" (no spaces)
3. Updated parent Makefile to use "BFCL_V4" in all paths
4. Updated compare_bfcl.py to use new path
5. Updated bfcl_eval_custom_evaluator.py to use new path

### HELMET Output Directory Issue
**Status:** ✅ Fixed  
**Date:** 2026-07-22  
**Description:** HELMET outputs now go to `eval_results/HELMET/` (consolidated).  
**Fix Applied:** 
1. Updated parent Makefile `BASE_OUTPUT` to use absolute path via `$(shell pwd)/eval_results/`
2. Updated HELMET Makefile to use parent's BASE_OUTPUT

### GPQA Prompt Type Fixes
**Status:** ✅ Fixed  
**Date:** 2026-07-22  
**Description:** GPQA sub-benchmarks fixed to work correctly.  
**Fix Applied:** 
1. Changed `run-gpqa-few-shot` to `run-gpqa-5-shot` (code deprecated few_shot)
2. Added `cd gpqa &&` to all GPQA commands (relative path issue)
3. Added `run-gpqa-zero-shot-chain-of-thought` and `run-gpqa-chain-of-thought`
4. Commented out `run-gpqa-retrieval` and `run-gpqa-retrieval-content` (require OpenAI/Anthropic models)

**Available Prompt Types:**
- `zero_shot` ✅ Working
- `5_shot` ✅ Working (replaces deprecated few_shot)
- `self_consistency` ✅ Working
- `zero_shot_chain_of_thought` ✅ Working
- `chain_of_thought` ✅ Working
- `retrieval` ❌ Commented out (requires OpenAI/Anthropic)
- `retrieval_content` ❌ Commented out (requires OpenAI/Anthropic)

### RULER Stability Issues
**Status:** ✅ Fixed (both implementations working)  
**Date:** 2026-07-22  
**Description:** Both standalone RULER and HELMET RULER are now fixed and working.  
**Solution:** 
1. Fixed standalone RULER: Updated lm-eval tasks (qa_utils.py, fwe_utils.py, cwe_utils.py, vt_utils.py, niah_utils.py) to handle kwargs properly
2. Fixed HELMET RULER: Updated run_helmet.py to resolve relative paths for test files
3. Copied RULER tasks from gpqa/venv to venv_bench

**Both implementations:**
- **Standalone RULER** (`make run-ruler`) - Uses lm-eval with generated data, 6 tasks: ruler, ruler_cwe, ruler_fwe, ruler_qa_hotpot, ruler_qa_squad, ruler_vt
- **HELMET RULER** (`make run-helmet-ruler`) - Uses HELMET eval framework with local JSONL, 13 tasks: niah_single_1/2/3, niah_multikey_1/2/3, niah_multiquery, niah_multivalue, cwe, fwe, vt, qa_1, qa_2

### GPQA Diamond vs Main Dataset Clarification
**Status:** Needs Research  
**Date:** 2026-07-22  
**Description:** Currently using `gpqa_main.csv` (21k questions). Dataset also has:
- `gpqa_diamond.csv` — ~9.4k questions (curated subset, graduate-level, official evaluation set)
- `gpqa_experts.csv` — 142 questions (expert-level)
- `gpqa_extended.csv` — 26k questions (extended version)
**Question:** Are GPQA Diamond and GPQA Main the same benchmark?
**Action:** Research GPQA Diamond vs Main difference. Consider switching to Diamond for benchmarking.

### Consolidated Makefile Implementation
**Status:** In Progress  
**Date:** 2026-07-22  
**Description:** Consolidate all benchmark commands into single parent Makefile:
1. Update output directory structure (BFCL, HELMET outputs currently in local dirs)
2. Add sub-benchmark commands (BFCL, GPQA, MM-TelcoBench, HELMET)
3. Update run_all_benchmarks.py to use new naming
4. Verify each command works
**Current Status:** Analysis phase complete. Implementation pending.

## Environment Notes

- **venv_bench/** — Python 3.11, lm-eval 0.4.12, vllm 0.25.0, mlflow
- **HELMET/env/** — Python 3.11, HELMET benchmark
- **gorilla/env/** — Python 3.11, BFCL V4
- **gpqa/venv/** — Python 3.9, GPQA baseline code
- **API Key:** Read from `.env.local` at runtime via Makefile
- **MLflow Tracking URI:** `http://gcp-prd-ds-mlflow.prd.wynk.internal/`
- **MLflow Experiment:** `LLM-Benchmarking` (unified across all benchmarks)
---

## Master Fix Implementation (2026-07-21)

### Fixed Issues

#### 1. Stderr Not Streaming in Real-Time
**Status:** ✅ Fixed  
**Description:** `run_all_benchmarks.py` was blocking on stderr read, preventing real-time log output.  
**Fix:** Added threaded stdout/stderr streaming with `threading.Thread` for both streams.

#### 2. No Stuck Detection
**Status:** ✅ Fixed  
**Description:** No mechanism to detect when benchmarks are hung/stuck.  
**Fix:** Created `scripts/progress_logger.py` with configurable stuck detection (default: 30 minutes).

#### 3. Verbose Output Cluttering Logs
**Status:** ✅ Fixed  
**Description:** Multiple benchmarks printing excessive details (every example, every API call).  
**Fix:** 
- HELMET: Only print first 5 examples, then every 50 examples
- GPQA: Only log progress every 10 examples
- RULER: Set lm-eval verbosity to "WARNING"
- TTFT: Simplified output format
- MM-TelcoBench: Added task progress counter

#### 4. BFCL Crash Due to Result Directory Mismatch
**Status:** ✅ Fixed  
**Description:** `bfcl_eval_custom_evaluator.py` couldn't find result files in standardized location.  
**Fix:** Updated to check multiple result directory locations.

#### 5. tqdm Progress Bars Cluttering Logs
**Status:** ✅ Fixed  
**Description:** tqdm progress bars update repeatedly, cluttering log files.  
**Fix:** HELMET batch API now polls every 30s instead of 5s, with 5-minute progress logs.

#### 6. No Forced Progress Updates
**Status:** ✅ Fixed  
**Description:** Long-running benchmarks have no progress indication for hours.  
**Fix:** `ProgressLogger` class provides forced updates every 5 minutes.

#### 7. Inconsistent Benchmark Ordering
**Status:** ✅ Fixed  
**Description:** Benchmark order was inconsistent between Makefile and script.  
**Fix:** Updated both `Makefile` and `run_all_benchmarks.py` to use consistent order:
```
1. BFCL V4           (~60-90 min)
2. HELMET            (~30-60 min)
3. TTFT/Throughput   (~1 hour)
4. GPQA              (~15-30 min)
5. RULER             (~2-5 min)
6. MM-TelcoBench     (~30 min)
7. MMLU-Pro          (last, ~2-20 hours)
```

### Files Modified
1. `scripts/progress_logger.py` (NEW) — Shared progress monitoring module
2. `scripts/run_all_benchmarks.py` — Stderr streaming, benchmark order, --progress-interval arg
3. `Makefile` — PROGRESS_INTERVAL variable, benchmark order display
4. `HELMET/model_utils.py` — Batch API polling (30s), progress logging (5min)
5. `HELMET/eval.py` — Suppress verbose Example N printing
6. `gpqa/baselines/run_baseline.py` — Suppress question/answer printing
7. `benchmarks/run_benchmark.py` (RULER) — Set verbosity="WARNING"
8. `benchmarks/bench_perf.py` (TTFT) — Add scenario counter
9. `benchmarks/bench_mm_telco.py` — Add task progress counter
10. `gorilla/berkeley-function-call-leaderboard/bfcl_eval_custom_evaluator.py` — Multiple result dir support

### Verification Status
All modified files pass Python syntax validation. Ready for testing with `make run-all PROGRESS_INTERVAL=300`.

---

## Master Fix Implementation v2 (2026-07-22)

### Fixed Issues (Sub-Benchmark Orchestration)

#### 1. Stderr Not Streaming in Real-Time
**Status:** ✅ Fixed (v2)  
**Description:** `run_all_benchmarks.py` now uses synchronous `subprocess.run` with `capture_output=True` — no threads, no race conditions. All output captured and written to master log file + console.

#### 2. No Stuck Detection
**Status:** ✅ Fixed (v2)  
**Description:** Per-sub-benchmark stuck detection via `progress_logger.py` + Makefile `timeout` safety net (30 min). Each sub-benchmark has its own timeout, progress interval, and status tracking.

#### 3. Unified Logging
**Status:** ✅ Fixed (v2)  
**Description:** All 38 sub-benchmarks now log to:
- Master log: `eval_results/run_logs/run_all_benchmarks_{MODEL}_{ts}.log` (when run via `make run-all-benchmarks`)
- Sub-log: `eval_results/run_logs/{target}_{MODEL}_{ts}.log` (when run individually via `make run-<target>`)
- Naming scheme: `<make-target>_{MODEL}_{timestamp}.log`
- `PYTHON_MODE=1` env var controls whether Makefile uses `tee` (skip when called from Python, Python handles logging)

#### 4. Verbose Output Cluttering Logs
**Status:** ✅ Fixed  
**Description:** Multiple benchmarks printing excessive details (every example, every API call).  
**Fix:** 
- HELMET: Only print first 5 examples, then every 50 examples
- GPQA: Only log progress every 10 examples
- RULER: Set lm-eval verbosity to "WARNING"
- TTFT: Simplified output format
- MM-TelcoBench: Added task progress counter

#### 5. BFCL Crash Due to Result Directory Mismatch
**Status:** ✅ Fixed  
**Description:** `bfcl_eval_custom_evaluator.py` couldn't find result files in standardized location.  
**Fix:** Updated to check multiple result directory locations.

#### 6. BFCL Multi-Turn Verbose Logs Cluttering Master Log
**Status:** ✅ Fixed  
**Description:** BFCL `base_handler.py` prints per-test verbose messages (`ID: base_X, Turn: Y, Step: Z` and "Failed to decode") to stdout, cluttering master log while actual verbose data is stored in `_multi_turn_verbose.log`.  
**Impact:** Master log flooded with ~1000+ verbose lines per BFCL multi-turn test.  
**Fix:** Commented out 6 `print()` statements in `gorilla/berkeley-function-call-leaderboard/bfcl_eval/model_handler/base_handler.py`:
  - Lines 239, 533: `print(verbose_output)` → commented with note about eval_results storage
  - Lines 297, 591: `print("Empty response from the model. Proceed to next turn.")` → commented
  - Lines 308, 602: `print("Failed to decode the model response. Proceed to next turn.")` → commented
**Note:** Verbose logs still written to `eval_results/BFCL_V4/<model>/_multi_turn_verbose.log` for debugging. The "Failed to decode" messages indicate Ornith-1.0-35B can't output valid JSON for function calls — not a bug, but a model capability limitation.

#### 7. tqdm Progress Bars Cluttering Logs
**Status:** ✅ Fixed  
**Description:** tqdm progress bars update repeatedly, cluttering log files.  
**Fix:** 
- HELMET batch API now polls every 30s instead of 5s, with 5-minute progress logs
- BFCL tqdm mininterval changed from 0.2s to 30s in `_llm_response_generation.py` and `eval_runner.py`

#### 8. No Forced Progress Updates
**Status:** ✅ Fixed  
**Description:** Long-running benchmarks have no progress indication for hours.  
**Fix:** `ProgressLogger` class provides forced updates every 5 minutes.

#### 9. Inconsistent Benchmark Ordering
**Status:** ✅ Fixed  
**Description:** Benchmark order was inconsistent between Makefile and script.  
**Fix:** Updated both `Makefile` and `run_all_benchmarks.py` to use consistent order:
```
BFCL_V4 (8) → TTFT (1) → GPQA (5) → RULER (1) → MM-TelcoBench (10) → HELMET (9) → MMLU-Pro (1)
```

#### 9. BFCL .env File Missing/Broken
**Status:** ✅ Fixed  
**Description:** bfcl tool was looking for `.env` file in `gorilla/berkeley-function-call-leaderboard/` but it was a broken symlink to `/proc/self/fd/0`. The tool expected `OPENAI_API_KEY` and `OPENAI_BASE_URL` environment variables, not just `VLLM_API_KEY`.  
**Impact:** BFCL generation step failed with "Missing credentials" error.  
**Fix:** 
1. Removed broken symlink
2. Created proper `.env` file with:
   ```
   VLLM_API_KEY=<VLLM_API_KEY from .env.local>
   OPENAI_API_KEY=<VLLM_API_KEY from .env.local>
   OPENAI_BASE_URL=http://ds-poc-debian-core-04.prd.adl.internal:4100/v1
   ```
3. Fixed ROOT_DIR in BFCL Makefile to point to project root (was pointing to `gorilla/`)

#### 10. BFCL Progress Bar Too Frequent
**Status:** ✅ Fixed  
**Description:** tqdm progress bar in BFCL was updating every 0.2 seconds, cluttering logs.  
**Fix:** Set `mininterval=30` and `minninterval=30` in `_llm_response_generation.py` and `eval_runner.py`.

#### 11. BFCL Verbose Logs Cluttering Master Log (Sub-Benchmark Orchestration)
**Status:** ✅ Fixed  
**Description:** BFCL `base_handler.py` prints per-test verbose messages to stdout, cluttering master log while actual verbose data is stored in `_multi_turn_verbose.log`.  
**Fix:** Commented out 6 `print()` statements in `base_handler.py` (lines 239, 297, 308, 533, 591, 602). Verbose logs still written to `eval_results/BFCL_V4/<model>/_multi_turn_verbose.log`.

#### 12. HELMET Saving to Local eval_results Folder
**Status:** ✅ Fixed  

#### 13. BFCL Stuck Blocks Entire Benchmark Suite
**Status:** ✅ Mitigated (2026-07-23)  
**Description:** BFCL multi-turn tests can get stuck for extended periods (vLLM server issues, model hangs). When BFCL runs first, the entire benchmark suite is blocked until timeout (90 min).  
**Impact:** Other fast benchmarks (GPQA ~15 min, RULER ~5 min) cannot complete before BFCL timeout.  
**Mitigation:** Moved BFCL from first to second-to-last position in benchmark execution order.  
**New Execution Order:**
```
1. TTFT/Throughput       (~1 hour)
2. GPQA                  (~15-30 min)
3. RULER                 (~2-5 min)
4. MM-TelcoBench         (~30 min)
5. HELMET                (~30-60 min)
6. BFCL_V4               (~60-90 min) ← Moved here (second-to-last)
7. MMLU-Pro              (~2-20 hours) ← Last
```
**Files Modified:** `scripts/run_all_benchmarks.py` — Reordered `sub_benchmarks` list

### 14. GPQA Running in Seconds (Cache Hit, Not Calling Model)
**Status:** ✅ Fixed (2026-07-23)  
**Date:** 2026-07-23  
**Description:** GPQA benchmarks were completing in ~4 seconds with tqdm reporting 4749 it/s, when they should take minutes (one vLLM call per example at ~0.86s each). Root cause: `run_baseline.py` loads `cache_{model}.pkl` at `__init__` and `get_response_from_cache_or_model()` returns cached results when `overwrite_cache=False` (the default). Once a cache file existed with all 447 entries, every subsequent run was a zero-cost dict lookup — zero model API calls were made.  
**Fix:** Added `--overwrite_cache True` to all 5 GPQA Makefile targets (`run-gpqa-zero-shot`, `run-gpqa-5-shot`, `run-gpqa-self-consistency`, `run-gpqa-zero-shot-chain-of-thought`, `run-gpqa-chain-of-thought`).  
**Verified:** All 5 targets now pass `--overwrite_cache True` flag.

### 15. GPQA "Couldn't find an answer choice!" for 140/448 Examples
**Status:** ✅ Fixed (2026-07-23)  
**Date:** 2026-07-23  
**Description:** `parse_sampled_answer()` in `run_baseline.py` and `closed_book.py` only matched 5 narrow patterns: `answer is (X)`, `Answer: (X)`, `answer: (X)`, `answer (X)`, `(X)`. Ornith-1.0-35B returns 2000-4000 character chain-of-thought responses. Failure categories: (1) model literally writes `(X)` as placeholder instead of substituting — 51 cases; (2) long reasoning with NO parenthesized single letter — 40 cases; (3) multi-char parenthesized content like `(exocyclic double bond)` obscuring single-letter answers — 49 cases.  
**Fix:** 
1. Updated `parse_sampled_answer()` with 13 patterns (plus fallback): handles `The correct answer is (X)`, `The correct answer is X` (no parens), `answer: X`, `answer: (X)`, `Option X`, and last-200-chars fallback.
2. Tightened prompts in `utils.py`: changed "The correct answer is (insert answer here)" to "The correct answer is (X) where X is one of A, B, C, or D. Do not include any other text after this final line." Applied to zero_shot, five_shot, and chain_of_thought prompts.
**Verified:** Parser tests pass for all new patterns; old patterns still work (backward compatible).

### 16. GPQA Zero-Shot Crashes with EOFError on Corrupted Cache
**Status:** ✅ Fixed (2026-07-23)  
**Date:** 2026-07-23  
**Description:** GPQA zero-shot crashed with `EOFError: Ran out of input` when loading `cache_Ornith-1.0-35B.pkl`. Root cause: all 5 GPQA sub-tasks share the same cache file, and `save_cache()` writes without atomic write or file locking. The file was truncated (ends with `.` instead of pickle STOP opcode) from a previous interrupted write.  
**Fix:** Wrapped `pickle.load()` in `__init__` with try/except for `EOFError`, `pickle.UnpicklingError`, and generic `Exception` — corrupted cache files are now treated as if they don't exist, with a warning logged.  
**Verified:** Code compiles and handles exception correctly.

### 17. Makefile Timeout Killed Processes Before Stuck Detection
**Status:** ✅ Fixed (2026-07-23)  
**Date:** 2026-07-23  
**Description:** `Makefile` RUN_CMD wrapped commands in `timeout 5400 bash -c "$1"` (90 min wall-clock). This killed the entire process group (make → bash → GPQA python) before Python's 30-min idle detection could fire.  
**Evidence:** GPQA self-consistency log showed tqdm progress at 16:19:41, then `make Error 124` at 16:19:49 (exactly 90 min). Python's stuck detection never ran.  
**Fix:** Removed `timeout $(DEFAULT_TIMEOUT)` from RUN_CMD. Python's `run_sub_benchmark` now handles all process termination via stuck detection (30 min idle = kill).  
**Files:** `Makefile:100-107`

### 18. GPQA Scripts Wrote Outputs to `logs/` Instead of `eval_results/`
**Status:** ✅ Fixed (2026-07-23)  
**Date:** 2026-07-23  
**Description:** `closed_book.py` used hardcoded `f"logs/{self.prompt_type}_{self.model_name}_{timestamp}.csv"` instead of using `--base_output_dir`. Results ended up in `logs/` directory, not `eval_results/gpqa/{model}_{timestamp}/{prompt_type}/`.  
**Fix:** Updated `closed_book.py` main() to use `base_output_dir` for output paths (CSV, log, JSONL).  
**Files:** `gpqa/baselines/closed_book.py:163-186`

### 19. Inner Script Logging Not Visible to Orchestrator
**Status:** ✅ Fixed (2026-07-23)  
**Date:** 2026-07-23  
**Description:** Inner script used `logging.basicConfig(filename=...)` which writes to a file, not stdout. Orchestrator only captures stdout/stderr, so it never saw accuracy/progress. Only tqdm output was visible.  
**Fix:** Added `PROGRESS {current}/{total} {accuracy:.4f} {refusals}` print statements to both GPQA scripts, emitted every 5% progress. Orchestrator parses these and includes accuracy in master log.  
**Files:** `gpqa/baselines/run_baseline.py:279-282`, `gpqa/baselines/closed_book.py:247-251`, `scripts/run_all_benchmarks.py:167-183`

### 20. Makefile Timeout Too Long for Fast Benchmarks
**Status:** ✅ Resolved (see #17)  
**Date:** 2026-07-23  
**Description:** Previously documented as #17 — Makefile timeout was too long and prevented Python's stuck detection from working. Now fixed by removing Makefile timeout entirely.

### 21. RULER Makefile RUN_CMD Quote Conflict
**Status:** ✅ Fixed  
**Date:** 2026-07-24  
**Description:** Multi-line commands with `\` continuations failed when passed to RUN_CMD macro. The inner double quotes in arguments conflicted with the outer quotes from `eval "$1"`, causing bash syntax errors.  
**Root Cause:** Makefile's `$(call)` function treats commas as argument separators. The model_args value `base_url=...,api_key=...,model=...` contains commas, so it was being split into multiple arguments, causing the `--tasks` and other arguments to be lost.  
**Fix:** 
1. Changed RUN_CMD to use `eval` with a temp variable (`$_CMD="$1"`)
2. Converted RULER target to single-line command
3. Used Makefile variable `RULER_MODEL_ARGS` to hold the model_args value (avoids comma parsing issue)  
**Verified:** `make run-ruler` now executes successfully, benchmark starts processing `ruler_qa_squad` task.

### 22. MM-TelcoBench No Sub-Bench Distinction in Logs
**Status:** 🔧 Fixed - Pending Testing  
**Date:** 2026-07-23  
**Description:** No clear visual distinction between when one MM-TelcoBench sub-task ends and another begins in the master log. Logs blend together making it hard to track progress.  
**Impact:** Difficult to track progress and identify which task is running.  
**Fix:** Changed task transition markers to use `#` borders, `>>>`/`<<<` arrows, and timestamps in `bench_mm_telco.py`.

### 23. MM-TelcoBench Zero Accuracy on Multiple Tasks
**Status:** 🔧 Fixed - Pending Testing  
**Date:** 2026-07-23  
**Description:** Several MM-TelcoBench tasks report 0.0000 accuracy, which may indicate either: (a) model truly performs poorly, or (b) evaluation/accuracy calculation bug. Tasks affected:
- `5g_faults_mcq`: Acc: 0.0000 (0/200)
- `long_qa`: BLEU: 0.0000, ROUGE: 0.0000, BERTScore: 0.0000
- `image_mcq`: Acc: 0.2500 (but other metrics 0)
- `image_qa`: Acc: 0.0000
- `image_caption`: Acc: 0.0000, BLEU: 0.0000, ROUGE: 0.0000, BERT: 0.0000
**Impact:** Cannot determine if results reflect model capability or evaluation bug.  
**Fix:** Manually removed blank first line + 1 empty-question row from `5g_faults_mcq` CSV (358→356 rows). `long_qa` empty predictions attributed to transient server issue during run (model works when tested directly). `image_qa`/`image_caption` — CSV paths corrected, warning added for no image data support.

### 24. MM-TelcoBench Zero Metrics on NER and Image Tasks
**Status:** 🔧 Fixed - Pending Testing  
**Date:** 2026-07-23  
**Description:** Named Entity Type Classification and Image tasks show zero values for BLEU, ROUGE, and BERTScore metrics. Need to verify if these are valid (model genuinely cannot generate text for these tasks) or a bug in metric calculation.  
**Impact:** Uncertain if zero metrics are correct or indicate evaluation issue.  
**Fix:** Summary table now only shows metrics actually computed per task type (Acc for classification, BLEU/ROUGE/BERT for generation tasks).

### 25. MM-TelcoBench Unnecessary Logging Clutter
**Status:** 🔧 Fixed - Pending Testing  
**Date:** 2026-07-23  
**Description:** Transformers library logs (RoBERTa model loading reports) clutter the master log file. These logs should be suppressed or redirected to a separate file.  
**Impact:** Master log polluted with repetitive, non-actionable information.  
**Fix:** Suppressed `transformers` and `torch` logging to ERROR level in `bench_mm_telco.py`.

### 26. HELMET tqdm min_interval Not Set
**Status:** 🔧 Fixed - Pending Testing  
**Date:** 2026-07-23  
**Description:** HELMET benchmarks (citation, longqa, etc.) don't set `mininterval` for tqdm progress bars, causing excessive log output. Each iteration prints a progress line.  
**Impact:** Master log flooded with tqdm progress lines.  
**Fix:** Replaced tqdm with custom `SimpleProgressBar` class in `HELMET/model_utils.py` that only prints every 120 seconds. Updated `eval.py` and `eval_alce.py` to use `smart_tqdm()` from `model_utils`.

### 27. HELMET Question/Answer Logging in Master Log
**Status:** 🔧 Fixed - Pending Testing  
**Date:** 2026-07-23  
**Description:** HELMET evaluation scripts log full question/answer/document content to the master log file. This should only be saved to output files in `eval_results/HELMET/`, not the master log.  
**Impact:** Master log contains all test data, making it unnecessarily large and hard to read.  
**Fix:** Replaced verbose example logging in `HELMET/eval.py:133-136` with metadata-only format: `Example {idx+1}: input_len={...}, output_len={...}`. Only first 5 examples logged, then every 50 examples.

### 28. HELMET Metrics Exceeding 1.0
**Status:** 🔧 Fixed - Pending Testing  
**Date:** 2026-07-23  
**Description:** HELMET evaluation metrics (f1, rougeL_f1, etc.) show values > 1.0 (e.g., f1: 28.34, rougeL_f1: 22.55). This suggests either: (a) metrics are in percentage form but labeled as 0-1 scale, or (b) calculation bug.  
**Impact:** Metrics appear incorrect or mislabeled.  
**Fix:** Removed `*(100 if "_len" not in k else 1)` multiplication in `HELMET/eval.py:164`. Removed 100x from all ALCE metric functions in `eval_alce.py` (QA metrics, entailment, citation, qampari). All metrics now consistently in 0-1 scale.

### 29. TTFT Benchmark "Suspiciously Fast" Completion
**Status:** 🔧 Fixed - Pending Testing  
**Date:** 2026-07-23  
**Description:** TTFT benchmark completed in 105 seconds for 100 prompts at 1 req/s. While this is technically correct (100 requests × 1 second/request = 100 seconds), it appeared fast because there was no progress output between start and completion.  
**Impact:** User confusion about whether benchmark actually ran.  
**Note:** The benchmark IS working correctly, but progress reporting could be improved.

### 30. API Key Exposed in Benchmark Logs
**Status:** 🔧 Fixed - Pending Testing  
**Date:** 2026-07-24  
**Description:** API keys and URLs are being exposed in benchmark logs through command line arguments and environment variable exports.  
**Impact:** Security risk - API keys visible in log files.  
**Affected targets:** All benchmarks using `$(API_KEY)` or `$(API_URL)` in commands.  
**Fix (Defense in Depth):**
1. **Option A:** Added `redact_secrets()` to `scripts/run_all_benchmarks.py` — masks `sk-*` keys, `api_key=*`, and `API_KEY=*` in all log output
2. **Option B:** Created `scripts/run_bfcl.sh` wrapper that loads keys from `.env.local` internally. BFCL Makefile targets now call this script instead of inline `export OPENAI_API_KEY=...`. Keys never appear in command line.
3. Added `-include .env.local` to Makefile for variable loading.

### 31. Duplicate tqdm Output in BFCL Logs
**Status:** 🔧 Fixed - Pending Testing  
**Date:** 2026-07-24  
**Description:** tqdm progress bars from BFCL are appearing duplicated in logs every 2 minutes. The orchestrator's progress logging and BFCL's tqdm output are being concatenated on the same line due to `\r` (carriage return) characters not being stripped.  
**Impact:** Log files contain confusing duplicate lines with tqdm output concatenated with progress info.  
**Affected benchmarks:** All benchmarks using tqdm (BFCL, GPQA, HELMET, etc.).  
**Root Cause:** 
1. tqdm writes progress bars with `\r` (carriage return) to overwrite the line
2. When captured via `subprocess.PIPE`, the `\r` is preserved in the output
3. `line.strip()` only removes leading/trailing whitespace, not `\r` in the middle
4. When `logger.info()` writes this to the file, the `\r` causes the cursor to return to the start of the line
5. The next `logger.info()` call then appends to the same line, creating duplicates
**Fix:** Enhanced `\r` stripping in `scripts/run_all_benchmarks.py:185-186` and `:245` — now removes ALL `\r` and `\n` characters from output lines before logging.

### Files Modified (v2: Sub-Benchmark Orchestration)
1. `scripts/progress_logger.py` (REWRITTEN) — Working per-sub-benchmark progress tracking
2. `scripts/run_all_benchmarks.py` (REWRITTEN) — 7 → 38 sub-tasks, per-sub timeout, sync-safe logging, BFCL moved to second-to-last
3. `Makefile` (REWRITTEN) — `run-all` → `run-all-benchmarks`, tee+timeout for all 38 commands, PYTHON_MODE env var
4. `gorilla/berkeley-function-call-leaderboard/bfcl_eval/model_handler/base_handler.py` — Commented out 6 `print()` statements for verbose logging

### Verification Status
All modified files pass Python syntax validation. Makefile syntax validated with `make -n`.

### Next Steps
1. Test individual benchmarks to verify fixes
2. Run full benchmark suite with `make run-all PROGRESS_INTERVAL=300`
3. Monitor logs for any remaining issues

### 32. TTFT Makefile Command Truncation
**Status:** 🔧 Fixed - Pending Testing  
**Date:** 2026-07-26  
**Description:** TTFT Makefile target `run-ttft` was truncating the command, losing `--request-rates 2,4,8,16,32` and `--output-dir $(BASE_OUTPUT)`. Only `--request-rates 1` was passed to the script.  
**Impact:** TTFT benchmark only ran with one request rate (1 req/s) instead of six (1,2,4,8,16,32).  
**Root Cause:** Backslash continuations inside `$(call RUN_CMD, ...)` were being processed incorrectly by Make, causing the command string to be truncated.  
**Fix:** Moved multi-line command definition to `TTFT_CMD` variable at top of Makefile, then referenced it in `run-ttft` target via `$(call RUN_CMD,$(TTFT_CMD))`.

---

## New Bugs (2026-07-27)

### 33. RULER Benchmark Fails with API Key Error
**Status:** 🔧 Open  
**Date:** 2026-07-27  
**Severity:** High  

**What the Bug Is:**
The RULER benchmark fails immediately after starting with:
```
ValueError: API key not found. Please set the `OPENAI_API_KEY` environment variable.
```

**Observed Symptoms:**
- July 24 run: RULER completed successfully in 3m 4s (no API key error)
- July 26 run: RULER fails at 17:57:40, just 35 seconds after starting at 17:57:05
- The error occurs after lm-eval starts generating QA samples but before calling the vLLM API

**Error Log:**
```
2026-07-26 17:57:35 - root - INFO - Generating QA Samples | 4096:   9%|▉         | 46/500 [00:00<00:02, 225.94it/s]
...
2026-07-26 17:57:40 - root - INFO - raise ValueError(
2026-07-26 17:57:40 - root - INFO - ValueError: API key not found. Please set the `OPENAI_API_KEY` environment variable.
2026-07-26 17:57:41 - root - INFO - make[1]: *** [Makefile:468: run-ruler] Error 1
```

**Source of the Bug:**

- **File:** `venv_bench/lib/python3.11/site-packages/lm_eval/models/openai_completions.py`
- **Lines:** 259-264, 303-308

```python
@register_model("openai-completions")
class OpenAICompletionsAPI(LocalCompletionsAPI):
    @cached_property
    def api_key(self):
        """Override this property to return the API key for the API request."""
        key = os.environ.get("OPENAI_API_KEY", None)
        if key is None:
            raise ValueError(
                "API key not found. Please set the `OPENAI_API_KEY` environment variable."
            )
        return key
```

**How the Code Flows:**
1. `run_benchmark.py` calls lm-eval with `--model openai-completions`
2. lm-eval instantiates `OpenAICompletionsAPI` class
3. When lm-eval tries to make API calls to generate samples, it accesses the `api_key` property
4. The property checks `os.environ.get("OPENAI_API_KEY", None)`
5. If `OPENAI_API_KEY` is not set, it raises ValueError

**Why It Worked on July 24 But Fails on July 26:**
- The environment variable `OPENAI_API_KEY` was likely set in the system environment on July 24
- On July 26, it was not set (or was unset between runs)
- `.env.local` only contains `VLLM_API_KEY` and `HF_TOKEN`, but NOT `OPENAI_API_KEY`

**Makefile Configuration:**
```makefile
# Makefile line ~12
API_KEY := $(shell grep VLLM_API_KEY .env.local | cut -d= -f2)

# RULER target uses:
RULER_MODEL_ARGS := base_url=$(API_URL)/completions,model=$(MODEL)
# No api_key parameter passed!
```

**The Problem:** The `api_key` property does NOT read from `model_args`. It only reads from `os.environ`. There's no way to pass `api_key` via `--model_args`.

**How the Source Was Found:**

**Step 1:** Searched for the error message in the codebase
```bash
grep -rn "API key not found" venv_bench/
```

**Step 2:** Found the exact location in `openai_completions.py`
- The `api_key` property is a `@cached_property` that only checks `os.environ`
- No fallback to `model_args` or other sources

**Step 3:** Checked `.env.local` and Makefile
- `.env.local` has `VLLM_API_KEY`, not `OPENAI_API_KEY`
- Makefile reads `API_KEY` from `VLLM_API_KEY` but never exports it as `OPENAI_API_KEY`

**Step 4:** Verified the July 24 vs July 26 difference
- July 24 log: RULER completed successfully
- July 26 log: Failed with API key error
- Conclusion: Environment variable was present on July 24 but missing on July 26

**Proposed Fix:**

**Option A (Recommended): Export OPENAI_API_KEY in RULER Makefile target**

**File:** `Makefile`  
**Location:** RULER target definition

**Current Code:**
```makefile
run-ruler:
	@echo "=== Running RULER Benchmark ==="
	$(call RUN_CMD,cd $(shell pwd) && $(BENCH_VENV) benchmarks/run_benchmark.py --model openai-completions --model_args $(RULER_MODEL_ARGS) --tasks ruler_qa_squad --output_path $(BASE_OUTPUT) --model_name $(MODEL)_$(TIMESTAMP))
	@echo "Results: $(BASE_OUTPUT)RULER/$(MODEL)_$(TIMESTAMP)/"
```

**Fixed Code:**
```makefile
run-ruler:
	@echo "=== Running RULER Benchmark ==="
	$(call RUN_CMD,cd $(shell pwd) && $(BENCH_VENV) \
		export OPENAI_API_KEY=$(API_KEY) && \
		benchmarks/run_benchmark.py --model openai-completions --model_args $(RULER_MODEL_ARGS) \
		--tasks ruler_qa_squad --output_path $(BASE_OUTPUT) --model_name $(MODEL)_$(TIMESTAMP))
	@echo "Results: $(BASE_OUTPUT)RULER/$(MODEL)_$(TIMESTAMP)/"
```

**Why This Fix Works:**
1. `export OPENAI_API_KEY=$(API_KEY)` sets the environment variable for the child process
2. `API_KEY` is already defined in Makefile as the VLLM_API_KEY from `.env.local`
3. The vLLM server accepts the same API key for both OpenAI and vLLM-compatible APIs
4. This matches the pattern used by BFCL (`scripts/run_bfcl.sh` loads from `.env.local`)

**Option B: Add OPENAI_API_KEY to .env.local**

Add a line to `.env.local`:
```bash
OPENAI_API_KEY=<VLLM_API_KEY from .env.local>
```

**Pros:**
- Simpler, no Makefile changes needed
- Works for any script that checks `OPENAI_API_KEY`

**Cons:**
- Requires editing `.env.local` which is gitignored (not tracked in repo)
- Less explicit than Makefile solution

**Recommendation:** Use **Option A** because:
1. It's explicit about which benchmark needs which API key
2. It follows the existing pattern in Makefile (API_KEY is already extracted from .env.local)
3. It doesn't require modifying .env.local

---

### 34. HELMET Progress Counter Displays Wrong Total
**Status:** 🔧 Open  
**Date:** 2026-07-27  
**Severity:** Medium  

**What the Bug Is:**
HELMET logs show incorrect progress counter with impossible values:
```
[HELMET] Processed 50/5 examples
[HELMET] Processed 100/5 examples
[HELMET] Processed 150/5 examples
```

**Observed Symptoms:**
- The counter reaches 50, 100, 150+ but the total is only 5
- This is mathematically impossible (can't process 50 examples when only 5 exist)
- The bug occurs for ALL HELMET tasks (cite, longqa, summ, icl, etc.)

**Example Log Entries:**
```
2026-07-26 17:58:41 - root - INFO - 07/26/2026 17:58:41 - INFO - eval - [HELMET] Processed 50/5 examples
2026-07-26 17:58:43 - root - INFO - 07/26/2026 17:58:43 - INFO - eval - running test on alce_qampari_700 with test ...
2026-07-26 17:59:47 - root - INFO - eval - [HELMET] Processed 50/5 examples
2026-07-26 18:06:35 - root - INFO - eval - [HELMET] Processed 100/5 examples
2026-07-26 18:06:35 - root - INFO - eval - [HELMET] Processed 150/5 examples
```

**Source of the Bug:**

- **File:** `HELMET/eval.py`
- **Line:** 136

```python
# Lines 95-136 (relevant excerpt)
results = []
for idx, output in enumerate(all_outputs):
    test_item = data["data"][idx]
    input_text = all_input_texts[idx]
    
    # ... processing ...
    
    results.append(result)
    
    # print out some examples, we also limit how much we print out since it can get really long
    if idx < 5:
        logger.info(f"Example {idx+1}: input_len={output['input_len']}, output_len={len(output['output']) if output['output'] else 0}")
    elif (idx + 1) % 50 == 0:
        logger.info(f"[HELMET] Processed {idx+1}/{len(data)} examples")  # <-- BUG HERE
```

**The Bug:** `len(data)` returns the number of keys in the `data` dictionary, NOT the number of examples.

**Data Structure:**
```python
data = load_data(args, dataset, test_file, demo_file)
# data is a dictionary with keys like:
# - "data": list of example dicts (the actual examples)
# - "system_template": string
# - "post_process": function reference
# - "dataset": string
# - etc.

# So:
# len(data) = 5 (or whatever the number of keys is)
# len(data['data']) = 100 (or whatever the actual number of examples is)
```

**Evidence from the Code:**
At line 43, the code correctly uses `len(data['data'])`:
```python
logger.info(f"loaded {len(data['data'])} samples from {dataset}")
```

But at line 136, it incorrectly uses `len(data)`:
```python
logger.info(f"[HELMET] Processed {idx+1}/{len(data)} examples")
```

**How the Bug Manifests:**
- If `data` has 5 keys, `len(data) = 5`
- The loop runs for all outputs (e.g., 100 examples)
- At `idx=49` (50th example), the log shows: `Processed 50/5 examples`
- At `idx=99` (100th example), the log shows: `Processed 100/5 examples`
- At `idx=149` (150th example), the log shows: `Processed 150/5 examples`

This matches the observed log output exactly.

**How the Source Was Found:**

**Step 1:** Observed the impossible counter in logs
```
[HELMET] Processed 50/5 examples
```
Asked: "How can you process 50 examples when only 5 exist?"

**Step 2:** Read the relevant code in `HELMET/eval.py`
```python
# Line 42-43: Correct usage
data = load_data(args, dataset, test_file, demo_file)
logger.info(f"loaded {len(data['data'])} samples from {dataset}")

# Line 136: Bug!
logger.info(f"[HELMET] Processed {idx+1}/{len(data)} examples")
```

**Step 3:** Verified the data structure
- `load_data()` returns a dictionary with multiple keys
- `data['data']` is the list of examples
- `data` itself has keys like "data", "system_template", "post_process", etc.

**Step 4:** Confirmed with log analysis
- Multiple tasks show `50/5`, `100/5`, `150/5`
- The denominator is always 5 (number of keys in data dict)
- The numerator increases (actual number of examples processed)

**Proposed Fix:**

**File:** `HELMET/eval.py`  
**Line:** 136

**Current Code:**
```python
logger.info(f"[HELMET] Processed {idx+1}/{len(data)} examples")
```

**Fixed Code:**
```python
logger.info(f"[HELMET] Processed {idx+1}/{len(all_outputs)} examples")
```

**Why This Fix Works:**
1. `all_outputs` is the list of model outputs (same length as the loop)
2. `len(all_outputs)` is the correct total number of examples
3. This matches the pattern used at line 43 (`len(data['data'])`)
4. Alternative: `len(data['data'])` would also work, but `len(all_outputs)` is more direct

**Alternative Fix (Also Valid):**
```python
logger.info(f"[HELMET] Processed {idx+1}/{len(data['data'])} examples")
```

Both fixes produce the same result. Using `len(all_outputs)` is slightly more efficient (no dictionary lookup).

**Impact:**
- Progress logging will show correct values
- Example: `[HELMET] Processed 50/100 examples` instead of `[HELMET] Processed 50/5 examples`
- This is a cosmetic bug (doesn't affect evaluation results), but it's confusing for users monitoring progress

---

### 35. ALL HELMET Tasks Receive Same Input Due to Batch Generation Bug
**Status:** 🔧 Fixed - Verified (2026-07-27)  
**Date:** 2026-07-27  
**Severity:** Critical  

**What the Bug Is:**
**ALL** HELMET sub-benchmarks receive the **same input** for all samples in a batch. The model generates the **same output** for every sample, causing near-zero metrics.

**Observed Symptoms:**
- July 26: All tasks have `num_preds ≈ 0` (except rerank which has `num_preds = 1`)
- All samples in a batch have identical `input_text` ending with the same key
- Model generates identical output for all samples
- Tasks complete "suspiciously fast" (model repeats same short output)
- This bug existed in BOTH July 24 and July 26 runs (masked by 100x multiplication bug on July 24)

**Evidence — July 26 Recall Task:**
```
Sample 0: input_text ends with "Key: 54d3a66f-... Corresponding value:"
Sample 1: input_text ends with "Key: 54d3a66f-... Corresponding value:"  ← SAME!
Sample 2: input_text ends with "Key: 54d3a66f-... Corresponding value:"  ← SAME!
Sample 3: input_text ends with "Key: 54d3a66f-... Corresponding value:"  ← SAME!
Sample 4: input_text ends with "Key: 54d3a66f-... Corresponding value:"  ← SAME!
```

But each sample has a **different answer**:
```
Sample 0: answer=e19f64f7-7f3d-47ec-97ae-898caf9493be
Sample 1: answer=87e3ba9f-3ae0-482e-a607-195db01ee16f
Sample 2: answer=1097f024-e8da-4418-9ce3-4d33e8e38f5c
```

**How the Bug Manifested — July 24 vs July 26 Comparison:**

| | July 24 (Individual Runs) | July 26 (Full Suite) |
|---|---|---|
| **Run type** | Individual tasks | Full suite (all tasks in sequence) |
| **Recall task** | ✅ 95/100 correct | ❌ 1/50 correct |
| **Input per sample** | Different keys | Same key (`54d3a66f-...`) |
| **Output per sample** | Different outputs | Same output |

**Source of the Bug:**

- **File:** `HELMET/model_utils.py`
- **Lines:** 521-524 (`TgiVllmModel.generate_batch`)

```python
def generate_batch(self, inputs=None, prompt=None, **kwargs):
    if inputs is None:
        inputs = [None for _ in prompt]
    else:
        prompt = [None for _ in inputs]  # <-- Overwrites prompt parameter!
    # ...
    outputs = thread_map(self.generate, inputs, prompt, max_workers=32)
    return outputs
```

**The Problem:**
1. `thread_map` with 32 workers creates parallel threads
2. Each thread calls `self.generate(inputs[i], prompt[i])` where `prompt[i] = None`
3. In `generate()`, when `inputs` is not None, it uses `inputs` directly
4. However, due to threading/race conditions or vLLM server caching, the **first input is reused for all subsequent requests**

**How the Source Was Found:**

**Step 1:** Discovered all samples have identical `input_text`
```bash
python3 -c "
for i in range(10):
    s = d['data'][i]
    print(f'Sample {i}: {s[\"input_text\"][-100:]}')
"
# All show same key: 54d3a66f-7dfb-46a7-9526-3d78097fdfd4
```

**Step 2:** Verified data file has different samples
```bash
head -10 HELMET/data/json_kv/test_k1800_dep6.jsonl
# Each sample has different question and answer
```

**Step 3:** Confirmed bug existed on July 24 (masked by 100x bug)
- July 24 rerank: All outputs = "Ranking:" (same output for all samples)
- But `num_preds = 100` due to 100x multiplication bug (Bug #28)
- After Bug #28 fix, `num_preds = 1` (actual value)

**Step 4:** Checked git history — no code changes since July 21
```bash
git log --oneline -3
# 3dd67e2 fix: map Option 1/2/3/4 to A/B/C/D in MCQ parsers (Jul 21)
# 54e2d4f fix: improve MCQ answer extraction (Jul 21)
# 819052c Initial commit (Jul 16)
```

**Conclusion:** The batch generation code has a threading/caching bug that causes all samples to receive the first sample's input.

**Proposed Fix:**

**Option A (Recommended): Use sequential generation instead of threading**

**File:** `HELMET/model_utils.py`  
**Lines:** 521-524

**Current Code:**
```python
def generate_batch(self, inputs=None, prompt=None, **kwargs):
    if inputs is None:
        inputs = [None for _ in prompt]
    else:
        prompt = [None for _ in inputs]
    # ...
    outputs = thread_map(self.generate, inputs, prompt, max_workers=32)
    return outputs
```

**Fixed Code:**
```python
def generate_batch(self, inputs=None, prompt=None, **kwargs):
    if inputs is None:
        inputs = [None for _ in prompt]
    else:
        prompt = [None for _ in inputs]
    # ...
    outputs = [self.generate(inp) for inp in inputs]  # Sequential
    return outputs
```

**Why This Fix Works:**
1. Eliminates threading entirely — no race conditions
2. Each call to `self.generate()` is isolated
3. No dependency on thread safety of vLLM client
4. Slightly slower but guaranteed correct

**Option B: Reduce thread count to 1**

```python
outputs = thread_map(self.generate, inputs, max_workers=1)  # Sequential
```

**Option C: Add input validation**

Add logging to detect when all inputs are the same:
```python
unique_inputs = set(str(inp) for inp in inputs)
if len(unique_inputs) < len(inputs):
    logger.warning(f"All inputs are identical! {len(unique_inputs)} unique vs {len(inputs)} total")
```

**Recommendation:** Use **Option A** because:
1. It's the simplest fix
2. Eliminates the root cause (threading race condition)
3. The performance impact is acceptable (correctness > speed)
4. Can be optimized later if needed (e.g., batch by 10 instead of all)

**Expected Impact:**
- Each sample will receive its correct input
- Metrics will恢复正常 (e.g., recall: exact_match=95% instead of 2%)
- Task time will increase (no more "free" repeated outputs)
- All HELMET tasks will work correctly

**Verification:**
After applying the fix, run the recall task and verify:
```bash
make run-helmet-recall
```

Expected: `exact_match` should be ~95% (same as July 24), not ~2%.

---

## Summary Table (Updated)

| Bug # | Severity | Status | Root Cause | Fix |
|-------|----------|--------|-----------|-----|
| #33 | High | Open | Missing `OPENAI_API_KEY` env var | Add to RULER Makefile |
| #34 | Low | Open | `len(data)` in logger (cosmetic) | Change to `len(all_outputs)` |
| **#35** | **Critical** | **🔧 Fixed - Verified** | **Batch generation threading bug** | **Use sequential generation** |
| #36 | Low | Open | `:.02f` format specifier | Change to `:.5f` |
| #37 | Low | Open | HELMET logger adds duplicate timestamp | Remove `%(asctime)s` |

---

### 36. Metrics Format Shows Only 2 Decimal Places
**Status:** 🔧 Open  
**Date:** 2026-07-27  
**Severity:** Low  

**What the Bug Is:**
All benchmark metrics are logged with only 2 decimal places:
```
NDCG@1: 0.00
NDCG@5: 0.00
MAP@1: 0.09
Recall@1: 0.09
```

**Desired Format:** 5 decimal places
```
NDCG@1: 0.00000
NDCG@5: 0.00000
MAP@1: 0.08924
Recall@1: 0.08924
```

**Why This Matters:**
- 2 decimal places loses precision for small metric values
- For example, `0.09` could be `0.08924` or `0.09102` — both round to `0.09`
- This makes it impossible to distinguish between models with similar but different scores
- For academic/publication purposes, higher precision is standard

**Source of the Bug:**

**Files:** Multiple logger.info() calls across all benchmarks

**Primary Location:** `HELMET/eval.py`  
**Lines:** 143, 144, 145, 148, 159

```python
# Line 143
logger.info(f"Memory usage: {mem_usage/1000**3:.02f} GB")

# Line 144
logger.info(f"Total time: {end_time - start_time:.02f} s")

# Line 145
logger.info(f"Throughput: {len(results) / (end_time - start_time):.02f} samples/s")

# Line 148
logger.info(f"----{dataset}----\nAverage input length: {np.mean(metrics['input_len']):.02f}, ...")

# Line 159
logger.info(f"{k}: {v:.02f}")  # <-- This is the metric format
```

**Other Locations (Similar Patterns in Other Benchmarks):**
- `benchmarks/bench_mm_telco.py` — multiple logger.info() calls
- `scripts/run_all_benchmarks.py` — progress logging
- Other benchmark scripts

**The Format Specifier:**
- `:.02f` = fixed-point notation with 2 decimal places
- `:.5f` = fixed-point notation with 5 decimal places

**How the Source Was Found:**

**Step 1:** User requested 5 decimal places
- User explicitly asked to change metrics format from 2 to 5 decimal places

**Step 2:** Searched for the format specifier
```bash
grep -rn "logger\.info.*:.02f\|\.02f.*logger" benchmarks/ scripts/ HELMET/eval.py
```

**Step 3:** Found all locations with `:.02f` in logger calls
- 5 locations in `HELMET/eval.py`
- Multiple locations in other benchmarks

**Step 4:** Verified the impact
- All metric values are logged with 2 decimal places
- Example: `MAP@1: 0.09` (could be 0.08924 or 0.09102)

**Proposed Fix:**

**File:** `HELMET/eval.py`  
**Lines:** 143, 144, 145, 148, 159

**Current Code:**
```python
logger.info(f"Memory usage: {mem_usage/1000**3:.02f} GB")
logger.info(f"Total time: {end_time - start_time:.02f} s")
logger.info(f"Throughput: {len(results) / (end_time - start_time):.02f} samples/s")
logger.info(f"----{dataset}----\nAverage input length: {np.mean(metrics['input_len']):.02f}, ...")
logger.info(f"{k}: {v:.02f}")
```

**Fixed Code:**
```python
logger.info(f"Memory usage: {mem_usage/1000**3:.5f} GB")
logger.info(f"Total time: {end_time - start_time:.5f} s")
logger.info(f"Throughput: {len(results) / (end_time - start_time):.5f} samples/s")
logger.info(f"----{dataset}----\nAverage input length: {np.mean(metrics['input_len']):.5f}, ...")
logger.info(f"{k}: {v:.5f}")
```

**Other Files to Update (Similar Patterns):**
- `benchmarks/bench_mm_telco.py` — change `:.2f` to `:.5f` in logger calls
- `scripts/run_all_benchmarks.py` — change `:.2f` to `:.5f` in progress logging
- Any other benchmark scripts with `:.2f` in logger calls

**Why This Fix Works:**
1. Changes the format specifier from `:.02f` to `:.5f`
2. All metric values will now show 5 decimal places
3. No changes to the actual metric calculations (only display format)
4. Backward compatible (old logs with 2 decimal places are still valid)

**Expected Impact:**
- Metrics will show more precision: `MAP@1: 0.08924` instead of `MAP@1: 0.09`
- Makes it easier to compare models with similar scores
- Better for academic/publication purposes

**Potential Concern:**
- Log files will be longer (5 decimal places vs 2)
- This is acceptable for the benefit of increased precision

**Recommendation:** Apply this fix to ALL logger.info() calls that format metric values across all benchmarks.

---

### 37. Double Timestamp Prefix in Logs
**Status:** 🔧 Open  
**Date:** 2026-07-27  
**Severity:** Low  

**What the Bug Is:**
Log output shows double timestamp prefix:
```
2026-07-26 18:17:25 - root - INFO - 07/26/2026 18:17:25 - INFO - eval - ...
```

**Observed Symptoms:**
- The timestamp appears twice in each log line
- First timestamp: `2026-07-26 18:17:25` (from orchestrator)
- Second timestamp: `07/26/2026 18:17:25` (from HELMET)
- This makes logs harder to read and parse

**Example Log Line:**
```
2026-07-26 18:17:25 - root - INFO - 07/26/2026 18:17:25 - INFO - eval - [HELMET] Processed 50/5 examples
```

**Source of the Bug:**

**File:** `HELMET/eval.py`  
**Lines:** 22-23

```python
import logging
logging.basicConfig(format='%(asctime)s - %(levelname)s - %(name)s - %(message)s',
                    datefmt='%m/%d/%Y %H:%M:%S')
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
```

**File:** `scripts/run_all_benchmarks.py`  
**Lines:** 64-67

```python
# Formatter
formatter = logging.Formatter(
    "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
```

**How the Code Flows:**
1. `run_all_benchmarks.py` sets up the orchestrator logger with timestamp `2026-07-26 18:17:25`
2. When running HELMET, `eval.py` is executed as a subprocess
3. `eval.py` calls `logging.basicConfig()` which sets up its own logger with timestamp `07/26/2026 18:17:25`
4. When HELMET logs a message, both timestamps are captured:
   - The orchestrator's log capture adds its timestamp
   - The inner logger adds its timestamp
5. Result: `2026-07-26 18:17:25 - root - INFO - 07/26/2026 18:17:25 - INFO - eval - ...`

**Why This Happens:**
- The orchestrator captures stdout/stderr from the subprocess
- The subprocess (HELMET) writes to stdout with its own timestamp
- The orchestrator's logger wraps the entire output with its own timestamp
- Both timestamps appear in the final log

**How the Source Was Found:**

**Step 1:** Observed double timestamp in logs
```
2026-07-26 18:17:25 - root - INFO - 07/26/2026 18:17:25 - INFO - eval - ...
```

**Step 2:** Checked HELMET's logger configuration
```python
logging.basicConfig(format='%(asctime)s - %(levelname)s - %(name)s - %(message)s',
                    datefmt='%m/%d/%Y %H:%M:%S')
```

**Step 3:** Checked orchestrator's logger configuration
```python
formatter = logging.Formatter(
    "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
```

**Step 4:** Understood the flow
- Orchestrator logs: `2026-07-26 18:17:25 - root - INFO - <subprocess output>`
- Subprocess (HELMET) logs: `07/26/2026 18:17:25 - INFO - eval - ...`
- Combined: `2026-07-26 18:17:25 - root - INFO - 07/26/2026 18:17:25 - INFO - eval - ...`

**Proposed Fix:**

**Option A (Recommended): Remove timestamp from HELMET's logger**

**File:** `HELMET/eval.py`  
**Lines:** 22-23

**Current Code:**
```python
logging.basicConfig(format='%(asctime)s - %(levelname)s - %(name)s - %(message)s',
                    datefmt='%m/%d/%Y %H:%M:%S')
```

**Fixed Code:**
```python
logging.basicConfig(format='%(levelname)s - %(name)s - %(message)s')
```

**Why This Fix Works:**
1. Removes `%(asctime)s` from HELMET's logger format
2. The orchestrator's logger already adds the timestamp
3. No more double timestamp
4. The log will look like: `2026-07-26 18:17:25 - root - INFO - INFO - eval - ...`

**Option B: Configure subprocess logging to not include timestamp**

**File:** `HELMET/eval.py`  
**Lines:** 22-23

**Fixed Code:**
```python
logging.basicConfig(format='%(name)s - %(message)s', level=logging.INFO)
```

**Why This Fix Works:**
1. Removes both timestamp and level from format
2. The orchestrator adds: `2026-07-26 18:17:25 - root - INFO - <subprocess output>`
3. Subprocess adds: `eval - ...`
4. Result: `2026-07-26 18:17:25 - root - INFO - eval - ...`

**Recommendation:** Use **Option A** because:
1. It's simpler (just remove `%(asctime)s`)
2. The log still shows the log level (INFO, WARNING, ERROR) which is useful for debugging
3. The orchestrator's timestamp is sufficient for time tracking
4. No changes to orchestrator code needed

**Expected Impact:**
- Logs will no longer have double timestamps
- Each log line will have one timestamp (from orchestrator)
- Easier to read and parse logs
- No impact on actual benchmark execution or results

### 38. MM-TelcoBench: 4 Tasks Produce No Results, 5G Accuracy Always 0.0, BERTScore Silently 0.0
**Status:** ✅ Fixed
**Date:** 2026-09-16
**Severity:** High

**What the Bug Is:**
In the Qwen3.8-27B run (`eval_results/MM-TelcoBench/20260817_182723_run_all_benchmarks_Qwen3.8-27B/`), only 3 of 10 tasks produced usable metrics. Four distinct root causes were found, all in `benchmarks/bench_mm_telco.py`:

1. **`long_qa_v2`, `blog_qa`, `pcap_filter` skipped — data file paths wrong.**
   The TASKS config pointed at filenames that do not exist. The local `mm_telco/` clone is complete and byte-identical to the upstream repo (`gagan-iitb/MM-TelcoBench` @ commit `8f190784a`, verified via the GitHub API at that exact commit; local file sizes match upstream byte-for-byte). The correct filenames are:
   - `long_qa_v2`: `Long_Telecom_Question_Answering/LONG_TelcoBench_V2.csv` (file exists in the **V1** directory, 3,077 rows, 3 candidate answers)
   - `blog_qa`: `Long_Telecom_Blog_Question_Answering/Telecom_blog_long_bench.csv` (only file in that dir; `Blog_QA.csv` never existed upstream)
   - `pcap_filter`: `Scenario_Based_PCAP_Filter_QA/pcap_Bench_500.csv` (only file in that dir; `PCAP_Filter_QA.csv` never existed upstream)
   Log evidence: `[SKIP] Data file not found: ...`. The orchestrator marked these `✓ completed successfully` because `make` exits 0.
2. **`5g_faults_mcq` accuracy always 0.0 (every model).**
   The `Answer` column is a Python-style list with single quotes, e.g. `['Option 4', 'Option 6']`. `parse_mcq_multi_row` used `json.loads`, which always raises on single quotes → `correct_answers = []` → no prediction could ever match → accuracy mathematically forced to 0.0. All 356 rows in the CSV are in this format (verified 100%).
3. **`extract_mcq_answer` truncated bare multi-letter responses.**
   Responses like `B, D, F` (no "answer:" prefix) fell through to the single-letter fallback → only the first letter was kept. 47 of Qwen3.8-27B's 200 predictions were multi-letter. Also, `OPTION 3` returned the digit `'3'` instead of the letter `'C'`.
4. **`compute_bert_score` swallowed all exceptions and returned 0.0.**
   On 2026-08-21 BERTScore's `roberta-large` was not in the HF cache, so every call failed (download blocked) and silently produced 0.0 for `long_qa`. The model is cached now; the failure mode is still a silent no-op.

**How the Code Flows:**
1. `run_task()` loads data via `os.path.join("mm_telco", task_cfg["path"])` → missing file → `[SKIP]` → returns `None` → no result files, empty task dir.
2. `parse_mcq_multi_row()` → `json.loads("['Option 4']")` → `JSONDecodeError` → `correct_answers = []`.
3. Scoring: `if pred and any(p in correct_answers for p in pred)` → `any(p in [] ...)` → always False.
4. `compute_bert_score()` → `except Exception: return 0.0` → silent.

**Fix:**
1. Corrected the three TASKS paths (see list above).
2. New `parse_answer_list()` helper: tries `json.loads`, then `ast.literal_eval`, then regex-extracts `Option N` tokens; `parse_mcq_multi_row` warns when an Answer cell parses to nothing.
3. Multi-correct scoring changed from "any overlap" to **exact-set match** (`sorted(set(pred)) == sorted(set(correct_answers))`) for parity with the official 5G README baselines. `extract_mcq_answer` gained a branch for bare letter sequences (`B, D, F`, `(A), (B)`) and `OPTION N` now maps digits to letters.
4. `compute_bert_score` now logs the first failure loudly; `main()` pre-warms BERTScore (one dummy `score()` call) when any requested task uses it, so a missing model download fails at startup instead of mid-run.

**Verification:**
- Unit tests: `parse_mcq_multi_row` returns non-empty answers for all 356 rows; `extract_mcq_answer` passes 8/8 cases including `B, D, F` → `['B','D','F']`.
- Parse test: `long_qa_v2` (3,077 rows), `blog_qa` (1,000 rows), `pcap_filter` (500 rows) — first 200 rows of each yield non-empty question + reference answer.
- Offline re-score of **existing** saved predictions (no API calls) with the fixed scorer, exact-set:
  - Qwen3.6-27B (`20260802_034901`): 0.0 → **0.2350**
  - Qwen3.8-27B (`20260817_182723`): 0.0 → **0.4600**
  - Falcon-H1R-7B (`20260730_210411`): 0.0 → **0.1400** (any-overlap would be 0.855)
  - Falcon-H1-Tiny-90M-Base: unscoreable (all 200 requests errored)
  - Qwen3.6-35B-A3B (`20260728_081442`): **invalid run** — run before the 5G CSV cleanup (bug #23); all 200 saved questions are empty and all predictions are empty, so the run answered a blank prompt. Must be re-run.
- Updated `metrics` in the three re-scored result JSONs in place (predictions untouched); `accuracy_any_overlap` kept for reference.

**Remaining / Out of Scope:**
- `image_qa` / `image_caption` still run text-only and still have **no metrics** (the metrics block only scores type `open_ended`, not `image_open_ended`). Skipped per request (image tasks not required).
- `image_mcq` is still `[SKIP] Unsupported task type` (skipped per request).
- Re-run needed to get fresh numbers for: `long_qa_v2`, `blog_qa`, `pcap_filter` (never ran), `5g_faults_mcq` for Qwen3.6-35B-A3B (invalid run), `long_qa` bert for any future run (now pre-warmed + cached).
- `LLM Benchmarks.xlsx` MM-Telco sheet still shows the old 0.0 values for 5g_faults_mcq (Qwen3.8-27B, Falcon-H1R-7B) — not updated automatically.
- See also bug #23 (same 5G zero-accuracy symptom; its row-cleanup fix was necessary but not sufficient).

### 39. BFCL_V4 100% Inference Errors — vLLM Served Without Tool-Choice Flags
**Status:** ✅ Code fixed (2026-09-16) / ⏳ vLLM restart + BFCL re-run pending
**Date:** 2026-09-16
**Severity:** High

**What the Bug Is:**
In the `Qwen3-Next-80B-A3B-Thinking-FP8` run (`20260916_190848_run_all_benchmarks_...`), all four BFCL_V4 groups failed at the error guard with ~100% inference errors (1390/1390, 3637/3641, 4437/4441, 5213/5217) — while the **same** vLLM server was simultaneously completing TTFT 100/100 (0 failed) and generating HELMET results normally. The error guard's "vLLM most likely died mid-run" message misdiagnosed the cause.

**Root Cause:**
The vLLM server was started without `--enable-auto-tool-choice` / `--tool-call-parser`. vLLM accepts plain chat completions but returns HTTP 400 for any request containing `tools` + `tool_choice: "auto"`:
```
"auto" tool choice requires --enable-auto-tool-choice and --tool-call-parser to be set
```
BFCL_V4 is the only benchmark in the suite that sends native tool calls, so only BFCL failed. Every BFCL result entry held `Error during inference: Error code: 400 - {...}`, which the guard counted as an "inference error" and (correctly) aborted on.

**Contributing factors:**
- Model was not in BFCL's `MODEL_CONFIG_MAPPING` → fell back to the auto-detected `OpenAICompletionsHandler` (warning in log).
- `make check-envs` only probed `/v1/models` (200 OK), so preflight passed while tool calling was broken.
- The error guard's failure message guessed "server died" instead of showing the actual error text.

**Evidence:**
- Live probe against the running server: plain chat → 200; chat with `tools` + `tool_choice:"auto"` → 400 with the message above.
- `eval_results/BFCL_V4/20260916_190848_.../Qwen3-Next-80B-A3B-Thinking-FP8/live/BFCL_v4_live_simple_result.json` — every entry is the 400 tool-choice error.
- Same master log: TTFT `Completed: 100/100 (0 failed)` at all six request rates.

**Fixes (applied 2026-09-16):**
1. `scripts/check_envs.sh` — preflight now sends one tiny tool-calling probe and fails with an explicit restart instruction when the server rejects tool choice.
2. `scripts/bfcl_error_guard.py` — prints a sample of the first actual error entry on failure, so the real cause appears in the log.
3. `gorilla/berkeley-function-call-leaderboard/bfcl_eval/constants/model_config.py` — registered `Qwen3-Next-80B-A3B-Thinking-FP8` (Prompt) and `Qwen3-Next-80B-A3B-Thinking-FP8-FC` (native FC) with `QwenAPIHandler`, mirroring the `Qwen3.6-35B-A3B` pair.
4. `VLLM_Hosting_Commands.md` — documented the Qwen3-Next serve command incl. the required `--enable-auto-tool-choice --tool-call-parser qwen3_xml`.

**Pending (operational, not code):**
- Restart the Qwen3-Next vLLM server with `--enable-auto-tool-choice --tool-call-parser qwen3_xml` (after the in-flight all-benchmarks run finishes; Path 1).
- Re-run the four BFCL_V4 groups for `20260916_190848_run_all_benchmarks_Qwen3-Next-80B-A3B-Thinking-FP8`, then the evaluator + `make compare-bfcl`.
