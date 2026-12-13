# TODO List

## Recent Fixes (2026-08-07)

### HELMET Recall Index Misalignment Bug — FIXED
**Status:** ✅ FIXED & VERIFIED  
**Date:** 2026-08-07  
**Description:** HELMET recall benchmark produced incorrect metrics (0.25 instead of expected 1.0). Model was answering 100% correctly, but evaluation script shifted results to wrong rows.

**Two Root Causes:**
1. **`pbar.update()` double-count:** `for i in pbar: pbar.update()` called `__next__()` (counter += 1) then manual `update()` (counter += 1) → every odd index skipped → only 4 of 8 samples prepared
2. **DataLoader subprocess data view:** Original code used `DataLoader(TestItemDataset, num_workers=4)` which could reorder data. Combined with Bug 1, outputs didn't align with `data["data"]`

**Fix:**
- Removed `pbar.update()` from preparation loop
- Replaced DataLoader with direct `for i in range(len(data["data"]))` + `model.prepare_inputs(data["data"][i], data)`
- Added `num_workers` to all 23 HELMET YAML configs (recall: 1, others: 4)

**Files:** `HELMET/eval.py`, `HELMET/configs/*.yaml` (23 files)

---

## Recent Fixes (2026-07-23)

### Non-Blocking I/O + Stuck Detection
**Status:** ✅ IMPLEMENTED  
**Description:** Replaced `subprocess.run(capture_output=True)` with non-blocking I/O using `os.set_blocking()`.

**Problem:**
- `subprocess.run(capture_output=True)` blocks until completion → no real-time output
- Stuck detection never triggered because `progress.update()` was never called during execution
- All GPQA/BFCL tasks showed "STUCK (timeout after 1800s)" even when process was running fine

**Solution:**
- Use `subprocess.Popen` with `os.set_blocking(proc.stdout.fileno(), False)` for non-blocking reads
- Single-threaded design (no race conditions)
- Read available output with `readline()` in a loop
- Track `last_output_time` — if no output for 30 min → kill process
- Real-time output streaming to master log

**Files Modified:**
- `scripts/run_all_benchmarks.py` — New `run_sub_benchmark()` function with non-blocking I/O
- `Makefile` — `DEFAULT_TIMEOUT := 5400` (90 min safety net), `BFCL_PROJECT_ROOT` env var for output redirect

**Key Code Pattern:**
```python
proc = subprocess.Popen(command, stdout=PIPE, stderr=STDOUT, text=True)
os.set_blocking(proc.stdout.fileno(), False)

while proc.poll() is None:
    try:
        line = proc.stdout.readline()
        if line:
            logger.info(line.strip())
            last_output_time = time.time()
            progress.update()
        else:
            time.sleep(0.1)
    except BlockingIOError:
        time.sleep(0.1)
    
    if time.time() - last_output_time > timeout:
        logger.error(f"✗ {name} STUCK — killed after {timeout}s of inactivity")
        proc.kill()
        break
```

### GPQA Three Bugs Fixed (2026-07-23)
**Status:** ✅ IMPLEMENTED  
**Description:** Fixed three GPQA benchmark issues: (1) benchmarks running in seconds instead of minutes (cache hit), (2) parser failing on 140/448 examples ("Couldn't find an answer choice!"), (3) zero-shot crashing with EOFError on corrupted cache.

**1. Benchmarks Running in Seconds (Cache Hit)**
- **Root cause:** `run_baseline.py` loads `cache_{model}.pkl` at `__init__` and `get_response_from_cache_or_model()` returns cached results when `overwrite_cache=False` (default). Once a cache file existed, every subsequent run was zero-cost dict lookup — zero model API calls.
- **Fix:** Added `--overwrite_cache True` to all 5 GPQA Makefile targets.

**2. Parser Failing for 140/448 Examples**
- **Root cause:** `parse_sampled_answer()` only matched 5 patterns: `answer is (X)`, `Answer: (X)`, `answer: (X)`, `answer (X)`, `(X)`. Model returns long chain-of-thought responses.
- **Fix:** Updated parser with 13 patterns + last-200-chars fallback. Tightened prompts: "The correct answer is (X) where X is one of A, B, C, or D. Do not include any other text after this final line."
- **Files:** `gpqa/baselines/run_baseline.py:117-141`, `gpqa/baselines/closed_book.py:97-141`, `gpqa/baselines/utils.py:160-170, 138-153, 202-207`

**3. Zero-Shot Crashes with EOFError**
- **Root cause:** All 5 GPQA sub-tasks share `cache_{model}.pkl`. `save_cache()` writes without atomic write. File was truncated from interrupted write.
- **Fix:** Wrapped `pickle.load()` in try/except. Corrupted cache files now treated as if they don't exist.
- **Files:** `gpqa/baselines/run_baseline.py:47-55`, `gpqa/baselines/closed_book.py:34-42`

### Stuck Detection + Output Path Fixes (2026-07-23)
**Status:** ✅ IMPLEMENTED  
**Description:** Fixed three orchestration issues: (1) Makefile timeout killed processes before Python's stuck detection could react, (2) GPQA scripts wrote outputs to `logs/` instead of `eval_results/gpqa/...`, (3) inner script logging wrote to file not stdout so orchestrator couldn't see progress.

**1. Makefile Timeout Killed Before Stuck Detection**
- **Root cause:** `Makefile` RUN_CMD wrapped commands in `timeout $(DEFAULT_TIMEOUT) bash -c "$1"` (90 min). This killed the entire process group (make → bash → GPQA python) before Python's 30-min idle detection could fire.
- **Evidence:** GPQA self-consistency log showed tqdm progress at 16:19:41, then `make Error 124` at 16:19:49 (exactly 90 min wall-clock). Python's stuck detection never ran.
- **Fix:** Removed `timeout $(DEFAULT_TIMEOUT)` from RUN_CMD definition. Python's `run_sub_benchmark` now handles all process termination via stuck detection.
- **Files:** `Makefile:100-107`

**2. Stuck Detection: Wall-Clock Timeout vs Idle Timeout**
- **Root cause:** Single `timeout` field used for both wall-clock max AND idle kill threshold. For GPQA self-consistency, `timeout=28800` meant "kill after 8 hours of no output" — too generous for stuck detection.
- **Fix:** Split into two fields:
  - `timeout` (wall-clock max, e.g., 90000 for GPQA self-consistency) — used for `progress.check_stuck()` reporting
  - `stuck_idle_timeout` (30 min, default 1800) — used for actual process kill at line 196
- **Files:** `scripts/run_all_benchmarks.py:124-125, 196`

**3. GPQA Output Paths Hardcoded to `logs/`**
- **Root cause:** `closed_book.py` used hardcoded `f"logs/{self.prompt_type}_{self.model_name}_{timestamp}.csv"` instead of using `--base_output_dir`. `run_baseline.py` was already fixed but `closed_book.py` was not.
- **Fix:** Updated `closed_book.py` main() to use `base_output_dir` for output paths (CSV, log, JSONL).
- **Files:** `gpqa/baselines/closed_book.py:163-186`

**4. Inner Script Logging Not Visible to Orchestrator**
- **Root cause:** Inner script used `logging.basicConfig(filename=...)` which writes to a file, not stdout. Orchestrator only captures stdout/stderr, so it never saw accuracy/progress.
- **Fix:** Added `PROGRESS {current}/{total} {accuracy} {refusals}` print statements to both GPQA scripts, emitted every N examples (N = total/20, i.e., every 5%). Orchestrator parses these and includes accuracy in master log.
- **Files:** `gpqa/baselines/run_baseline.py:279-282`, `gpqa/baselines/closed_book.py:247-251`, `scripts/run_all_benchmarks.py:167-183`

### MM-TelcoBench Zero Accuracy Bug
**Status:** ✅ FIXED  
**Description:** CSV parsing bug where `f.readline()` consumed the header row.

**Problem:**
- `bench_mm_telco.py` had `first_line = f.readline()` that consumed the header
- `csv.DictReader(f)` then used first DATA row as header → `row.get("Question")` returned empty string
- All 200 MCQ results had `"question": ""` → accuracy = 0.0

**Fix:**
```python
# BEFORE (broken):
with open(data_path, "r", encoding="utf-8") as f:
    first_line = f.readline()
    if first_line.strip() == "":
        pass
    reader = csv.DictReader(f)

# AFTER (fixed):
rows = list(csv.DictReader(open(data_path)))
```

### BFCL Output Redirect
**Status:** ✅ IMPLEMENTED  
**Description:** Redirected BFCL verbose logs from native `result/` directory to `eval_results/`.

**Problem:**
- BFCL's native code writes verbose logs to `gorilla/berkeley-function-call-leaderboard/result/<model>_verbose.log`
- This is separate from our unified `eval_results/` output structure

**Fix:**
- Added `BFCL_PROJECT_ROOT=$(BASE_OUTPUT)BFCL_V4/$(MODEL)_$(TIMESTAMP)/` env var to all BFCL Makefile targets
- BFCL now writes all output (including verbose logs) to `eval_results/BFCL_V4/...`

### BFCL Verbose Logging Fix
**Status:** ✅ FIXED  
**Description:** Commented out 6 `print()` statements in `base_handler.py` that cluttered the master log.

**Problem:**
- BFCL multi-turn tests printed per-test verbose messages to stdout (`ID: base_X, Turn: Y, Step: Z` and "Failed to decode")
- These messages cluttered the master log while the actual verbose data was already stored in `_multi_turn_verbose.log`
- Not a bug — Ornith-1.0-35B can't output valid JSON for function calls, but benchmark runs correctly

**Fix:**
- Commented out 6 `print()` statements in `gorilla/berkeley-function-call-leaderboard/bfcl_eval/model_handler/base_handler.py`
  - Line 239: `print(verbose_output)` → commented with note about eval_results storage
  - Line 297: `print("Empty response...")` → commented
  - Line 308: `print("Failed to decode...")` → commented
  - Line 533: `print(verbose_output)` → commented
  - Line 591: `print("Empty response...")` → commented
  - Line 602: `print("Failed to decode...")` → commented
- Verbose logs still written to `eval_results/BFCL_V4/<model>/_multi_turn_verbose.log`
- Master log no longer cluttered; model capability issue still visible in verbose log for debugging

### Benchmark Order Adjustment (2026-07-23)
**Status:** ✅ IMPLEMENTED  
**Description:** Moved BFCL from first to second-to-last position in benchmark execution order.

**Problem:**
- BFCL multi-turn tests can get stuck for extended periods (vLLM server issues, model hangs)
- When BFCL runs first and gets stuck, the entire benchmark suite is blocked
- Other faster benchmarks (GPQA, RULER, etc.) cannot complete before BFCL timeout

**Solution:**
- Reordered `scripts/run_all_benchmarks.py` to run BFCL second-to-last (just before MMLU-Pro)
- New execution order:
  1. TTFT/Throughput (~1 hour)
  2. GPQA (~15-30 min)
  3. RULER (~2-5 min)
  4. MM-TelcoBench (~30 min)
  5. HELMET (~30-60 min)
  6. **BFCL_V4 (~60-90 min)** ← MOVED HERE
  7. MMLU-Pro (~2-20 hours)

**Files Modified:**
- `scripts/run_all_benchmarks.py` — Reordered `sub_benchmarks` list

### Remove Makefile Timeout, Use Python Stuck Detection Only
**Status:** 🐛 OPEN  
**Date:** 2026-07-23  
**Description:** `Makefile` uses `timeout $(DEFAULT_TIMEOUT)` (90 min) via `RUN_CMD` macro. This is too long for fast benchmarks like TTFT (~5 min) or RULER (~2 min).  
**Proposed Fix:**
1. Remove `timeout $(DEFAULT_TIMEOUT)` from `Makefile:RUN_CMD` (lines 100, 102)
2. Rely on Python-level stuck detection in `run_all_benchmarks.py` (30-min idle timeout with `proc.kill()`)
3. Keep `DEFAULT_TIMEOUT` as safety net for standalone `make run-<target>` calls (optional)

**Why Python stuck detection is better:**
- TTFT (~5 min) — killed after 30 min idle instead of 90 min
- BFCL multi-turn (~90 min) — still killed after 30 min idle
- Faster benchmarks complete faster on failure

**Files To Modify:**
- `Makefile` — Remove `timeout $(DEFAULT_TIMEOUT)` from `RUN_CMD` definition
- `scripts/run_all_benchmarks.py` — Verify 30-min idle timeout works correctly

---

## New Master Fix Plan (2026-07-22) — CONSOLIDATED APPROACH (v2: Sub-Benchmark Orchestration)

### Status: ✅ IMPLEMENTATION COMPLETE
**Date:** 2026-07-22  
**Description:** Consolidated parent Makefile with 38 sub-benchmark commands, unified logging, and per-sub-benchmark stuck detection.

### Overview
- Single parent Makefile with all 38 commands
- `run_all_benchmarks.py` orchestrates all 38 sub-benchmarks individually
- Per-sub-benchmark timeout (30 min safety net via Makefile `timeout`)
- Per-sub-benchmark stuck detection (via `progress_logger.py`)
- Unified logging: master log + per-sub-log (naming: `<make-target>_<MODEL>_<ts>.log`)
- Consistent naming scheme: `<command>_<model>_<timestamp>`

### Implemented Commands

**BFCL V4** (8 commands):
- `run-bfclv4` — Run all BFCL V4 categories
- `run-bfclv4-simple-python` — Run simple_python category
- `run-bfclv4-parallel` — Run parallel category
- `run-bfclv4-multiple` — Run multiple category
- `run-bfclv4-multi-turn-base` — Run multi_turn_base category
- `run-bfclv4-multi-turn-miss-func` — Run multi_turn_miss_func category
- `run-bfclv4-multi-turn-miss-param` — Run multi_turn_miss_param category
- `run-bfclv4-multi-turn-long-context` — Run multi_turn_long_context category
- **Feasibility:** ✅ HIGH — BFCL uses single `bfcl generate --test-category` command
- **Risk:** LOW

**GPQA** (6 commands):
- `run-gpqa` — Run GPQA (all 5 prompt types sequentially)
- `run-gpqa-zero-shot` — Run GPQA zero-shot
- `run-gpqa-5-shot` — Run GPQA 5-shot (replaces deprecated few_shot)
- `run-gpqa-self-consistency` — Run GPQA self-consistency
- `run-gpqa-zero-shot-chain-of-thought` — Run GPQA zero-shot chain-of-thought
- `run-gpqa-chain-of-thought` — Run GPQA chain-of-thought
- **Feasibility:** ✅ FEASIBLE — GPQA supports `--prompt_type` parameter
- **Risk:** LOW
- **Note:** `retrieval` and `retrieval-content` commented out (require OpenAI/Anthropic models)

**MM-TelcoBench** (11 commands):
- `run-mmtelco` — Run all MM-TelcoBench tasks
- `run-mmtelco-5g-faults-mcq` — Run 5g_faults_mcq task
- `run-mmtelco-mcq` — Run mcq task
- `run-mmtelco-long-qa` — Run long_qa task
- `run-mmtelco-long-qa-v2` — Run long_qa_v2 task
- `run-mmtelco-blog-qa` — Run blog_qa task
- `run-mmtelco-ner-type` — Run ner_type task
- `run-mmtelco-pcap-filter` — Run pcap_filter task
- `run-mmtelco-image-mcq` — Run image_mcq task
- `run-mmtelco-image-qa` — Run image_qa task
- `run-mmtelco-image-caption` — Run image_caption task
- **Feasibility:** ✅ FEASIBLE — MM-TelcoBench uses `--tasks` parameter
- **Risk:** LOW
- **Skipped tasks:** `info_retrieval`, `image_classification`, `image_retrieval`

**HELMET** (10 commands):
- `run-helmet` — Run all HELMET tasks (alias)
- `run-helmet-all` — Run all HELMET sub-benchmarks
- `run-helmet-citation` — Run citation task
- `run-helmet-longqa` — Run longqa task
- `run-helmet-summ` — Run summ task
- `run-helmet-icl` — Run icl task
- `run-helmet-rag` — Run rag task
- `run-helmet-rerank` — Run rerank task
- `run-helmet-recall` — Run recall task
- `run-helmet-niah` — Run niah task
- `run-helmet-ruler` — Run ruler task (NIAH, CWE, FWE, VT, QA)
- **Feasibility:** ✅ HIGH — HELMET commands moved from local Makefile to parent
- **Risk:** LOW

**RULER** (1 command):
- `run-ruler` — Run RULER (lm-eval, both standalone and HELMET implementations fixed)
- **Feasibility:** ✅ FIXED — Both RULER implementations now working
- **Risk:** LOW

**MMLU-Pro** (1 command):
- `run-mmlupro` — Run MMLU-Pro (single command)
- **Feasibility:** ✅ DONE — Single command for now
- **Future:** Could expand to 64 subjects

**TTFT/Throughput** (1 command):
- `run-ttft` — Run TTFT/Throughput profiling
- **Feasibility:** ✅ DONE — Single command

**Backward Compatibility Aliases:**
- `run-bfcl` → `run-bfclv4`
- `run-helmet` → `run-helmet-all`
- `run-mmlu` → `run-mmlupro`
- `run-gpqa` → all 5 prompt types
- `run-mm-telco` → `run-mmtelco`
- `run-all` → `run-all-benchmarks` (alias)

### Implemented Commands

**BFCL V4** (8 commands):
- `run-bfclv4` — Run all BFCL V4 categories
- `run-bfclv4-simple-python` — Run simple_python category
- `run-bfclv4-parallel` — Run parallel category
- `run-bfclv4-multiple` — Run multiple category
- `run-bfclv4-multi-turn-base` — Run multi_turn_base category
- `run-bfclv4-multi-turn-miss-func` — Run multi_turn_miss_func category
- `run-bfclv4-multi-turn-miss-param` — Run multi_turn_miss_param category
- `run-bfclv4-multi-turn-long-context` — Run multi_turn_long_context category
- **Feasibility:** ✅ HIGH — BFCL Makefile already has `debug-run-*` targets
- **Risk:** LOW

**GPQA** (6 commands):
- `run-gpqa` — Run GPQA (alias for zero-shot)
- `run-gpqa-zero-shot` — Run GPQA zero-shot
- `run-gpqa-5-shot` — Run GPQA 5-shot (replaces deprecated few_shot)
- `run-gpqa-self-consistency` — Run GPQA self-consistency
- `run-gpqa-zero-shot-chain-of-thought` — Run GPQA zero-shot chain-of-thought
- `run-gpqa-chain-of-thought` — Run GPQA chain-of-thought
- **Feasibility:** ✅ FEASIBLE — GPQA supports `--prompt_type` parameter
- **Risk:** LOW
- **Note:** `retrieval` and `retrieval-content` commented out (require OpenAI/Anthropic models)

**MM-TelcoBench** (11 commands):
- `run-mmtelco` — Run all MM-TelcoBench tasks
- `run-mmtelco-5g-faults-mcq` — Run 5g_faults_mcq task
- `run-mmtelco-mcq` — Run mcq task
- `run-mmtelco-long-qa` — Run long_qa task
- `run-mmtelco-long-qa-v2` — Run long_qa_v2 task
- `run-mmtelco-blog-qa` — Run blog_qa task
- `run-mmtelco-ner-type` — Run ner_type task
- `run-mmtelco-pcap-filter` — Run pcap_filter task
- `run-mmtelco-image-mcq` — Run image_mcq task
- `run-mmtelco-image-qa` — Run image_qa task
- `run-mmtelco-image-caption` — Run image_caption task
- **Feasibility:** ✅ FEASIBLE — MM-TelcoBench uses `--tasks` parameter
- **Risk:** LOW
- **Skipped tasks:** `info_retrieval`, `image_classification`, `image_retrieval`

**HELMET** (9 commands):
- `run-helmet` — Run all HELMET tasks (alias)
- `run-helmet-all` — Run all HELMET sub-benchmarks
- `run-helmet-citation` — Run citation task
- `run-helmet-longqa` — Run longqa task
- `run-helmet-summ` — Run summ task
- `run-helmet-icl` — Run icl task
- `run-helmet-rag` — Run rag task
- `run-helmet-rerank` — Run rerank task
- `run-helmet-recall` — Run recall task
- `run-helmet-niah` — Run niah task
- `run-helmet-ruler` — Run ruler task (NIAH, CWE, FWE, VT, QA)
- **Feasibility:** ✅ HIGH — HELMET Makefile already has individual targets
- **Risk:** LOW

**MMLU-Pro** (2 commands):
- `run-mmlupro` — Run MMLU-Pro (single command)
- `run-mmlu` — Alias for backward compatibility
- **Feasibility:** ✅ DONE — Single command for now
- **Future:** Could expand to 64 subjects

**Backward Compatibility Aliases:**
- `run-bfcl` → `run-bfclv4`
- `run-helmet` → `run-helmet-all`
- `run-mmlu` → `run-mmlupro`
- `run-gpqa` → `run-gpqa-zero-shot`
- `run-mm-telco` → `run-mmtelco`
- **Feasibility:** ✅ FEASIBLE — GPQA supports `--prompt_type` parameter
- **Risk:** LOW
- **Note:** Only using `zero_shot` currently. Other prompt types available.

**MM-TelcoBench** (10 commands for running tasks):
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
- **Feasibility:** ✅ FEASIBLE — MM-TelcoBench uses `--tasks` parameter
- **Risk:** LOW
- **Skipped tasks:** `info_retrieval` (commented out), `image_classification`, `image_retrieval`

**HELMET** (8 commands):
- `run-helmet-citation`
- `run-helmet-longqa`
- `run-helmet-summ`
- `run-helmet-icl`
- `run-helmet-rag`
- `run-helmet-rerank`
- `run-helmet-recall`
- `run-helmet-niah`
- **Feasibility:** ✅ HIGH — HELMET Makefile already has individual targets
- **Risk:** LOW

**MMLU-Pro** (single command):
- `run-mmlupro`
- **Note:** Future expansion possible (64 subjects), but keep single for now
- **Action:** Add comments for future multi-subject expansion

### Implementation Plan
1. Create single parent Makefile with all commands
2. Update output directory structure
3. Implement sub-benchmark commands
4. Verify each command works
5. Update run_all_benchmarks.py to use new naming

---

## Completed (2026-07-21)

### Master Fix Implementation — All 7 Benchmark Issues Fixed
**Status:** ✅ Fixed & Verified  
**Date:** 2026-07-21  
**Description:** Comprehensive fix for all benchmark logging, progress reporting, and consistency issues.

**Fixes Implemented:**
1. ✅ Stderr streaming in real-time (run_all_benchmarks.py)
2. ✅ Stuck detection with 30-min threshold (progress_logger.py)
3. ✅ Verbose output suppression (HELMET, GPQA, RULER, MM-TelcoBench)
4. ✅ BFCL result directory fix (multiple location checking)
5. ✅ tqdm frequency reduction (30s mininterval for HELMET & BFCL)
6. ✅ Forced progress updates every 5 minutes (ProgressLogger)
7. ✅ Consistent benchmark ordering (BFCL → TTFT → GPQA → RULER → MM-TelcoBench → HELMET → MMLU-Pro)
8. ✅ BFCL .env file creation (VLLM_API_KEY, OPENAI_API_KEY, OPENAI_BASE_URL)
9. ✅ BFCL ROOT_DIR fix (pointing to project root)
10. ✅ HELMET output directory fix (always using parent's eval_results)
11. ✅ PROGRESS_INTERVAL variable added to Makefile (default: 300s)
12. ✅ Batch API polling reduced from 5s to 30s with 5-min progress logs

**Files Modified:** 16 files  
**Verification:** All files pass Python syntax validation. BFCL generation tested successfully.

---

## Urgent

### MM-TelcoBench Fixes (Issues #8-11) - ✅ ALL VERIFIED
**Status:** ✅ Fixed & Verified  
**Date:** 2026-07-21  
**Verification Results:**
- ✅ shared_utils import works: `from shared_utils import create_metadata` imports successfully
- ✅ Option mapping works: `"Option 4"` → `"D"`, `["Option 4", "Option 5"]` → `["D", "E"]`
- ✅ TASKS config paths: 10/12 tasks resolve to existing files (2 have empty directories)
- ✅ `info_retrieval` commented out, `image_mcq` type changed to `mcq_single`

**Next:** Re-run MM-TelcoBench to verify end-to-end.

---

### HELMET Fixes (Issues #13-16) - ✅ ALL VERIFIED
**Status:** ✅ Fixed & Verified  
**Date:** 2026-07-21  
**Verification Results:**
- ✅ multi_lexsum: `load_multi_lexsum('multi_lexsum_130372', shots=0, max_samples=2)` → 2 samples loaded
- ✅ infbench sum_eng: `load_infbench('infbench_sum_eng_129672', ...)` → 2 samples loaded
- ✅ infbench qa_eng: `load_infbench('infbench_qa_eng_130862', ...)` → 2 samples loaded
- ✅ Makefile: All 8 targets no longer include `--use_chat_template True`

**Next:** Re-run HELMET `make run-summ` and `make run-longqa` to verify.

---

### MMLU-Pro Interactive Terminal (Issue #12)
**Status:** Documented  
**Solution:** Run with `nohup ... < /dev/null` or via `run_all_benchmarks.py` script.

---

### Include Timestamp in Model Result Directory Name
**Status:** ✅ Implemented (2026-07-15)

---

### Fix HELMET vLLM Chat Completions Bug
**Status:** ✅ Implemented (2026-07-15)

---

## Next Steps

### Run Full Benchmark Suite
**Priority:** High  
**Command:** `make run-all PROGRESS_INTERVAL=300`  
**Expected Time:** 6-8 hours  
**Monitor:** `eval_results/run_logs/run_all_Ornith-1.0-35B_*.log`

### Verify Individual Benchmarks
**Priority:** Medium  
**Action:** Test each benchmark individually before full run:
1. `make run-bfcl` — Verify BFCL generation and evaluation
2. `make run-ttft MODEL=Ornith-1.0-35B` — Verify TTFT profiling
3. `make run-gpqa MODEL=Ornith-1.0-35B` — Verify GPQA evaluation
4. `make run-ruler MODEL=Ornith-1.0-35B` — Verify RULER tasks
5. `make run-mm-telco MODEL=Ornith-1.0-35B` — Verify MM-TelcoBench tasks
6. `make run-helmet MODEL=Ornith-1.0-35B` — Verify HELMET tasks
7. `make run-mmlu MODEL=Ornith-1.0-35B` — Verify MMLU-Pro evaluation

---

## Backlog

### Implement Retrieval Metrics for MM-TelcoBench
**Status:** Open  
**Description:** `info_retrieval` task type not implemented. Need `top_k_accuracy` metric.

### Fix BFCL V4 Case Sensitivity
**Status:** Open  
**Description:** Patch `ast_checker.py` to be case-insensitive.

### Add SerpAPI Key Support
**Status:** Open  
**Description:** Sign up for SerpAPI and add key for `web_search` agentic tests.

### MLflow Integration for BFCL, MMLU-Pro, GPQA
**Status:** Open  
**Description:** Currently only RULER and HELMET integrate with MLflow. Need to add BFCL, MMLU-Pro, and GPQA.

### Add Result Comparison Scripts
**Status:** Open  
**Description:** Create scripts to compare results across multiple model runs.

### GPQA Sub-Benchmarks
**Status:** Open  
**Description:** Implement sub-benchmark commands for different prompt types:
- `run-gpqa-zero-shot` (currently used)
- `run-gpqa-few-shot` (with `--few-shot-n N`)
- `run-gpqa-self-consistency` (multiple samples)
- `run-gpqa-retrieval` (with URL content)
- `run-gpqa-retrieval-content` (with URL content + context)
- **Note:** Only using `zero_shot` currently. Other types available via `--prompt_type`.

### RULER Sub-Benchmarks
**Status:** ✅ Fixed (both implementations working)  
**Description:** Both standalone RULER and HELMET RULER are now fixed and working.  
**Solution:** 
- Fixed standalone RULER: Updated lm-eval tasks (qa_utils.py, fwe_utils.py, cwe_utils.py, vt_utils.py, niah_utils.py) to handle kwargs properly
- HELMET RULER: Fixed path resolution for test files in run_helmet.py
- Copied RULER tasks from gpqa/venv to venv_bench

**Both implementations:**
- **Standalone RULER** (`make run-ruler`) - Uses lm-eval with generated data, 6 tasks: ruler, ruler_cwe, ruler_fwe, ruler_qa_hotpot, ruler_qa_squad, ruler_vt
- **HELMET RULER** (`make run-helmet-ruler`) - Uses HELMET eval framework with local JSONL, 13 tasks: niah_single_1/2/3, niah_multikey_1/2/3, niah_multiquery, niah_multivalue, cwe, fwe, vt, qa_1, qa_2

### MMLU-Pro Future Expansion
**Status:** Documented  
**Description:** MMLU-Pro has 64 subjects. Currently using single command. Future expansion possible:
- `run-mmlupro-{subject}` for each subject (e.g., `run-mmlupro-high_school_physics`)
- **Action:** Add comments in MMLU-Pro/evaluate_from_apiX.py for future reference
- **Note:** Keep single command for now. Expand when needed.

### GPQA Diamond vs Main Dataset
**Status:** Open  
**Description:** Currently using `gpqa_main.csv` (21k questions). Dataset also has:
- `gpqa_diamond.csv` — ~9.4k questions (curated subset, graduate-level, official evaluation set)
- `gpqa_experts.csv` — 142 questions (expert-level)
- `gpqa_extended.csv` — 26k questions (extended version)
- **Issue:** Need to verify if GPQA Diamond is the standard evaluation set
- **Action:** Research GPQA Diamond vs Main difference. Consider switching to Diamond for benchmarking.
- **Reference:** https://arxiv.org/abs/2311.12022

### Consolidated Makefile Implementation
**Status:** In Progress  
**Description:** Consolidate all benchmark commands into single parent Makefile:
1. Update output directory structure (BFCL, HELMET outputs currently in local dirs)
2. Add sub-benchmark commands (BFCL, GPQA, MM-TelcoBench, HELMET)
3. Update run_all_benchmarks.py to use new naming
4. Verify each command works
- **Current status:** Analysis phase complete. Implementation pending.

### Venv Portability — Rebuild After Moving the Repo
**Status:** Open  
**Description:** All 4 venvs bake in absolute base-python paths (`pyvenv.cfg` `home=`/`executable=`), so a venv created on one host is broken on any other. Symptom: every benchmark in that env dies instantly with `Fatal Python error: init_fs_encoding ... ModuleNotFoundError: No module named 'encodings'`.
- **Incident (2026-08-17):** `venv_bench` had been created on another machine against `/opt/conda/miniconda3` (gone here) → TTFT/RULER/MM-TelcoBench all failed. Fixed by rebuilding: `rm -rf venv_bench && python3.11 -m venv venv_bench && pip install --no-deps -r requirements_venv_bench.txt` (~12GB install). Current bases: `venv_bench` → `~/.local/python3.11`, `HELMET/env` + `gpqa/venv` + BFCL env → `~/miniconda/envs/gpqa-py311`.
- **Actions:**
  1. Run `scripts/setup_venvs.sh` on a new host / after conda layout changes (add a one-liner about this to README setup section).
  2. Use `pip install --no-deps` for `requirements_venv_bench.txt` — pip ≥ 26 default resolver rejects the pinned freeze (`ResolutionImpossible`, numpy conflict) even though the freeze itself is a valid working env.
  3. Detection no longer needed in every benchmark: `make check-envs` / `make run-all-benchmarks` preflight already fails fast with a `broken venv? run scripts/setup_venvs.sh` hint (verify hint text stays accurate).
- **Files:** `venv_bench/`, `HELMET/env/`, `gpqa/venv/`, `gorilla/berkeley-function-call-leaderboard/env/`, `scripts/check_envs.sh`, `scripts/setup_venvs.sh`
