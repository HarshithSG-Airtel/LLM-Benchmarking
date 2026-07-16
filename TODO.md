# TODO List

## Urgent

### Include Timestamp in Model Result Directory Name

**Task:** When saving model benchmark results, include the current date and time in the result directory name.

**Current behavior:**
```
eval_results/GPQA/Ornith-1.0-35B/
eval_results/BFCL V4/ORNITH-1.0-35B/
```

**Expected behavior:**
```
eval_results/GPQA/Ornith-1.0-35B_20260715_143022/
eval_results/BFCL V4/ORNITH-1.0-35B_20260715_143022/
```

**Why:**
- Prevents overwriting previous results when re-running benchmarks
- Makes it easy to identify when a benchmark was run
- Allows comparison of results across different runs/times

**Implementation:**
- Get current timestamp when starting benchmark
- Format: `YYYYMMDD_HHMMSS` (e.g., `20260715_143022`)
- Append to model name in output directory path
- Use `datetime.now().strftime("%Y%m%d_%H%M%S")`
- Apply to all 7 benchmarks:
  - RULER
  - HELMET
  - BFCL V4
  - MMLU-Pro
  - GPQA
  - TTFT/Throughput Profiling
  - MM-TelcoBench

**Status:** ✅ Implemented (2026-07-15)

**Files Modified:**
- `Makefile` - GPQA, TTFT, MM-TelcoBench now use TIMESTAMP
- `benchmarks/bench_perf.py` - TTFT adds timestamp to output dir
- `benchmarks/bench_mm_telco.py` - MM-TelcoBench adds timestamp to output dir
- `HELMET/benchmarks/run_helmet.py` - HELMET adds timestamp to output dir
- `gorilla/berkeley-function-call-leaderboard/Makefile` - BFCL V4 includes timestamp in BASE_OUTPUT

**Note:** Compare scripts (`compare_*.py`) already use glob/listdir to find model directories, so they work with timestamped directories without modification.
---

### Fix HELMET vLLM Chat Completions Bug (2026-07-15)

**Issue:** vLLM server chat completions endpoint returns `Content: None` even though tokens are generated. This caused all HELMET benchmarks to fail with "No results to evaluate" because the model output was always None.

**Root Cause:** The vLLM server is generating tokens but not including them in the chat completion response. This is a vLLM server configuration bug.

**Fix:** Modified `HELMET/model_utils.py` to use the `completions` endpoint instead of `chat.completions` endpoint:
- Changed `self.model.chat.completions.create` to `self.model.completions.create`
- Changed parameter from `messages` to `prompt`
- Changed output extraction from `output.choices[0].message.content` to `output.choices[0].text`
- Updated both `generate()` and `batch_api()` methods

**Verified:** Single sample test now returns proper output:
```python
{'output': '\n\nThe sum of 2 and 2 is 4...', 'input_len': 7, 'output_len': 512, ...}
```
