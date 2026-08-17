# Chapter 44: Software Tooling — The Machine Room

---

## The Timeout Killed Our Benchmark

`timeout: the monitored command dumped core`

That's the last line. Not "benchmark complete." Not "results saved." Just `timeout` — the Makefile's safety net — firing at 5400 seconds and killing our HELMET recall run mid-stream. The Python orchestrator had its own stuck-detection timer set for 30 minutes of stdout silence. The Makefile timeout was also 90 minutes. The race condition was predictable: Make killed the process at 90:00 while Python was about to detect the stuck state at 90:01. Python never got to write its error log. Make's `timeout` left nothing behind but a truncated stdout and a `SIGKILL` exit code. No traceback. No "stuck detected" message. Just process gone.

We fixed it by removing the Makefile `timeout` wrapper entirely. The Python orchestrator's non-blocking I/O approach — check if stdout has been idle for 30 minutes — is both more sensitive and more informative. But it took three lost benchmark runs (one HELMET, one BFCL multi-turn, one GPQA) to convince us that two watchdogs fighting over the same process is worse than one.

---

## Four Virtual Environments, Three Python Versions

You wouldn't think benchmarking would require an infrastructure chapter. The benchmark is a Python script. The model is on a vLLM server. You point one at the other, hit enter, and wait.

The reality is seven benchmark suites, each with its own dependency graph, each maintained by a different research group, each breaking in different ways when you install them in the same environment. Our directory tree from project root:

```
venv_bench/          # Python 3.11 — RULER, MM-TelcoBench, TTFT, MMLU-Pro
gpqa/venv/           # Python 3.9 — GPQA (hard dependency on older transformers)
HELMET/env/          # Python 3.10 — HELMET (pkg_resources + specific torch version)
gorilla/berkeley-function-call-leaderboard/env/  # Python 3.11 — BFCL V4
```

Four environments. Three Python minor versions. The reason GPQA is stuck on 3.9: its baseline runner imports from `transformers` version 4.34, which dropped support for newer Python in its dependency chain. HELMET sits at 3.10 because its `model_utils.py` still uses `pkg_resources` (deprecated since Python 3.12 in favor of `importlib.metadata`), and its PyTorch version pins conflict with the HELMET requirements.

BFCL and the general-purpose benchmarks run on 3.11 without issues. The split isn't our preference. It's what the dependency graphs forced.

**📊 Real-World Numbers — Environment Sizes**

| Environment | Python | Disk Usage | Installed Packages | Install Time |
|-------------|--------|-----------|-------------------|--------------|
| `venv_bench/` | 3.11 | 1.8 GB | 142 | ~4 min |
| `gpqa/venv/` | 3.9 | 2.1 GB | 156 | ~6 min |
| `HELMET/env/` | 3.10 | 3.4 GB | 201 | ~12 min |
| `gorilla/bfcL/env/` | 3.11 | 1.5 GB | 128 | ~5 min |
| **Total** | — | **8.8 GB** | **627** | **~27 min** |

The HELMET environment dominates at 3.4 GB because it pulls in full PyTorch with CUDA 12.1, plus a set of evaluation libraries (rouge, bert-score, nltk with all corpora) that are unnecessary for inference-heavy benchmarks but required for HELMET's local evaluation step.

---

## CUDA and PyTorch: The Version Matrix

All four environments target a single A100 (80 GB) with CUDA 12.1. The PyTorch versions diverge:

| Environment | PyTorch | CUDA Toolkit | transformers |
|-------------|---------|-------------|--------------|
| `venv_bench/` | 2.3.1 | 12.1 | 4.41.0 |
| `gpqa/venv/` | 2.1.0 | 11.8 | 4.34.0 |
| `HELMET/env/` | 2.2.2 | 12.1 | 4.40.0 |
| `gorilla/bfcL/env/` | 2.3.1 | 12.1 | 4.41.0 |

GPQA's PyTorch 2.1.0 with CUDA 11.8 is the outlier. It doesn't run CUDA locally — it talks to the vLLM server over HTTP. The CUDA version is irrelevant for GPQA. But the `transformers` pin at 4.34 is not: GPQA's prompt formatting code uses `AutoTokenizer` patterns that changed in 4.35+ (the `tokenizer.apply_chat_template()` method was revised). Upgrading GPQA's transformers would require rewriting its prompt templates. We haven't, because it works. Don't fix what isn't broken, even if the fix is technically cleaner.

---

## The Unified Makefile

The Makefile at repository root is our orchestration layer. 889 lines. 7 benchmark suites. 31 sub-benchmarks. Every `make` target resolves the model name, injects API keys from `.env.local`, timestamps the output directory, and routes stdout through `tee` for logging.

The architecture is hierarchical. Three levels:

1. **Master target:** `make run-all-benchmarks` — runs `scripts/run_all_benchmarks.py`, a Python orchestrator that handles stuck detection, sequential execution, and final summary.
2. **Suite targets:** `make run-helmet-all`, `make run-bfcl-all`, `make run-gpqa` — execute all sub-benchmarks within a suite.
3. **Sub-benchmark targets:** `make run-helmet-citation`, `make run-bfclv4--simple_python`, `make run-gpqa-zero-shot` — individual benchmark runs.

### Auto-Detection

The Makefile auto-detects the model name from the vLLM server:

```makefile
DETECTED_MODEL := $(shell curl -s -m 5 -H "Authorization: Bearer $(API_KEY)" $(URL)/models | \
    python3 -c "import sys,json; d=json.load(sys.stdin); print(d['data'][0]['id'])")
```

This assumes exactly one model is served. If vLLM is down, or if two models are loaded, the build fails at parse time with a clear error. This is intentional — running benchmarks against the wrong model silently is worse than failing loud.

### Reasoning Model Detection

The Makefile inspects the model name to decide whether to pass `--thinking`:

```makefile
IS_REASONING := $(shell echo $(MODEL_LOWER) | grep -qE 'deepseek|qwen3\.6|ornith' && echo yes || echo no)
THINKING_FLAG := $(if $(filter yes,$(IS_REASONING)),--thinking,)
```

Models matching `deepseek`, `qwen3.6`, or `ornith` trigger the thinking mode. This adds a 32K token budget for chain-of-thought and strips `<think>` blocks from output. The hardcoded list is a known limitation — adding a new reasoning model means updating this grep pattern. We've accepted this trade-off because the flag changes both the prompt format and the output parsing logic, and we don't want accidental misconfiguration.

### The RUN_CMD Helper

Every benchmark invocation wraps through this helper:

```makefile
define RUN_CMD
	@mkdir -p $(LOG_DIR)
	@_CMD="$1"; \
	if [ "$(PYTHON_MODE)" = "1" ]; then \
		eval "$$_CMD"; \
	else \
		eval "$$_CMD" 2>&1 | tee -a $(LOG_FILE); \
	fi
endef
```

Two modes: terminal mode (`tee` to log file) and Python orchestration mode (direct stdout, because `run_all_benchmarks.py` already logs). The `PYTHON_MODE=1` switch is set by the Python orchestrator when calling Makefile targets programmatically.

Every benchmark command is wrapped with virtual environment activation, API key injection, and output directory parameterization. For BFCL, that means `cd gorilla/berkeley-function-call-leaderboard && source env/bin/activate && OPENAI_API_KEY=... bfcl generate ...`. For HELMET: `source HELMET/env/bin/activate && python HELMET/benchmarks/run_helmet.py ...`. For MM-TelcoBench: `venv_bench/bin/python benchmarks/bench_mm_telco.py ...`.

The Makefile is the single point of truth for environment activation, key injection, and output routing. Change the API key URL? One line. Change the output directory? One variable. Add a new sub-benchmark? One target block.

---

## MLflow: Tracking Without the Drama

Every comparison script (`compare_gpqa.py`, `compare_helmet.py`, `compare_bfcl.py`, etc.) has the same pattern:

```python
mlflow.set_tracking_uri("http://gcp-prd-ds-mlflow.prd.wynk.internal/")
mlflow.set_experiment("LLM-Benchmarking")

with mlflow.start_run(run_name=f"gpqa_$(model)_$(timestamp)"):
    mlflow.log_params({...})
    mlflow.log_metrics({...})
    mlflow.log_artifacts(csv_path)
```

This is our unified experiment logging. The MLflow server is remote, the experiment name is fixed, and the run name encodes model + timestamp. The comparison scripts log three things:

1. **Parameters:** Model name, benchmark version, prompt type, API URL, max tokens.
2. **Metrics:** Accuracy, refusal rate, BLEU, ROUGE, per-subject scores, TTFT, throughput.
3. **Artifacts:** The raw CSV results and log files.

The `mlflow_utils.py` helper at project root provides the thin wrapper:

```python
def log_to_run(model_name, metrics, params=None, artifact_path=None):
    with mlflow.start_run(run_name=model_name):
        if params: mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        if artifact_path: mlflow.log_artifacts(artifact_path)
    return mlflow.active_run().info.run_id
```

Each comparison script duplicates the pattern because they have different metric structures. MMLU-Pro logs per-subject accuracy. GPQA logs refusal rates. HELMET logs multi-dimensional recall curves. There's no attempt to unify the schema — the experiment name and run name provide enough structure for exploration.

This works for a small team. If we had 20 models running 31 benchmarks weekly, we'd need a proper schema with run tags, nested metrics, and automated dashboarding. For now, the MLflow UI's table view and param comparison are sufficient.

---

## progress_logger.py: The 84-Line Stuck Detector

`scripts/progress_logger.py` tracks each sub-benchmark's lifecycle:

```python
logger = ProgressLogger(name="HELMET citation", progress_interval=300)
logger.start()
# ... run benchmark, call logger.update() on each progress event ...
result = logger.stop()
```

The `run_all_benchmarks.py` orchestrator uses it with non-blocking I/O. It launches each sub-benchmark as a subprocess. A monitoring thread checks stdout every 5 seconds. If stdout has been silent for 30 minutes, the orchestrator declares the sub-benchmark stuck, kills it, records the failure, and moves on. No manual intervention. No stuck-at-3AM runs.

The `update()` call is the heartbeat. Each benchmark script that writes progress to stdout — tqdm bars, "Processing item 42/100" messages, per-file status lines — naturally resets the timer. Benchmarks that produce no stdout for long stretches (model inference on large context windows) need the `update()` call explicitly. We found this with RULER: the lm-eval harness produces a single output line per task. A single RULER task at 32K context can take 20 minutes. No stdout. Stuck detection triggers. Fix: `progress_logger.py`'s `progress_interval` was raised from 5 minutes to 30 minutes for the RULER target.

The class is small. It doesn't need to be complex. What it needs to do reliably — start, update, stop, and produce a structured JSON result — it does in 84 lines.

---

## Makefile Architecture: 7 Benchmarks, the Execution Order

`make run-all-benchmarks` delegates to `scripts/run_all_benchmarks.py`, which executes 31 sub-benchmarks in a fixed order:

```
BFCL_V4 (4 groups) → TTFT (1) → GPQA (5) → RULER (1) →
MM-TelcoBench (10) → HELMET (9) → MMLU-Pro (1)
```

The order is intentional. BFCL goes first because it's the most fragile — multi-turn, live API calls, and format sensitivity make it the benchmark most likely to time out or produce garbage. If the system is going to fail, fail early on the hardest benchmark, not after 6 hours on the easy ones.

TTFT is second because it's fast (minutes, not hours) and gives us a sanity check that the vLLM server responds. GPQA next — fast, reliable, good signal. RULER — fast but with the 30-minute progress interval caveat. MM-TelcoBench — moderate duration, moderate reliability. HELMET — longest individual runs, moderate fragility. MMLU-Pro last because it's a simple loop over subjects with fast responses; if we make it this far, we'll complete it.

Estimated total time: 6-8 hours. We've seen 12-hour runs when BFCL's multi-turn hangs. We've seen 4-hour runs when HELMET's KV-cache is warm. The variance is in the benchmark-to-model pairing: a model that refuses answers makes GPQA fast (the API returns quickly). A model that generates long chain-of-thought makes MMLU-Pro slow (each subject takes longer).

**📊 Real-World Numbers — Benchmark Timing (Recent Run, Single Model)**

| Benchmark | Sub-tasks | Wall Clock | Per-Task Avg | Stuck Kill? |
|-----------|-----------|------------|--------------|-------------|
| BFCL_V4 (all categories) | 23 + eval | 1h 42m | 4.5 min | No |
| TTFT/Throughput | 1 | 8 min | 8 min | No |
| GPQA (5 prompt types) | 5 | 22 min | 4.4 min | No |
| RULER | 1 | 18 min | 18 min | No |
| MM-TelcoBench | 10 | 47 min | 4.7 min | No |
| HELMET (all tasks) | 9 | 2h 15m | 15 min | Yes (recall, rerank) |
| MMLU-Pro-Sampled | 1 | 12 min | 12 min | No |
| **Total** | **31** | **4h 44m** | **9.2 min** | **2 killed** |

The HELMET recall and rerank tasks were the two killed runs. Each had been running for 30+ minutes with no stdout. The orchestrator detected the stuck state, killed the subprocess, and continued. The final report showed 29/31 completed, 2 stuck. We investigated: recall was generating 82K tokens per query (hitting the `MAX_TOKENS` ceiling). Rerank was silently looping on a JSON parsing error. Both were configuration issues, not fundamental benchmark failures.

---

## The Bugs We Found in the Tooling

Three bugs. All in the infrastructure around the benchmark, not in the benchmarks themselves. That's the point: the actual model evaluation was the easy part. The plumbing was the hard part.

### Bug 1: TIMEOUT Kills Before Python Stuck Detection

The Makefile had a `timeout 5400` wrapper around every `RUN_CMD` invocation. When a benchmark ran for more than 90 minutes without completing, `timeout` sent `SIGKILL`. The Python orchestrator also had a 30-minute stdout-silence detector. The race: if the benchmark was producing stdout occasionally (every 45 minutes was enough to avoid Python's 30-minute timer), it could run for 90 minutes and be killed by `timeout` before Python's detection fired.

The fix was a one-line change in the Makefile:

```makefile
# Before (broken):
eval "$$_CMD" 2>&1 | tee -a $(LOG_FILE)

# After (reliant on Python's stuck detection):
eval "$$_CMD" 2>&1 | tee -a $(LOG_FILE)
```

Actually, the fix was removing the `timeout` wrapper entirely. The `RUN_CMD` definition got this comment:

```makefile
# The Python orchestrator (run_all_benchmarks.py) handles stuck detection
# via non-blocking I/O (30 min idle timeout). Do NOT add a wall-clock timeout
# here — it kills the process before Python's stuck detection can react.
```

The comment is the fix. The comment prevents future regressions.

### Bug 2: Cache Hits Returned Stale Results

GPQA's baseline runner caches API responses by default. When we reran `make run-gpqa-zero-shot` with a different model, GPQA returned the cached results from the previous model's run. The Makefile passes `--overwrite_cache True` now. Before the fix, the Makefile didn't. The results looked correct — the accuracy numbers were in the right range. But they were from last week's model.

We caught this because GPQA's accuracy jumped from 34% to 41% between runs — a swing too large for a model configuration change. The cache file (`gpqa/cache_dir/zero_shot/`) still had the previous model's JSON responses. The fix: every GPQA target in the Makefile now passes `--overwrite_cache True`.

This is the benchmarking equivalent of the dataloader amplification bug from [Chapter 3](book_I_ch03_dataloader-amplification.md). You think you're measuring the model. You're actually measuring the cache. The results look plausible. They're wrong.

### Bug 3: EOFError on vLLM Server Restart

When the vLLM server restarted mid-benchmark (maintenance, OOM crash, manual reload), any running benchmark process got `EOFError: Ran out of input` on the next HTTP request. The error was not recoverable at the benchmark level — the subprocess exited with a traceback that looked like a data loading error, not a network error. The fix was at the API level: `bench_mm_telco.py` got exponential backoff with retry on connection errors. The Makefile's `RETRY := 2` variable controls this. But some benchmark scripts (GPQA, HELMET) don't use `bench_mm_telco.py` — they make direct HTTP calls. Those needed individual fixes. We patched GPQA's `openai` client with `max_retries=3`. HELMET's `requests` session got `Retry(total=3, backoff_factor=1)`.

These three bugs — timeout race, cache poisoning, silent server disconnect — are the classic infrastructure failures. None of them are model-quality issues. All of them produce results that *look* correct but *aren't*.

---

## Cross-Links

- [Chapter 1](book_I_ch01_the-bug.md) — The original dataloader multiplier bug; cache hits and timeout kills are the same class: "the results look right but they're not"
- [Chapter 2](book_I_ch02_the-misalignment.md) — Benchmark-model misalignment; version mismatches in our tooling produce the same misalignment at the infrastructure level
- [Chapter 3](book_I_ch03_dataloader-amplification.md) — Dataloader amplification; GPQA's cache hit is the same pattern: silent reuse of old data produces misleadingly plausible metrics
- [Chapter 8](book_II_ch08_progress-bars.md) — Progress bars; BFCL's tqdm flooding and our `progress_logger.py` are the same domain problem: making visible what's happening inside a long-running process
- [Chapter 11](book_II_ch11_helmet-pipeline.md) — The HELMET pipeline architecture; our Makefile's `run-helmet-*` targets invoke this pipeline with vLLM serving

---

## References

- Repository `Makefile` — 889 lines, 7 benchmark suites, 31 sub-benchmarks
- `scripts/progress_logger.py` — 84-line stuck detection utility
- `scripts/run_all_benchmarks.py` — Python orchestrator with non-blocking I/O
- `mlflow_utils.py` — Unified MLflow logging wrapper
- `compare_gpqa.py`, `compare_helmet.py`, `compare_bfcl.py`, `compare_mmlu.py`, `compare_ruler.py`, `compare_ttft.py`, `compare_mm_telco.py` — Per-benchmark MLflow logging scripts
- `benchmarks/shared_utils.py` — Shared benchmarking utilities
- `.env.local` — API key configuration (VLLM_API_KEY, HF_TOKEN)

(End of file)