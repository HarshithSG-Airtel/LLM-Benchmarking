# llmbench: one scorecard for every model (coding-first)

`llmbench` replaces the Makefile + `run_all_benchmarks.py` + `compare_*.py` + hand-filled xlsx
workflow. It queries a vLLM OpenAI endpoint and produces:
- a per-field scorecard (`results/scorecard_<suite>.md` and `.xlsx`)
- a gains/losses comparison between any two runs, with paired 95% confidence intervals.

The old harness is still in the repo for reference (`make` now only prints help).
Its numbers in `LLM Benchmarks.xlsx` were affected by the bugs listed at the end of this file.

## Quick start
```bash
scripts/restore_cache.sh                     # after every VM reboot (/mnt/tmp is wiped); ~0.7 GB
scripts/llmbench doctor --model qwen3.8-27b-nvfp4
scripts/llmbench run --model qwen3.8-27b-nvfp4 --suite smoke     # ~30-45 min wiring check
scripts/llmbench run --model qwen3.8-27b-nvfp4 --suite core      # the real scorecard (~6-10 h)
scripts/llmbench report --suite core                             # all models, latest core run each
scripts/llmbench compare qwen3.8-27b-nvfp4 my-new-model          # gains / losses
```
- **Test a new model:**
  1. Serve it with vLLM.
  2. Add an entry to `llmbench/config/models.yaml`: served name, thinking on/off, sampling, context length, BFCL tool mode.
  3. Run `--suite core`, then `compare` it against your current model.
- **Resume an interrupted run:** `run --resume <run_id>`. Finished samples are kept.
- **Run only some benchmarks:** `--only livecodebench,bfcl_v4`.

## What gets measured
| Field (weight) | Benchmark | Notes |
|---|---|---|
| Coding: generation (25) | **LiveCodeBench** v5+v6 (182 problems since 2025-01) | Executed in a local sandbox: `unshare -rn` (no network) plus rlimits. Use `date_from` to stay after a model's training cutoff. |
| Coding: agentic (20) | *planned* | SWE-bench and Terminal-Bench need Docker images (~100 GB) on `/`, and `/` is nearly full. They are reported as "n/a" and excluded through `coverage`. |
| Tool use (15) | **BFCL v4** | Official vendored `bfcl generate` + `bfcl evaluate`. The model is registered at runtime (no `model_config.py` edits). |
| Reasoning/math (15) | **GPQA-Diamond** (×4 option shuffles), **AIME 2025+2026** (×4) | |
| Long context (10) | **RULER-style NIAH**: single, multikey and multivalue at 32k/64k/128k | Generated locally and sized with the server's tokenizer. |
| Knowledge (5) | **MMLU-Pro** | Fixed 20% stratified sample, micro average. |
| Instruction following (5) | **IFEval** | Google's reference checker, vendored. |
| Telco domain (5) | **MM-Telco**: MCQ, 5G multi-answer faults, NER type | |
| Perf (not weighted) | `vllm bench serve` | Wall-clock throughput, TTFT/TPOT p50/p99. |

- **Composite** is the weighted mean of the fields that ran.
- **Coverage** is the share of the total weight those fields represent. Only compare composites at equal coverage.
- **coding** is the weighted mean of the coding and tool-use fields.

## Rules that make the numbers trustworthy
Each rule fixes a bug that existed in the old harness.
- **Answers come from `message.content` only**, after vLLM's reasoning parser. Thinking text is never scored, and extraction takes the *last* explicit `ANSWER: X`, `\boxed{}` or code block.
- **Truncation and errors are visible:**
  - `finish_reason=length` counts as wrong and appears in a `truncated%` column. Thinking models get 32k tokens by default and 64k for code and math in `core`.
  - Request errors and missing samples count as wrong.
  - An error rate above 2% marks the benchmark **INVALID**, and the run exits non-zero.
- **Per-model settings come from `models.yaml`**: thinking, sampling, tool mode and context length. There is no model-name regex.
- **Before each benchmark, the harness checks** that the server is up and still serving the expected model.
- **Results are reproducible:** seeds are fixed, sample lists are fixed, and CIs use a grouped bootstrap (repeats of one question are not treated as independent). `compare` uses paired deltas on shared sample ids and only calls a difference significant when the CI excludes 0.

## Files
- `llmbench/`
  - `config/{models,suites,fields}.yaml`
  - `runners/`: one file per benchmark
  - `client.py`, `extract.py`, `sandbox.py`, `stats.py`, `store.py`, `report.py`, `cli.py`
  - `tests/`: run with `python3 -m unittest discover -s llmbench/tests -t .`
- `results/runs/<run_id>/`
  - `meta.json`, `metrics.jsonl`: committed
  - `samples/`: per-sample completions, used by resume and compare. Gitignored, but kept on the persistent disk.
- `scripts/restore_cache.sh`: rebuilds everything on `/mnt/tmp` (datasets, plus the 2 MB of IFEval dependencies).

## Old-harness bugs (why `LLM Benchmarks.xlsx` numbers are unreliable)
| Benchmark | Bug |
|---|---|
| GPQA | `max_tokens=500` cut off thinking models; the parser took the first `(X)`; stale pickle caches were reused. Scores were about 0.11–0.37. |
| HELMET/RULER | `/v1/completions` was used, so no chat template was applied; the thinking budget grew +32k per dataset; failures were silently dropped. Many cells read 0.02. |
| BFCL | The custom evaluator mapped agentic and memory IDs wrongly (always 0/0), counted inference errors as correct on irrelevance, dropped missing entries, and scored the newest run instead of the requested one. |
| TTFT | Throughput = tokens / *mean latency* (about N× too high); `--input-len 512` sent about 100 tokens. |
| MM-Telco | Stripping `<think>` was a no-op; lowercase patterns were matched against upper-cased text, so the article "A" won; errors left the denominator; image tasks had empty prompts. |
| MMLU-Pro | Infinite retry; timeouts dropped unanswered questions; OVERALL was a macro average over partial rows. |
| Makefile | `.<TAB>PHONY` typo, so a bare `make` launched the full suite (fixed). |

Scores from the old harness are kept only on the xlsx "Legacy" sheet, and only for MMLU-Pro and non-agentic BFCL.
