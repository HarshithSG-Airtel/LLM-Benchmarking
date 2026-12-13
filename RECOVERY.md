# Recovery notes (2026-12-13)

The working copy at `/mnt/tmp/B0336827/LLM-Benchmarking` was erased when the VM rebooted on 2026-12-05.
`/mnt/tmp` is a RAID0 of local NVMe scratch SSDs, and those are wiped on every stop, move or reboot.

This tree was rebuilt from three sources:
1. GitHub `main` (last push 2026-08-17, commit 99ab8ad).
2. opencode snapshot store (`~/.local/share/opencode/snapshot/dd284749…`), working-tree state at 2026-12-03 01:39. Each file was checked by its git blob hash.
3. Post-push edits replayed from `~/.local/share/opencode/opencode.db`.

| Status | Paths |
|---|---|
| Exact (hash-verified vs the 12-03 snapshot) | Makefile, scripts/*, benchmarks/bench_mm_telco.py, benchmarks/bench_perf.py, BFCL evaluator + model_config, BUGS.md, SESSION_CONTEXT.md, VLLM_Hosting_Commands.md, TODO.md, `LLM Benchmarks.xlsx`, gpqa/ (whole tree), book/ (whole tree), qwen_mind/ |
| Lost: older version restored | benchmarks/run_benchmark.py (Aug-17 version), .gitignore, BOOK_WRITING_TRACKER.md (44/48 edits replayed; not written to disk) |
| Lost | requirements_all.txt, the raw `eval_results/` (only the summary xlsx and 3 manual docs survived) |

The plaintext vLLM API key that appeared in several docs has been redacted. **Rotate it**: it was published in the public GitHub history.

**Rule:** never keep the only copy of work on `/mnt/tmp`. Code lives in `~/LLM-Benchmarking` on the persistent disk, and you should push at least daily.
`/mnt/tmp` is only for caches that can be re-downloaded (datasets, HF cache, docker images).
