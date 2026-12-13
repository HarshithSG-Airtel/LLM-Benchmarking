# Root Filesystem Storage Investigation — 2026-11-16

**Scope:** `/dev/nvme0n1p1` (ext4, mounted at `/`). Read-only audit.
**Auditor:** diagnostics subagent. No changes were made to the system.

---

## 1. Headline numbers

| Metric | Value |
|---|---|
| Total | 492 GB |
| Used (df) | 447 GB (95%) |
| Free (df) | 26 GB |
| Inodes | 2,355,003 / 32,759,808 used (**8%** — no inode exhaustion) |
| ext4 reserved blocks (5%) | ≈ 24.6 GB (part of "used", not reclaimable without `tune2fs -m`) |
| File content total (du, xdev) | ≈ 404 GB (incl. 51 GB `/swapfile`) |

`/mnt/tmp` (where this repo + qwen_mind live) is a **separate** ext4 (`/dev/md0`) and is not part of the problem.

### Top 5 consumers on `/`

| Rank | Path | Size | What it is |
|---|---|---|---|
| 1 | `/home` | 295 GB | 3 user homes (ml 117 GB, B0336827 100 GB, new_workspace 78 GB) |
| 2 | `/swapfile` | 51 GB | Swap (single fixed file) |
| 3 | `/usr` | 26 GB | System packages, incl. CUDA 13.2 (4.8 GB) + CUDA 12.4 (4.1 GB) |
| 4 | `/opt` | 13 GB | python3.10 (7.7 GB), nvidia tooling (4.4 GB), nessus agent (1.5 GB) |
| 5 | `/mnt/data` | 11 GB | One training checkpoint (`saved_models_docker_sq`, user `ml`, Sep 7) — **on the root fs**, not on `/mnt/tmp` |
| — | `/var` | 9.8 GB | journal 3.9 GB, /var/tmp 3.9 GB, apt cache 1.1 GB |

### Biggest single waste (one line)

`/home/ml/.cache/uv/archive-v0` = **56 GB** of cached package wheels — the single largest, unambiguously safe item on the disk.

---

## 2. Itemized classification table

Legend: **LB** = load-bearing / in-use (do not touch) · **CS** = cache-safe (recommend cleanup) · **UJ** = unclear (user judgment)

| Item | Size | Classification | Recommendation |
|---|---|---|---|
| `~B0336827/.cache/huggingface/hub` (all blobs) | 25 GB | **LB** | **DO-NOT-TOUCH.** Verified: all 29 blob files are referenced by live snapshots (incl. `nvidia--Qwen3.8-27B-NVFP4`, ~22 GB: two 9.3 GB safetensors shards + 1.9 GB + smaller). Zero unreferenced/stale blobs. Served by vLLM on :8000 *and* qwen_mind. |
| `~B0336827/.config/opencode/opencode.json` | KB | **LB** | Do not touch (OpenCode config). |
| `~B0336827/miniconda` + envs (`vllm` 8.2 GB, `gpqa-py311`) | 19 GB | **LB** | Running vLLM engine uses this env (`.../miniconda/bin/vllm serve ...`). Do not touch. |
| `~B0336827/Poster-Classification` (store 8.3 GB, results 2.1 GB, datasets, git) | 13 GB | **LB** | User's Poster store — do not touch. |
| `~B0336827/LLM-Guardrails/models/` (d3-nano 4.2, d3-edge 1.2, qwen3guard-gen 1.5, qwen3guard-gen-scope-v3 2.9) | 9.6 GB | **LB** | Current-generation guardrail models (v6/v7/v8 era per PROJECT_TRACKER). Do not touch. |
| `~B0336827/LLM-Guardrails/classifiers/` — 12 versioned XLMR/distilbert dirs (Oct runs) | 23 GB | **UJ** | Previous-generation (v4/v4.1/v4.2, Oct 2026). If the XLMR generation is fully retired in favor of the d3 models, up to ~23 GB frees; at minimum the superseded r2/r3/r4/r5/r5c variants (~12.2 GB) are candidates. Needs user call — no running process references this path. |
| `~B0336827/.local/share/opencode/opencode.db` | 2.6 GB (dir 2.9) | **LB** | Active OpenCode session DB — growing; do not truncate. |
| `~B0336827/.vscode-server/cli/servers/` — ≥6 stale VS Code server installs (~660 MB each) | ~5.2 GB | **CS** | Delete all but the newest `Stable-*` dir (~4.5 GB freed); VS Code re-downloads on demand. |
| `/home/ml/.cache/uv/archive-v0` | 56 GB | **CS** | uv package cache — `uv cache clean`. Fully re-downloadable. Biggest win on disk. |
| `/home/ml/.cache/pip/http-v2` | 12 GB | **CS** | pip HTTP cache — `pip cache purge`. |
| `/home/ml/.cache/vllm/torch_compile_cache` | 2.2 GB | **CS** | vLLM compile cache (user ml); re-generated on next run. Optional. |
| `/home/ml/cuda-repo-debian13-13-2-local_13.2.1-..._amd64.deb` | 3.9 GB | **CS** | Already-installed CUDA 13.2 installer (CUDA is in `/usr/local/cuda-13.2`). Safe to delete. |
| `/home/ml/miniconda3/envs/` (llm1 9.6, flag_env 6.3, self_query_new 6.0, neuralflix 5.9) | 35 GB | **UJ** | `neuralflix` env is **active** (15 running Jupyter kernels). Others — judge per project. |
| `/home/new_workspace/neuralflix/semantic/saved_models/v5.4.1/` — 10 checkpoints × 6.4 GB + model.safetensors | 66 GB | **UJ** | June 2026 training run (user ml); dir untouched since Jun 21. But the neuralflix env is still active in Jupyter — confirm with ml owner before any action. |
| `/home/new_workspace/neuralflix/semantic/training_data/v5.4.1/final_data/` (2 × 4.6 GB jsonl) | 9.1 GB | **UJ** | Training data for the above run. Same judgment. |
| `/mnt/data/saved_models_docker_sq/` (model.safetensors 3.6 GB + optimizer.pt 7.1 GB, Sep 7) | 11 GB | **UJ** | Single old training checkpoint on the root fs by user ml. Likely disposable, but ask ml. |
| `/usr/local/cuda-12.4` | 4.1 GB | **UJ** | Older CUDA toolkit; CUDA 13.2 is present. Keep if any build script pins 12.4. |
| `/opt/python/3.10`, `/opt/nvidia/*`, `/opt/nessus_agent` | 13 GB | **LB/UJ** | System tooling (nsight, nessus). Leave. |
| `/var/log/journal` | 3.9 GB | **CS** | systemd journal (no `SystemMaxUse` set → sits at ~4 GB, self-rotating). `journalctl --vacuum-size=500M` frees ~3.4 GB. |
| `/var/log/syslog` + rotations | 287 MB | **CS** | 230 MB uncompressed daily log; ~300 MB retained. Trim old `.gz` rotations, keep 2. |
| `/var/cache/apt` (archives) | 1.1 GB | **CS** | `apt-get clean`. |
| `/var/tmp` — CUDA JIT temps (tmpxft_* moe_gemm), Python-3.11.11.tgz, opencode scratch | ~1.5 GB readable | **CS** | Stale build/JIT scratch; safe to remove (verify no training job running first). |
| `/var/tmp/mcp-*` (546 dirs), `pyright-*` (16), `torchelastic_*` (13) — other users (ml, jupyter) | ~2.4 GB (unreadable to this audit) | **CS** | Per-session MCP/pyright/torch-elastic scratch dirs, never cleaned; oldest from May. Needs sudo to remove; verify no active session owns the recent ones. |
| `/var/mail/mail` (exim spool) | 315 MB | **UJ** | Unread mail spool — confirm before deleting. |
| `/home/B0336827/.cache/vllm` + `flashinfer` + `pip` | 215 MB | **CS** | Tiny; optional. Re-generated. |
| `/boot` (3 kernels: 6.12.90/100/117) | 105 MB | **CS** | Optional `apt-get autoremove --purge linux-image-6.12.90*`. Minor. |
| `/home/jupyter` | 684 MB | **UJ** | Small; judge if jupyter user still active. |
| `/swapfile` | 51 GB | **UJ** | Large fixed consumer on the same disk. Shrinking requires reboot + RAM headroom — user judgment, last resort. |
| `~B0336827/.cache/huggingface` other (xet 848 KB, modules 420 KB, transformers) | ~1.5 MB | **LB** | Negligible; leave. |

**Discrepancy note:** the task brief estimated the HF cache at ~60 GB. Measured: **25 GB** total in `hub/` (Qwen3.8-27B-NVFP4 ≈ 22 GB). The ~60 GB figure does not match reality on 2026-11-16.

---

## 3. Safe-cleanup plan (ranked by space freed / risk)

**Excluded from this plan (load-bearing / in-use):** the entire `~/.cache/huggingface` HF hub (incl. `nvidia--Qwen3.8-27B-NVFP4`), `~/.config/opencode`, `~/miniconda`, `~/Poster-Classification`, `~/LLM-Guardrails/models/`, `~/.local/share/opencode`, qwen_mind + vLLM processes and their data on `/mnt/tmp`, `/home/ml/miniconda3/envs/neuralflix` (active kernels).

> None of these commands were executed by the audit. Each is what the user would run.

| # | Step | Space freed | Command |
|---|---|---|---|
| 1 | Clear uv package cache (user ml) | **~56 GB** | `su - ml -c 'uv cache clean'` (or `rm -rf /home/ml/.cache/uv/archive-v0` if `uv` not on PATH) |
| 2 | Clear pip HTTP cache (user ml) | **~12 GB** | `su - ml -c 'pip cache purge'` (or `rm -rf /home/ml/.cache/pip/http-v2`) |
| 3 | Delete installed CUDA 13.2 `.deb` installer | **~3.9 GB** | `rm -f /home/ml/cuda-repo-debian13-13-2-local_13.2.1-595.58.03-1_amd64.deb` |
| 4 | Vacuum systemd journal to 500 MB | **~3.4 GB** | `journalctl --vacuum-size=500M` |
| 5 | apt package cache | **~1.1 GB** | `apt-get clean && apt-get autoclean` |
| 6 | Remove stale VS Code server versions (keep newest `Stable-*`) | **~4.5 GB** | `ls -dt ~/.vscode-server/cli/servers/Stable-* \| tail -n +2 \| xargs -r rm -rf` (verify newest first: `ls -lt ~/.vscode-server/cli/servers/`) |
| 7 | Clear readable `/var/tmp` JIT/build scratch (confirm no training job running) | **~1.5 GB** | `rm -f /var/tmp/tmpxft_* /var/tmp/Python-3.11.11.tgz && rm -rf /var/tmp/opencode/imgcache` |
| 8 | Trim old syslog rotations (keep 2) | **~0.25 GB** | `rm -f /var/log/syslog.3.gz /var/log/syslog.4.gz` (then `journalctl`/syslog keep ~300 MB) |
| 9 | (sudo) remove stale other-user scratch in `/var/tmp` (`mcp-*`, `pyright-*`, `torchelastic_*` older than 7 days) | **~2.4 GB** | `find /var/tmp -maxdepth 1 \( -name 'mcp-*' -o -name 'pyright-*' -o -name 'torchelastic_*' \) -mtime +7 -exec rm -rf {} +` — run as root, and only after confirming no ml/jupyter session is active |
| **Total** | | **~85 GB** | |

**Post-cleanup projection:** ~447 − 85 ≈ **362 GB used / ~130 GB free (≈73%)** — before any user-judgment items.

### Second tier (user judgment — could add ~120–190 GB)

| Candidate | Space | Gate |
|---|---|---|
| `/home/new_workspace/neuralflix/semantic/` (checkpoints + data, June run) | 76 GB | Confirm with user ml the v5.4.1 run is done/abandoned (env still has live kernels). |
| `~/LLM-Guardrails/classifiers/` (retired XLMR generations) | up to 23 GB (≥12 GB safe subset: r2–r5c variants) | User to confirm the d3/qwen3guard generation fully supersedes the XLMR fences. |
| `/mnt/data/saved_models_docker_sq/` | 11 GB | Ask ml; Sep 7 checkpoint. |
| `/home/ml/miniconda3/envs/{llm1,flag_env,self_query_new}` | up to 22 GB | Ask ml which envs are live. |
| `/usr/local/cuda-12.4` | 4.1 GB | Check no build pins CUDA 12.4. |
| `/swapfile` shrink (e.g. 51→16 GB) | up to 35 GB | Requires reboot; check RAM usage first. |

---

## 4. Growth-watch items

| Item | Current | Rate / behavior |
|---|---|---|
| systemd journal (`/var/log/journal`) | 3.9 GB | ~72 MB segment every ~1.5 days; self-rotates near 4 GB default cap (no `SystemMaxUse` set). Set a cap (`SystemMaxUse=1G`) to keep it bounded. |
| `/var/log/syslog*` | ~300 MB retained | ~230 MB uncompressed per day, 4-compressed + 1-plain rotations retained by logrotate — bounded, ~stable. |
| uv / pip caches (user ml) | 68 GB | Grows with every install/build until cleaned. Set `UV_CACHE_DIR`/`PIP_CACHE_DIR` retention or periodic `uv cache clean`. |
| `/var/tmp/mcp-*` scratch | 546 dirs, 3.9 GB total | One dir per MCP session, never auto-removed; oldest May. Will keep accumulating with OpenCode/Cursor usage. |
| `~/.local/share/opencode/opencode.db` | 2.6 GB | Grows with OpenCode session history. No retention policy visible. |
| vLLM `torch_compile_cache` (2.2 GB ml, 146 MB B0336827) + flashinfer | ~2.4 GB | One-time per model/shape; roughly stable. |
| HF hub | 25 GB | Grows only on new model pulls. |
| **Training checkpoints** (neuralflix pattern: 6.4 GB per checkpoint incl. optimizer state; LLM-Guardrails is actively iterating per PROJECT_TRACKER, last activity Nov 12) | — | The dominant *future* risk: if LLM-Guardrails resumes saving full checkpoints (weights+optimizer) on `/`, a few runs can consume tens of GB. Recommend `save_only_model=True` / moving checkpoints to `/mnt/tmp` (separate md0 disk) for future training. |

---

## 5. Unexpected / needs user judgment

1. **HF cache is smaller than believed (25 GB, not ~60 GB), and entirely in use** — no stale HF snapshots exist on this machine; every blob in `hub/blobs` is referenced by a live snapshot. Any "clean the HF cache" plan is a no-op here.
2. **The real hogs are in `/home/ml` (117 GB)** — 68 GB of which is uv+pip wheel caches, and `/home/new_workspace` (76 GB of June training checkpoints). Neither is B0336827's data; ownership calls needed.
3. **`/mnt/data` is on the root filesystem** — the 11 GB `saved_models_docker_sq` checkpoint sits on the disk that is 95% full, not on the larger `/mnt/tmp` md0 volume. Any future "saved model" dumps should target `/mnt/tmp`.
4. **51 GB swapfile on the same disk** — a fixed ~10% of capacity that counts toward the 95%. Shrinking it (needs reboot) is a meaningful lever if RAM headroom exists.
5. **546 abandoned MCP scratch dirs in `/var/tmp`** (plus 16 pyright, 13 torchelastic) — evidence that per-session temp dirs are never cleaned; this is a slow leak, and the tooling should be asked to clean up after sessions.
6. **`/home/ml/miniconda3/envs/neuralflix` is active** (15 live Jupyter kernels), so the 76 GB June checkpoints must *not* be treated as stale without asking ml — they may still be loaded/referenced.
7. **LLM-Guardrails has 12 XLMR classifier generations (23 GB) alongside the current d3 model set (9.6 GB)** — the old generations are the largest remaining B0336827-owned cleanup, but deletion is a project decision (some fences may still serve v4.2).
8. Nothing crashed/odd: no core dumps, no lost+found bloat, inodes healthy, no single anomalous file beyond the ones tabulated.
