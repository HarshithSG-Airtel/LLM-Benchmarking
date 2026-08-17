# LLM-Benchmarking

Comprehensive benchmarking suite for evaluating large language models on long-context understanding, retrieval, and function calling tasks.

## Benchmarks

| Benchmark | Description | Time Estimate |
|---|---|---|
| RULER | Long-context QA via lm-eval | ~4 hours |
| HELMET | Long-context eval (8 tasks) | ~8-10 hours |
| BFCL V4 | Berkeley Function Calling Leaderboard | ~6 hours |
| MMLU-Pro | Academic knowledge assessment | ~2 hours |
| GPQA | Graduate-level QA | ~3 hours |
| TTFT/Throughput | Performance profiling | ~1 hour |
| MM-TelcoBench | Telecom domain QA | ~30 min |

## Quick Start

### One-Command Setup

```bash
bash scripts/setup_project.sh
```

This script will:
1. Verify the vendored benchmark repositories are present
2. Download HELMET datasets (~34 GB)
3. Create all 4 venvs with their dependencies
4. Create a `.env.local` template for credentials

### Manual Setup

```bash
# 1. Benchmark repositories (HELMET, gorilla, gpqa, MMLU-Pro, mm_telco)
#    are already vendored in this repo - no cloning needed.

# 2. Download HELMET datasets
cd HELMET && bash scripts/download_data.sh && cd ..

# 3. Create all venvs
bash scripts/setup_venvs.sh

# 4. Set up credentials
cat > .env.local << 'EOF'
VLLM_API_KEY=your_vllm_api_key_here
HF_TOKEN=your_huggingface_token_here
EOF
```

## Configuration

All API credentials are stored in `.env.local` (this file is NOT committed to git):

```bash
# Edit .env.local with your credentials
VLLM_API_KEY=your_vllm_api_key_here
HF_TOKEN=your_huggingface_token_here
```

## Usage

### Run All Benchmarks

```bash
make run-all
```

This runs all 7 benchmarks sequentially (estimated 25-30 hours total).

### Run Individual Benchmarks

```bash
# Long-context benchmarks
make run-ruler          # RULER (lm-eval long-context)
make run-helmet         # HELMET (8 long-context tasks)

# Function calling
make run-bfcl           # BFCL V4 (Berkeley Function Calling Leaderboard)

# Knowledge benchmarks
make run-mmlu           # MMLU-Pro
make run-gpqa           # GPQA

# Performance profiling
make run-ttft           # TTFT/Throughput profiling

# Domain-specific
make run-mm-telco       # MM-TelcoBench (telecom QA)
```

### Compare Results

```bash
make compare-ruler
make compare-helmet
make compare-bfcl
make compare-mmlu
make compare-gpqa
make compare-ttft
make compare-mm-telco
```

### Utilities

```bash
make list-models        # List models on vLLM server
make clean-results      # Remove all eval_results/
```

## Repository Structure

```
LLM-Benchmarking/
├── scripts/
│   ├── setup_project.sh      # One-command full setup
│   ├── setup_venvs.sh        # Recreate all 4 venvs
│   └── migrate_to_gcs.sh     # Migrate to GCS for server transfer
├── benchmarks/               # Shared benchmark utilities
│   ├── run_benchmark.py      # lm-eval wrapper with MLflow
│   ├── bench_perf.py         # TTFT/Throughput profiling
│   ├── bench_mm_telco.py     # MM-TelcoBench
│   └── shared_utils.py       # Shared utilities
├── HELMET/                   # HELMET long-context benchmark (vendored)
│   ├── data/                 # ~34 GB datasets (kilt, ruler, alce, etc.) - LOCAL ONLY
│   ├── env/                  # Python 3.11 venv (~5.2 GB) - LOCAL ONLY
│   └── eval_results/         # Benchmark results - LOCAL ONLY
├── gorilla/                  # BFCL V4 benchmark (vendored)
│   └── berkeley-function-call-leaderboard/
│       ├── env/              # Python 3.11 venv (~5.5 GB) - LOCAL ONLY
│       ├── result/           # Model responses - LOCAL ONLY
│       └── score/            # Evaluation scores - LOCAL ONLY
├── gpqa/                     # GPQA benchmark (vendored)
│   ├── venv/                 # Python 3.9 venv - LOCAL ONLY
│   └── dataset/              # GPQA questions (committed)
├── MMLU-Pro/                 # MMLU-Pro benchmark (vendored)
├── mm_telco/                 # MM-TelcoBench data (vendored)
├── venv_bench/               # Main benchmark venv (Python 3.11, ~12 GB)
│                             # Contains: vllm, torch, lm_eval, etc.
├── requirements_*.txt        # Frozen dependencies for each venv
├── Makefile                  # Unified Makefile for all benchmarks
├── .env.local                # API keys (NOT committed to git)
└── README.md                 # This file
```

## Vendored Repositories

The benchmark implementations are committed inside this repository (no
submodules, no extra clones). Each directory originates from the upstream
project listed below and includes local modifications needed for this
setup (parser/extraction fixes, adapted baselines, extra scripts).

| Directory | Upstream | Local modifications |
|---|---|---|
| `HELMET/` | https://github.com/princeton-nlp/HELMET | Robust MCQ answer extraction, multi-turn eval patches, `compare_helmet.py`, RULER data generator, bug repro scripts |
| `gorilla/` | https://github.com/ShishirPatil/gorilla | BFCL eval runner/evaluator changes, `bfcl_debug.py`, `bfcl_eval_custom_evaluator.py` |
| `gpqa/` | https://github.com/idavidrein/gpqa | Adapted baselines (`run_baseline.py`, `closed_book.py`, `open_book.py`, `utils.py`) |
| `MMLU-Pro/` | https://github.com/TIGER-AI-Lab/MMLU-Pro | `evaluate_from_apiX*.py` scripts |
| `mm_telco/` | https://github.com/gagan-iitb/MM-TelcoBench | Dataset updates (CSVs) |

Heavy per-machine artifacts (datasets, venvs, results, caches, logs,
`.env.local` secrets) are excluded via `.gitignore` and must be recreated
locally by `scripts/setup_project.sh`.

## Python Versions

| Venv | Python Version | Purpose |
|---|---|---|
| `venv_bench/` | 3.11.8 | Main benchmark (vllm, torch, lm_eval) |
| `gpqa/venv/` | 3.9.18 | GPQA benchmark (requires 3.9) |
| `HELMET/env/` | 3.11.8 | HELMET benchmark |
| `gorilla/*/env/` | 3.11.8 | BFCL V4 benchmark |

**Note:** GPQA requires Python 3.9. The other venvs use Python 3.11.

## vLLM Server

All benchmarks connect to a vLLM server. Configure the server URL in `Makefile`:

```makefile
# Default URL (override via env var or .env.local)
API_URL ?= http://ds-poc-debian-core-04.prd.adl.internal:4100/v1
```

## Troubleshooting

### Venv Setup Fails
- Ensure Python 3.9+ (3.11 for most, 3.9 specifically for GPQA)
- Check network connectivity for pip installs
- Try: `pip install --upgrade pip`

### HELMET Data Download Fails
- The download script fetches ~34 GB from multiple sources
- Ensure you have at least 40 GB free disk space
- Check internet connectivity

### vLLM Connection Errors
- Verify vLLM server is running: `curl http://<server>:4100/v1/models`
- Check API key in `.env.local`
- Verify server URL in `Makefile`

### MMLU-Pro Stuck on "Business" Category
- This is a known issue with the streaming API
- Try running with `--num_workers 1` to reduce concurrent requests
- Check vLLM server logs for errors

## Known Issues

1. **ICL datasets in HELMET**: Require HuggingFace datasets ≥ 2.14 (fixed in this repo)
2. **RAG tasks producing short outputs**: Fixed with prompt_template changes
3. **GPQA Python version**: Requires Python 3.9, not 3.10 or 3.11
4. **HELMET data size**: 34 GB, download may take time on slow connections

## License

See individual sub-repositories for their respective licenses:
- [gpqa](https://github.com/idavidrein/gpqa)
- [HELMET](https://github.com/princeton-nlp/HELMET)
- [gorilla](https://github.com/ShishirPatil/gorilla)
- [MMLU-Pro](https://github.com/TIGER-Lab/MMLU-Pro)
- [MM-TelcoBench](https://github.com/gagan-iitb/MM-TelcoBench)

## Contributing

This is a private benchmarking project. For questions or issues, contact the project maintainers.