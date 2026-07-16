#!/bin/bash
# ============================================================
# LLM-Benchmarking Venv Setup Script
# Run this on the new server to recreate all 4 venvs
# ============================================================
set -e

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH=""

echo "============================================================"
echo "LLM-Benchmarking Venv Setup"
echo "Root: $ROOT"
echo "============================================================"
echo ""

# Check that requirements files exist
for req in requirements_venv_bench.txt requirements_gpqa.txt requirements_helmet.txt requirements_bfcl.txt; do
    if [ ! -f "$ROOT/$req" ]; then
        echo "ERROR: Missing $req - cannot proceed."
        exit 1
    fi
done

# ============================================================
# 1. venv_bench (Python 3.11) - Main benchmark venv with vllm
# ============================================================
echo "============================================================"
echo "1. Creating venv_bench (Python 3.11)..."
echo "   Location: $ROOT/venv_bench"
echo "   Expected size: ~12 GB"
echo "============================================================"

if [ -d "$ROOT/venv_bench" ]; then
    echo "   Removing existing venv_bench..."
    rm -rf "$ROOT/venv_bench"
fi

python3.11 -m venv "$ROOT/venv_bench"
source "$ROOT/venv_bench/bin/activate"
pip install -q --upgrade pip
pip install -q -r "$ROOT/requirements_venv_bench.txt"
deactivate
echo "   Done!"
echo ""

# ============================================================
# 2. gpqa venv (Python 3.10) - GPQA benchmark
# ============================================================
echo "============================================================"
echo "2. Creating gpqa venv (Python 3.10)..."
echo "   Location: $ROOT/gpqa/venv"
echo "   Expected size: ~11 GB"
echo "============================================================"

if [ -d "$ROOT/gpqa/venv" ]; then
    echo "   Removing existing gpqa/venv..."
    rm -rf "$ROOT/gpqa/venv"
fi

python3.10 -m venv "$ROOT/gpqa/venv"
source "$ROOT/gpqa/venv/bin/activate"
pip install -q --upgrade pip
pip install -q -r "$ROOT/requirements_gpqa.txt"
deactivate
echo "   Done!"
echo ""

# ============================================================
# 3. HELMET env (Python 3.11)
# ============================================================
echo "============================================================"
echo "3. Creating HELMET env (Python 3.11)..."
echo "   Location: $ROOT/HELMET/env"
echo "   Expected size: ~5.2 GB"
echo "============================================================"

if [ -d "$ROOT/HELMET/env" ]; then
    echo "   Removing existing HELMET/env..."
    rm -rf "$ROOT/HELMET/env"
fi

python3.11 -m venv "$ROOT/HELMET/env"
source "$ROOT/HELMET/env/bin/activate"
pip install -q --upgrade pip
pip install -q -r "$ROOT/requirements_helmet.txt"
deactivate
echo "   Done!"
echo ""

# ============================================================
# 4. BFCL env (Python 3.11) - BFCL V4 benchmark
# ============================================================
echo "============================================================"
echo "4. Creating BFCL env (Python 3.11)..."
echo "   Location: $ROOT/gorilla/berkeley-function-call-leaderboard/env"
echo "   Expected size: ~5.5 GB"
echo "============================================================"

BFCL_DIR="$ROOT/gorilla/berkeley-function-call-leaderboard"

if [ -d "$BFCL_DIR/env" ]; then
    echo "   Removing existing BFCL env..."
    rm -rf "$BFCL_DIR/env"
fi

python3.11 -m venv "$BFCL_DIR/env"
source "$BFCL_DIR/env/bin/activate"
pip install -q --upgrade pip
pip install -q -r "$ROOT/requirements_bfcl.txt"
# BFCL has an editable install of bfcl_eval from gorilla repo
pip install -q -e "$BFCL_DIR"
deactivate
echo "   Done!"
echo ""

# ============================================================
# Summary
# ============================================================
echo "============================================================"
echo "All venvs created successfully!"
echo ""
echo "Summary:"
echo "  venv_bench        -> $ROOT/venv_bench"
echo "  gpqa/venv         -> $ROOT/gpqa/venv"
echo "  HELMET/env        -> $ROOT/HELMET/env"
echo "  BFCL/env          -> $BFCL_DIR/env"
echo ""
echo "Next steps:"
echo "  1. Download HELMET datasets (see HELMET/README.md)"
echo "  2. Restore .env.local with your API credentials"
echo "  3. Update API_URL in .env.local if needed"
echo "============================================================"