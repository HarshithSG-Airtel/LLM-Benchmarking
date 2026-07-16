#!/bin/bash
# ============================================================
# LLM-Benchmarking Migration Script
# Pack code + data into tarballs and upload to GCS for transfer
# to new server.
#
# Usage:
#   bash scripts/migrate_to_gcs.sh                    # code only
#   bash scripts/migrate_to_gcs.sh --include-data      # code + HELMET datasets
#
# GCS bucket: gs://wynk-ml-workspace/_temp/harshith/LLM-Benchmarking
#
# NOTE: Runs on a disk with limited space. Uses streaming to avoid
#       writing large tarballs to local disk before upload.
# ============================================================
set -e

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUCKET="gs://wynk-ml-workspace/_temp/harshith/LLM-Benchmarking"
INCLUDE_DATA=false

# Parse arguments
for arg in "$@"; do
    case $arg in
        --include-data)
            INCLUDE_DATA=true
            shift
            ;;
        *)
            echo "Unknown argument: $arg"
            echo "Usage: bash scripts/migrate_to_gcs.sh [--include-data]"
            exit 1
            ;;
    esac
done

echo "============================================================"
echo "LLM-Benchmarking Migration to GCS"
echo "============================================================"
echo ""
echo "Root:         $ROOT"
echo "Bucket:       $BUCKET"
echo "Include data: $INCLUDE_DATA"
echo ""

# Check required tools
for cmd in tar gsutil; do
    if ! command -v $cmd &> /dev/null; then
        echo "ERROR: $cmd is not installed. Please install it and try again."
        exit 1
    fi
done

# ============================================================
# Step 1: Freeze all venvs
# ============================================================
echo "============================================================"
echo "Step 1: Freezing all venv dependencies..."
echo "============================================================"

"$ROOT/venv_bench/bin/python" -m pip freeze > "$ROOT/requirements_venv_bench.txt"
echo "  venv_bench: $(wc -l < "$ROOT/requirements_venv_bench.txt") packages"

"$ROOT/gpqa/venv/bin/python" -m pip freeze > "$ROOT/requirements_gpqa.txt"
echo "  gpqa: $(wc -l < "$ROOT/requirements_gpqa.txt") packages"

"$ROOT/HELMET/env/bin/python" -m pip freeze > "$ROOT/requirements_helmet.txt"
echo "  helmet: $(wc -l < "$ROOT/requirements_helmet.txt") packages"

"$ROOT/gorilla/berkeley-function-call-leaderboard/env/bin/python" -m pip freeze > "$ROOT/requirements_bfcl.txt"
echo "  bfcl: $(wc -l < "$ROOT/requirements_bfcl.txt") packages"

echo ""

# ============================================================
# Step 2: Stream code tarball directly to GCS (no local file)
# ============================================================
echo "============================================================"
echo "Step 2: Streaming code tarball to GCS..."
echo "============================================================"

tar -czf - \
    --exclude='venv_bench/' \
    --exclude='gpqa/venv/' \
    --exclude='HELMET/env/' \
    --exclude='gorilla/berkeley-function-call-leaderboard/env/' \
    --exclude='__pycache__/' \
    --exclude='*.pyc' \
    --exclude='eval_results/' \
    --exclude='*.pkl' \
    --exclude='*.tar.gz' \
    --exclude='.git/' \
    --exclude='.env.local' \
    --exclude='scripts/migrate_to_gcs.sh' \
    --exclude='scripts/setup_venvs.sh' \
    -C "$ROOT" \
    . | gsutil cp - "$BUCKET/LLM-Benchmarking_code.tar.gz"

echo "  Code tarball uploaded successfully!"
echo ""

# ============================================================
# Step 3: Optional - Stream HELMET data directly to GCS
# ============================================================
if [ "$INCLUDE_DATA" = true ]; then
    echo "============================================================"
    echo "Step 3: Streaming HELMET data tarball to GCS..."
    echo "============================================================"

    tar -czf - \
        --exclude='**/*.git' \
        --exclude='*.tar.gz' \
        -C "$ROOT" \
        HELMET/data/ | gsutil cp - "$BUCKET/LLM-Benchmarking_helmet_data.tar.gz"

    echo "  HELMET data tarball uploaded successfully!"
    echo ""
else
    echo "============================================================"
    echo "Step 3: Skipping HELMET data (use --include-data to include)"
    echo "============================================================"
    echo ""
fi

# ============================================================
# Step 4: Verify upload
# ============================================================
echo "============================================================"
echo "Step 4: Verifying upload..."
echo "============================================================"

echo "  Checking code tarball..."
gsutil ls -lh "$BUCKET/LLM-Benchmarking_code.tar.gz"

if [ "$INCLUDE_DATA" = true ]; then
    echo "  Checking HELMET data tarball..."
    gsutil ls -lh "$BUCKET/LLM-Benchmarking_helmet_data.tar.gz"
fi
echo ""

# ============================================================
# Summary
# ============================================================
echo "============================================================"
echo "Upload complete!"
echo ""
echo "To download on the new server:"
echo "  gcloud storage cp $BUCKET/LLM-Benchmarking_code.tar.gz ."
echo "  tar -xzf LLM-Benchmarking_code.tar.gz"
if [ "$INCLUDE_DATA" = true ]; then
    echo "  gcloud storage cp $BUCKET/LLM-Benchmarking_helmet_data.tar.gz ."
    echo "  tar -xzf LLM-Benchmarking_helmet_data.tar.gz"
fi
echo "  Then run: bash scripts/setup_venvs.sh"
echo "============================================================"