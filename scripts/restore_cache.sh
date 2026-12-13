#!/usr/bin/env bash
# Rebuild everything llmbench keeps on /mnt/tmp (local NVMe: WIPED on every VM stop/reboot).
# Safe to re-run any time; only missing pieces are fetched. Nothing here is precious:
# source + results live in ~/LLM-Benchmarking on the persistent disk.
#
#   scripts/restore_cache.sh            # datasets + IFEval deps (~0.7 GB)
#   LLMBENCH_CACHE=/other/dir scripts/restore_cache.sh
set -euo pipefail
cd "$(dirname "$0")/.."
CACHE="${LLMBENCH_CACHE:-/mnt/tmp/llmbench-cache}"
PY="${PYTHON:-python3}"
mkdir -p "$CACHE"
echo "[restore] cache: $CACHE"

# 1. tiny pure-python deps for the IFEval scorer (not installed into the base env on purpose)
if [ ! -d "$CACHE/pylib/langdetect" ] || [ ! -d "$CACHE/pylib/immutabledict" ]; then
  "$PY" -m pip install -q --target "$CACHE/pylib" langdetect==1.0.9 immutabledict
fi

# 2. datasets (LiveCodeBench v5+v6, MMLU-Pro, AIME 2025/2026, IFEval, GPQA from the vendored zip)
LLMBENCH_CACHE="$CACHE" "$PY" -m llmbench fetch

# 3. nltk punkt for IFEval (normally already in ~/nltk_data on the persistent disk)
"$PY" - <<'PY'
import nltk
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt", quiet=True); nltk.download("punkt_tab", quiet=True)
PY

LLMBENCH_CACHE="$CACHE" "$PY" -m llmbench doctor || true
echo "[restore] done ($(du -sh "$CACHE" | cut -f1))"
