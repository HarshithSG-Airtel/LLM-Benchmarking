#!/usr/bin/env bash
# Legacy wrapper — kept for backwards compatibility.
# BFCL env vars (OPENAI_API_KEY, OPENAI_BASE_URL) are now set directly
# from the Makefile via $(BFCL_ENV). If invoked standalone, fallback to
# .env.local and localhost.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"

# Standalone fallback only (Makefile passes these directly)
if [ -z "$OPENAI_API_KEY" ] && [ -f "$ROOT_DIR/.env.local" ]; then
    set -a
    source "$ROOT_DIR/.env.local"
    set +a
    export OPENAI_API_KEY="${OPENAI_API_KEY:-$VLLM_API_KEY}"
fi

export OPENAI_BASE_URL="${OPENAI_BASE_URL:-http://localhost:8000/v1}"
export BFCL_PROJECT_ROOT="${BFCL_PROJECT_ROOT:-$ROOT_DIR/eval_results/BFCL_V4}"

exec "$@"
