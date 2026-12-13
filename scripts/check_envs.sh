#!/usr/bin/env bash
# ============================================================================
# Preflight check for the LLM benchmark suite.
#
# Validates before a long run:
#   1. vLLM endpoint reachable + exactly one model served
#   2. Each python env starts and has the modules its entry points need
#   3. Required benchmark paths exist
#   4. Free disk space for eval_results/
#
# Usage:  VLLM_URL=... VLLM_API_KEY=... bash scripts/check_envs.sh
# Exit:   0 if no hard failures (warnings allowed), 1 otherwise.
# ============================================================================
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

FAILURES=0
WARNINGS=0
ok()   { printf '  [ OK ] %s\n' "$1"; }
warn() { printf '  [WARN] %s\n' "$1"; WARNINGS=$((WARNINGS+1)); }
fail() { printf '  [FAIL] %s\n' "$1"; FAILURES=$((FAILURES+1)); }

check_python() { # <label> <python> [module ...]
    local label="$1" py="$2"; shift 2
    if [[ ! -x "$py" ]]; then
        fail "$label: interpreter missing: $py"
        return
    fi
    if ! "$py" -c 'import sys; sys.exit(0)' >/dev/null 2>&1; then
        fail "$label: $py fails to start (broken venv? run scripts/setup_venvs.sh)"
        return
    fi
    local missing=()
    local mod
    for mod in "$@"; do
        "$py" -c "import $mod" >/dev/null 2>&1 || missing+=("$mod")
    done
    if ((${#missing[@]})); then
        fail "$label: missing modules: ${missing[*]}"
    else
        ok "$label: interpreter OK${*:+, modules OK ($*)}"
    fi
}

echo "=== Benchmark Suite Preflight Check ==="
echo "Root: $ROOT"

# --- 1. vLLM endpoint + model detection (expects exactly one model) --------
echo ""
echo "-- vLLM endpoint --"
URL="${VLLM_URL:-http://ds-mcrn-rocinante.prd.adl.internal:8000/v1}"
API_KEY="${VLLM_API_KEY:-$(grep '^VLLM_API_KEY=' "$ROOT/.env.local" 2>/dev/null | cut -d= -f2)}"
MODELS_JSON="$(curl -s -m 5 -H "Authorization: Bearer $API_KEY" "$URL/models" 2>/dev/null || true)"
IDS="$(printf '%s' "$MODELS_JSON" | python3 -c '
import sys, json
data = sys.stdin.read().strip()
ids = [m.get("id") for m in (json.loads(data).get("data") or [])] if data else []
print("\n".join(ids))
' 2>/dev/null || true)"
if [[ -z "$IDS" ]]; then
    fail "vLLM: cannot detect model at $URL/models (server down or bad API key?)"
else
    COUNT="$(printf '%s' "$IDS" | grep -c .)"
    if ((COUNT == 1)); then
        ok "vLLM: exactly one model served: $IDS"
    else
        fail "vLLM: $COUNT models served ($(printf '%s' "$IDS" | paste -sd, -)); auto-detection requires exactly one"
    fi
fi

# --- 1b. Tool-calling capability (BFCL_V4 sends tools + tool_choice=auto) ----
# A server started without --enable-auto-tool-choice --tool-call-parser answers
# plain chat fine but 400s every tool-calling request, so /models alone is not
# enough. Probe with one tiny tool-calling request.
if [[ -n "$IDS" ]]; then
    PROBE_MODEL="$(printf '%s' "$IDS" | head -n1)"
    TOOL_RESP="$(curl -s -m 20 -X POST "$URL/chat/completions" \
        -H "Authorization: Bearer $API_KEY" -H "Content-Type: application/json" \
        -d '{"model":"'"$PROBE_MODEL"'","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"get_weather","description":"Get the weather in a city","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}],"tool_choice":"auto","max_tokens":1}' 2>/dev/null || true)"
    if printf '%s' "$TOOL_RESP" | grep -q 'requires --enable-auto-tool-choice'; then
        fail "vLLM: tool calling disabled (\"auto\" tool choice rejected) — restart with --enable-auto-tool-choice --tool-call-parser <parser>, otherwise BFCL_V4 will 100% fail"
    elif printf '%s' "$TOOL_RESP" | grep -q '"error"'; then
        warn "vLLM: tool-calling probe returned an error: $(printf '%s' "$TOOL_RESP" | head -c 200)"
    elif [[ -n "$TOOL_RESP" ]]; then
        ok "vLLM: tool calling enabled"
    else
        warn "vLLM: tool-calling probe got no response"
    fi
fi

# --- 2. Python envs ----------------------------------------------------------
echo ""
echo "-- Python envs --"
check_python "venv_bench  (TTFT, RULER, MM-TelcoBench)" venv_bench/bin/python lm_eval aiohttp requests
SYS_PY="$(command -v python || echo /nonexistent)"
check_python "system py   (MMLU-Pro)" "$SYS_PY" datasets openai
check_python "HELMET env  (HELMET)" HELMET/env/bin/python transformers openai
check_python "gpqa venv   (GPQA)" gpqa/venv/bin/python openai pandas numpy
check_python "BFCL env    (BFCL_V4)" gorilla/berkeley-function-call-leaderboard/env/bin/python
BFCL_BIN="gorilla/berkeley-function-call-leaderboard/env/bin/bfcl"
if [[ -x "$BFCL_BIN" ]]; then
    ok "BFCL: bfcl CLI present"
else
    fail "BFCL: bfcl CLI missing: $BFCL_BIN"
fi

# --- 3. Required paths --------------------------------------------------------
echo ""
echo "-- Required paths --"
REQUIRED=(
    benchmarks/run_benchmark.py
    benchmarks/bench_perf.py
    benchmarks/bench_mm_telco.py
    gpqa/baselines/run_baseline.py
    gpqa/dataset/gpqa_main.csv
    HELMET/benchmarks/run_helmet.py
    MMLU-Pro/evaluate_from_apiX_sampled.py
    scripts/run_all_benchmarks.py
)
MISSING=()
for p in "${REQUIRED[@]}"; do
    [[ -f "$p" ]] || MISSING+=("$p")
done
if ((${#MISSING[@]})); then
    for p in "${MISSING[@]}"; do
        fail "missing: $p"
    done
else
    ok "all ${#REQUIRED[@]} required paths present"
fi

# --- 4. Disk space -------------------------------------------------------------
echo ""
echo "-- Disk space --"
AVAIL_KB="$(df -Pk "$ROOT" 2>/dev/null | awk 'NR==2{print $4}')"
if [[ -n "${AVAIL_KB:-}" ]]; then
    GB=$((AVAIL_KB/1024/1024))
    if ((AVAIL_KB < 2 * 1024 * 1024)); then
        fail "disk: only ${GB}GB free — a full run needs much more"
    elif ((AVAIL_KB < 20 * 1024 * 1024)); then
        warn "disk: ${GB}GB free (under 20GB recommended)"
    else
        ok "disk: ${GB}GB free"
    fi
else
    warn "disk: could not determine free space"
fi

# --- Summary --------------------------------------------------------------------
echo ""
if ((FAILURES)); then
    echo "Preflight FAILED: $FAILURES failure(s), $WARNINGS warning(s)"
    exit 1
fi
echo "Preflight OK: $WARNINGS warning(s)"
exit 0
