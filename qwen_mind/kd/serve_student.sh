#!/usr/bin/env bash
# Serve a student checkpoint next to the teacher (small GPU slice) for llmbench:
#   kd/serve_student.sh /mnt/tmp/qwen_mind/students/run1/final        # trained student
#   kd/serve_student.sh Qwen/Qwen3.5-0.8B qwen3.5-0.8b-base           # untrained baseline
# then: scripts/llmbench run --model qwen-mind-student --suite core   (or qwen3.5-0.8b-base)
set -euo pipefail
MODEL="${1:?model path or HF id}"
NAME="${2:-qwen-mind-student}"
PORT="${PORT:-8002}"
exec vllm serve "$MODEL" --served-model-name "$NAME" --host 127.0.0.1 --port "$PORT" \
  --gpu-memory-utilization "${GPU_UTIL:-0.10}" --max-model-len "${MAX_LEN:-65536}" \
  --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_xml
