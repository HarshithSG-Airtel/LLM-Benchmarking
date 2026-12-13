whatvllm serve deepreinforce-ai/Ornith-1.0-35B \
     --served-model-name Ornith-1.0-35B \
     --tensor-parallel-size 1 \
     --host 0.0.0.0 --port 8000 \
     --max-model-len 262144 \
     --gpu-memory-utilization 0.95 \
     --kv-cache-dtype fp8 \
     --enable-chunked-prefill \
     --max-num-seqs 128 \
     --enable-prefix-caching \
     --enable-auto-tool-choice --tool-call-parser qwen3_xml \
     --reasoning-parser qwen3 \
     --trust-remote-code \
     --download-dir /mnt/tmp/ornith/


vllm serve Qwen/Qwen3.6-35B-A3B --served-model-name Qwen3.6-35B-A3B --tensor-parallel-size 1 --host 0.0.0.0 --port 8000 --max-model-len 262144 --gpu-memory-utilization 0.95 --kv-cache-dtype fp8 --enable-chunked-prefill --max-num-seqs 128 --enable-prefix-caching --enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3 --trust-remote-code --download-dir /mnt/tmp/Qwen3.6-35B-A3B/


vllm serve Qwen/Qwen3.6-27B --served-model-name Qwen3.6-27B --tensor-parallel-size 1 --host 0.0.0.0 --port 8000 --max-model-len 262144 --gpu-memory-utilization 0.95 --kv-cache-dtype fp8 --enable-chunked-prefill --max-num-seqs 128 --enable-prefix-caching --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 --trust-remote-code --download-dir /mnt/tmp/qwen36/

vllm serve tiiuae/Falcon-H1R-7B --served-model-name Falcon-H1R-7B --tensor-parallel-size 1 --host 0.0.0.0 --port 8000 --max-model-len 262144 --gpu-memory-utilization 0.95 --kv-cache-dtype fp8 --enable-chunked-prefill --max-num-seqs 128 --enable-prefix-caching --enable-auto-tool-choice --tool-call-parser hermes --trust-remote-code --download-dir /mnt/tmp/falcon/

# NOTE: --enable-auto-tool-choice --tool-call-parser is REQUIRED for BFCL_V4
# (every BFCL request sends tools + tool_choice=auto; without these flags vLLM
# 400s them all while plain chat still works).
vllm serve Qwen/Qwen3-Next-80B-A3B-Thinking-FP8 --served-model-name Qwen3-Next-80B-A3B-Thinking-FP8 --tensor-parallel-size 1 --host 0.0.0.0 --port 8000 --max-model-len 262144 --gpu-memory-utilization 0.95 --kv-cache-dtype fp8 --enable-chunked-prefill --max-num-seqs 128 --enable-prefix-caching --enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser deepseek_r1 --speculative-config '{"method":"qwen3_next_mtp","num_speculative_tokens":2}' --trust-remote-code --download-dir /mnt/tmp/Qwen3-Next-80B-A3B-Thinking-FP8/
/
vllm serve nvidia/Qwen3.8-27B-NVFP4   --host 0.0.0.0   --port 8000   --tensor-parallel-size 1   --max-model-len 262144   --gpu-memory-utilization 0.92   --kv-cache-dtype fp8   --max-num-batched-tokens 8192   --language-model-only --enable-auto-tool-choice   --tool-call-parser qwen3_xml   --reasoning-parser qwen3

vllm serve nvidia/Qwen3.8-27B-NVFP4   --host 0.0xopn.0.0   --port 8000   --tensor-parallel-size 1   --max-model-len 262144   --gpu-memory-utilization 0.84   --kv-cache-dtype fp8   --max-num-batched-tokens 8192   --language-model-only --enable-auto-tool-choice   --tool-call-parser qwen3_xml   --reasoning-parser qwen3