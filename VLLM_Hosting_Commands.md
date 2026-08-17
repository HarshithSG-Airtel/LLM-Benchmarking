vllm serve deepreinforce-ai/Ornith-1.0-35B \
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

