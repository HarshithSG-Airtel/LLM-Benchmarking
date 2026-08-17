# Chapter 16: vLLM — The Engine

---

## The Engine That Disrupted Inference

Before vLLM, inference servers were slow. HuggingFace's `text-generation-inference` (TGI) was the standard. It did batching, it did prefill/decode separation, it did quantization. But it had a fundamental limitation: static KV-cache allocation. You allocated memory for the maximum context length, and that memory sat idle for shorter requests.

vLLM changed everything in 2023 with three innovations:
1. **PagedAttention** — virtual memory for KV-cache (Chapter 13)
2. **Continuous batching** — requests join and leave the batch dynamically
3. **Disaggregated serving** — separate prefill and decode engines

Together, these made vLLM 2-4× faster than TGI for production serving. Within a year, vLLM became the default inference engine for open-source models.

---

## Architecture

vLLM's architecture has four layers:

### Engine
The orchestration layer. Manages the lifecycle of requests: receive → schedule → execute → return. The engine is a Python process that coordinates workers.

### Scheduler
Decides which requests to process next. Implements continuous batching: requests that finish generation are replaced with new requests, no waiting for the full batch to complete. The scheduler also handles prefill/decode separation.

### Worker
One per GPU. Executes model forward passes. Holds the model weights and KV-cache in GPU memory. Communicates with the engine via RPC.

### Model Runner
The lowest level. Runs the actual PyTorch model forward pass. Handles chunked prefill, prefix caching, and KV-cache placement.

The flow for our HELMET generation:
```
Client → Engine (Python) → Scheduler → Worker (GPU) → Model Runner → Forward Pass → Token → Engine → Client
```

---

## Continuous Batching

Traditional batching: N requests start together, N requests finish together. If request A finishes in 10 tokens and request B finishes in 1000 tokens, request A sits in the batch waiting for request B. GPU sits idle.

Continuous batching: request A finishes, immediately replaced by request C. The batch is always full. Request C joins mid-stream. Request D joins when request E finishes. The GPU never waits.

Our vLLM config uses `--max-num-seqs 128`, which means up to 128 concurrent sequences in the batch. At low load (our HELMET runs, 8 samples), the batch is small and sequential. At full load, the scheduler continuously replaces finished sequences with new ones.

The TTFT results (SESSION_CONTEXT.md) show how continuous batching affects latency:
| Req/s | TTFT (ms) | Throughput (tok/s) |
|-------|-----------|----------------------|
| 1 | 114.5 | 6838.7 |
| 32 | 9818.2 | 1869.4 |

At 1 req/s, TTFT is 114ms (basically prefill time). At 32 req/s, TTFT jumps to 9.8s because the scheduler queues 31 other requests before processing this one. Throughput drops 3.7× because the GPU is processing multiple requests' prefills sequentially.

---

## Chunked Prefill

Long contexts are expensive. For a 256K-token context, the prefill pass processes 256K² attention pairs. That's 65.5 billion operations. If you try to prefill all 256K tokens at once, you use massive GPU memory (the intermediate activations for 256K tokens are enormous).

Chunked prefill breaks the context into chunks. Prefill 4096 tokens at a time. Write the KV-cache blocks. Process the next 4096. This keeps memory usage bounded and allows the scheduler to interleave prefill and decode work.

Our config uses `--enable-chunked-prefill`. For HELMET recall samples (short context, ~2K tokens), chunking isn't triggered. For long QA and summarization tasks (32K-128K context), chunking is critical.

---

## Prefix Caching

When two requests share a prefix — like two HELMET samples that begin with the same system prompt — the KV-cache for the prefix is computed once and reused. The prefix is identified by its hash. Identical hashes reuse the same KV-cache blocks.

Our config uses `--enable-prefix-caching`. This matters most for chat-based benchmarks where the system prompt is shared across all samples. Our HELMET samples have minimal shared prefix (just the recall prompt template), so the benefit is modest. But for benchmarks like MMLU-Pro where every question uses the same instruction prefix, prefix caching can save significant compute.

---

## Our Specific Configuration

```bash
vllm serve deepreinforce-ai/Ornith-1.0-35B \
    --served-model-name Ornith-1.0-35B \
    --tensor-parallel-size 1 \
    --host 0.0.0.0 --port 8000 \
    --max-model-len 262144 \         # 256K tokens
    --gpu-memory-utilization 0.95 \  # Leave 5% for activations
    --kv-cache-dtype fp8 \           # FP8 KV-cache ( halves memory)
    --enable-chunked-prefill \       # Chunked long-context prefill
    --max-num-seqs 128 \             # Max 128 concurrent sequences
    --enable-prefix-caching \        # Cache shared prefixes
    --enable-auto-tool-choice \      # Auto function calling detection
    --tool-call-parser qwen3_xml \   # Parse tool calls from XML format
    --reasoning-parser qwen3 \       # Parse <thinking> tags
    --trust-remote-code \            # Allow custom model code
    --download-dir /mnt/tmp/ornith/  # Local model cache
```

Key parameters explained:
- `--max-model-len 262144`: Enables 256K context. Required for HELMET's long-context tasks. Without this, the model caps at 4K.
- `--gpu-memory-utilization 0.95`: Uses 95% of VRAM for model + cache. Leaves 5% for activations (attention computation overhead). If set to 1.0, the server crashes on OOM during prefill.
- `--kv-cache-dtype fp8`: Reduces KV-cache from BF16 to FP8, halving cache memory. Critical for 256K context on single GPU.
- `--tensor-parallel-size 1`: Single GPU. For multi-GPU serving, would be `--tensor-parallel-size N`.

---

## Why vLLM Won

Three reasons vLLM became the default:

1. **PagedAttention** was a step-function improvement. It solved a real memory problem with an elegant OS-inspired solution. No other inference server had it at the time.

2. **Open-source and accessible.** vLLM was created at UC Berkeley, released under Apache 2.0. It was free, well-documented, and easy to use. TGI (HuggingFace) is also open-source, but vLLM was faster.

3. **Ecosystem integration.** HuggingFace integrated vLLM into their inference API. Together AI deployed vLLM at scale. OpenAI-compatible API made it drop-in compatible with existing OpenAI clients.

---

**👤 The Human Story — vLLM's Berkeley Origins**

vLLM was created by Woosuk Kwon, Zhuohan Li, and Hao Zhang at UC Berkeley's RISELab (Resilient Internet Systems Lab). The project started in 2022 as an academic experiment: "What if we treat GPU memory like OS virtual memory for LLM inference?"

The paper, "Efficient Memory Management for Large Language Model Serving with PagedAttention," was published at MLSys 2023. Within weeks, the GitHub repository got 1000 stars. Within a month, companies started deploying it. Within a year, it was the default inference engine for open-source models at dozens of companies.

The Berkeley connection is significant. Academic projects are usually slow to reach production. vLLM reached production in months, not years. Why? Because the problem it solved was real, the solution was obvious (virtual memory is a 50-year-old idea), and the execution was clean. The paper was 13 pages. The code was ~5K lines. The innovation was the insight, not the complexity.

---

**📡 Industry Pulse — vLLM vs SGLang: The 2026 Inference War**

As of 2026, the LLM inference landscape has two major players:

| Feature | vLLM | SGLang |
|---------|------|--------|
| Origin | UC Berkeley | UC Berkeley (different group) |
| Key Innovation | PagedAttention | Radix Cache + structured generation |
| Throughput | High | Up to 3× higher for structured gen |
| Radix/Prefix Caching | Basic | Advanced tree-based |
| Structured Gen | Emerging | Native support |
| Community | Larger | Growing fast |

SGLang's key advantage: Radix Cache. It caches prefixes in a tree structure, enabling more efficient prefix reuse than vLLM's hash-based approach. For chat-based workloads where thousands of requests share the same system prompt and conversation history, Radix Cache provides better memory efficiency.

SGLang's structured generation (constrained decoding) is also superior. It guarantees JSON-structured output natively, which matters for function calling and agentic workloads. Our BFCL evaluation would benefit from SGLang's structured generation.

But vLLM remains the default. The ecosystem lock-in (HuggingFace, Together AI, Replicate) is too strong. SGLang is the rising challenger, but vLLM is the incumbent.

---

**📊 Real-World Numbers — Our TTFT Results**

From SESSION_CONTEXT.md, our `Ornith-1.0-35B` TTFT/throughput profile (512 input / 512 output tokens):

| Rate (req/s) | TTFT (ms) | Throughput (tok/s) | TPOT (ms) | E2E (ms) |
|-------------|-----------|-------------------|-----------|----------|
| 1 | 114.5 | 6838.7 | 14.3 | 7487 |
| 2 | 282.8 | 4331.2 | 22.5 | 11821 |
| 4 | 4147.3 | 2720.2 | 28.6 | 18822 |
| 8 | 6885.3 | 2127.4 | 33.4 | 24067 |
| 16 | 9015.1 | 1911.7 | 34.6 | 26782 |
| 32 | 9818.2 | 1869.4 | 34.2 | 27389 |

**Key observations:**
- TTFT scales approximately linearly with request rate (114ms → 9.8s)
- Throughput drops ~3.7× under full load (6839 → 1869 tok/s)
- 0 failures across all 600 requests — the server never crashed
- TPOT stabilizes around 34ms at higher concurrency

These numbers confirm vLLM's continuous batching works: throughput under load drops but doesn't collapse. The server gracefully handles 32 concurrent requests without dropping any.

---

## What Comes Next

Chapter 17 covers the inference infrastructure trio: HuggingFace Transformers, vLLM, and TGI. Chapter 18 dives into tokenization. Chapter 19 covers chat templates and API compatibility.

---

## References

- vLLM GitHub — github.com/vllm-project/vllm
- PagedAttention paper — Kwon et al. (2023)
- `VLLM_Hosting_Commands.md` — our server configuration
- SGLang — sg.lan
- SESSION_CONTEXT.md — TTFT benchmark results
- `model_utils.py` — TgiVllmModel implementation (lines 461-593)
- Chapter 13 — KV-cache and PagedAttention
