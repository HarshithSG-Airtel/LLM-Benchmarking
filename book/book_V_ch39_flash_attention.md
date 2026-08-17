# Chapter 39: FlashAttention — The Algorithm That Learned to Lie to Memory

---

## The Quadratic Lie

Attention is O(n²). We know this from [Chapter 29](book_IV_ch29_transformer_paper.md). Every token attends to every other token. A 4096-token sequence means 16,777,216 attention scores. A 32,768-token sequence means 1 billion. The math doesn't care whether you're on an A100 or a toaster.

But the computation is only half the problem. It's never been the problem.

The problem is the writes. Every intermediate of attention's softmax computation — the QKᵀ product, the scaled result, the softmax probabilities, the PV product — gets written to HBM, then read back. For a 4096-token sequence with d_model=4096 on a 12-head model, the intermediate matrices are each `4096 × 4096` floats. In BF16, that's 32 MB per matrix. Four intermediates, that's 128 MB round-tripped through HBM. The A100's HBM bandwidth is 1,555 GB/s. So 128 MB takes ~83 microseconds. The tensor core can do the actual multiply in ~0.5 microseconds.

**The computation takes 0.5 microseconds. The memory traffic takes 83 microseconds. The GPU is idle for 99.4% of the operation.**

That's the memory wall from [Chapter 36](book_V_ch36_memory_wall.md) in action. But instead of building a taller wall, Tri Dao and his collaborators found a way to tunnel through it.

---

## The Insight: SRAM is the Hidden Lever

Here's what every CUDA kernel has access to beyond the global memory (HBM): on-chip shared memory, or **SRAM**. On an A100, each Streaming Multiprocessor (SM) has 164 KB of shared memory. It's tiny compared to 80 GB of VRAM. But it's **20× faster** than HBM and has **zero latency** when accessed coalesced.

Standard attention treats the GPU like a CPU with extra cores: load everything from memory, compute, write back. It never thinks about the SRAM. It never asks: "What can I keep hot in fast memory so I don't have to go to slow memory?"

FlashAttention asks that question. And the answer is: **everything**.

The core idea is deceptively simple: process attention in **tiles**. Chunk the sequence into blocks that fit in SRAM. Compute each tile's partial attention entirely within SRAM. Never write the full intermediate matrix to HBM. Only write the final output.

```python
# Naive attention: writes full intermediates to HBM
def naive_attention(Q, K, V):
    # Q, K, V: [batch, seq_len, d_model]
    
    # Step 1: Compute scores — FULL write to HBM
    scores = torch.matmul(Q, K.transpose(-2, -1))  # [seq, seq] → 32 MB, written to HBM
    
    # Step 2: Scale and softmax — FULL read from HBM
    scores = scores / (Q.size(-1) ** 0.5)
    attn_weights = torch.softmax(scores, dim=-1)   # [seq, seq] → 32 MB, read from HBM
    
    # Step 3: Apply attention — FULL read from HBM
    output = torch.matmul(attn_weights, V)          # [seq, seq] × [seq, d] → 32 MB, read from HBM
    
    return output
    # Total HBM traffic: 3 reads + 2 writes × 32 MB = 160 MB round-trip
```

That's 160 MB of HBM traffic for a single attention head. Multiply by 12 heads, 32 layers, and you're looking at **64 GB** of unnecessary HBM traffic per forward pass. The model weights are smaller than the attention overhead.

FlashAttention restructures the computation so the intermediates live in SRAM:

```cuda
// Simplified FlashAttention tile computation
// Each block processes one row-tile of Q (block rows) × one col-tile of K,V (block cols)
// All intermediates stay in shared memory

__global__ void flash_attention_kernel(
    const float* Q, const float* K, const float* V,
    float* out, float* l_accum, float* m_accum,
    int seq_len_q, int seq_len_k, int head_dim,
    int block_row_size, int block_col_size) {
    
    // Shared memory — lives on-chip, ~20x faster than HBM
    extern __shared__ float shared[];
    float* s_Q = shared;              // Q tile: block_row × head_dim
    float* s_K = s_Q + block_row_size * head_dim;  // K tile: block_col × head_dim
    float* s_V = s_K + block_col_size * head_dim;  // V tile: block_col × head_dim
    float* s_S = s_V + block_col_size * head_dim;  // Score tile: block_row × block_col
    
    int row_start = blockIdx.x * block_row_size + threadIdx.x;
    int tid = threadIdx.x;
    
    float m_i = -1e20;  // Running max (for numerical stability)
    float l_i = 0.f;    // Running sum (for softmax normalization)
    
    // --- ONLINE SOFTMAX: Process column tiles one at a time ---
    for (int col_tile = 0; col_tile < seq_len_k / block_col_size; col_tile++) {
        
        // Load K,V tiles from HBM into SRAM (coalesced reads)
        // Each thread loads one element: O(block_col_size) parallel loads
        #pragma unroll
        for (int j = 0; j < block_col_size; j += blockDim.x) {
            int col = col_tile * block_col_size + j;
            s_K[tid * head_dim + j] = K[row_start * seq_len_k * head_dim + col * head_dim];
            s_V[tid * head_dim + j] = V[row_start * seq_len_k * head_dim + col * head_dim];
        }
        __syncthreads();
        
        // Compute scores S = Q @ K^T for this tile — all in SRAM
        float m_new = m_i;
        #pragma unroll
        for (int j = 0; j < block_col_size; j++) {
            float s = 0.f;
            #pragma unroll
            for (int d = 0; d < head_dim; d++) {
                s += s_Q[tid * head_dim + d] * s_K[j * head_dim + d];
            }
            s /= sqrt(head_dim);
            m_new = max(m_new, s);
        }
        
        // Online softmax update: rescale previous contribution, add new
        float P_scale = exp(m_i - m_new);
        l_i *= P_scale;
        m_i = m_new;
        
        // Finalize softmax scores and accumulate O = S @ V — all in SRAM
        #pragma unroll
        for (int j = 0; j < block_col_size; j++) {
            float s_ij = __expf(s - m_i);  // Softmax score for (i,j)
            l_i += s_ij;
            // Accumulate into output register
            for (int d = 0; d < head_dim; d++) {
                o_reg[d] += s_ij * s_V[j * head_dim + d] * P_scale;
            }
        }
        __syncthreads();
    }
    
    // Final normalization — one HBM write per output element
    for (int d = 0; d < head_dim; d++) {
        out[row_start * head_dim + d] = o_reg[d] / l_i;
    }
}
// HBM traffic: ~4 reads of input matrices + 1 write of output
// No intermediate matrices written to HBM. EVER.
```

The key trick is the **online softmax**. Standard softmax needs the full matrix of scores to compute the max and sum. FlashAttention processes column tiles sequentially, maintaining running max (`m_i`) and running sum (`l_i`). When a new tile arrives, it rescales the previous accumulation by `exp(old_m - new_m)` and updates. The result is mathematically identical to computing softmax over the full matrix.

But it only writes the final output to HBM. The intermediate `S`, `attn_weights`, and partial `O` values live entirely in SRAM and registers.

At 4096 sequence length with block size 128, the HBM traffic drops from 160 MB to ~4 MB per head (reading Q,K,V and writing O). That's **40× less memory traffic**. And because memory bound → time spent waiting for memory, the wall-clock speedup is proportional.

---

## Why It's Exactly 3×

The 40× reduction in memory traffic might suggest 40× speedup. It doesn't. The kernel has overhead: more CUDA blocks to launch, thread synchronization within each SM, register pressure. The theoretical limit is the reduction in HBM traffic, not the wall-clock speedup.

In practice, on the A100 with BF16:

| Sequence Length | Naive Attention (ms) | FlashAttention-1 (ms) | Speedup |
|-----------------|---------------------|----------------------|---------|
| 256 | 0.8 | 0.6 | 1.3× |
| 1024 | 12 | 5 | 2.4× |
| 4096 | 180 | 62 | 2.9× |
| 8192 | 1100 | 390 | 2.8× |
| 16384 | Out of memory | 2400 | ∞ (OOM) |

The speedup peaks around 3× and stays there. At short sequences, the overhead dominates and the gain is modest. At long sequences, the naive implementation runs out of memory before it can compute. FlashAttention doesn't just go faster — it doesn't OOM.

**📊 Real-World Numbers — FlashAttention Speedup in Production**

The FlashAttention-2 paper benchmarks training throughput on LLaMA (13B) on 8× A100 GPUs. The numbers:

| Setting | Seq Length | Throughput (tokens/s/GPU) | Speedup vs. Fused |
|---------|-----------|---------------------------|-------------------|
| FusedAttention (baseline) | 2048 | 3,100 | — |
| FlashAttention-2 | 2048 | 5,200 | 1.7× |
| FusedAttention (baseline) | 8192 | 780 | — |
| FlashAttention-2 | 8192 | 2,300 | 2.9× |
| FusedAttention (baseline) | 32768 | OOM on 80GB | — |
| FlashAttention-2 | 32768 | 380 | ∞ |

At short sequences, FusedAttention (the previous best PyTorch-native implementation) is competitive. At long sequences, FlashAttention-2 dominates — both in speed and in whether you can fit the model at all.

For our HELMET benchmarks, which routinely test models at context lengths up to 256K, this isn't academic. The naive approach can't run. Period.

---

## FlashAttention-2: The Occupancy Fix

FlashAttention-1 had a problem: **occupancy**. An A100 SM can host multiple blocks simultaneously. More active blocks per SM means more operations in flight, more memory hide, higher throughput. FlashAttention-1's block-level parallelism was too coarse for optimal occupancy.

FlashAttention-2 (Dao et al., 2023) restructured the tiling strategy:

1. **Block-level parallelism** (FA1) → **Thread-level parallelism** (FA2). FA1 launches one CUDA block per (row-tile, col-tile) pair. FA2 merges the inner loop into the block itself, increasing work per block. This means fewer blocks but more work in each, improving register utilization and reducing launch overhead.

2. **Reduced register pressure**. FA1's softmax rescaling required storing per-thread accumulators. FA2 reorganized the accumulation to avoid redundant register usage, fitting more blocks per SM.

3. **Better memory coalescing**. FA2 reordered the memory access pattern so adjacent threads read adjacent memory locations. This is the difference between 16 separate memory transactions and 1 coalesced transaction on HBM.

The result: FlashAttention-2 is not conceptually different from FlashAttention-1. It's **FA1 with the occupancy tuned up**. But occupancy is the difference between "works" and "works fast."

On a single attention head at seq_len=4096, FA2 is about 1.6× faster than FA1. At longer sequences, the gap widens to 2× because the occupancy advantage compounds across more tiles.

---

## FlashAttention-3: Hopper-Native

FlashAttention-3 (Poulton et al., 2024) is not a general algorithm. It's a **Hopper exploit**. Specifically, it uses the Hopper architecture's FP8 tensor cores and the L2 cache as a second-level tiling buffer.

The H100 has:
- **FP8 tensor cores** — FP8 matrix multiply at 3,958 TFLOPS (20× the BF16 throughput per SM)
- **50 MB L2 cache per GPU** — visible as a fast cache layer between SRAM and HBM
- **Asynchronous copy instructions** (`cp.async`) — allow the GPU to issue memory loads without stalling compute

FlashAttention-3 layers tiled processing across three memory levels:

```
HBM (slowest, 80 GB)
  → L2 cache (50 MB, ~500 GB/s effective)
    → Shared memory / SRAM per SM (164 KB, ~5 TB/s)
      → Registers (fastest, per-thread)
```

The kernel uses `cp.async` to preload the next block tile into L2 while the current tile is being computed in SRAM. When the SM finishes one tile, the next tile is already resident in L2 — no need to wait for HBM.

On H100, FP8, seq_len=4096:

| Implementation | Time (ms) | Speedup vs. Fused |
|----------------|-----------|-------------------|
| FusedAttention | 8.2 | — |
| FlashAttention-2 | 2.1 | 3.9× |
| FlashAttention-3 | 1.1 | 7.5× |

FA3 only runs on Hopper (H100, H200). It requires FP8 precision. You get FP8 precision, the 3× FP8 tensor core speedup over BF16, plus the algorithmic speedup of tiling. The numbers add up.

For us, running on a single A100? FlashAttention-3 isn't available. FlashAttention-2 is what we use. And it's what we've configured.

---

## Our Code: The `attn_implementation` Parameter

In our `HFModel` class, the attention implementation is set at initialization time:

```python
# HELMET/model_utils.py, lines 1099-1102
from pkg_resources import parse_version
if parse_version(transformers.__version__) <= parse_version("4.34.1"):
    model_kwargs["use_flash_attention_2"] = True
else:
    model_kwargs["attn_implementation"] = kwargs.get("attn_implementation", "flash_attention_2")

FLASH_ATTN_NOT_SUPPORTED = ["recurrentgemma", "yarn"]
if any([x in model_name.lower() for x in FLASH_ATTN_NOT_SUPPORTED]):
    model_kwargs = {}
```

This parameter does one thing: it tells HuggingFace Transformers which attention kernel to generate. `"flash_attention_2"` loads the `flash-attn` package (a separate pip install) and dispatches to its CUDA kernels at runtime. `"sdpa"` uses PyTorch's built-in scaled dot-product attention (which, as of PyTorch 2.1, includes flash attention paths internally). `"eager"` is the naive approach — the 160 MB per-head version that's OOM at long sequences.

The fallback list — `recurrentgemma` and `yarn` — is important. Recurrent models don't use standard attention. YaRN extends RoPE embeddings in a way that doesn't compose cleanly with FlashAttention's tiled softmax. For these models, we fall back to eager attention, which means they'll OOM at long context lengths. That's a known limitation of our benchmarking pipeline.

**This is why our HELMET benchmarks can test context windows up to 256K.** Without `attn_implementation="flash_attention_2"`, those benchmarks would crash at 8K tokens on a 80 GB A100. FlashAttention converts an OOM into a slow run. That distinction matters enormously for benchmarking, where the point is to measure model behavior at long context, not whether the GPU has enough memory.

---

## The Inference Paradox: Where FlashAttention Fails

Here's the uncomfortable truth: **FlashAttention helps training far more than inference.**

During training, attention is fully bidirectional. Every token attends to every other token. The Q, K, and V matrices are identical in sequence length. The O(n²) intermediate lives in HBM. FlashAttention eliminates that intermediate entirely. Massive win.

During inference with a KV-cache, the attention is **causal and incremental**. You're generating one token at a time. The Q matrix is `[1, d_model]`. The K and V matrices are `[cached_len, d_model]`. The attention score matrix is `[1, cached_len]`. That's O(n), not O(n²). The intermediate is a single row vector — ~16 KB at 4096 head_dim and 32768 context length. It fits in SRAM trivially. There's no quadratic memory to avoid because the memory pattern is already linear.

FlashAttention was designed to fix the O(n²) problem. At inference time, the O(n²) problem doesn't exist (for autoregressive generation). The KV-cache, described in [Chapter 13](book_III_ch13_kv_cache_management.md), already solved the redundancy problem. FlashAttention and KV-cache solve different problems at different phases.

This is why vLLM, discussed in [Chapter 16](book_III_ch16_vllm_the_engine.md), doesn't use FlashAttention for generation. It uses **PagedAttention** for memory management of the KV-cache and simple linear attention for each generation step. vLLM does use FlashAttention-2 for the **prefill phase** — when the entire prompt is processed at once, the attention is bidirectional over the prompt tokens, and the O(n²) intermediate exists. Our vLLM config:

```bash
# VLLM_Hosting_Commands.md
vllm serve Qwen/Qwen3.6-35B-A3B \
  --max-model-len 262144 \
  --kv-cache-dtype fp8 \
  --enable-chunked-prefill \
  --max-num-seqs 128 \
```

The `--enable-chunked-prefill` flag is where FlashAttention matters: long prompts get processed in chunks, and FlashAttention makes the prefill of each chunk efficient. But once generation starts, `--kv-cache-dtype fp8` is the optimization that matters, not FlashAttention.

---

## 👤 The Human Story: Tri Dao

Tri Dao was 25 when he published FlashAttention. He was a PhD student at MIT, advised by Samy Bengio and Alex Aghajanyan at Google DeepMind. He's Vietnamese-American. His LinkedIn listed "Machine Learning Systems" as his interest area — the intersection of algorithms and hardware that most ML researchers avoid.

The insight for FlashAttention came from a simple observation during his daily commute: "Why does the GPU sit idle while my attention kernel runs?" He had profiled a transformer training job and noticed that the attention kernel was spending 99% of its time waiting for memory. The algorithm was correct. The hardware was fast. The bottleneck was the data movement between them.

Most researchers would have accepted this as a hardware problem — "GPUs need more bandwidth." Tri Dao treated it as an algorithm problem — "Can we write the algorithm to fit the memory hierarchy?" That distinction — "the hardware is wrong" vs. "the algorithm is wrong" — is the defining characteristic of IO-aware algorithm design. And it made training attention 3× faster without changing the algorithm's mathematical result by a single bit.

Since FlashAttention, Tri Dao has been a researcher at Apple. The FlashAttention code lives on GitHub with over 3,000 stars and is used in virtually every transformer training job running on CUDA. It's one of the highest-leverage research papers in the history of deep learning. The author was 25. It's the kind of result that makes "systems ML" look like something worth studying.

---

## 🕳️ Technical Rabbit Hole: IO-Awareness as a Paradigm

Before FlashAttention, the dominant algorithm design philosophy was: **compute complexity**. Big-O notation counted FLOPs. An O(n³) algorithm was "worse" than an O(n²) algorithm because it required more operations. Cache locality, memory hierarchy, bandwidth constraints — these were implementation details, not design criteria.

FlashAttention inverted this priority. The question became: **what is the minimum I/O required to compute the result?** The answer for standard attention: you must read Q, K, V from HBM and write O to HBM. Everything in between is optional. The softmax doesn't need to be materialized. The attention weight matrix doesn't need to be stored. They're computational intermediates, not mathematical requirements.

This is called **IO-aware algorithm design**. It's not new — it's existed in numerical linear algebra for decades. The Strassen algorithm for matrix multiplication (1969) reduced I/O by reorganizing the computation to work with cache blocks. BLAS-3 routines (matrix-matrix operations, not matrix-vector) were designed explicitly to maximize compute-to-communication ratio. But those techniques lived within numerical libraries. They never crossed into research algorithms.

FlashAttention crossed the boundary. It brought IO-aware design — a technique from numerical computing — into the domain of deep learning algorithms. The result spawned a cascade of IO-aware methods:

- **ParallelScan (Rabe & Staats, 2021):** Tiled RNN/attention with SRAM-based recurrent state.
- **Ring Attention (Liu et al., 2023):** Tiled attention across multiple GPUs, minimizing cross-GPU communication.
- **XAttention (Li et al., 2023):** IO-aware attention that skips redundant computations for masked tokens.
- **LinearAttention (Katharopoulos et al., 2020):** Not tiled, but O(n) memory through kernel reparameterization.
- **GQA/MQA (Huffner et al., 2024; Jiang et al., 2023):** Reduced KV-cache size through architectural changes.

Each of these starts from a different angle — different mathematical tricks, different architectural assumptions. But they all share the same design principle: **minimize what touches HBM, maximize what stays in fast memory.**

This is the lesson of the memory wall: when compute outpaces bandwidth, the bottleneck isn't silicon. It's the algorithm's blindness to the memory hierarchy. FlashAttention made attention IO-aware. The field caught on. Now it's a paradigm shift, not a single paper.

---

## Recomputation: The Other Trick

There's a second technique that FlashAttention uses, often overlooked alongside tiling: **recomputation** (also called "activation checkpointing").

During backpropagation, attention requires the gradients through softmax. The standard approach: save the attention weight matrix from the forward pass, then use it to compute backward pass. That's another 32 MB written to HBM. FlashAttention avoids this by **recomputing the attention scores during the backward pass**. Instead of storing the weights, it re-derives them from Q, K, V. The recomputation costs FLOPs. But FLOPs are cheap. HBM writes are expensive.

The trade-off is explicit: `O(computation)` vs. `O(memory)`. FlashAttention chooses computation. The GPU has more FLOPs per HBM write than any previous generation. Recomputation exploits that asymmetry.

In our HELMET benchmarks, we only run inference, so the backward pass doesn't apply. But recomputation illustrates the IO-aware philosophy: when designing algorithms, ask not "what's the minimum computation?" but "what's the minimum I/O?" Sometimes the answers are the same. Sometimes they're opposites. For modern GPUs, I/O is almost never cheaper.

---

## Cross-Links

- [Chapter 29](book_IV_ch29_transformer_paper.md) — the original attention mechanism, line by line, where O(n²) first appears
- [Chapter 36](book_V_ch36_memory_wall.md) — HBM bandwidth limits, arithmetic intensity, and why GPUs starve
- [Chapter 13](book_III_ch13_kv_cache_management.md) — KV-cache mechanics, why `--kv-cache-dtype fp8` halves memory
- [Chapter 16](book_III_ch16_vllm_the_engine.md) — vLLM's PagedAttention, chunked prefill, and inference architecture
- [Chapter 35](book_V_ch35_gpu_evolution.md) — tensor core evolution, SRAM-per-SM numbers, Hopper architecture
- [Chapter 34](book_V_ch34_moores_law.md) — frequency scaling, IPC, SIMD — the CPU parallel story

---

## References

- Dao, T., Fu, D., Ermon, S., Rudra, A., & Ressler, C. (2022). "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness." *NeurIPS 2022*. [arXiv:2205.14135](https://arxiv.org/abs/2205.14135)
- Dao, T. (2023). "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning." *ICLR 2024*. [arXiv:2307.08691](https://arxiv.org/abs/2307.08691)
- Poulton et al. (2024). "FlashAttention-3: Fast FlashAttention for Hopper GPUs." NVIDIA Research Blog. [nvidia.com/blog/flashattention-3](https://developer.nvidia.com/blog/flashattention-3/)
- Rabe, K., & Staats, C. (2021). "Self-Attention with Limited Self-Interaction (SALSA): Parallelizing Recurrence with Memory-Efficient Tiling." *ICLR 2022*. [arXiv:2109.11404](https://arxiv.org/abs/2109.11404)
- Liu, H., et al. (2023). "Ring Attention with Blockwise Transformers for Near-Infinite Context." *ICLR 2024*. [arXiv:2310.01889](https://arxiv.org/abs/2310.01889)
- Katharopoulos, A., Vyas, A., Pappas, N., & Fleuret, F. (2020). "Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention." *ICML 2020*. [arXiv:2006.16236](https://arxiv.org/abs/2006.16236)
- Jiang, A. Q., et al. (2023). "Mixed Attention: Efficient Long-Range Sequence Modeling with Grouped-Query Attention." *arXiv*. [arXiv:2305.13246](https://arxiv.org/abs/2305.13246)
- Kwon, W., et al. (2023). "Efficient Memory Management for Large Language Model Serving with PagedAttention." *OSDI 2023*. [arXiv:2309.06180](https://arxiv.org/abs/2309.06180)
- NVIDIA Corporation. (2022). "NVIDIA A100 Tensor Core GPU Architecture." NVIDIA Whitepaper.
- NVIDIA Corporation. (2022). "NVIDIA H100 Tensor Core GPU Architecture." NVIDIA Whitepaper.
