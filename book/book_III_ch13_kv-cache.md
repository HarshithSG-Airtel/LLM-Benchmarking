# Chapter 13: KV-Cache — The Memory That Remembers

---

## The Problem: Re-Computing Everything

When a transformer model processes a sequence, it computes attention across all tokens. For a 10,000-token context, every token attends to the other 9,999 tokens. That's O(n²) computation.

During generation, this becomes worse. The model generates one token at a time. To generate token T+1, it attends to tokens 1 through T. After generating T+1, the model generates T+2 — and now it attends to tokens 1 through T+1. Tokens 1 through T are processed again. They've been computed before, but the model doesn't remember. It processes them again, from scratch, every single time.

This is the fundamental inefficiency of autoregressive generation: the model re-processes its own history on every generation step. For a 1,000-token response, the model re-processes the 10,000-token context 1,000 times. The context is processed 1,000×. The new tokens are processed once.

The KV-cache fixes this by caching what doesn't change.

---

## How KV-Cache Works

In attention, each token produces a key (K) and value (V). The query (Q) for a new token attends to all previous keys. The attention output is a weighted sum of all values, where the weights are determined by how similar the query is to each key.

Here's the insight: once a token's key and value are computed, they never change. Token 5's key at generation step 500 is identical to token 5's key at generation step 1000. The token didn't change. The embedding didn't change. The attention computation is deterministic.

So you cache the keys and values. The KV-cache stores every token's key and value from every attention layer, every attention head. When generating a new token, you:

1. Compute Q, K, V for the new token only.
2. Attend to the cache (all previous K, V) plus the new K, V.
3. Append the new K, V to the cache.

This eliminates redundant computation. The context is processed once during prefill. Each generation step processes only one new token.

Without KV-cache: O(n) tokens × O(n) context = O(n²) per generation step, O(n²) × O(n) = O(n³) total.
With KV-cache: O(n) once for prefill + O(1) per step × O(n) steps = O(n²) total.

A factor of n speedup for long contexts. At 10K tokens, that's 10K×. In practice, it's slightly less due to memory overhead, but the asymptotic improvement is dramatic.

---

## KV-Cache Size

The KV-cache grows with every token generated. The size is:

```
KV_size = 2 × seq_len × num_layers × num_heads × head_dim × dtype_size
```

- Factor of 2: both key and value are cached
- Seq_len: the number of tokens
- num_layers: typically 32-64 for modern models
- num_heads: typically 32-64
- head_dim: typically 128
- dtype_size: 2 bytes for FP16/BF16, 4 bytes for FP32, 1 byte for FP8

For Ornith-1.0-35B (32 layers, 32 heads, head_dim 128, BF16):
```
KV_size = 2 × 262,144 × 32 × 32 × 128 × 2 = 6.9 GB per sequence
```

At 256K context length, a single sequence's KV-cache is 6.9GB. Our vLLM server uses FP8 KV-cache (`--kv-cache-dtype fp8`), which halves that to 3.45GB per sequence. With 128 concurrent sequences (`--max-num-seqs 128`), the theoretical maximum KV-cache is 441GB — far more than a single A100's 80GB VRAM.

This is why KV-cache management is critical. You can't simply allocate memory for every possible sequence. You need virtual memory.

---

## PagedAttention: Virtual Memory for LLMIngestion

vLLM's PagedAttention (Kwon et al., 2023) solves the KV-cache memory problem by borrowing from operating system virtual memory.

In virtual memory, the OS divides memory into fixed-size pages. Physical memory is allocated on demand when a page is accessed. Pages that aren't used don't consume physical memory. The page table maps virtual addresses to physical page frames.

PagedAttention does the same for KV-cache. It divides the cache into fixed-size blocks (each block holds keys/values for 16 tokens). Physical GPU memory is allocated on demand. The block table maps logical block indices to physical GPU memory blocks.

This solves two problems:

**1. Memory fragmentation.** Without PagedAttention, the KV-cache requires contiguous memory for each sequence. A 256K-context sequence needs one 6.9GB block. If 3 sequences are running, you need 3 × 6.9 = 20.7GB of contiguous allocation. PagedAttention divides sequences into small blocks (128 blocks of 16 tokens each for 2K tokens), which can be allocated anywhere in GPU memory.

**2. Memory overallocation.** Many inference servers pre-allocate KV-cache for the maximum possible context length. For 128 sequences at 262,144 tokens, that's 441GB pre-allocated. PagedAttention allocates only what's used. A 1K-token sequence uses 64 blocks. A 262K-token sequence uses 16,384 blocks. Short sequences don't pay for long context they never use.

The performance improvement is dramatic. vLLM reports 2-4× throughput improvement over static KV-cache allocation. Not because PagedAttention is faster at attention — it's not, the attention computation is identical. It's because PagedAttention allows more sequences to be batched simultaneously without running out of memory. More batches per GPU = higher throughput.

---

## KV-Cache Sharing

Speculative decoding introduces a new challenge. In speculative decoding, a small model drafts tokens, and a large model verifies them. If verification fails, the draft tokens were "wrong" and shouldn't be in the cache.

But computing the KV-cache for wrong tokens is wasteful. You computed them, then you threw them away. KV-cache sharing solves this by keeping separate cache versions for successful and speculative paths. When a draft is accepted, the KV-cache from the draft is shared with the verified output, avoiding recomputation.

In practice, the savings are modest. Our vLLM server doesn't use speculative decoding, so this doesn't apply to our benchmark runs. But as speculative decoding becomes standard (it's in vLLM, SGLang, and TensorRT-LLM), KV-cache sharing will matter for inference efficiency.

---

## Our Configuration

Our vLLM server is configured for maximum KV-cache efficiency:

```
--max-model-len 262144       # 256K context length
--kv-cache-dtype fp8          # 8-bit KV cache (halves memory)
--enable-chunked-prefill      # Process long contexts in chunks
--enable-prefix-caching       # Reuse prefixes that match previous requests
--gpu-memory-utilization 0.95 # Leave 5% for model weights + activation
```

The `--enable-prefix-caching` is particularly clever. If two requests share a prefix — like two HELMET samples that both start with the same system prompt — the KV-cache for the prefix is computed once and reused for both. No recomputation. No extra memory.

This matters for benchmarks where many samples share common prompt structure. In HELMET, each sample has a different context but similar prompt format. Prefix caching helps with repeated system prompts but not with the unique context portion.

---

**📊 Real-World Numbers — Our KV-Cache Calculation**

Based on our vLLM config `Ornith-1.0-35B`:

| Parameter | Value | Notes |
|-----------|-------|-------|
| Max context length | 262,144 | 256K tokens |
| KV-cache dtype | FP8 | 1 byte per element |
| Layers | ~32 | Estimated for 35B model |
| Heads | ~32 | Estimated |
| Head dimension | 128 | Standard |
| KV size per token | ~8KB | 2 × 32 × 32 × 128 × 1 |
| KV at 1K tokens | ~8MB | Short context, fits easily |
| KV at 256K tokens | ~2GB | Per sequence, fits in A100 |
| KV at 256K, 128 sequences | ~256GB | Exceeds single-GPU VRAM |

**The implication:** with `--max-num-seqs 128` and max context length, we can't serve all 128 sequences simultaneously. The GPU would be out of memory. PagedAttention handles this by allocating blocks on demand and evicting unused ones. In practice, the server serves fewer concurrent sequences as context lengths grow.

For our HELMET recall runs (8 samples, short context), the KV-cache is trivial. The bottleneck is the API round-trip time, not memory bandwidth.

---

**🕳️ Technical Rabbit Hole — The Page Table Analogy in Detail**

PagedAttention's page table is modeled on x86 virtual memory. Here's how it maps:

| Virtual Memory | PagedAttention |
|---|---|
| Virtual address | Logical block index (seq, block) |
| Physical page frame | Physical GPU memory block (16 token-KVs) |
| Page table | Block table (maps logical → physical) |
| Page size | Block size (16 tokens, configurable) |
| TLB (Translation Lookaside Buffer) | Block table cache in GPU SRAM |
| Page fault | Allocation of new physical block |
| Page eviction | Block reuse when GPU memory full |

The key innovation is that attention computation works on logical (contiguous) KV blocks, but the attention kernel accesses them via the block table. Modern GPUs (A100, H100) have support for indirect memory access patterns through texture memory and shared memory tiling, making the overhead of PagedAttention's indirect addressing minimal.

The block table lookup adds one level of indirection: instead of reading `KV[token_index][layer][head]`, the kernel reads `block_table[block_index] → physical_block → KV[layer][head]`. This indirection fits in GPU SRAM, so the performance impact is negligible.

---

**🔮 Future Speculation — KV-Cache Compression**

KV-cache is the biggest growth area in inference optimization. Emerging techniques include:

- **H2O (Hong et al., 2024):** Evicts "less important" KV tokens to reduce cache size. Uses attention magnitude as a proxy for importance.
- **SnapKV (Liu et al., 2024):** Window-based KV compression that retains only the most attended tokens.
- **Quantized KV-cache:** FP8 is just the start. INT4 KV-cache is in active development, though quantizing attention results without accuracy loss is challenging.
- **KV-cache sharing across requests:** When multiple requests share context (e.g., same document, different questions), cache the context once and share across requests.

The trend is clear: as context lengths grow (256K, 1M), KV-cache becomes the bottleneck. Models can't be faster than their cache. Compression is the only path forward.

---

## What Comes Next

Chapter 14 covers quantization — how FP32 models become FP8 models, why BF16 exists, and how NVIDIA's tensor cores made 8-bit math practical for production inference. Chapter 15 covers speculative decoding. Chapter 16 covers vLLM's architecture in depth.

---

## References

- vLLM PagedAttention paper — Kwon et al. (2023), "Efficient Memory Management for Large Language Model Serving with PagedAttention"
- `VLLM_Hosting_Commands.md` — our vLLM server configuration
- `model_utils.py` — TgiVllmModel generation implementation
- H2O KV eviction — Hong et al. (2024)
- SnapKV — Liu et al. (2024)
- Flash Attention 2 — Dao (2023)
- SESSION_CONTEXT.md — TTFT results and benchmark timing
