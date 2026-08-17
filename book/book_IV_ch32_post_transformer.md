# Chapter 32: Post-Transformer Architectures

---

## The Transformer Isn't the End of Architecture

The transformer was the dominant architecture for 7 years. Dominance doesn't mean perfection. It means "better than everything else available at the time." Every architectural breakthrough invites follow-up improvements. The transformer was no exception.

The post-transformer era hasn't replaced the transformer. It has **extended** it. The most successful models are hybrids: transformer cores with architectural modifications that address the transformer's limitations. Two modification paths emerged:

1. **Make attention linear-time:** Replace or supplement attention with architectures that scale as O(n) instead of O(n²).
2. **Make models bigger without more compute:** Use Mixture-of-Experts to increase parameters while keeping per-token compute constant.

Both paths are active. Both have produced results. Neither has replaced the pure transformer.

---

## The Lineages: Encoder, Decoder, and Encoder-Decoder

Before the modifications, let's trace the three lineages that emerged from the original transformer:

### Decoder-Only: The GPT Lineage

The decoder-only approach — remove the encoder, stack decoder layers, train on causal language modeling — became the dominant architecture for general-purpose AI. The progression:

- **GPT-1 (2018):** 117M parameters. 12 layers. Proved that unsupervised pre-training on causal LM could yield a model capable of downstream tasks with minimal fine-tuning. (Radford et al.)
- **GPT-2 (2019):** 1.5B parameters. 48 layers. First model where the distinction between "pre-trained" and "fine-tuned" blurred. The model could generate coherent text that was indistinguishable from human writing at its scale. (Radford et al.)
- **GPT-3 (2020):** 175B parameters. 96 layers. Emergent abilities appear: in-context learning, few-shot prompting, chain-of-thought reasoning. The model becomes a general-purpose tool. (Brown et al.)
- **GPT-3.5 (2022):** Unknown parameters (likely 175B). Optimized for instruction following. Powers ChatGPT. (OpenAI)
- **GPT-4 (2023):** Unknown architecture (likely MoE + attention). Multimodal. Benchmark performance exceeds human-level on many tasks. (OpenAI)
- **LLaMA-1/2/3 (2023-2024):** Meta's open-source decoder family. 7B to 405B params. RoPE positional encoding, SwiGLU activations, grouped-query attention. The LLaMA architecture became the template for most open-source models.
- **Mistral/Mixtral (2023-2024):** Mistral AI's decoder models. Sliding window attention, GQA (Grouped-Query Attention). Mixtral introduced MoE to the decoder-only lineage.
- **Qwen (2023-2024):** Alibaba's decoder family. Multi-token prediction, hybrid MoE, strong multilingual capabilities.
- **Phi (2023-2024):** Microsoft's decoder family. Small but strong. "Small Models, Big Data" philosophy. Trained on highly curated, synthetic data. Competes with models 10x its size.

Common to all: decoder-only transformer. SwiGLU/GeLU activations. RoPE positional encoding (or variant). LayerPre-LN). GQA or MHA attention. Grouped or multi-head attention. FlashAttention 2.

The decoder-only approach won because it's simple. Train on next-token prediction. No auxiliary tasks. No encoder. No cross-attention. The model learns to predict the next token given all previous tokens. Everything else follows.

### Encoder-Only: The BERT Lineage

The encoder-only approach — use only bidirectional attention. Every token attends to every other token. Perfect for tasks that require understanding the full context. Limited for generation.

- **BERT (2019):** 340M (Base) to 340B (Large). Masked Language Modeling + Next Sentence Prediction. Dominated NLP benchmarks for 3 years. (Devlin et al.)
- **RoBERTa (2019):** 125M to 355M. "A Reimplementation of BERT" — removed NSP objective, trained longer, bigger batches. Better results with the same architecture. (Liu et al.)
- **DeBERTa (2020):** 3 parameters. Disentangled representations and attention. Better token classification and QA. (He et al.)
- **ELECTRA (2020):** 365M. "Efficiently transforming BERT." Replaces MLM with a "replaced token detection" objective. Faster training. (Clark et al.)

The encoder-only lineage is still relevant, but it's no longer the cutting edge. The decoder-only models have surpassed encoders on most tasks. The encoder's advantage — bidirectional attention — matters less when the decoder is large enough. A 175B decoder outperforms a 340M encoder on understanding tasks because the sheer scale of the decoder compensates for the lack of bidirectionality.

### Encoder-Decoder: T5, BART

The encoder-decoder lineage persists for tasks that require both understanding and generation: translation, summarization, structured output.

- **T5 (2020):** "Text-to-Text Transfer Transformer." 220M to 11B. Frames every NLP task as a text-to-text problem. Summarization → "summarize: [text]". Classification → "sentiment of [text]:". Unified framework. (Raffel et al.)
- **BART (2020):** "Bidirectional and Auto-Regressive Transformers." 400M to 340M. Combines BERT's bidirectional encoder with GPT's autoregressive decoder. Pre-trained on denoising objectives (in/delete/rotate text). Strong on summarization and QA. (Lewis et al.)
- **FLAN-T5 (2022):** T5 fine-tuned on 4K tasks with instruction templates. Massive improvement on benchmarks. Showed that instruction tuning dramatically improves zero-shot performance. (Wang et al.)

The encoder-decoder approach is declining. Decoder-only models, with their simplicity and scale, are increasingly used for both understanding and generation tasks. The encoder-decoder architecture survives for specific use cases: machine translation, structured data extraction, long-document summarization.

---

## Mamba — The Linear Alternative

Gu and Dao released "Mamba: Linear-Time Sequence Modeling with Selective State Spaces" in March 2023. Mamba was not a transformer. It was a State Space Model (SSM). And it was **fast**.

### The Math, Briefly

An SSM maps a 1D input sequence `x(t)` to an output sequence `y(t)` through a latent state `h(t)`:

```
h'(t) = A * h(t) + B * x(t)
y(t)   = C * h(t)
```

This is a continuous-time linear system. `A` is the state transition matrix. `B` and `C` are input/output projection matrices. Discretized, this becomes:

```
h_t = 𝑎_bar * h_{t-1} + 𝑏_bar * x_t
y_t = C * h_t
```

The key insight: this is **linear in sequence length**. Processing `N` tokens requires `N` matrix multiplications of dimension `d × d`. Total compute: O(N × d²). Compare to the transformer's attention, which requires computing `N × N` attention weights: O(N² × d).

For long sequences (`N >> d`), SSMs are dramatically cheaper. For short sequences (`N < d`), the overhead of the state space can make SSMs slower.

### What Makes Mamba Special

Previous SSM models (S4, H3) were good. But they had two problems: (1) they were static — the same `B` and `C` matrices were used for all inputs. (2) They weren't well-integrated with modern deep learning frameworks.

Mamba solved both by making `B` and `C` **input-dependent**:

```python
# Mamba, conceptually:
for t in range(seq_len):
    x_t = input[t]
    B_t = conv1d(x_t) @ W_B    # Input-dependent B
    C_t = conv1d(x_t) @ W_C    # Input-dependent C
    h_t = discretize(A, B_t) @ h_{t-1} + discretize(B_t) @ x_t
    y_t = C_t @ h_t @ sigmoid(C_t @ h_t)  # gated output
```

The `B` and `C` matrices are learned from the input. This makes the SSM **selective**: different inputs produce different state dynamics. The model can choose to remember or forget, depending on the input. This selectivity is what made previous SSMs limited.

Mamba also included a **hardware-aware parallel scan** algorithm that made SSM training efficient on GPUs. The `h_t` computation is inherently sequential, but the parallel scan algorithm allows GPU acceleration by converting the recurrence into a prefix-sum problem.

### Mamba vs. Transformer: The Results

Mamba trained a 2.8B parameter model (~2B tokens). The model matched GPT-2 on language modeling benchmarks. It was **faster** at both training and inference. At inference, Mamba's throughput scales linearly with sequence length. Transformer throughput decreases as 1/N due to the KV-cache growing with N.

But Mamba had a weakness: **multi-tasking**. On language modeling, Mamba was competitive. On tasks requiring long-range reasoning, Mamba struggled. The SSM's linear-time architecture couldn't capture the same types of dependencies that attention could. The selective mechanism helped, but wasn't enough.

Mamba showed that non-attention architectures could work. It didn't replace attention. It showed that attention wasn't the only game in town. And it spawned a wave of follow-up work: Mamba-2, Jamba, Hyena, RetNet, and others.

---

## Jamba — The Hybrid

AI21 Labs released Jamba in July 2024. Jamba was the first production model to mix attention and SSMs. The architecture alternated Mamba blocks with Transformer blocks:

```
Input → [Mamba Block] → [Transformer Block] → [Mamba Block] → ... → Output
```

The intuition: Mamba is efficient for capturing local, sequential patterns. Attention is efficient for capturing global, long-range dependencies. Alternating the two gives you the best of both worlds. Linear-time for most computation. Quadratic-time only where needed.

Jamba used 13B parameters. It supported 256K context (256K tokens). That context length was possible because the Mamba blocks scaled linearly, and only the attention blocks scaled quadratically. With fewer attention layers, the memory footprint was manageable.

Jamba's results were competitive with pure-transformer models of similar size. The hybrid approach showed promise, but it didn't produce a dramatic advantage. The conclusion from early adopters: hybrids are interesting, but the engineering complexity of maintaining two different architectures outweighed the practical benefits for most use cases.

Jamba remained niche. AI21 Labs continued developing it, but the broader field largely stuck with pure transformers. The hybrid path is alive but not dominant.

---

## Mixtral — The MoE Revolution

If the scaling laws say "more parameters → better performance", and the compute budget says "more parameters → more cost", the tension is fundamental. More parameters need more compute. More compute costs more money.

Mixture-of-Experts (MoE) solves this tension. The idea: build a model with many parameters, but only activate a **fraction** of them for each token.

### How MoE Works

Instead of a single FFN at each layer, an MoE layer has multiple **experts** — each a separate FFN. A **gating network** routes each token to a subset of experts:

```python
# MoE layer:
# experts[0..n_experts-1] — each is a separate FFN
# top_k = 2 (activate 2 experts per token)

def moe_forward(x):
    gate_logits = gate_network(x)  # (seq_len, n_experts)
    top_k_indices, top_k_weights = topk(gate_logits, k=top_k)
    
    output = 0
    for idx, weight in zip(top_k_indices, top_k_weights):
        output += weight * experts[idx](x)
    return output
```

The gating network learns to route tokens to the most relevant experts. Token 1 might go to experts 3 and 7. Token 2 might go to experts 1 and 5. Each expert processes its tokens independently. The outputs are weighted and summed.

**Total parameters** = n_experts × expert_params. But **active parameters per token** = top_k × expert_params.

### Mixtral 8x7B

Mistral AI released Mixtral 8x7B in December 2023. 8 experts. Each expert ~7B parameters. Total parameters: ~45B. Active parameters per token: ~12B (2 experts out of 8).

The key metric: **compute**. Training and inference compute is determined by active parameters, not total parameters. Mixtral 8x7B has 45B total parameters but uses ~12B active parameters per token. Its compute cost is similar to a 12B dense model. But its capacity is 45B. It combines the capacity of a large model with the efficiency of a small model.

Mixtral 8x7B outperformed its dense counterparts (including its own Mistral 7B) on most benchmarks, while using less compute per token than a 45B dense model. The tradeoff: MoE models are more complex to train and serve. The load balancing across experts is non-trivial. The gating network can develop routing biases. Some experts get used more than others.

### The MoE Lineage

MoE isn't new. Google has used MoE internally since 2017 (GShard, 2021). The Switch Transformer (Fedus et al., 2021) was the first open MoE model — 1T parameters, top-1 routing. GLaM (Du et al., 2021) followed — 1.2T parameters, top-2 routing. Both showed strong results but were never released publicly.

Mixtral was MoE's first public success. It proved that MoE could work for open-source models. And it spawned a wave of follow-up work:

- **Mixtral 8x22B (2024):** Bigger experts, same routing. Better benchmarks, same compute.
- **Qwen1.5-MoE (2024):** Alibaba's MoE model. Hybrid routing. Multi-token prediction.
- **DeepSeek-V2 (2024):** 236B total params, 27B active per token. Strong results.
- **Gemma 2 (2024):** Google's 27B MoE model. Efficient training.

MoE is the primary path to scaling beyond 100B parameters without 1000x the compute. Every large open-source model beyond ~100B uses MoE. The question is whether MoE can reach 1T parameters while remaining efficient. The theoretical answer is yes. The practical answer depends on hardware, infrastructure, and load-balancing tricks.

---

## Why MoE Scales Better

The scaling argument for MoE is straightforward:

| Model Type | Params | Active Params | Compute | Benchmarks |
|-----------|--------|---------------|---------|------------|
| Dense 7B | 7B | 7B | $X | Good |
| Dense 70B | 70B | 70B | $10X | Better |
| MoE 45B (8x7B) | 45B | ~12B | ~$2X | Good+ |

The MoE model has 45B total parameters (more than 7B) but uses only ~12B active (less than 70B). It gets the capacity of a large model with the compute of a small one. The benchmark performance sits between the 7B and 70B, but closer to the 70B.

MoE is compute-efficient. More parameters → more capacity → better performance. Fixed compute → fixed cost. The scaling is **parameter-centric**, not compute-centric.

This is the future of model scaling. Dense models hit the compute wall. MoE models push the wall further out. Every organization that wants to build models larger than 100B params is using MoE. The question is how far they can push it.

---

## The Architecture Landscape in 2025

The current architecture landscape is not a replacement of the transformer. It's an **extension** of the transformer.

**Dominant:** Decoder-only transformer. SwiGLU. RoPE. GQA. FlashAttention 2. Pre-LN. The "standard" LLM architecture.

**Growing:** MoE + transformer. Same transformer core, MoE FFN. More parameters, same compute. Efficient scaling.

**Exploring:** Hybrid attention + SSM. Mamba blocks interleaved with transformer. Linear-time for most, quadratic for key. Niche but interesting.

**Declining:** Encoder-only (BERT family). Encoder-decoder (T5, BART). Still used, but new research focuses on decoder-only and MoE.

The transformer isn't dead. It's been extended. MoE is the primary extension. SSMs are the interesting alternative. Hybrids are the bridge.

---

**🕳️ Technical Rabbit Hole — How Mamba Achieves O(n)**

The transformer's attention is O(n²) because every token attends to every other token. The attention matrix is `n × n`. Computing `softmax(QK^T)` requires `n²` dot products.

Mamba avoids this entirely. The SSM recurrence `h_t = a_bar * h_{t-1} + b_bar * x_t` is O(n) — one step per token. But how is it efficient on GPUs?

The trick is the **parallel scan**. The recurrence can be rewritten as:

```
h_t = a_bar^t * h_0 + sum(a_bar^(t-i) * b_bar_i * x_i, i=0..t)
```

This is a **prefix sum**: `h_t = f(t) + sum(g(0..t))`. And prefix sums can be computed in parallel using a tree-based algorithm:

```
Step 1: Compute pairwise operations: (g(0), g(1)), (g(2), g(3)), ...
Step 2: Combine: ((g(0),g(1)), (g(2),g(3))), ...
...
Final: Scan = g(0)+g(1)+g(2)+...+g(t)
```

The parallel scan is O(log n) depth, O(n) total work. GPUs love prefix sums. CUDA has hardware support for parallel scan operations. Mamba uses this to train the SSM efficiently, even though the underlying operation is sequential.

This is why Mamba's training is fast. The "scan" converts a sequential recurrence into a parallel computation. The GPU can process the entire sequence simultaneously, just like attention. The difference: attention is O(n²), scan is O(n).

---

**📡 Industry Pulse — Jamba's Release**

AI21 Labs released Jamba in July 2024, at the height of the context length race. Jamba's 256K context supported by mixing SSMs with attention. The marketing message was "the same quality as transformers, but faster."

The reception was mixed. Benchmarks showed Jamba was competitive with LLaMA-2-70B on tasks up to 32K context. Beyond that, the advantage appeared: Jamba handled 128K-256K context better than LLaMA, because the Mamba blocks scaled linearly. But within 32K, the hybrid offered no clear advantage.

AI21 Labs continued developing Jamba. They released Jamba-1.5 in early 2025, with improved benchmarks and better hybrid routing. The model remained niche — not widely adopted, but respected as an interesting architectural experiment.

The broader takeaway: the hybrid approach works, but it's hard to beat the pure transformer when the task is within the transformer's comfort zone. The hybrid's advantage only appears at extreme context lengths and with careful tuning. For most applications, the pure transformer + RoPE + NTK scaling + PagedAttention is sufficient.

---

**📊 Real-World Numbers — Mixtral 8x7B**

| Metric | Value |
|--------|-------|
| Total parameters | 46.7B |
| Active parameters | 12.9B per token |
| Number of experts | 8 |
| Top-k routing | 2 |
| Expert dimension | 14,336 |
| Hidden dimension | 4,096 |
| Context length | 32,768 |
| Training tokens | ~9T |
| Training compute | ~2.5 × 10^23 FLOPs |
| Training hardware | 4,096 × TPU v4 cores |
| Benchmark (MMLU) | 60.9 (vs. LLaMA-2-70B: 68.9) |

The key number: 46.7B total params, but only 12.9B active per token. The model uses ~28% of its total capacity per token. The other 72% is "on standby", contributing capacity without compute cost. This is the MoE advantage. The model is effectively a 46B-parameter model that trains and runs like a 13B-parameter model.

The benchmark gap (60.9 vs. 68.9 on MMLU) is real. The MoE model is smaller in active parameters than the dense 70B model. But its parameter efficiency — performance per total param — is higher. For a given compute budget, MoE can build a bigger, more capable model.

---

## Cross-Links

- See [Chapter 29](book_IV_ch29_transformer_paper.md) for the original transformer architecture
- See [Chapter 31](book_IV_ch31_scaling_laws.md) for how scaling laws motivate MoE
- See [Chapter 25](book_III_ch25_quantization_cloud_gpu_economy.md) for the economics of training MoE models
- See [Chapter 30](book_IV_ch30_positional_encoding.md) for how RoPE and context length interact with architecture choice
- See [Chapter 35](book_V_ch35_gpu_evolution.md) for why SSMs need GPU-optimized implementations

## References

- Gu, A., & Dao, T. (2023). "Mamba: Linear-Time Sequence Modeling with Selective State Spaces." *arXiv:2312.00752](https://arxiv.org/abs/2312.00752)
- Fedus, W., Zoph, B., & Shazeer, N. (2021). "Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity." *JMLR*.
- Du, N., Huang, Y., Dai, A.M., et al. (2021). "GLaM: Efficient Scaling of Language Models with Mixture-of-Exprets." *arXiv*.
- Mistral AI. (2023). "Mixtral 8x7B." [Technical Report](https://mistral.ai/news/mixtral-8x7b/)
- AI21 Labs. (2024). "Jamba." [Technical Report](https://www.ai21.com/blog/announcing-jamba)
- Radford, A., et al. (2018-2019). "GPT-1, GPT-2, GPT-3." OpenAI.
- Devlin, J., et al. (2019). "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding." *NAACL*.
- Raffel, C., et al. (2020). "Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer." *JMLR*.
- Lewis, M., et al. (2020). "BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension." *ACL*.
