# Chapter 30: Positional Encoding Evolution

---

## The Position Problem

The transformer has no recurrence. No sequence processing step-by-step. Feed it the tokens `["cat", "sits"]` or `["sits", "cat"]`, it processes them identically. Attention is permutation-invariant. Without position information, "the cat sits" and "sits the cat" would produce the same representation.

Every model must solve this. The question is **how**.

The original transformer (Vaswani et al., 2017) used **sine-cosine positional encoding** — fixed, non-learned functions of position and dimension. It was elegant. It had theoretical properties. And it didn't extrapolate well. From that single design choice, the positional encoding field has evolved rapidly:

1. Sine-Cosine → Learned → RoPE → ALiBi → YaRN → NTK-Aware → LongRoPE → UniPELT

Each step was a response to a limitation of the previous approach. And the driving force was the same for all: **context length**. Models needed to handle longer and longer sequences. Positional encoding was the bottleneck.

---

## Step 0: Sine-Cosine (The Original, 2017)

```python
PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```

**Properties:**
- Fixed (not learned). No parameters.
- Each dimension has a different frequency. Low dimensions = fine-grained. High dimensions = coarse-grained.
- `PE(pos+k)` is a linear function of `PE(pos)` — the model can, in principle, attend to **relative** positions.

**Limitations:**
- The frequencies are fixed at training time. The model learned to use them for sequences up to `L_train` tokens. At inference time for `L_infer > L_train`, the model is seeing positions it has **no idea what those positions mean. Performance degrades. The degradation is abrupt. A model trained on 2048 tokens performs fine at 2048. At 4096, performance drops noticeably. At 8192, it's broken.

This was acceptable in 2017, when most models handled sequences of 512 tokens. By 2023, when models needed 32K, 128K, or 256K, the problem was untenable.

---

## Step 1: Learned Positional Embeddings (2018)

BERT (Devlin et al., 2018) replaced sine-cosine with **learned** positional embeddings. Each position `0..max_seq_len-1` gets its own embedding vector. Max_seq_len was typically 512. The model learned the positional representations from data.

**Advantages:** Learned encodings can adapt to the data. They learn the most useful position representations.

**Limitations:** If you train on 512 positions, you can only handle 512 tokens at inference. Extrapolation is impossible — positions `512+` have no learned embedding.

Fine-tuning on longer sequences, the model learns new embeddings for the new positions. But the quality is often worse than if the model had been trained on long sequences from the start. The positional encoding was trained on a specific length distribution. Changing the distribution changes the learned representations, which can hurt performance on the original distribution.

Learned positional embeddings worked for fixed-length tasks. They didn't work for "handle arbitrary length" tasks. And the trend was toward arbitrary length. Researchers needed something that could **extrapolate**.

---

## Step 2: ALiBi — Linear Biases (2021)

Press, Xie, and others at Allen AI published "Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation" in 2021. The approach was radically different: instead of encoding position into the inputs, encode position into the **attention scores**.

```python
# ALiBi:
for each head h:
    m_h = 2^(-h/8)  # slope, different per head
    attention_scores[i, j] = Q[i] @ K[j] - m_h * |i - j|
    attention_weights = softmax(attention_scores, axis=-1)
```

No positional embeddings at all. Instead, each attention head applies a **linear penalty** based on the absolute distance between positions. Head 1 has a steep slope (strong position-dependence). Head 8 has a shallow slope (weak position-dependence).

**Why it works:** The linear penalty means attention naturally decays with distance. Nearby tokens attend more. Distant tokens attend less. The decay rate is different per head, allowing the model to learn different positional sensitivities.

**Why it extrapolates:** The penalty is based on `|i - j|`, not on `i` or `j` individually. If the model has seen sequences up to position 2048, it knows what a distance of 100 looks like. At inference, a distance of 100 at position 3000 is the same distance of 100 at position 100. The model can generalize.

ALiBi was a breakthrough. It was simple. It extrapolated well. And it required no parameters. Several models (including PaLM and Falcon) adopted ALiBi.

**Limitations:** ALiBi's linear penalty is one specific function. It works, but it's not optimal for all tasks. And ALiBi's extrapolation is **relative** — it works for distances the model has seen, but it doesn't inherently understand absolute position. For some tasks (like "find the token at position 500"), this matters.

---

## Step 3: RoPE — Rotary Positional Embedding (2021)

Su, Ahmed, Lu, Wang, and others at UCLA published "RoFormer: Enhanced Transformer with Rotary Position Embedding" in March 2021. RoPE was the encoding that won.

### How RoPE Works

Instead of adding position as a fixed vector or bias, RoPE **rotates** the query and key vectors by position-dependent angles. The rotation is different for each dimension pair.

```python
# RoPE, conceptually:
for each position pos:
    for each dimension pair (2i, 2i+1):
        theta_i = 10000^(-2i/d_model)  # frequency
        m = pos * theta_i  # rotation angle

        # Rotate query and key by angle m in the (2i, 2i+1) plane:
        Q_rotated[2i]   = Q[2i] * cos(m) - Q[2i+1] * sin(m)
        Q_rotated[2i+1] = Q[2i] * sin(m) + Q[2i+1] * cos(m)
        
        K_rotated[2i]   = K[2i] * cos(m) - K[2i+1] * sin(m)
        K_rotated[2i+1] = K[2i] * sin(m) + K[2i+1] * cos(m)

# Then compute attention as usual:
attention(Q_rotated, K_rotated, V)
```

The key insight: rotating both Q and K by position-dependent angles means the **dot product `Q @ K^T` depends only on the relative position `i - j`, not on `i` or `j` individually. The rotation "baked" the relative position into the attention score.

### Why RoPE Won

Three properties made RoPE the dominant choice:

1. **Relative position:** The dot product inherently captures relative distances. This is what attention should do — know how far apart two tokens are, not where they are absolutely.

2. **Extrapolation:** RoPE's rotation angles are continuous functions of position. The model has seen rotations at angles 0..2048*theta. At inference, rotations at angles 2049*theta and beyond are just further along the same continuous function. The model can extrapolate, though not perfectly — the angles keep increasing, and eventually the rotations cycle. But this cycling is slow enough that it works for sequences up to ~4x training length.

3. **No parameters:** Like ALiBi, RoPE requires no learnable parameters. The rotation is a fixed function. No fine-tuning needed.

RoPE is used by LLaMA, Falcon, Qwen, Mistral, and most other modern LLMs. It's become the default.

**Limitations:** RoPE's extrapolation is not perfect. Beyond ~2x training length, performance degrades. The rotation angles at very large positions are different from anything seen at training time. The model hasn't learned what those rotations mean. Subsequent work addressed this through **interpolation** and **extrapolation-aware training**.

---

## Step 4: NTK-Aware Scaling & YaRN (2023-2024)

The next wave of positional encoding research focused on **extrapolation**. The goal: train on sequences of length `L`, but work at inference on sequences of length `k*L`.

### NTK-Aware Interpolation

The term "NTK" comes from the Neural Tangent Kernel literature (Jacot et al., 2018). In the positional encoding context, the idea is to **interpolate** the rotation frequencies: instead of using `10000^(2i/d_model)` as the base frequency, use a **scaled** base that compresses the frequency spectrum.

```python
# Original RoPE:
theta_i = 10000^(-2i/d_model)

# NTK-Aware (scale by factor s):
theta_i = (10000 * s)^(-2i/d_model)
# where s = L_infer / L_train
```

By scaling the base frequency, the rotation angles at `L_infer` match the angles the model saw at `L_train`. The model thinks it's seeing sequence of length `L_train`, but it's actually seeing `L_infer`. It's "thinking" it's at position `i / s`, not position `i`.

This works. It's simple. It's effective for moderate extrapolation (2x, 4x). It's been used in LLaMA-derived models to extend context length without retraining.

### YaRN — Yet another RoPE extensioN

Peng, Zhang, and Huang published "YaRN: Efficient Context Window Extension of Large Language Models" in April 2023. YaRN combines NTK-aware interpolation with **dynamic frequency capping**.

The idea: low frequencies (high dimensions) are good for fine-grained position info. High frequencies (low dimensions) are good for fine-grained info. For long sequences, you want more low-frequency info and less high-frequency info. YaRN **caps** the maximum frequency:

```python
# YaRN:
for each dimension i:
    theta_i = min(original_theta_i, max_theta)
    # Cap at max theta, to reduce high-frequency content
```

This makes the positional encoding smoother. Smoother means more extrapolatable. The model sees fewer rapid fluctuations in position information, so it can generalize to unseen positions more easily.

YaRN has been adopted by LLaMA-hermes models. It's the standard approach for extending context without full retraining.

---

## Step 5: LongRoPE & UniPELT (2024)

As context lengths pushed toward 256K and beyond, two approaches emerged:

### LongRoPE

LongRoPE (Liu et al., 2024) is a variant of RoPE that uses **different base frequencies** for different layers of the model. Early layers use higher frequencies (local context). Later layers use lower frequencies (global context).

The intuition: in a deep model, early layers capture local structure (syntax, word-level relationships). Later layers capture global structure (discourse, document-level relationships). Positional encoding that varies by layer is more appropriate.

LongRoPE has shown strong extrapolation results for sequences up to 1M tokens. It's used in some long-context models.

### UniPELT — Unified Position Encoding Length Tuning

Hao et al. (2024) proposed UniPELT, a method to extend context length with **minimal fine-tuning**. Instead of retraining the entire model, UniPELT only fine-tunes the positional encoding while freezing the rest of the model.

Key insight: the attention weights are already good. The model already knows how to attend. The **what** is right. The **position** encoding is the only thing that needs adjustment. By fine-tuning just the positional encoding — keeping the rest of the model frozen — you can extend context with a fraction of the compute.

UniPELT requires ~3 days on 2x A100s, compared to weeks for full retraining.

---

## The Context Length Race

Here's where the numbers lived. The context length race accelerated from 2022 onward. The goal: handle longer sequences without retraining.

```
2017: Transformer — 512 tokens (sine-cosine)
2018: GPT-2 — 1024 tokens (learned embeddings)
2019: BERT — 512 tokens (learned embeddings)
2021: T5-11B — 4096 tokens (learned, interpolated)
2022: Claude 1 — 100K tokens (novel position scheme, proprietary)
2023: LLaMA-2 — 4096 tokens (RoPE, NTK-aware to 8K/32K)
2023: Yi-34B — 4096 tokens (RoPE, YaRN to 32K/64K)
2024: Llama-3 — 8192 tokens (RoPE, NTK-aware to 128K)
2024: Qwen2.5-72B — 128K tokens (RoPE, Long context)
2024: Yi (01-25): Mistral Large — 128K tokens (ALiBi + RoPE hybrid)
2025: Llama-3.1 — 128K tokens (RoPE, NTK-aware)
2025: Llama-3.3 — 128K tokens, same architecture
2025: Various proprietary models — 1M+ tokens context
```

The acceleration was driven by three factors:

1. **Hardware:** GPUs got bigger. vRAM increased. KV-cache could be larger.
2. **Data:** Web data grew. Longer documents became available. Longer context enabled more of it.
3. **Benchmarks:** RULER (Hsieh et al., 2024) and HELMET gave us ways to measure long-context abilities. The metrics drove the race.

Our vLLM setup configures `--max-model-len 262144` — exactly 256K tokens. This is 2^18. A power of 2. Not coincidentally. Memory allocation, cache management, and attention computation.

---

**🕳️ Technical Rabbit Hole — The Complex Number Connection in RoPE**

RoPE is often explained as "rotating vectors in 2D planes." That's accurate. But there's a deeper mathematical structure.

The rotation pair `(2i, 2i+1)` can be viewed as a **complex number**:

```
z = x + iy  where x = Q[2i], y = Q[2i+1]
```

Rotating by angle `m`:

```
z_rotated = z * exp(i * m) = z * (cos(m) + i * sin(m))
```

This is just complex multiplication. The query at position `pos` is the complex representation of the original vector, multiplied by `exp(i * pos * theta)`.

The key property: the **dot product** of two rotated queries Q_i and Q_j becomes:

```
(Q_i * exp(i * i * theta)) · (Q_j * exp(i * j * theta))
= Q_i · Q_j * exp(-i * (i - j) * theta)
= Q_i · Q_j * exp(i * (j - i) * theta)
```

The real part of this product depends only on `j - i`. The relative position. The absolute positions `i` and `j` cancel out.

This is why RoPE works. The rotation in the complex plane makes the dot product a function of relative position. It's not an engineering hack. It's a consequence of how complex numbers multiply.

The "frequency" `theta_i = 10000^(-2i/d_model)` determines the rotation speed. Low dimensions (small `i`) rotate slowly — they capture long-range position relationships. High dimensions (large `i`) rotate quickly — they capture fine-grained, short-range relationships. The 10000 base is a hyperparameter that controls the frequency range.

---

**📡 Industry Pulse — The Context Length Race**

The context length race became a marketing arms race. The numbers grow faster than the underlying technology justifies:

**2023-2024:** Models claimed 128K context. Benchmarks showed they were good at "finding a needle in a haystack" for sequences up to ~32K, but performance degraded sharply beyond that.

**2024-2025:** Models claimed 256K context. Benchmarks improved, but the pattern held: strong within ~2x training length, degraded beyond. Models that were "trained" on 8192 tokens could handle ~16K-32K well, but 128K was a stretch.

**The numbers are aspirational, not accurate. A model that "supports 256K context" can technically process 256K tokens. But how well it handles information at position 200K when prompted at position 255K is a different question. That's exactly what HELMET and RULER measure.

The race continues. 1M+ token contexts are being claimed. Whether the models can actually **use** that context well remains the open question.

---

**📊 Real-World Numbers — Our vLLM Config**

```
--max-model-len 262144
```

That's 256K tokens. Our HELMET benchmark runs at this length. The model has been trained on sequences up to 8192 tokens. With RoPe + NTK-aware scaling, it can handle sequences up to ~32K well. The HELMEM tests push to 256K to see where the **actual recall** breaks down.

The numbers we've seen: at 256K, the model's ability to retrieve specific facts from the context window is significantly degraded. At 8192, it's near perfect. At 65536, it's in between. The degradation is gradual, not abrupt. And it varies by model, by position encoding, and by the specific HELMET task.

This is the positional encoding problem, in practice. The theory says it should extrapolate. The reality says it **degrades**. The gap between theory and practice is where our benchmark pipeline exists.

---

## Why This Matters for Our Benchmarks

Here's the direct connection to our work. RULER (Hsieh et al., 2024) tests long-context abilities at different sequence lengths. The test is designed to measure whether the model can handle sequences longer than it was trained on.

RULER's "Needle in a Haystack" test — insert a fact at position `p` in a sequence of length `L`, then ask the model to retrieve it — directly tests positional encoding extrapolation. If the model has strong positional encoding, it can retrieve the fact regardless of position. If the positional encoding has degraded, the model can't retrieve.

HELMET uses a similar principle, but with more nuance. Instead of a single fact, HELMET tests retrieval of entities, facts, and reasoning across long sequences. The retrieval rate at 256K context — our 0.25 vs 1.0 result from Book I — is a direct measurement of how well the positional encoding is working at that length.

When we saw 0.25 recall at 256K, that wasn't a "bug" in the model. It was the positional encoding doing what positional encodings do at extreme extrapolation: **gradually losing precision**. The model still has access to the information through attention. The attention weights are just less focused. The model is looking at the right position, but the signal is weaker.

This is not a fixable problem. It's the fundamental limitation of current positional encoding approaches. The only solution is to train on longer sequences, which requires more data and more compute, which drives the arms race.

---

## Cross-Links

- See [Chapter 29](book_IV_ch29_transformer_paper.md) for the original sine-cosine encoding
- See [Chapter 21](book_III_ch21_long-context_benchmarks.md) for how RULER and HELMEM test positional encoding extrapolation
- See [Chapter 1](book_I_ch01_the_bug.md) for the 0.25 recall result that motivated this investigation
- See [Chapter 13](book_III_ch13_kv_cache_management.md) for how KV-caching interacts with long context windows
- See [Chapter 31](book_IV_ch31_scaling_laws.md) for how scaling models affects positional encoding

## References

- Vaswani, A., et al. (2017). "Attention Is All You Need." *NeurIPS*.
- press, S.X., et al. (2022). "Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation." *ICLR*.
- Su, J., Ahmed, A., Lu, Y., et al. (2021). "RoFormer: Enhanced Transformer with Rotary Position Embedding." *arXiv*.
- Peng, B., et al. (2023). "YaRN: Efficient Context Window Extension of Large Language Models." *arXiv*.
- Liu, S., et al. (2024). "LongRoPE: Extending Context Window with RoPE." *arXiv*.
- Hao, S., et al. (2024). "UniPELT: Unified Position Encoding Length Tuning." *arXiv*.
- Hsieh, C.-P., et al. (2024). "RULER: What's the Real Context Size of Your Model?" *arXiv*.

