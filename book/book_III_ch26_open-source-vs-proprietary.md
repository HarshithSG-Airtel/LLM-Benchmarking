# Chapter 26: Open-Source vs Proprietary

---

## The Great Divide

The AI industry is split into two camps:

**Open-source:** LLaMA family, Mistral, Qwen, DeepSeek, Falcon. Models released with weights. Anyone can download, fine-tune, serve, or inspect.

**Proprietary:** GPT-4, Claude, Gemini. Models released as APIs. Nobody sees the weights. You can't inspect them. You can't fine-tune them. You can pay to use them.

Both camps produce excellent models. Both camps have advantages. The choice between them is the most consequential decision an AI team makes.

---

## Why Open-Source?

**Transparency:** You can inspect the model weights. You can see the tokenizer. You can reproduce results. No black box.

**Fine-tuning:** You can adapt the model to your domain. LoRA, QLoRA, full fine-tuning — all options available.

**Cost control:** Serve the model on your own hardware. No per-token fees. Predictable costs.

**No rate limits:** Your own server, your own throughput. No API limits, no quotas.

**Community:** HuggingFace Hub has hundreds of fine-tuned models, LoRA adapters, and datasets. The ecosystem is rich.

---

## Why Proprietary?

**Performance:** GPT-4 and Claude lead on most benchmarks. The proprietary models are the best.

**Reliability:** OpenAI, Anthropic, and Google have robust infrastructures. 99.9% uptime. Support. SLAs.

**No maintenance:** You don't manage hardware. You don't update CUDA. You don't debug vLLM OOM errors.

**Safety:** Proprietary models implement content filtering, refusal systems, and responsible AI practices.

**Latest features:** Function calling, JSON mode, structured generation — proprietary APIs add features faster than open-source implementations.

---

## The Licensing Wars

Licensing has become a battleground:

**Meta's LLaMA license:** Permissive but restrictive. Free for research and use under $7M revenue. Requires attribution. Meta can revoke the license.

**Mistral's Apache 2.0:** Fully permissive. Use however you want. No revenue cap. The most open license among major model releases.

**Qwen's Apache 2.0:** Same as Mistral. Fully open.

**DeepSeek's MIT:** Fully permissive. Open for research and commercial use.

The license determines who can use the model and how. Apache 2.0 is the gold standard — it allows commercial use without restrictions. Meta's custom license is more restrictive, which some companies find problematic. Our project uses models with permissive licenses (Qwen, DeepSeek, our custom Ornith model).

---

## Why Open-Source Matters for Benchmarking

Benchmarking requires reproducibility. You need to know what model you're running, what the weights are, what the tokenizer is. Proprietary models are black boxes — you can benchmark their outputs, but you can't inspect their internals.

Our project benchmarks open-source models exclusively:
- **Ornith-1.0-35B:** Our custom model.
- **Qwen/Qwen3.6-35B-A3B:** Qwen's mixture-of-experts model.
- **Qwen/Qwen3.6-27B:** Qwen's 27B dense model.
- **tiiuae/Falcon-H1R-7B:** Falcon's 7B reasoning model.

All are open-weight. All can be inspected, fine-tuned, and evaluated transparently.

---

## The Models in Our Setup

From VLLM_Hosting_Commands.md:

```bash
vllm serve deepreinforce-ai/Ornith-1.0-35B \
    --served-model-name Ornith-1.0-35B \
    --tensor-parallel-size 1 \
    --max-model-len 262144 \
    --kv-cache-dtype fp8

vllm serve Qwen/Qwen3.6-35B-A3B \
    --served-model-name Qwen3.6-35B-A3B \
    --max-model-len 262144 \
    --kv-cache-dtype fp8 \
    --enable-auto-tool-choice --tool-call-parser qwen3_xml

vllm serve Qwen/Qwen3.6-27B \
    --served-model-name Qwen3.6-27B \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder

vllm serve tiiuae/Falcon-H1R-7B \
    --served-model-name Falcon-H1R-7B \
    --enable-auto-tool-choice --tool-call-parser hermes
```

Each model serves on the same vLLM infrastructure, same vRAM, same benchmark pipeline. The only difference is the weights. This consistency is critical for fair comparison.

---

**📡 Industry Pulse — Meta's Open-Sourcing Strategy**

Meta releases Llama models with increasing frequency: Llama-2 (2023), Llama-3 (2024), Llama-3.1 (2024), Llama-3.2 (2025). Each release is larger, more capable, and more permissively licensed.

The strategy is clear: Meta doesn't sell models. Meta sells ads. Llama is a marketing tool that drives ecosystem adoption to Meta's cloud platform (Meta AI Cloud). The open-source model is the lead magnet; the cloud is the revenue.

This is the same playbook as Android: give away the operating system, make money on the app store and ads. Meta's Llama strategy is "give away the model, make money on inference hosting."

---

**👤 The Human Story — Mistral AI**

Mistral AI was founded in 2023 in Paris by a tiny team: Arthur Mensch (ex-Google DeepMind), Timothée Lacroix (ex-Meta), Guillaume Lample (ex-Facebook Research), and Alexandre Sablayrolles (ex-Meta). They raised $100 million and released Mistral-7B, which outperformed many models 5× its size.

The thesis was clear: open-source models could compete with proprietary models if trained efficiently. Mistral-7B used group-query attention (GQA), sliding window attention (SWA), and careful data curation. The result: a 7B model that outperformed Llama-2-13B.

By 2026, Mistral is a top-tier AI company with 100+ employees. Their models (Mistral-7B, Mistral Small, Mistral Large) are among the most downloaded on HuggingFace. The tiny French startup proved that open-source can compete at the highest level.

---

**🕳️ Technical Rabbit Hole — The HuggingFace Hub**

The HuggingFace Hub is the "GitHub of AI." It hosts 100K+ models, 100K+ datasets, and thousands of demo Spaces. Every model on the Hub is searchable, downloadable, and deployable.

The model card is a key feature. Each model has a README with:
- Training data sources
- Benchmark scores
- Usage example
- License information
- Ethical considerations

The Hub democratizes model access. You can download a 7B model or a 70B model with one command. You can fine-tune it, evaluate it, deploy it. The infrastructure that makes open-source models accessible is as important as the models themselves.

---

## What Comes Next

Book III is complete. We've traced the bug from the evaluation pipeline outward to KV-cache, quantization, speculative decoding, vLLM architecture, tokenization, chat templates, benchmarks, RLHF, the cloud GPU economy, and the open-source ecosystem.

Book IV pivots to the transformer revolution. Chapter 27 begins with pre-transformer ML — perceptrons, RNNs, CNNs, and the road to attention. Chapter 29 is the core transformer chapter: Vaswani et al.'s "Attention Is All You Need," line by line.

---

## References

- Meta LLaMA licensing — llama.meta.com
- Mistral Apache 2.0 — github.com/mistralai
- Qwen Apache 2.0 — github.com/QwenLM
- DeepSeek MIT — github.com/deepseek-ai
- VLLM_Hosting_Commands.md — our model serving configurations
- SESSION_CONTEXT.md — model list and vLLM configuration
- HuggingFace Hub — huggingface.co
- Chapter 5 — Defense-in-depth and pipeline integrity
- Chapter 6 — Dual-actor anti-pattern and single-owner invariant
