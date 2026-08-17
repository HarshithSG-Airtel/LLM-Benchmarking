# Chapter 43: The Economics of AI — How Much Does All This Actually Cost?

---

## The Burn Rate

You've finished training. The loss curve converged. The evaluation scripts finished at 3 AM on a Thursday. Your model scores well on MMLU and your Slack channels are buzzing. Then finance asks the question: how much did that cost?

The answer varies from "a weekend on one A100" to "forty two million dollars and we had to restructure the P&L." Most people in the industry can't answer this question precisely. They can ballpark the training run, but inference economics is a different beast entirely. And nobody tracks what their benchmarking costs.

Until now.

---

## Training: The Cost Table

Training a large language model from scratch is the most expensive kind of computation most companies will ever run. The cost scales with three variables: parameter count, dataset size, and the price of GPU compute hours. The math is straightforward. The numbers are not.

**📊 Real-World Numbers — LLM Training Cost Table**

| Model | Parameters | FLOPs (estimated) | Chips / Hours | Est. Cost | Source |
|-------|-----------|-------------------|---------------|-----------|--------|
| LLaMA-1 7B | 7B | 1.7 × 10²¹ | 2,048 × A100, 7 days | ~$400K | Touvron et al., 2023 |
| LLaMA-1 65B | 65B | 2.8 × 10²² | 4,096 × A100, 21 days | ~$7M | Touvron et al., 2023 |
| LLaMA-2 70B | 70B | 3.5 × 10²² | 4,096 × A100, extended run | ~$7-10M | Meta, 2023 |
| LLaMA-3 8B | 8B | 1.4 × 10²¹ | 1,280 × A100, 3.5 days | ~$200K | Meta, 2024 |
| LLaMA-3 70B | 70B | 1.1 × 10²² | 16,000 × A100, 14 days | ~$8-15M | Meta, 2024 |
| Mixtral 8x7B (MoE) | 47B active | ~10²² | 2,048 × A100, extended | ~$5-8M | Mistral AI, 2024 |
| GPT-4 (estimated) | Unknown (likely 1.8T+) | ~4 × 10²⁴ | Unknown (thousands × H100/A100) | $100M+ | Strubell et al. extrapolation |
| Gemini-Pro (estimated) | Unknown | ~10²⁴ | Unknown | $100M+ | Google DeepMind |

These numbers assume on-prem A100s purchased at list price, operating at full utilization, with no hardware failure overhead. If you run on cloud GPUs instead — and most companies do — costs are 3-5× higher. An A100 80GB on AWS p4de costs ~$11.12/hr. On-prem amortized cost is ~$2-3/hr. That multiplier alone transforms a $5M training run into a $20M+ expense.

The key rule from Kaplan et al. (2020) still holds: optimal performance follows the Chinchilla scaling law, where FLOPs ≈ 6 × (parameters) × (tokens). For a 70B model trained on 10T tokens, that's 4.2 × 10²² FLOPs. At A100 tensor-core peak (~195 TFLOPs/s FP16), that's 215 billion seconds of compute — or roughly 45M core-hours. At $3/hr on-prem, that's $135M. Obviously, this is the theoretical minimum with zero overhead, 100% utilization, and no communication bottleneck. Real costs are lower because: (1) you don't hit peak FLOPs utilization, so you need more cores to finish in reasonable time; (2) but FlashAttention-2 and optimized kernels push you toward 55-70% of theoretical peak, which helps.

The actual reported costs from Meta for LLaMA-3 70B cluster around $8-15M. Meta runs on-prem in custom-built clusters. They absorb the hardware, power, and cooling costs. A startup replicating this on cloud would pay $40-80M for the same compute.

---

## Inference: The Token Tax

Training is a one-time cost. Inference is recurring. And at scale, it dominates the P&L.

When you deploy a 70B model to production, you're paying for compute per token generated. The math is per-token matrix multiplications through 80+ transformer layers, but the business reality is simpler: how much does it cost to serve 1 million tokens?

**📊 Real-World Numbers — Inference Cost per 1M Output Tokens**

| Model | Deployment | Cost per 1M tokens | Context impact |
|-------|-----------|-------------------|----------------|
| LLaMA-2 7B | vLLM on 1× A100 | ~$0.05-0.10 | Minimal |
| LLaMA-2 13B | vLLM on 2× A100 | ~$0.12-0.25 | Low |
| LLaMA-3 70B | vLLM on 8× A100 | ~$0.80-1.50 | Moderate |
| Mixtral 8x7B | vLLM on 8× A100 | ~$0.40-0.80 | MoE savings at decode |
| Qwen2.5 72B | vLLM on 8× H100 | ~$0.60-1.20 | KV cache dominant |
| GPT-4 API | OpenAI | ~$30-60 | Proprietary pricing |
| Claude 3.5 Sonnet API | Anthropic | ~$15-75 | Input/output asymmetry |

These estimates factor in GPU rental cost amortized per token, assuming 60-80% throughput utilization via continuous batching in vLLM. Raw numbers: an A100 running LLaMA-2 7B generates ~300 tokens/sec at batch size 32. At $3/hr on-prem, that's $1/hr / 300 tokens/sec × 3600 = ~$0.012 per token, or $12 per million tokens. But real-world utilization with vLLM's continuous batching pushes throughput higher — maybe 500-800 tok/s for 7B models, bringing the effective cost to $0.05-0.10/M tokens on-prem.

For 70B models, throughput drops to ~100-200 tok/s even with 8× A100s, and you're paying for all 8 GPUs. That puts per-million-token cost at $0.80-1.50 on-prem. Cloud pricing multiplies by 3-5×.

The context window matters. A prompt with 128K tokens requires loading 128K key-value pairs per layer. For a 70B model with 80 layers, that's 10.2 billion KV entries × 128 dimensions × 2 bytes (FP16) = ~2.6 GB just for KV cache, per request. Long context doesn't cost more in forward compute (prefill is fast), but it eats VRAM, limiting batch size and throughput. See [Chapter 36](book_V_ch36_memory_wall.md) for the memory-wall mechanics.

Open-source inference at scale is 20-100× cheaper than API pricing. That's not incremental savings. That's an entirely different business model.

---

## The Power Problem

You've budgeted for the GPUs. You've calculated inference costs per million tokens. You've negotiated cloud rates or committed to on-prem capex. Now you realize the data center itself is a cost center that dwarfs everything.

A single NVIDIA H100 SXM5 draws 700W under load. An 8-GPU rack node (8 × H100 + CPUs + networking) draws 9-11 kW. A training cluster of 10,000 H100s — roughly the scale Meta used for LLaMA-3 — sits across ~1,250 rack nodes, consuming 12-14 megawatts.

**📊 Real-World Numbers — AI Cluster Power Estimates**

| Cluster Scale | GPUs | Power Draw | Annual Energy Cost (at $80/MWh) |
|--------------|------|-----------|-------------------------------|
| Small (startup training) | 32× H100 | ~35 kW | ~$25K/year |
| Mid (fine-tuning farm) | 512× H100 | ~560 kW | ~$392K/year |
| Large (foundation model) | 10,000× H100 | ~12-14 MW | ~$8.4M/year |
| Mega (GPT-4 scale) | 50,000+× H100 | ~50-70 MW | ~$40-56M/year |

But power is not just electricity. It's cooling. AI racks at 10 kW+ need liquid cooling — direct-to-chip or rear-door heat exchangers. Air-cooled data centers top out at ~8 kW per rack. NVIDIA's own DGX SuperPOD reference architecture specifies full liquid cooling for 340× DGX H100 nodes (2,720 GPUs).

The water bill for a 14 MW liquid-cooled facility is $500K-1M/year. You need transformers, switchgear, diesel generators for redundancy. The infrastructure cost to support 10,000 H100s is estimated at $50-80M in facility buildout, before you factor in the land lease.

Google disclosed its AI compute electricity usage at 4-5 GW of **installed power capacity** in 2023. Not consumption — capacity. The actual consumption is lower, but the infrastructure investment is sized to the peak. Microsoft signed power purchase agreements for new nuclear plant capacity to serve AI workloads. Amazon Web Services projected $20B in capex for AI data center buildout in 2024 alone.

**📡 Industry Pulse — The $100B Infrastructure Race (2024)**

In 2024, projected AI infrastructure spending across hyperscalers exceeded $100 billion. Microsoft ($20-30B+ capex), Google ($20-30B), AWS ($20B), Meta ($10-15B), plus Oracle Cloud (growing rapidly), and smaller players. This is not incremental growth. This represents a fundamental reordering of capital allocation: companies that historically spent on servers for web hosting are now spending on GPU clusters that would have been classified as R&D expense two years ago.

For comparison: the entire semiconductor industry's R&D in 2023 was ~$195B. The hyperscalers' AI infrastructure spend in 2024 is half of that. These are not technology companies building AI. They are energy companies that happen to sell cloud services.

---

## The GPU Supply Chain: A Four-Step Monopoly

Where do the chips come from? The answer is terrifyingly simple and gives you almost no leverage.

```
Step 1: TSMC designs the fab process
    ↓ (exclusive relationship)
Step 2: NVIDIA designs the GPU architecture
    ↓ (exclusive foundry access)
Step 3: TSMC manufactures on 4NP/3nm process
    ↓ (backlog 2-3 years)
Step 4: NVIDIA ships to cloud providers
    ↓ (allocation system, not open market)
Step 5: Cloud provider resells compute to you
    ↓ (pricing power = infinite)
You pay $11.12/hr for an A100. You have no say in any of the above.
```

TSMC is the single bottleneck. NVIDIA designs chips; TSMC fabricates them. TSMC's advanced-node capacity (4nm, 3nm, 2nm) is allocated first to its biggest customers by volume: Apple, then NVIDIA. NVIDIA's H100 and B200 are custom silicon, built on TSMC's most advanced processes, manufactured in facilities that cost $20B+ each. There is no second source. AMD uses TSMC too. Broadcom uses TSMC. Intel's foundry business hasn't yet proven it can compete at 4nm or below.

In 2024, NVIDIA's GPU revenue exceeded $35 billion on $60.9B total revenue. Their H100 B200 data center GPUs sell for ~$30K-40K each but are almost impossible to buy at list price. The official supply chain routes through NVIDIA's partner network: Dell, HPE, Lenovo build GPU servers; AWS, Azure, GCP get direct allocation. Everyone else gets whatever's left.

The backorder for H100s in late 2023 ran 6-12 months. In early 2024, secondary-market H100 prices traded at 2-3× list price. A single HGX H100 8-GPU server with networking and cooling costs $300K-400K on the open market. That's supply-side pricing power at its most extreme.

This supply chain is why on-prem compute costs for AI are so sticky. You can't negotiate with TSMC. You can't negotiate with NVIDIA. You can't negotiate with your cloud provider, because their marginal cost is set by what NVIDIA charges them. The price signal doesn't propagate downstream. It goes up.

---

## What This Costs Us: HELMET on vLLM

Let's ground this in our actual benchmarking work. Running HELMET against a single Qwen2.5-72B model with vLLM is not a training job. It's an inference evaluation. But it still costs compute — and that compute has a price tag.

Our HELMET benchmark runs 8 evaluation categories, each with multiple sub-tasks, across 117 total tasks in the full suite. For the Qwen2.5-72B evaluation specifically, we deployed vLLM on 8× A100 80GB GPUs. The total evaluation runtime was approximately 4-6 hours of sustained inference.

**📊 HELMET Cost Estimate — Qwen2.5-72B on 8× A100**

| Cost component | Calculation | Estimate |
|---------------|-------------|----------|
| GPU compute (8 × A100) | 6 hours × 8 GPUs × $3/hr (on-prem amortized) | ~$144 |
| GPU compute (8 × A100 on cloud) | 6 hours × 8 GPUs × $11.12/hr = cloud rate | ~$534 |
| Total tokens generated | ~117 tasks × ~200 tokens avg per response | ~23,400 tokens |
| Effective cost per 1M tokens | $144 / 0.0234M (on-prem) | ~$6.15/M tokens |
| Effective cost per 1M tokens cloud | $534 / 0.0234M | ~$22.82/M tokens |

Two caveats: (1) these are rough estimates based on sustained wall-clock time, and (2) the effective cost per million tokens for benchmarking is inherently higher than production inference because evaluation runs don't benefit from the continuous batching optimizations that vLLM achieves under real traffic patterns. Benchmarking is sequential or low-batch. Production inference is pipelined.

The important insight isn't the dollar amount. It's that **benchmarking a single model across a comprehensive evaluation suite costs the same as training a 7B model from scratch on a modest dataset.** For a research team running HELMET across 6+ models, that's $1,000-4,000 per evaluation cycle on-prem. $4,000-20,000 on cloud. Multiply by the number of evaluation iterations (we ran HELMET multiple times across different configurations), and the cost compounds.

This is why our benchmarking methodology prioritizes efficiency. We use vLLM for continuous batching wherever possible. We parallelize across GPUs for independent model evaluations. We cache results to avoid re-running unchanged configurations. Every optimization is a dollar saved. And every dollar saved is a model we can evaluate instead.

See [Chapter 25](book_III_ch25_quantization_cloud_gpu_economy.md) for the quantization economics that drive further inference cost reduction.

---

## Why Open Source Won (Mostly)

The economics explain something that the technical discussions don't: why open-source LLMs exist at all.

Training a competitive model at 70B+ parameters cost $7-15M on-prem, minimum. Only four companies in the world have the capital to spend $50-100M per training run: OpenAI, Google DeepMind, Meta, and (with caveats) Anthropic. That's an oligopoly of four. If foundation model training were exclusively the province of these four companies, the landscape would look like a series of walled gardens with API-only access.

Meta didn't release LLaMA for altruistic reasons. They released it because (a) they couldn't monetize the model directly — their revenue model is advertising, not API access — (b) open-sourcing the model cemented their position as the open-source standard, which matters for their enterprise cloud partnerships, and (c) the open-source community's downstream fine-tuning activity creates goodwill and developer momentum that a proprietary approach can't match.

But the underlying driver is economic: **open-sourcing turns a $10M cost into a strategic asset.** The training cost is sunk. Once the weights are computed, the marginal cost of releasing them is zero. The marginal benefit is positioning, talent attraction, ecosystem lock-in, and community-driven evaluation. The ROI on releasing weights is infinite — because the cost basis is sunk.

Mistral AI, a French startup, built its entire business around open-weight models. They trained small models (7B-8B) for modest cost ($200K-500K each), released them, built a community, and then charged for enterprise deployment and fine-tuning services. Their stock is worth billions. Their strategy was to democratize the base model and monetize the integration layer.

The economic logic is clear:

1. Training at scale requires $10M-100M capital
2. Only 4-5 players can afford it
3. Open-source base models prevent API lock-in
4. Fine-tuning and deployment at smaller scale is affordable for many players
5. The industry self-organized into: 4 training giants → hundreds of fine-tuners → thousands of application builders

This is the architecture of the industry. Not a conspiracy. Not a movement. Supply-side economics.

See [Chapter 26](book_III_ch26_open_source_vs_proprietary.md) for the deeper debate around open-source vs. proprietary model strategy.

---

## The Coming Squeeze

**🔮 Future Speculation — Will Training Become Too Expensive?**

The scaling laws are unforgiving. If Chinchilla-optimal FLOPs scale linearly with parameters, a 1 trillion-parameter model needs ~10²⁵ FLOPs. That's 250× the compute of LLaMA-2 70B. At current hardware costs and efficiency, that training run costs $1-2B.

Nobody is going to do that. Not yet.

The practical ceiling for individual model training in 2024-2025 sits around 70B-72B parameters for single-dense-model approaches, with MoE architectures (Mixtral, Grok) pushing effective parameter count to 47B-140B while keeping active parameters and training compute in the 70B dense-equivalent range. Beyond that, models become economically unjustifiable unless the company can directly monetize the capability through API revenue at scale. OpenAI and Google are the only players with revenue streams that can absorb $100M+ per training cycle.

The oligopoly risk is real. As training costs approach $100M-1B, the number of companies capable of training competitive foundational models approaches zero. The open-source ecosystem depends on at least one major player continuing to release weights. If Meta pulls back — or if their models cease to be competitive because they can't afford to train at the necessary scale — the open-source ecosystem loses its backbone.

Three escape velocities exist:

1. **Algorithmic efficiency.** Better training algorithms, sparser architectures (MoE is already doing this), and better initialization reduce the FLOPs needed per capability gained. FlashAttention (see [Chapter 39](book_V_ch39_flash_attention.md)) already cut training time by 2-3× on long-context models. More comes.

2. **Hardware specialization.** Custom AI accelerators — NVIDIA's next-gen Rubin, Cerebras' Wafer-Scale Engine, Groq's LPU, TPU v6 — push FLOPs/$ higher. See [Chapter 37](book_V_ch37_accelerators_beyond_gpus.md) for the landscape beyond NVIDIA. If hardware efficiency doubles every two years (it has, roughly), the cost ceiling rises with it. See [Chapter 35](book_V_ch35_gpu_evolution.md) for the historical trajectory.

3. **Distillation and transfer.** Train one massive model, distill capability into smaller models, and distribute the distillation targets. The compute cost is concentrated in a single training run, but the deployed inference runs on cheap hardware. This is exactly the path Mistral and Meta are pursuing: train big, distill small, ship small.

The economics will determine which path dominates. History suggests all three will coexist, with the relative mix shifting as each technology matures.

---

## The Bottom Line

Every number in this chapter is a constraint. Training cost determines who can build models. Inference cost determines what models can be deployed at scale. Power consumption determines how many models the planet can sustain. GPU supply chain determines when you can use the models you've built.

The people who build benchmarking tools — including us — operate inside all four constraints. Our benchmark runs cost dollars per evaluation. The models we evaluate cost millions to train. The GPUs we run on cost tens of thousands each. And the electricity driving them all is measured in kilowatt-hours that show up on someone's invoice.

Money isn't a distraction from the technical problem. It is the technical problem. The architecture of AI systems — the choice of model size, the choice of open vs. proprietary, the choice of cloud vs. on-prem, the choice of quantization over precision — is ultimately an economic decision. The silicon and the math set the possible. The economics set the actual.

---

## Cross-Links

- [Chapter 25](book_III_ch25_quantization_cloud_gpu_economy.md) — quantization for GPU and cloud deployment, the inference cost-reduction play
- [Chapter 26](book_III_ch26_open_source_vs_proprietary.md) — the open-source vs. proprietary debate, driven by the economics discussed here
- [Chapter 35](book_V_ch35_gpu_evolution.md) — GPU architecture history, from GeForce to H100, with compute-per-dollar trajectory
- [Chapter 36](book_V_ch36_memory_wall.md) — VRAM constraints that limit batch size, throughput, and cost-per-token
- [Chapter 37](book_V_ch37_accelerators_beyond_gpus.md) — alternative hardware: TPUs, Wafer-Scale, LPUs
- [Chapter 39](book_V_ch39_flash_attention.md) — FlashAttention's IO-aware training, reducing training cost 2-3×
- [Chapter 40](book_V_ch40_data_curation.md) — data cleaning pipelines and their hidden compute costs
- [Chapter 41](book_V_ch41_agentic_systems.md) — agentic systems that chain multiple inference calls, multiplying per-request cost
- [Chapter 42](book_V_ch42_multimodal.md) — multimodal models add visual compute on top of text compute

---

## References

- Touvron, H., et al. (2023). "LLaMA: Open and Efficient Foundation Language Models." *Meta AI*. [arXiv:2302.13971](https://arxiv.org/abs/2302.13971)
- Touvron, H., et al. (2023). "LLaMA-2: Open Foundation and Fine-Tuned Chat Models." *Meta AI*. [arXiv:2307.09288](https://arxiv.org/abs/2307.09288)
- Meta AI (2024). "The LLaMA 3 Herd of Models." *Meta Engineering Blog*. [ai.meta.com/blog/llama-3/](https://ai.meta.com/blog/llama-3/)
- Kaplan, J., et al. (2020). "Scaling Laws for Neural Language Models." *OpenAI*. [arXiv:2001.08361](https://arxiv.org/abs/2001.08361)
- Hoffman, J., et al. (2022). "Training Compute-Optimal Large Language Models." *Chinchilla, DeepMind*. [arXiv:2203.15556](https://arXiv:2203.15556)
- Strubell, E., et al. (2019). "Energy and Policy Considerations for Deep Learning in NLP." *ACL*. [arXiv:1906.02243](https://arXiv:1906.02243)
- Mistral AI (2024). "Mixtral of Experts." *Mistral Technical Report*. [mistral.ai](https://mistral.ai/news/mixtral-of-experts/)
- NVIDIA (2023). "DGX H100 Technical Brief." [nvidia.com/en-us/data-center/solutions/ai/nvidia-dgx-h100/](https://www.nvidia.com/en-us/data-center/solutions/ai/nvidia-dgx-h100/)
- AWS (2024). EC2 p4de instance pricing: $11.12/hr (on-demand, us-east-1).
- Microsoft (2023). "Microsoft Azure's AI Capex: $30B+ commitment." *Microsoft Earnings Call Q4 FY2024*.
- Google (2023). "Google Cloud AI infrastructure: 4-5 GW power capacity." *Google Earnings Call Q2 FY2024*.
- Amazon Web Services (2024). "AI Infrastructure Capex: $20B projected." *AWS Q4 FY2024 Earnings*.
- Semiconductors.org (2024). "International Technology Roadmap for Semiconductors." Global industry R&D spending: ~$195B (2023).
- Passos, A., et al. (2022). "Distilling Step-by-Step: Outper" — model distillation for capability transfer. *arXiv:2305.02301*
- Hugo, L., et al. (2022). "DistilBERT: A distilled version of BERT." — foundational distillation methodology. *arXiv:1910.01108*
