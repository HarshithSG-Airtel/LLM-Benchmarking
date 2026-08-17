# Chapter 31: Scaling Laws

---

## The Empirical Regularity

Train a neural network. Double the number of parameters. The loss goes down. Double the amount of training data. Loss goes down. Double the compute budget. Loss goes down.

Nobody expected these relationships to follow clean mathematical curves. They should be messy. Neural networks are famously non-linear, unpredictable, and sensitive to initialization. Small changes in architecture, data, or optimization should produce unpredictable results.

But in 2020, Kaplan, McCandlish, Henighan, Brown, Chess, Child, Gray, Radford, Wu, and Le at OpenAI published "Scaling Laws for Neural Language Models." They trained transformer language models at **15 different sizes**, from 3 million parameters to 200 million parameters, on multiple datasets, for multiple dataset sizes. They plotted training loss against compute.

The result was a straight line.

```
Loss ∝ Compute^(-α)
```

On a log-log plot, loss vs. compute was a straight line with a negative slope `α ≈ 0.07`. More precisely, each 2x increase in compute reduced perplexity by a constant factor. The relationship held from 3M to 200M parameters. It held across different architectures. It held across different datasets.

This was not just a trend. It was a **law**.

The implications were staggering. If loss decreases predictably with compute, you can predict the performance of a model before training it. You can choose the optimal architecture for your budget. You can answer the question "how big should I make this model?" with mathematics instead of guesswork.

---

## The Three Axes: Parameters, Data, Compute

Kaplan et al. decomposed the scaling law into three independent axes:

### 1. Parameters

```
Loss ∝ N_params^(-α_p)   where α_p ≈ 0.075
```

More parameters → lower loss. The relationship is a power law. Each 10x increase in parameters reduces loss by a constant factor. The effect is strong but diminishing — the first 10x gives more improvement than the second 10x.

**Intuition:** More parameters mean more capacity. The model can represent more complex functions. The relationship to data is not one-to-one — more parameters don't always mean better generalization — but for large models trained on massive data, the trend holds.

### 2. Data (Tokens)

```
Loss ∝ N_tokens^(-α_d)   where α_d ≈ 0.07
```

More tokens → lower loss. Also a power law. Each 10x increase in training tokens reduces loss by a constant factor.

**Intuition:** More data provides more examples. The model sees more of the distribution. It learns more of the patterns. But with enough data, the marginal improvement per additional token diminishes — the new tokens contain less novel information.

### 3. Compute

```
Loss ∝ Compute^(-α_c)   where α_c ≈ 0.07
```

Compute is the product of parameters and data. You can increase compute by making the model bigger, or by giving it more data, or by doing both. The scaling law holds regardless of which axis you increase.

The critical insight: **the total compute budget** matters more than the individual parameters or data size. If you have a fixed compute budget, you can allocate it to parameters, data, or a mix. The scaling laws tell you how to allocate optimally.

---

## The Chinchilla Rules (2022)

Kaplan et al. (2020) focused on the relationship between compute and loss. Hoffmann, Borgeaud, Mensch, Bushman, Barrault, Cavalli, Chen, Friesen, and others at DeepMind (now Google DeepMind) followed up with "Training Compute-Optimal Large Language Models" in March 2022.

The Chinchilla paper trained **16 models** ranging from 7M to 16B parameters. For each model size, they trained on 5 different data sizes (from 5B to 1T tokens). This produced a comprehensive grid of results — 80 different training runs across 16 sizes and 5 data amounts.

The result: the **Chinchilla rules**. Two optimal ratios:

1. **N_tokens = 20 × N_params.** For every parameter in the model, train on 20 tokens.

2. **Compute = 6 × N_params.** The total FLOPs should be 6 times the number of parameters.

These ratios are derived from fitting the scaling law to the Chinchilla data. They're empirical, not derived from theory. But they work. And they have profound implications.

### What This Means in Practice

The Chinchilla rules define a "compute-optimal" training strategy. If you have a fixed compute budget `C`:

```
N_params = C / 6
N_tokens = 20 * N_params = C / 3
```

For example, with a budget of $1 trillion FLOPs:
- **N_params** = 200B / 6 ≈ 33B parameters
- **N_tokens** = 600B tokens

Make the model 33B. Train on 600B tokens. That's Chinchilla-optimal. Deviate from this ratio, and you waste compute.

### The Deviation in Practice

Here's where things get interesting. The field did **not** follow the Chinchilla rules.

After 2022, the trend was: **make the model bigger, give it the same (or less) data per parameter.

- **GPT-3 (2020):** 175B parameters, 300B tokens. Tokens/param ≈ 1.7. Way under-trained by Chinchilla standards.
- **PaLM (2022):** 540B parameters, ~1T tokens. Tokens/param ≈ 1.8. Still under-trained.
- **LLaMA-1 (2023):** 65B parameters, 1.4T tokens. Tokens/param ≈ 21. Close to Chinchilla-optimal.
- **LLaMA-2 (2023):** 70B parameters, 2T tokens. Tokens/param ≈ 28.6. Even better.
- **LLaMA-3 (2024):** 70B parameters, 15T tokens. Tokens/param ≈ 214. Heavily over-trained. Quality over Chinchilla.
- **GPT-4 (2023):** Unknown parameters, unknown data. Rumored to be heavily under-trained (more parameters than Chinchilla-optimal).

OpenAI and Google went bigger. Meta went more data. The question is which approach is better.

The answer depends on what you're optimizing for. If you optimize for **benchmark scores**, under-training (bigger model, less data) can work. Over-sized models have more capacity. Benchmarks measure capacity. Under-trained models have higher benchmark performance.

If you optimize for **generalization and robustness**, over-training (smaller model, more data) is better. Over-trained models have seen more of the distribution. They generalize better. They're more robust to out-of-distribution inputs.

The industry split: OpenAI went huge and under-trained (GPT-3/4). Meta went big and over-trained (LLaMA-3). Both produced strong models. Both had tradeoffs.

---

## The Wall

Scaling laws hold — but do they hold forever?

At some point, the relationship breaks. The loss stops decreasing. Performance plateaus. The question is: where?

### The Data Wall

The Chinchilla rules say `N_tokens = 20 × N_params`. For a 1T-parameter model, that's 20T tokens. How many unique, high-quality tokens can you realistically collect? The entire English Wikipedia is ~1.5B words. The entire Common Crawl is ~40TB of text. After filtering for quality and deduplication, you have maybe 1-3T tokens of high-quality data. Scale up to 20T, you're scraping lower-quality data. The law of diminishing returns applies. Each token adds less new information.

The question: can you generate enough synthetic data to fill the gap? Fine-tuning on synthetic data works for some tasks. But synthetic data has a ceiling: it's generated by models that were themselves trained on finite data. You can't create more information by rearranging existing information.

### The Compute Wall

Training a 1T-parameter model on 20T tokens requires ~2 × 10^25 FLOPs. On a cluster of H100 GPUs, this takes weeks. The cost: tens of millions of dollars. Only a handful of organizations can afford this. The compute wall is economic, not technical.

### The Diminishing Returns Wall

The scaling law has an exponent α ≈ 0.0748. This means each 100x increase in compute (from 10^1 to 10^25 FLOPs) reduces loss by about a factor of 100^0.0748 ≈ 3.6. To reduce loss by a factor of 10, you need 1000x more compute. To reduce loss by another factor of 10, you need another 1000x. The curve flattens as you go.

This is the fundamental tension in LLM development: each additional dollar of compute buys less improvement than the previous dollar. The ROI of scaling is declining. The question is whether it's declining fast enough to make scaling uneconomical.

---

## Benchmarks Become the Currency

When performance becomes predictable, benchmarks become the **currency**. You can compare two models by their benchmark scores. If Model A scores higher than Model B on MMLU, then A is "better" on knowledge.

Benchmarks became the metric for scaling. As models got bigger, benchmark scores went up. The relationship was tight enough that benchmark score became a proxy for model size. High benchmark score → big model. Low benchmark score → small model.

This is why the benchmarking ecosystem (Chapter 23) became so important. If benchmarks are the currency, then the people who control the benchmarks control the narrative. If you can design a benchmark that your model does well on, you can claim superiority.

This is also why **benchmark gaming** — optimizing specifically for benchmark performance, became a concern. If models are explicitly trained to perform well on known benchmarks, the benchmark stops measuring general capability. It measures benchmark-specific optimization. The benchmark loses its meaning.

The arms race between benchmarks and models is the direct descendant of the scaling laws. Scaling makes performance predictable. Predictability incentivizes gaming. Gaming necessitates new benchmarks. New benchmarks drive new scaling. The cycle continues.

---

## The Compute-to-Performance Curve

Here's the actual cost curve, in approximate numbers:

```
Model Size     | Training FLOPs      | GPU Hours (A100) | Cost (approx)
---------------|---------------------|------------------|--------------
1B params      | ~6 × 10^19          | ~10,000          | ~$50,000
7B params      | ~4.2 × 10^20        | ~70,000          | ~$350,000
70B params     | ~4.2 × 10^21        | ~700,000         | ~$3.5M
405B params    | ~2.4 × 10^22        | ~4M              | ~$20M
1T params      | ~6 × 10^22          | ~10M             | ~$50M

These are rough estimates based on public pricing for cloud GPU compute. Actual costs vary based on hardware, optimization, and data pipeline efficiency. But the curve is real: scaling up 10x in parameters roughly multiplies the training cost by 10x.

The implication: to build a 1000x bigger model (1B → 1T params), you need 1000x more compute. The cost curve is linear. The performance curve is sublinear (power law with exponent 0.0748). This is the fundamental economic equation of the LLM industry.

---

**📊 Real-World Numbers — Chinchilla's Compute Chart**

The Chinchilla paper included a plot of training loss vs. FLOPs, color-coded by model size, with contour lines showing data per parameter. The take-away:

- On the diagonal of the plot (where tokens/param = 20×), models are **compute-optimal**.
- Above the diagonal (bigger models, less data per param, **under-trained**. More capacity than data to fill it.
- Below the diagonal (smaller models, more data per param, **over-trained**. More data than capacity.

The contour lines showed that **moving along the diagonal** — increasing both params and data proportionally — gives the best performance per FLOP. Deviating from the diagonal wastes compute.

The implication: if you have a fixed compute budget, the Chinchilla-optimal model is the one that hits the diagonal. Bigger model + same data → waste. Smaller model + same data → waste. The sweet spot is exactly on the curve.

In practice, this means: if you're benchmarking a model, check its tokens/param ratio. If it's well below 20, it's under-trained. Its benchmark performance may be inflated by model size, not by genuine capability. If it's well above 20, it's over-trained. Its performance is more reliable, but it may be hitting diminishing returns.

Our HELMEM setup benchmarks models across the spectrum: 7B (LLaMA-3-8B: 214 tokens/param, 70B (LLaMA-3-70B: 214 tokens/param), 405B (Qwen-72B: 125 tokens/param), and larger. The tokens/param ratio affects how each model performs on long-context tasks. Under-trained models are worse at out-of-distribution tasks.

---

**🔮 Future Speculation — Hitting the Wall?**

Are we approaching the limits of scaling? The debate is active:

**The optimists (scaling still works):**
- The scaling law has held from 3M to 1T+ parameters. No evidence of a fundamental limit.
- Data quality is improving. Filtering, deduplication, curation techniques.
- Architecture improvements (efficiency) and algorithmic advances (better training techniques) keep the curve going.
- The "wall" is economic, not technical. We have enough data and compute for decades of scaling.

**The pessimists (scaling is hitting limits):**
- Data quality is degrading. Web crawl data contains low-quality content. High-quality text is finite.
- Synthetic data doesn't add new information. It rearranges existing knowledge.
- The scaling law exponent is small (0.0748). Each 1000x compute buys only 3x improvement.
- Models are showing diminishing returns on benchmarks. The "last mile" of performance requires disproportionate compute.
- The economic returns are declining. Each additional dollar of compute buys less ROI.

**The middle ground (scaling changes direction):**
- The current scaling laws may hold for "breadth" (coverage of knowledge) but not for "depth" (reasoning, generalization).
- New approaches — better RLHF, better data curation, better architectures — may provide improvements that don't scale with compute.
- The scaling law may have a "knee" — a point where the curve flattens — that we haven't reached yet.

The truth is probably all three. Scaling still works, but it's getting more expensive per improvement. Data curation and algorithmic improvements will matter more. And the "wall" is real, but distant. We're not hitting it yet, but we're approaching it.

---

## Cross-Links

- See [Chapter 23](book_III_ch23_benchmarking_arms_race.md) for how benchmark scores drive the scaling narrative
- See [Chapter 25](book_III_ch25_quantization_cloud_gpu_economy.md) for the economics of training large models
- See [Chapter 26](book_III_ch26_open_source_vs_proprietary.md) for how OpenAI vs Meta's scaling strategies
- See [Chapter 32](book_IV_ch32_post_transformer_architectures.md) for architectural alternatives to pure scaling
- See [Chapter 34](book_V_ch34_moores_law.md) for how Moore's Law enabled the scaling era

## References

- Kaplan, J., McCandlish, S., Henighan, T., Brown, T.B., Chess, B., Child, R., Gray, S., Radford, A., Wu, J., & Le, Q.V. (2020). "Scaling Laws for Neural Language Models." *OpenAI Research*. [arXiv:2001.08361](https://arxiv.org/abs/2001.08361)
- Hoffmann, J., Borgeaud, S., Mensch, A., Buchatskaya, E., Cai, T., Rutherford, E., Casas, D.d.l., Henderson, S., Welbl, J., Clark, A., Hennigan, T., et al. (2022). "Training Compute-Optimal Large Language Models." *NeurIPS*. [arXiv:2203.15556](https://arxiv.org/abs/2203.15556)
