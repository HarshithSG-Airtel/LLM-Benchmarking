# Chapter 14: Quantization — Squeezing Precision

---

## The Precision Economy

Every number in an LLM is a floating-point value. In the original implementation, these are FP32 — 32-bit floats. 32 bits per weight × 35 billion weights = 140 GB. That doesn't fit on a single GPU.

The solution is quantization: represent each weight with fewer bits. FP16 uses 16 bits (70 GB). BF16 uses 16 bits but with a different bit layout (70 GB). FP8 uses 8 bits (35 GB). INT4 uses 4 bits (17.5 GB).

Each step halves the memory. Each step risks accuracy. The art of quantization is halving the memory without halving the intelligence.

---

## FP32 → FP16 → BF16

FP32 (IEEE 754) has 1 sign bit, 8 exponent bits, and 23 mantissa bits. The exponent range is [-126, +127].

FP16 has 1 sign bit, 5 exponent bits, and 10 mantissa bits. Exponent range: [-14, +15]. The problem: the range is tiny. The value 1000.0 overflows. The mantissa is narrow, so rounding errors accumulate. FP16 is too small for many ML workloads.

BF16 (Brain Float 16) was designed by Google for TPUs. It has 1 sign bit, 8 exponent bits, and 7 mantissa bits. Same exponent range as FP32, narrower mantissa. No overflow for common ML values. Slightly less precision, but enough for training and inference.

Our vLLM server uses BF16 for model weights (the default for modern NVIDIA GPUs) and FP8 for KV-cache. The weights are BF16-computed, FP8-cached.

---

## FP8: The New Frontier

FP8 has two variants:
- **E4M3:** 4-bit exponent, 3-bit mantissa. Range: [±448]. Supports zero and inf.
- **E5M2:** 5-bit exponent, 2-bit mantissa. Range: [±57344]. Wider range, less precision.

NVIDIA's Hopper architecture (H100) introduced FP8 tensor cores. FP8 matrix multiply on H100 is 2× faster than BF16 matrix multiply — because each 16-bit register holds two FP8 values instead of one BF16 value. Double throughput, double everything.

Before Hopper, FP8 was impractical. The hardware didn't support it efficiently. After Hopper, FP8 became the sweet spot: half the memory of BF16 with near-BF16 accuracy, and actually faster on the hardware.

Our config uses `--kv-cache-dtype fp8` to halve the KV-cache memory. The KV-cache is the largest memory consumer during inference. Halving it means more concurrent sequences, higher throughput, and the ability to serve longer contexts on the same GPU.

---

## Post-Training Quantization

PTQ (Post-Training Quantization) compresses a model after training, without fine-tuning. The main PTQ methods:

### GPTQ (Frantar et al., 2022)
Layer-by-layer quantization using Hessian information. For each layer, GPTQ finds the INT4 weight matrix that minimizes the reconstruction error, conditioned on the already-quantized previous layers. Uses second-order optimization (Newton's method) for each layer.

### AWQ (Lin et al., 2023)
Activation-aware Weight Quantization. Before quantizing weights, AWQ scales the activations so that the most important weights (the outliers) are better preserved. The scaling is learned from a small calibration dataset.

### SmoothQuant (Zhang et al., 2023)
Smooths activations before quantization by dividing the weights by a smooth factor and multiplying the input by the same factor. Mathematically, `W @ X = (W/s) @ (sX)`. The smoothing factor `s` is chosen per-channel to reduce activation outliers.

### SqueezeLLM (Liu et al., 2024)
Outlier-free quantization that modifies the activation distribution using learned scaling factors.

The accuracy-precision curve for PTQ is:
- INT8: ~0.3% accuracy drop (nearly lossless)
- INT4: ~2-5% accuracy drop (noticeable, still usable)

PTQ is attractive because it requires no retraining. You take a trained model, quantize it, deploy it. The overhead is minutes, not days.

---

## QLoRA: Fine-Tuning at 4 Bits

QLoRA (Dettmers et al., 2023) goes further. It fine-tunes a model at INT4 precision. The process:

1. Quantize the base model to INT4 (4 bits per weight, 17.5GB for 35B).
2. Freeze the base weights.
3. Add LoRA adapters (low-rank decomposition: `ΔW = BA`, where B is r×d_out and A is d_in×r).
4. Train only the LoRA adapter weights in FP16/BF16.
5. During inference, the base model runs at INT4 speed. The adapters are applied in BF16.

The memory savings are dramatic. Fine-tuning a 35B model at FP32 requires 140GB+ of VRAM. Fine-tuning the same model at INT4 with 4-bit QLoRA requires ~24GB — it fits on a consumer GPU (RTX 3090).

QLoRA popularized the concept that you don't need massive clusters to fine-tune large models. You need clever quantization and a single 24GB GPU. This democratized fine-tuning and made it practical for research labs and small companies.

---

## Quantization-Aware Training

QAT (Quantization-Aware Training) trains the model with simulated quantization errors. During training, the forward pass uses full precision. The backward pass simulates quantization noise by adding stochastic noise to gradients. The model learns to be robust to quantization.

QAT is more accurate than PTQ but much more expensive. It requires retraining. For models already at 35B+ parameters, retraining is costly in time and compute. PTQ is preferred when retraining isn't feasible.

---

## Why FP8, Not INT4, for Our Setup

Our vLLM server uses FP8 KV-cache, not INT4. The reasons:

1. **Hardware support:** FP8 has native tensor core support on Hopper+. INT4 does too, but FP8 is faster for the KV-cache use case (matrix multiply with accumulated precision).

2. **Accuracy sensitivity:** KV-cache values are attention results, not model weights. They're more sensitive to quantization because they directly affect the attention distribution. FP8 preserves the dynamic range of attention values better than INT4.

3. **Model weights vs cache:** The model weights are at BF16 (high precision). The KV-cache at FP8 (medium precision) is the right balance. We don't quantize the model weights to FP8 or INT4 because the cost is accuracy loss at the weight level, which cascades through the entire model.

4. **vLLM implementation:** vLLM's FP8 KV-cache is mature and tested. INT4 KV-cache support is experimental.

---

**📊 Real-WorldNumbers — Precision Comparison**

| Format | Bits | Range | Precision | Size for 35B model | Speed (H100) | Accuracy drop |
|--------|------|-------|-----------|-------------------|----------------|-------------|
| FP32 | 32 | ±3.4×10³⁸ | 7 digits | 140 GB | 1× | Baseline |
| BF16 | 16 | ±3.4×10³⁸ | 2-3 digits | 70 GB | 2× | <0.1% |
| FP16 | 16 | ±6.5×10⁴ | 3 digits | 70 GB | 2× | <0.1% |
| FP8 E4M3 | 8 | ±448 | 0-1 digits | 35 GB | 4× | 0.5-1% |
| INT8 | 8 | ±127 | 0 digits | 35 GB | 4× | 0.3-1% |
| INT4 | 4 | ±7 | 0 digits | 17.5 GB | 8× | 2-5% |

**For our vLLM server:**
- Weights: BF16 (70 GB on A100, fits with 0.95 utilization = 76 GB usable)
- KV-cache: FP8 (halves cache memory from 6.9 GB/seq to 3.45 GB/seq at 256K)
- Activation: BF16 (standard for inference)

**With BF16 weights (70 GB) on A100 80GB (76 GB usable at 0.95 utilization):**
- Model weights consume 70/76 = 92% of VRAM
- KV-cache gets the remaining 6 GB = 6 / 3.45 = ~1.7 full 256K sequences
- For HELMET recall (8 samples, short context), we have plenty of KV memory

---

**🕳️ Technical Rabbit Hole — Why IEEE 754 Chose What It Chose**

The IEEE 754 standard (1985) defined floating-point arithmetic as: `(-1)^sign × 1.mantissa × 2^(exponent-bias)`.

The key decisions:
- **Normalization:** The leading bit of the mantissa is always 1 (for normalized numbers), so it's not stored. This gives one extra bit of precision "for free."
- **Exponent bias:** The exponent is biased (127 for FP32, 15 for FP16) so that all-positive representations can be compared as integers.
- **Special values:** +0, -0, +∞, -∞, NaN (Not a Number). NaN propagates through computations — any operation involving NaN returns NaN.

BF16 breaks these rules: it reuses FP32's 8-bit exponent (bias 127), which is wider than the standard FP16's 5-bit exponent (bias 15). This means BF16 has the same exponent range as FP32 but half the mantissa precision. The tradeoff is deliberate: in ML, overflow is more catastrophic than rounding. A weight that overflows to ±∞ breaks the entire computation. A weight that loses mantissa precision just gets slightly rounded.

FP8's E4M3 vs E5M2 is the same tradeoff: E4M3 has narrower exponent (range ±448) but more mantissa (3 bits). E5M2 has wider exponent (range ±57344) but less mantissa (2 bits). For ML weights, E4M3 is usually better — most values are small, and precision matters more than range. For KV-cache, E5M2 might be better — attention values can be extreme.

---

**📡 Industry Pulse — NVIDIA Hopper and the FP8 Revolution**

NVIDIA's H100 (Hopper, 2022) was the first GPU with dedicated FP8 tensor cores. The announcement was underwhelming in 2022 — nobody knew what to do with 8-bit matrix multiply. By 2024, as FP8 inference frameworks (vLLM, TensorRT-LLM, SGLang) matured, H100's FP8 cores became the key differentiator between H100 and older GPUs.

The economics are clear: H100's FP8 cores deliver 4× the throughput of A100's FP16 cores for the same memory bandwidth. FP8 inference on H100 is cheaper per token than BF16 inference on A100, even though H100 costs more per hour. The throughput difference outweighs the price difference.

This is why our vLLM config includes `--kv-cache-dtype fp8` — it's not just about fitting more cache in memory. It's about leveraging the hardware that's paying $10/hr per GPU.

---

## What Comes Next

Chapter 15 covers speculative and assisted decoding — why autoregressive generation is slow and how draft models can make it 2-3× faster. Chapter 16 is the deep dive into vLLM's architecture, from engine to worker to model runner.

---

## References

- GPTQ — Frantar et al. (2022), "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers"
- AWQ — Lin et al. (2023), "AWQ: Activation-aware Weight Quantization"
- SmoothQuant — Zhang et al. (2023), "SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models"
- QLoRA — Dettmers et al. (2023), "QLoRA: Efficient Finetuning of Quantized LLMs"
- IEEE 754 — Standard for Floating-Point Arithmetic (1985)
- `VLLM_Hosting_Commands.md` — `--kv-cache-dtype fp8` configuration
- SESSION_CONTEXT.md — model list and server configuration
