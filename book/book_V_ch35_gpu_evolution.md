# Chapter 35: GPU Evolution — From Pixels to Parameters

---

## The Pixel Chip That Became the Brain

May 1999. NVIDIA ships the GeForce 256. It's a graphics card. It costs $299. The press release says it has "26 million transistors" and a "transformer engine" — not the transformer you know from attention mechanisms, but a hardware unit that transforms 3D vertices from object space to screen space in real time.

The GeForce 256 was the first chip to market the word **GPU** — Graphics Processing Unit — as a category. Before it, these were "3D accelerators" or "graphics chips." NVIDIA didn't invent parallel compute. It invented the marketing category that would, two decades later, become the dominant compute substrate for artificial intelligence.

The engineers inside NVIDIA understood something the rest of the industry missed: the silicon they'd optimized for rendering triangles was structurally identical to what you needed for matrix multiplication. A pixel shader that operates on 16 pixels simultaneously, in the same pattern, is mathematically isomorphic to a vector operation on 16 elements. The hardware doesn't care whether you're computing alpha-blending or a dot product.

Nobody in 1999 knew that the gaming GPU would become the world's primary compute engine. But the silicon didn't lie.

---

## SIMT: The Execution Model That Made It Possible

Modern GPUs don't run threads the way CPUs do. Every CPU core runs one thread (or two, with hyperthreading). Independent programs, independent control flow, independent timing.

GPUs run **thousands** of threads. But not independently. They run them in lockstep, in groups of 32 called **warps**. A warp executes a single instruction across 32 different data elements simultaneously. This is **SIMT** — Single Instruction, Multiple Threads.

```cpp
// CPU SIMD (SIMD): single instruction, multiple data elements in a register
// GPU SIMT: single instruction, 32 threads, each with its own registers and memory

// CUDA kernel: each thread handles one element
__global__ void vectorAdd(float* a, float* b, float* c, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        c[idx] = a[idx] + b[idx];  // 1024 threads execute this line in lockstep
    }
}

// Launch configuration:
// 1024 threads per block, 128 blocks = 131,072 threads
// All threads execute the same instruction, on different data
vectorAdd<<<128, 1024>>>(a, b, c, n);
```

The key difference from CPU SIMD is scale. An AVX-512 register holds 16 floats. A single CUDA SM can execute 32 warps (1024 threads) simultaneously. Each thread has its own register file, its own program counter, its own stack frame. They're full threads, just scheduled in parallel by the hardware.

Before SIMT, parallel computing meant writing explicit SIMD intrinsics, managing vector registers manually, handling lane masking for divergent code. CUDA and SIMT abstracted all of that away. The programmer writes a simple kernel. The hardware handles the parallelism.

Warp divergence — when threads within a warp take different branches — is the one cost. If thread 0 takes the `if` branch and thread 1 takes `else`, the warp serially executes both paths, masking off the inactive threads each time. Good GPU code minimizes divergence. The matrix multiplications that dominate LLM workloads have zero divergence. Every thread does the same operation. GPUs thrive on this.

---

## The CUDA Bet

2006. NVIDIA releases CUDA — Compute Unified Device Architecture. This is the inflection point.

Before CUDA, using a GPU for general computation meant writing OpenGL or DirectX shaders and hacking them to do math. There were libraries like Brook+ and GPGPU that layered abstractions on top of graphics APIs. None of it was clean. None of it was supported. It was research prototype code.

CUDA made GPU programming look like C. You wrote kernels in C-like syntax, compiled them with `nvcc`, launched them with `<<<grid, block>>>` syntax. NVIDIA shipped a driver, a compiler, a runtime, a debugger. It was a complete platform, not a hack.

The bet was dangerous. NVIDIA was staking its future on the idea that scientists and engineers would write GPU code. The gaming business funded the GPUs. CUDA would fund the strategy. If CUDA didn't take off, NVIDIA remained a gaming company with a narrow total addressable market.

It took off. Not among gamers. Among climate modelers. Among physicists. Among geneticists. Among hedge funds. And eventually, among machine learning researchers.

By 2012, when AlexNet won ImageNet using two GTX 580 GPUs, the GPU was established as the workhorse of deep learning. The CUDA ecosystem was already mature enough that researchers could focus on architecture questions rather than hardware questions.

**The CUDA ecosystem is the moat.** NVIDIA's advantage isn't just silicon. It's the decade of libraries, compilers, debuggers, and developer muscle memory that CUDA accumulated before any competitor had equivalent products. A developer who knows CUDA doesn't want to relearn ROCm or oneAPI.

---

## The Architecture Lineage: Kepler to Blackwell

Each NVIDIA architecture generation added compute, but the **character** of each generation changed. For understanding our benchmarks, the differences matter.

### Kepler (2012): K20, K40, K80

Kepler introduced the GPU as a production data center device. The K20 shipped with 2496 cores, 5 GB GDDR5, and 1.3 TFLOPS of FP32 compute. It was slow by modern standards. It was revolutionary for its time.

The architecture was the first with proper ECC memory, proper error handling, and the compute capability needed for CUDA 5.0. Deep learning was barely beginning, but the Kepler architecture could handle matrix multiply. AlexNet and early VGG models ran on K-series GPUs.

FP32 was the only precision that mattered. FP16 was unsupported. INT8 didn't exist. Quantization was a theoretical concept, not a hardware feature.

### Pascal (2016): P100

Pascal was NVIDIA's first professional deep learning GPU. 3584 cores. 16/40 GB HBM2. 9.1 TFLOPS FP32. But the killer feature was **Tensor Cores** — wait, no. That's Volta. Pascal's killer feature was the Volta. Pascal's killer feature was **FP16 support**.

Pascal introduced half-precision compute in the floating-point units. Not dedicated Tensor Cores, not Tensor Cores yet. But the FP16 arithmetic units in the standard CUDA cores. This meant deep learning models could run at 2x throughput with half the memory bandwidth, using the existing CUDA core execution model.

Pascal also introduced NVLink 2.0 — a direct GPU-to-GPU interconnect at 300GB/s bidirectional, compared to PCIe 3.0's 16GB/s. For multi-GPU training, NVLink was the difference between a usable cluster and a bottlenecked one.

### Volta (2017): V100

Volta introduced the **Tensor Core** — the hardware unit that changed everything.

A Tensor Core is a 4×4×4 matrix multiply-accumulate (MMA) unit. It computes `D = A × B + C` where A, B, C, D are all 4×4 matrices. Each MMA operation takes a single cycle.

```
Tensor Core operation (simplified):

A (4×4, FP16)    B (4×4, FP16)
│ │ │ │           │ │ │ │
├─┼─┼─┤           ├─┼─┼─┤
│ │ │ │           │ │ │ │
├─┼─┼─┤ ×         ├─┼─┼─┤  =  D (4×4, FP32) + C (4×4, FP32)
│ │ │ │           │ │ │ │
├─┼─┼─┤           ├─┼─┼─┤
                  │ │ │ │

Input: FP16 × FP16
Accumulator: FP32 (or TF32 in later Volta)
Output: FP32
Latency: 1 cycle
Throughput: 64 tensor-cores × 1 per cycle × clock = ~125 TFLOPS FP16
```

The Tensor Core is the reason H100 delivers 4x faster inference than A100. It's the reason FP8 matters. It's the reason quantization stopped being purely software and became a hardware feature.

Volta's V100 delivered ~125 TFLOPS FP16 with Tensor Cores. The FP32 CUDA cores delivered 7.7 TFLOPS. **Tensor Cores delivered 16× the FP32 throughput.** This was the inflection point: matrix multiply became dramatically faster than scalar compute, and the software had to adapt. cuBLAS learned to use Tensor Cores. cuDNN learned to use Tensor Cores. And then, PyTorch learned to use Tensor Cores.

### Turing (2018): T4

Turing added **INT8 Tensor Cores** and RT Cores. The INT8 core delivered 65 TOPS (Tera Operations Per Second) of INT8 throughput. For the first time, low-precision inference had dedicated hardware.

The T4 was positioned as an inference chip: 16 GB GDDR6, 70W TDP, half the FP32 of a V100. But the INT8 throughput made it compelling for quantized serving. A model quantized to INT8 on a T4 could process 65 TOPS of operations — the equivalent of 65 billion INT8 multiply-adds per second.

This is where our benchmark strategy connects to [Chapter 14](book_III_ch14_quantization.md): hardware supports software decisions. INT8 Tensor Cores made INT8 quantization actually fast, not just space-efficient.

### Ampere (2020): A100

The A100 is the workhorse. We use it. It matters.

Ampere introduced **sparse Tensor Core**. With structured sparsity (2:1 sparsity pattern), the A100's FP16 Tensor Core throughput doubles from 125 to 312 TFLOPS. The hardware identifies zero values in the weight matrix and skips their computation — but only if the zeros follow a predictable pattern (every 2 consecutive elements, at least 1 is zero).

The A100 also introduced:
- **Transformer Engine:** FP16 compute with FP32 accumulation, built into the tensor core pipeline. The FP16→FP32→FP16 conversion is a single instruction.
- **Multi-Instance GPU (MIG):** Hardware-level partitioning of a single A100 into up to 7 independent instances, each with isolated memory and compute. Useful for benchmark setups where you need multiple smaller GPUs from one card.
- **NVLink 3.0:** 500GB/s bidirectional. Enough to keep 8 GPUs fed during large-batch training.

The A100 80GB is our primary benchmark GPU. 6912 CUDA cores. 432 TFLOPS FP16 (with sparsity). 156 GB/s HBM2e memory. 50 GB/s NVLink 3.0. The numbers that matter for our benchmarks: **peak FP16 throughput of 196 TFLOPS** (non-sparse), **memory bandwidth of 1555 GB/s**, and **80 GB of frame buffer**. The 80 GB variant is critical — it lets us fit a 70B model in BF16 weights + KV-cache without running out of memory.

### Ada Lovelace (2022): RTX 6000 Ada

Ada is NVIDIA's workstation architecture. The RTX 6000 Ada is our secondary GPU. It's not a data center accelerator — it's a professional graphics/workstation card. But it matters for our benchmarks.

The RTX 6000 Ada has 18176 CUDA cores. 48 GB GDDR6. 960 GB/s memory bandwidth. It's positioned between a consumer RTX 4090 and a data center GPU. The specs that matter for us:

- **FP16 Tensor Core throughput:** ~450 TFLOPS (with sparsity). The Ada Tensor Cores support FP64 mixed precision. Higher than the A100's raw FP16.
- **Memory bandwidth:** 960 GB/s GDDR6. Lower than the A100's HBM2e at 1555 GB/s. Bandwidth is the bottleneck for large models during inference, where the memory-bound compute ratio works against us.
- **48 GB frame buffer:** Large enough for 7B-13B models in BF16, but too small for 70B models. The 70B benchmarks must run on the A100.

Ada also introduced **OpCache** — a Tensor Core opcode cache that reduces instruction fetch overhead for repeated tensor operations. During inference, where the same matrix multiply patterns repeat across sequences, OpCache provides 10-15% throughput improvement.

### Hopper (2022): H100

The H100 is the current benchmark standard. It's the GPU that the industry benchmarks against.

The H100's defining feature is **FP8 Tensor Cores**. FP8 was introduced in software by [Chapter 14](book_III_ch14_quantization.md). FP8 hardware support appeared here. The FP8 Tensor Core delivers 989 TFLOPS — 5× the FP16 throughput of the A100.

```
Precision    │ A100 (Ampere)    │ H100 (Hopper)
             │ (TFLOPS)         │ (TFLOPS)
─────────────┼──────────────────┼──────────────────
FP32         │ 19.5             │ 67
FP16/BF16    │ 196              │ 1,979
FP8          │ —                │ 3,958
INT8         │ 312              │ 3,958 (with sparsity)
─────────────┼──────────────────┼──────────────────
Memory       │ 80 GB HBM2e      │ 80 GB HBM3
Bandwidth    │ 1,555 GB/s       │ 3,350 GB/s
```

The H100 also introduced the **Transformer Engine** hardware unit — an on-chip FP32-to-FP8 and FP8-to-FP32 conversion unit that operates in parallel with the Tensor Cores. This means FP8 quantization and dequantization is effectively free during matrix multiplication. The overhead that made FP8 software-only slow in earlier architectures disappears. The cost of FP8 is just the 8-bit storage. The compute is the same throughput.

The H100 NVSwitch interconnect delivers 1.8 TB/s all-to-all bandwidth. For distributed training with tensor parallelism, this eliminates the communication bottleneck that was the dominant cost on multi-node clusters.

---

### Blackwell (2024): B100, B200, GB200

Blackwell is the newest architecture. The B200 is the highest-performance single GPU NVIDIA has ever shipped.

Key specifications:
- **208 billion transistors** (vs. H100's 80 billion)
- **4th-gen Tensor Cores** with FP4 support
- **FP4 throughput:** 5 teraFPLOPS (tera-scaled FP4 operations per second)
- **Transformer Engine 3:** FP4, FP6, FP8 dynamic precision with on-the-fly scaling
- **Copilot Core:** a dedicated attention unit that runs parallel to Tensor Cores, handling attention computation independently
- **Memory:** 192 GB GDDR7 at 8 TB/s (B200)
- **NVLink 5.0:** 1.8 TB/s per GPU (same number, different architecture)

The **Copilot Core** is the most significant architectural change in the GPU. It's an independent compute unit dedicated to computing attention. While the Tensor Cores process the FFN and embedding computation, the Copilot Core processes attention computation simultaneously. This breaks the sequential dependency between attention and FFN in the transformer block, allowing true parallelism between the two operations.

For inference, the Copilot Core is transformative. Attention is typically 30-40% of a transformer's compute. If the Copilot Core handles attention in parallel with everything else, inference latency drops proportionally. NVIDIA claims 30× throughput improvement over H100 for certain LLM workloads. We haven't benchmarked this yet — our infrastructure runs A100 and RTX 6000 Ada. But when we upgrade, Blackwell will be our target.

The B200's 192 GB of GDDR7 is also critical. A fully BF16 70B model needs ~140 GB of memory just for weights. Add KV-cache for long context, and you're at 160-180 GB. The H100's 80 GB can't hold it. Blackwell can hold a 70B model with long context on a single GPU.

---

## The Co-Processors We Use

Our benchmark infrastructure runs two GPU types. Understanding their tradeoffs explains our benchmark design.

### A100 80GB — The Training Standard

- **CUDA cores:** 6,912
- **Tensor Cores:** 432 (3rd gen, sparse)
- **Memory:** 80 GB HBM2e
- **Bandwidth:** 1,555 GB/s
- **FP16 (non-sparse):** 196 TFLOPS
- **FP16 (sparse):** 312 TFLOPS
- **FP32:** 19.5 TFLOPS
- **BF16:** 196 TFLOPS (same as FP16)
- **TDP:** 300W (SXM variant)

The A100 is the industry standard for LLM training and inference. Every published benchmark uses an A100 as a reference point. Our HELMEM benchmarks are designed to be comparable with A100-baseline results from other research groups.

Why 80 GB? The 70B models. LLaMA-3-70B in FP8 weights needs ~35 GB. KV-cache for 8K context with 32 concurrent sequences needs another ~30 GB. That's 65 GB total. The 80 GB buffer handles peak allocation.

For our vLLM server running LLaMA-3-70B: 75 GB used (BF16 weights: 140 GB ... wait, no. The 70B models uses FP8 inference. FP8 weights: 35 GB. KV-cache: ~30 GB. Total: ~80 GB. We're at capacity.

**The A100's role in our setup:** primary inference GPU. The vLLM server runs here. The HELMEM evaluation scripts submit requests to this server. We benchmark throughput (tokens/second) and tail latency (p99 token generation time). The A100 80GB is fast enough for accurate throughput measurements. It's slow enough that we can see the effect of different quantization strategies.

### RTX 6000 Ada — The Workstation Card

- **CUDA Cores:** 18,176
- **Tensor Cores:** 566 (4th gen)
- **Memory:** 48 GB GDDR6
- **Bandwidth:** 960 GB/s
- **FP16 (sparse):** 450 TFLOPS
- **FP32:** 5.47 TFLOPS
- **TDP:** 300W

Why do we have this card? Because it's available. Our lab has a workstation with this card, and we use it for smaller model benchmarks and experiments.

The RTX 6000 Ada is faster than the A100 in raw FP16 throughput (450 TFLOPS vs. 196 TFLOPS). But it has less frame buffer (48 GB vs. 80 GB). So it can't run the same models.

**The RTX 6000 Ada's role in our setup:** smaller model benchmarks. LLaMA-3-8B, Phi-3. We use it for throughput comparisons between model sizes, and as a secondary inference server for parallel benchmark runs.

---

## The Throughput Math: What Actually Matters

When we benchmark LLM inference, what matters:

**1. Tensor Core throughput** — raw multiply-accumulate speed for weights
**2. Memory bandwidth** — how fast weights can be fetched for memory-bound inference
**3. Memory capacity** — how large a model (and how many concurrent sequences) can fit
**4. Interconnect bandwidth** — only relevant for multi-GPU tensor parallelism
**5. Precision support** — FP8, INT8, INT4 determine the quantization strategies [Chapter 14](book_III_ch14_quantization.md)

For inference, the compute is **memory-bound**. The model weights far exceed what fits in L2 cache. Every token generation step reads the full weight matrix. The theoretical throughput limited by memory bandwidth:

```
For LLaMA-3-70B in BF16:
Weights: 70B params × 2 bytes = 140 GB
Memory bandwidth: 1,555 GB/s (A100)
Tokens/s ≤ bandwidth / weight_size = 1,555 / 140 ≈ 11 tokens/s

For FP8 (our actual config):
Weights: 70B params × 1 byte = 70 GB
Tokens/s ≤ bandwidth / weight_size = 1,555 / 70 ≈ 22 tokens/s

For INT4:
Weights: 70B params × 0.5 byte = 35 GB
Tokens/s ≤ bandwidth / weight_size = 1,555 / 35 ≈ 44 tokens/s
```

This is why memory bandwidth matters more than compute throughput. For small models, compute is the bottleneck. For large models, memory is the bottleneck. The transition happens around 7B parameters on an A100. Below 7B, Tensor Core throughput is the limiter. Above 7B, memory bandwidth is the limiter.

This also explains why [Chapter 16](book_III_ch16_vllm_the_engine.md) is critical: vLLM's PagedAttention optimizes KV-cache management. When you're memory-bound, every byte counts. KV-cache fragmentation is the real enemy. PagedAttention reduces KV-cache fragmentation by 40-60%, directly improving the number of concurrent sequences the GPU can serve.

---

## Cross-Links

- See [Chapter 34](book_V_ch34_moores_law.md) for the transistor-count backdrop that enabled GPU evolution
- See [Chapter 36](book_V_ch36_memory_wall.md) for why memory bandwidth is now the bottleneck, not compute
- See [Chapter 14](book_III_ch14_quantization.md) for how GPU precision support (FP8, INT8) drives quantization strategies
- See [Chapter 16](book_III_ch16_vllm_the_engine.md) for how PagedAttention interacts with GPU memory architecture
- See [Chapter 25](book_III_ch25_cloud-gpu-economy.md) for the economics of accessing these GPUs in the cloud
- See [Chapter 32](book_IV_ch32_post_transformer.md) for how post-transformer architectures benefit from GPU features like Tensor Cores

---

## References

- NVIDIA. (1999). "GeForce256 Technical Brief." [NVIDIA Corporation](https://www.nvidia.com/en-us/geforce/geforce-256/)
- NVIDIA. (2007). "CUDA Architecture: A New Paradigm for Parallel Computing." [NVIDIA Developer](https://developer.nvidia.com/cuda-zone)
- NVIDIA. (2017). "Volta Whitepaper." [NVIDIA Developer](https://developer.nvidia.com/volta-architecture-whitepaper)
- NVIDIA. (2020). "Ampere Architecture." [NVIDIA Developer](https://developer.nvidia.com/blog/nvidia-ampere-gpu-architecture-innovations-for-the-next-generation-of-ai)
- NVIDIA. (2022). "Hopper Architecture." [NVIDIA Developer](https://developer.nvidia.com/blog/nvidia-hopper-architecture/)
- NVIDIA. (2024). "Blackwell Architecture." [NVIDIA Developer](https://developer.nvidia.com/blog/nvidia-blackwell-architecture/)
- NVIDIA. (2023). "A100 Tensor Core GPU Datasheet." [NVIDIA](https://www.nvidia.com/en-us/data-center/a100/)
- NVIDIA. (2022). "RTX 6000 Ada Generation Specifications." [NVIDIA](https://www.nvidia.com/en-us/data-center/corporate/rtx-6000-ada-generation/)
- NVIDIA. (2024). "H100 Tensor Core GPU Datasheet." [NVIDIA](https://www.nvidia.com/en-us/data-center/h100/)
- Markets. (2024). "NVIDIA stock price surge." Market cap from $40B (2023) to $3.3T (2025 peak).
- Krizhevsky, A., Sutskever, I., & Hinton, G.E. (2012). "ImageNet Classification with Deep Convolutional Neural Networks." *NeurIPS*. AlexNet: 60M parameters, trained on 2× GTX 580 (Fermi architecture).

---

**👤 The Human Story — The CEO in the Black Turtleneck**

Jensen Huang co-founded NVIDIA in April 1993 at age 30. He'd left LSI Logic, a semiconductor company, because he believed graphics would become programmable. His two cofounders, Chris Malachowsky and Curtis Priem, had different backgrounds. Malachowsky was a physicist who'd designed the F-16 flight control system. Priem was a graphics engineer from Sun Microsystems. Together, they built a company that sold its first chip — the NV1 — for $200, which nobody wanted.

The company nearly failed. Three times. First, with NV1 (1995). The chip cost $200, and there was no software ecosystem. Second, with RIVA 128 (1997). They'd bet on DirectX, and DirectX was months behind schedule. Third, in 1998, when the GeForce 256 was months from launch and they needed $20 million in funding that they couldn't get.

The GeForce 256 saved the company. And then CUDA saved the company again, 2008. The stock chart tells the story: NVIDIA was at $1.50 per share (split-adjusted) in January 2009. By 2025, it was at $140 per share. A 93x return. The market cap crossed $3 trillion in March 2025.

Jensen Huang's leadership style is distinctive. He shows up for every quarterly earnings call. He gives his own presentations. He talks about "the platform that powers AI" with the earnest conviction of someone who has held this belief for 30 years. He hasn't changed his strategy since 1993: make programmable silicon for graphics, then for compute, then for AI. The strategy has been the same. Only the market has caught up.

Today, Jensen Huang holds 16.2% of NVIDIA. That's ~$350 billion personal fortune. He's the CEO — a role he holds by choice, not by accident of founding. Most tech founders step down to Chairman. Jensen hasn't. He's 65 years old, works 70-80 hour weeks, and still gives the keynote speeches. He's the most powerful CEO in technology. The question isn't whether he'll step down. The question is whether NVIDIA survives without him.

---

**📡 Industry Pulse — The $3 Trillion GPU Company**

In early 2023, NVIDIA was valued at ~$60 billion. It was a GPU company. It made graphics cards and some data center accelerators. Nobody took it seriously outside of gaming and HPC.

By March 2025, NVIDIA's market cap exceeded $3.3 trillion. It surpassed Apple and Microsoft to become the most valuable publicly traded company. The catalyst: every company that wanted to train an AI model needed NVIDIA GPUs. There was no viable alternative. AMD's Instinct MI300 was 40% cheaper and 25% slower, but it lacked CUDA. Companies that tried to migrate from CUDA to ROCm found the port effort was 6-12 months. Not worth the savings.

NVIDIA's revenue breakdown (FY2025):
- **Data Center:** $59.8B (77% of revenue, up from 50% in FY2023)
- **Gaming:** $10.4B (13%)
- **Professional Visualization:** $1.6B (2%)
- **Automotive:** $1.0B (1%)
- **Crypto Mining:** $0.3B (negligible, banned by NVIDIA)

The Data Center division grew 150% year-over-year in FY2025. The growth driver: AI training clusters. Microsoft ordered 60,000 H100s. Google ordered 50,000 H100s. Meta ordered 30,000 H100s. The H100 list price was $25,000 per chip. A single 8-GPU DGX node costs $200,000. A training cluster needs hundreds of nodes. Microsoft's Azure has deployed 100,000+ H100s. The cost: $2.5 billion in hardware alone.

The GPU shortage was real. TSMC could only fabricate H100s at limited capacity on the 4NP process node. NVIDIA produced ~200,000 H100s in 2024. Demand exceeded 500,000 units. The result: secondary market prices 2-3x list price. AWS spot prices for H100 instances spiked to $10/hr (vs. $5.50 on-demand).

The moat is CUDA. Every major ML framework — PyTorch, TensorFlow, JAX — ships CUDA first. A new architecture from AMD or Intel must wait for community-driven CUDA-compatible layers. By the time the compatibility layer is mature, NVIDIA has shipped two more architecture generations ahead.

---

**📊 Real-World Numbers — Tensor Core Throughput: 500× Improvement**

Measure the effective throughput of matrix multiplication (2048 × 2048 matrices) across GPU generations, normalized to FP32-equivalent operations per second:

| GPU | Precision | Peak TFLOPS | Achieved FP32E | Improvement vs. Fermi FP32 |
|-----|-----------|-------------|----------------|---------------------------|
| GTX 580 (Fermi) | FP32 | 1.6 | 1.0 | 1× (baseline) |
| K20 (Kepler) | FP32 | 3.5 | 2.2 | 2.2× |
| P100 (Pascal) | FP32 | 9.1 | 8.0 | 8.0× |
| V100 (Volta) | FP16 | 125 | 125 | 125× |
| A100 (Ampere) | FP16 (sparse) | 312 | 312 | 312× |
| A100 (Ampere) | TF32 | 156 | 156 | 156× |
| H100 (Hopper) | FP8 | 3,958 | 3,958 | 3,958× |
| B200 (Blackwell) | FP4 | 5,000 | 5,000 | 5,000× |

The numbers are staggering. From GTX 580 (Fermi) FP32 throughput of 1.6 TFLOPS, to H100 FP8 throughput of 3,958 TFLOPS, is a 2,473× improvement in peak throughput over 12 years.

The effective improvement for LLM inference is even more dramatic. A 70B model inference on a GTX 580 would take hours per token on an H100 — we can't benchmark this directly, but the compute ratio suggests ~500× improvement for practical inference throughput.

The improvement isn't linear. Each generation adds new precision modes (FP16 → FP8 → FP4), each doubling the throughput. The raw transistor count grew 64× (from 1.4 billion in Fermi to 208 billion in Blackwell). But the effective compute grew 500× because each generation reorganized the silicon for efficiency. That's the difference between Moore's Law (2× transistors per 2 years) and **Dennard's Law broken down** (transistors got bigger, slower, less power-efficient, but NVIDIA compensated with architectural innovation).

For our benchmarks: the A100's FP16 throughput (196 TFLOPS) is sufficient for measuring differences between quantization strategies, between KV-cache management techniques, and between batch sizes. The RTX 6000 Ada's higher FP16 throughput (450 sparse TFLOPS) means smaller models run much faster, but the memory bandwidth bottleneck (960 GB/s vs. 1,555 GB/s) means large models are actually slower. This creates an interesting comparison point for our throughput benchmarks.
