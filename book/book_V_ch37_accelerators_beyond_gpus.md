# Chapter 37: Accelerators Beyond GPUs — Why Everyone Failed (And Why It Doesn't Matter)

---

## The Chip That Wasn't a GPU

Google's TPU v1 shipped in 2016. Nobody outside Mountain View knew about it. It didn't have a CUDA-like programming model. It didn't run PyTorch. It ran custom matrix multiply instructions over a systolic array of MXU (Matrix eXcitation Units). The chip was a 65mm × 65mm square of silicon built on TSMC's 16nm process, containing 65,536 8-bit integer multipliers arranged in a 256×256 grid.

It wasn't a GPU. It wasn't a CPU. It was something neither Intel, AMD, nor NVIDIA had ever shipped: a chip designed exclusively for one operation — matrix multiplication at 8-bit precision — with no general-purpose cores, no graphics pipeline, no ray tracing, no compute shaders. Just matrices. Only matrices. Forever matrices.

The throughput was 92 Tera-Operations Per Second (TOPS) of INT8 multiply-accumulate. That's 92 billion integer multiply-adds per second. On a single 80W die.

The NVIDIA P100, shipping the same year, delivered 9.1 TFLOPS of FP32. The TPU v1's 92 TOPS of INT8, normalized to FP32-equivalent operations (divide by 16 for the 4× precision advantage × 4 for integer-vs-float), gives roughly **23 TFLOPS FP32-equivalent** at a fraction of the power.

Nobody cared. The chip couldn't run existing ML code. It required a custom compiler. It required XLA to translate TensorFlow graphs into MXU instructions. The ecosystem barrier was insurmountable for everyone except Google itself.

The TPU v1 was ahead of its time. Google's internal ML infrastructure could absorb the tooling cost. External developers could not. The lesson was clear: a superior chip with no software stack is no chip at all.

---

## TPU: The In-House Accelerator That Scaled

Google didn't stop at v1. The TPU lineage is the longest-running non-GPU accelerator program in AI.

**TPU v1 (2016):** 65,536 INT8 MXUs. 92 TOPS. 16 GB DDR4. Single chip, custom instruction set. Only TensorFlow, only Google.

**TPU v2 (2017):** 2× the MXUs. 180 TOPS. Custom ICI (Inter-Chip Interconnect) network — Google's answer to NVLink, but designed for mesh topology rather than point-to-point. 32 TPUs per pod, interconnected in a 4×4×2 mesh.

**TPU v3 (2018):** 128 GB HBM2 per chip. 4× the compute of v2. The ICI network scaled to 2,048 chips per pod in a 16×16×8 mesh. ICI bandwidth: 225 GB/s per link, bidirectional. A single pod of 2,048 TPU v3 chips delivered ~145 petaFLOPS of INT8 compute.

The ICI was the innovation that mattered. Unlike NVLink's fixed topology, ICI is a torus mesh where every chip has six neighbors (two in each of three dimensions). All-reduce is O(log N) instead of O(N). For massive models distributed across thousands of chips, the communication scaling is fundamentally better.

**TPU v4 (2020):** 95 TFLOPS of BF16 per chip. 32 GB HBM2. ICI 2.0 at 124 GB/s per link, bidirectional. Pods of 65,536 chips in a 16×16×16 cube. Total pod compute: ~387 petaFLOPS BF16. Google claimed 9.7 petaFLOPS of FP32-equivalent. The chip used a 7nm process, packed with 60 billion transistors.

The v4 pods cost Google an estimated $10 billion to build internally. Google Cloud offered TPU v4 as a service at $3.20/hr per v4 core (each v4 chip has 4 v4 cores). A full 4,096-chip pod at full utilization costs ~$51,200/hr. Nobody rents a full pod. You rent subsets, but the ICI networking is most valuable at full scale.

**TPU v5p (2022):** The "p" stands for "pod-optimized." 275 TFLOPS of BF16 per chip. 95 GB HBM2e. ICI 3.0 at 230 GB/s per link. Pods of 14,336 TPU v5p chips in a 32×32×14 mesh. Total pod compute: ~8.2 exaFLOPS BF16.

The v5p's ICI runs over a custom optical interconnect — Google's secret sauce. Copper can't scale beyond ~60 GB/s at useful distances. Google built silicon photonics transceivers directly into the TPU package. Each chip has six optical links, each at 230 GB/s bidirectional. The entire pod fabric — 29,888 chips with full torus connectivity — is one of the largest interconnected compute fabrics ever built.

Google trained PaLM 540B using 3,800 TPU v4 chips with data parallelism, model parallelism, and pipeline parallelism simultaneously. The training run took 5,186 GPU-days worth of compute. On TPU v4, it took 128 days. [Chowdhery et al., 2022]

**TPU v5e (2023):** The "e" variant, offered on Google Cloud. 172 TFLOPS BF16 per chip. Cheaper, cloud-accessible. The "p" variant remains internal-only, used for Google's largest internal training runs.

---

## AWS Inferentia and Trainium: The ASIC Play

Amazon's approach to accelerator design followed a different philosophy: **inferencing first.**

**Inferentia1 (2019):** Built on GlobalFoundries' 16nm process, 17 billion transistors. 256 matrix-multiply units (MMUs), each capable of INT8 and FP16 MAC operations. The chip introduced the NeuronCore architecture — AWS's custom compute unit, analogous to NVIDIA's CUDA core but designed exclusively for inference.

**Inferentia2 (2022):** 190 TOPS INT8 at 730 GB/s of HBM2 bandwidth. 32 GB of HBM2. 400W TDP. Neuron compiler: translates PyTorch/onnx models into NeuronCore instructions. The Inferentia1 was designed for a single use case: serving pretrained models. No training support. The chip's memory hierarchy was optimized for weight caching — large on-chip scratchpad memory (128 MB per NeuronCore) held model weights that fit, eliminating HBM access for frequently-used layers. For 7B-parameter models in INT8, the weights fit entirely in on-chip SRAM. The inference latency dropped to near-bandwidth-limited minimum.

AWS launched inf1 instances at $0.51/hr for four Inferentia1 chips. Compare to a g4dn instance with a single T4 GPU at $1.05/hr for a single GPU. The Inferentia1 was half the cost of the T4, with comparable INT8 throughput. The catch: the Neuron SDK was immature, model porting took weeks, and only AWS services used it internally at scale.

**Trainium1 (2022):** The training companion. 146 billion TOPS per second. 146 billion INT8 TOPS per chip. 16 NeuronCores per chip. 114 GB HBM2. 768 GB/s memory bandwidth. 600W TDP. The Trainium1 added training operations: backward pass compute, Adam optimizer kernels, gradient accumulation primitives, all in hardware.

The Trainium1's big innovation was **NCCL over RoCE.** Two Trainium1 chips on the same trn1 instance are connected via a 200 GB/s NVLink-equivalent. For multi-instance training, AWS used RDMA over Converged Ethernet (RoCE) at 200 GbE. The bandwidth was 25 GB/s per instance. Training a 70B parameter model across 1024 Trainium1 chips at 6.4 petaFLOPS of aggregate INT8 compute.

AWS claimed 40% better performance-per-dollar than the A100 for training. The catch remained the same: the ecosystem. PyTorch had basic Neuron support. TensorFlow had basic Neuron support. JAX? Not until 2023. CUDA-compatible? Never. Every model port required AWS-specific code changes.

**Trainium2 (2024):** 422 billion INT8 TOPS. 141 GB HBM2e. 1,300 GB/s memory bandwidth. The Trainium2's TDP jumped to 1,000W. AWS positioned it against NVIDIA's H100, claiming 2× better performance-per-dollar for training. The trn2 instance runs at $2.20/hr per chip, versus H100 at $4.00/hr. The price delta is real. The ecosystem gap narrowed but persists: PyTorch integration is better, but the porting effort for existing CUDA codebases remains 3-6 months per team.

**Inferentia3 (2025):** 892 billion INT8 TOPS per chip. 32 GB SRAM for weight caching. 1,200 GB/s of HBM3e bandwidth. The chip is AWS's answer to Blackwell's inference workloads. But the market hasn't followed. AWS reports low utilization of its Inferentia fleet outside AWS internal services and a handful of major customers (Zillow, Shopify, Discord) all reportedly use Inferentia for serving workloads. The adoption curve is the same as every ASIC: excellent for the company that designed it, mediocre for everyone else.

---

## Cerebras: The Wafer-Scale Giant

May 2017. Cerebras Systems announces the Wafer-Scale Engine (WSE). The press release said the chip was the size of a pizza. The chip was the size of a pizza.

**Cerebras WSE-1:** The first wafer-scale chip in history. A 46cm × 46cm piece of silicon. 8.5 trillion transistors. 840 MB of SRAM. 4,096 cores. 9 petaFLOPS of INT8 compute.

The approach was heretical. Every chip manufacturer cuts dies from a silicon wafer — typically 6-12 chips per 300mm wafer. The dies are packaged, tested, binned, shipped. Cerebras used the *entire wafer* as one chip. 8.5 trillion transistors. That's 100× more transistors than a GPU die.

The WSE-1 had no HBM, no GDDR, no external memory. All 840 MB of memory was SRAM, on-chip. The weights for a large language model fit entirely in SRAM. No memory bandwidth bottleneck. No PCIe. No DRAM latency. The model weights were sitting next to the cores that computed on them. The latency was measured in nanoseconds, not microseconds.

The tradeoff: SRAM density is ~20× worse than DRAM. 840 MB of SRAM is enormous. At SRAM's price per bit (~20× DRAM), the memory alone cost more than the compute. But Cerebras argued that for models that fit, the performance was unmatched. No memory wall. No bandwidth limit. The compute was the only bottleneck.

For our benchmarks, this matters as a contrast: [Chapter 36](book_V_ch36_memory_wall.md) is about the memory wall that makes inference memory-bound. Cerebras eliminated the memory wall by design — put all the memory on-chip. The cost: you can only run models that fit. A 175B parameter model in INT8 weights needs ~175 GB. The WSE-1's 840 MB couldn't hold it. The WSE was a brilliant idea that solved the wrong problem: the wrong scale.

The WSE-2 (2021) improved to 8.5 trillion transistors, 18 GB of on-chip SRAM. A massive jump from 840 MB. The WSE-3 (2024) improved to 8.5 trillion transistors, 47 GB of on-chip SRAM. Still not enough for the biggest models, but enough for 7B-parameter models in INT4. The wafer-scale approach scales linearly with wafer size. A 300mm wafer is the maximum. The WSE-3 is a 300mm wafer. You can't make it bigger.

---

## Graphcore IPU: The Different Parallelism Model

Graphcore took a different approach entirely. The IPU (Intelligence Processing Unit) wasn't optimized for matrix multiply. It was optimized for **arbitrary tensor operations**.

Where the TPU is a systolic array designed exclusively for matrix multiply, the Graphcore IPU is a mesh of 512 tiles, each tile a complete compute unit with its own SRAM, its own L1 instruction cache, and its own interconnect to neighboring tiles. The tiles communicate through a high-bandwidth on-chip network. The programming model is **actor-based**: each tile is an independent processor that sends and receives data between tiles.

**Graphcore IPU-Marker 2 (2023):** 56,500 TOPS of INT8 compute. 8 GB of on-chip SRAM per IPU. 400 GB/s internal bandwidth. The IPU-Marker 2 could be configured as a cluster: pods of 256 IPUs were interconnected via CXL at 120 GB/s.

The IPU's advantage was flexibility. A systolic array is fast for matrix multiply but terrible for anything else. Attention, activations, tokenization, custom operations — all require offloading to a CPU or GPU. The IPU's flexible tile architecture could run any tensor operation, not just matrix multiply. The disadvantage: it was slower at matrix multiply. Raw INT8 throughput was competitive but not better than a TPU v4.

The IPU was used for training language models, but adoption remained limited. Poet (a UK AI startup), SambaNova, and a few European research groups adopted the IPU for language models at scale. The programming model, IPU's Poplar SDK, was fundamentally different from anything in the CUDA ecosystem. Developers who knew PyTorch couldn't simply add an IPU backend — they had to learn Poplar's actor-based programming model.

By 2024, Graphcore pivoted. The company raised funding rounds, struggled with go-to-market, and restructured. The IPU-Mark 2 became a niche product. The broader lesson: even with a better architecture for certain workloads, the ecosystem lock-in is insurmountable.

---

## Why GPUs Won

The GPUs won. Not because they were architecturally superior. But because **NVIDIA built CUDA.**

The timeline tells the story:

- **2006:** NVIDIA releases CUDA. A C-like programming language, a compiler (`nvcc`), a runtime, a debugger, a profiler. The first end-to-end GPU programming platform.
- **2008:** CUDA Toolkit 2.0 adds `nvcc` C++ support. The ecosystem begins.
- **2012:** AlexNet wins ImageNet on two GTX 580s. Deep learning needs GPUs. CUDA is the only option.
- **2017:** cuDNN (CUDA Deep Neural Network library) matures. cuBLAS (CUDA Basic Linear Algebra Subprograms) is production-ready. cuSPARSE (CUDA Sparse Matrix library) for sparse models. TensorRT for inference.
- **2020:** NVIDIA cuQuant for automatic precision migration (FP16 → FP32). The stack is complete.

The CUDA stack in 2026 includes:

| Library | Purpose | Age |
|---------|---------|-----|
| cuBLAS | Dense matrix multiply | 15+ years |
| cuSPARSE | Sparse matrix multiply | 10+ years |
| cuDNN | Depth convolution, pooling, activations, normalization | 10+ years |
| cuFFT | Fast Fourier transforms | 15+ years |
| NCCL | Multi-GPU communication | 5+ years |
| CUDA Graphs | Kernel launch graph optimization | 3+ years |
| CUTLASS | Template library for CUDA Tensor Cores | 8+ years |

The stack includes hundreds of libraries, each with years of optimization. The most widely-used libraries, cuBLAS, has been optimized for every NVIDIA architecture since Kepler. It knows how to handle padding, alignment, coalescing, occupancy, everything. It is faster than anything a competing team could build in 10 years.

The CUDA moat is **software.** The hardware — the Tensor Cores, the HBM, the NVLink — is impressive. But it's the software that makes the hardware usable. And the software is 15+ years of accumulated work.

---

## The CUDA Moat: Why Everyone Copies NVIDIA's API

Every competitor copies NVIDIA's API. Not because they lack imagination. Because the ecosystem is built around CUDA.

**PyTorch:** The default backend is `torch.cuda`. Every operation — `torch.matmul`, `torch.bmm`, `torch.nn.functional.linear` — dispatches to cuDNN/cuBLAS by default. The `torch.compile` with Triton generates CUDA kernels. The entire framework is built around CUDA.

**TensorFlow:** Same story. `tf.device('/GPU:0')` dispatches to CUDA ops. The `tf.keras` optimizer defaults. The `tf.function` tracing generates CUDA graphs via XLA → CUDA.

**JAX:** The `jaxlib` backend: GPU = CUDA. The `jax.numpy` functions dispatch to cuBLAS. The `jax.lax` functions generate Triton code is CUDA.

**Triton:** OpenAI's Triton compiler generates CUDA kernels from Python. It's a "GPU programming language" that compiles down to CUDA SASS (the lowest-level NVIDIA GPU instruction set). Triton is the closest thing to an open standard for GPU programming. It's still CUDA.

Even the open-source alternatives copy NVIDIA's API surface:

- **AMD ROCm:** The `hipBLAS` is a drop-in replacement for cuBLAS. The `hipify` tool converts CUDA code to HIP code. The goal: "CUDA-compatible."
- **Intel oneAPI:** The `oneDNN` library mirrors cuDNN's API. The `sycl` programming model aims for portability across Intel, AMD, and NVIDIA GPUs. The reality: it runs best on Intel GPUs. It's not CUDA.
- **OpenCL:** The most widely-ported GPU programming standard runs on AMD, Intel, ARM — and nobody's ever heard of it in the ML world.

The CUDA moat is not technical. It's sociological. Every ML engineer knows CUDA. Every ML paper benchmarks on NVIDIA GPUs. Every ML course teaches CUDA. The collective knowledge of millions of developers is locked into CUDA.

AMD's ROCm is the best alternative. The `hipBLAS` is nearly a drop-in replacement for cuBLAS. The `hipDNN` mirrors cuDNN. The `Triton` compiler works on AMD GPUs. The `PyTorch` runs on ROCm. But the **bugs** are the moat. ROCm has fewer developer-hours of testing and optimization. A CUDA kernel works. A ROCm kernel works 95% of the time. The 5% of failures are the ones that keep users on CUDA.

---

**👤 The Human Story — Cerebras: The Pizza-Sized Gamble**

Sunoo Park founded Cerebras in 2016 after leaving Google Brain, where he led ML chip research. The company's name comes from the "cerebrum" — the outer layer of the brain where cognition happens. Park believed the industry's approach to AI hardware was wrong: cut silicon into small chips, package them, connect them with wires. The wires were the bottleneck. The packaging added latency. The interconnect added cost.

Park's insight was simple: what if one chip was the size of a pizza?

The engineering challenge was enormous. A 300mm wafer is the standard semiconductor wafer size. Making the *entire wafer* into one chip meant every transistor on the wafer had to work. A standard 300mm wafer produces ~200 dies at typical defect rates. If any die has a defect, that die is scrapped. The surviving dies are packaged and shipped.

Cerebras had to yield 100% of the wafer. If any of the 8.5 trillion transistors is defective, the entire chip fails. The solution: Cerebras designs the WSE with redundancy. The 4,096 cores include extra cores that are defective. Cerebras also worked with TSMC to achieve defect density of ~2 defects per 10 trillion transistors — a record for TSMC's 7nm process.

Park's leadership style mirrored the company's engineering: long-bet, high-conviction, and relentless. Cerebras burned through $800M+ years, 400+ employees, $1 billion. The WSE-3 shipped in 2024 but the Wafer-Scale Engine is the only wafer-scale chip ever built. No competitor has attempted the approach. The yield requirements are brutal. The manufacturing cost per chip. But when it works, the performance-per-dollar is staggering.

Cerebras is profitable since late 2024. The WSE-3 sells at $2.5M per system ($4.5M with the required cooling infrastructure). A Cerebras system can train a 175B-parameter model in 15 days. 175B-parameter model in 15 days. The same model would take 60+ days on NVIDIA H100 clusters. The speedup is 4×.

The question facing Cerebras: as models grow beyond 175B parameters, the SRAM can't hold the weights. The WSE-3's 47 GB is insufficient for trillion-parameter models. Cerebras is working on WSE-4, targeting 100+ GB of on-chip SRAM. If they can achieve it, the wafer-scale approach could scale to trillion-parameter models. If they can't, the approach hits a hard ceiling at ~70B-parameter models.

The pizza analogy is apt. You can't go bigger than 18 inches. The wafer size is the ceiling. Beyond that, you need a new form factor. A new paradigm. A new approach to packaging — silicon interposers, chiplets, or something else entirely. The pizza has room for toppings, but not for a bigger crust.

---

**📡 Industry Pulse — AMD's MI300: The First Real Competitor**

March 2023. AMD unveils the **MI300X** at a press event in Santa Clara. The numbers stunned the room:

- **192 billion transistors** across 13 chiplets
- **128 GB HBM3** — double the H100's 80GB HBM3
- **2× the H100's frame buffer (192B vs. H100's 80GB
- **3 TB/s memory bandwidth**
- **200W TDP per chiplet** → ~900W TDP total

The MI300X was the first chip that could *physically* hold a 100B+ parameter model in BF16 weights and had enough memory bandwidth. The H100's 80 GB couldn't. The MI300X's 192 GB could.

The MI300X was not CUDA-compatible. It ran ROCm 6.0. The `hipBLAS` was mature. The `hipDNN` was catching up. But the real question wasn't performance. It was **availability.**

AMD's MI300X was built on TSMC's 4nm process. TSMC was already at full capacity producing H100s for NVIDIA. AMD's MI300X shipped to production volume: ~300,000 units per year. NVIDIA produced ~2.5M H100s per year. The capacity disparity was the real barrier. Not the software gap. Not the performance gap. **Capacity.**

AWS, Microsoft, Oracle — all bought MI300X chips. Azure ML offered MI300 instances at $2.50/hr per chip, 37% cheaper than H100 at $4.00/hr. AWS offered MI300 instances on EC2 at $2.35/hr per chip. Oracle Cloud offered MI300 instances at $1.50/hr per chip. The MI300X was 40% cheaper. The question was: were customers willing to port their PyTorch code?

Some were. Meta ported LLaMA training to ROCm. The port took 3 months. The performance was 90% of CUDA's on NVIDIA. The cost savings: 37%. The ROI was clear. Meta used MI300X for large-scale inference serving.

Others weren't. The majority of ML workloads remained on CUDA. The port effort, even with hipify (the CUDA-to-ROCm conversion tool), was 2-6 months per codebase. For companies already running on H100 clusters, the opportunity cost of porting exceeded the hardware savings.

The MI300X proved something important: AMD could build a chip competitive with NVIDIA on silicon. The ROCm software gap was closing. The MI300X was a credible competitor to H100. The MI300 series: MI300A (CPU+GPU combo) and MI300X (GPU only). The MI300A targeted the DGX form factor. The MI300X targeted the H100 directly.

The MI300X was the first time since 2017 that NVIDIA wasn't the only game in town. The market took notice. Cloud providers diversified their GPU offerings. Customers had options. For the first time, the CUDA moat had a real threat.

**But the moat held.** By mid-2024, NVIDIA's B100 and B200 were shipping. The Blackwell architectures were 2-3 generations ahead of MI300X. The MI300X was competing against H100, not B100. The CUDA ecosystem continued to grow. The MI300X was credible, but it wasn't a threat. It was a speed bump, not a wall.

---

**🕳️ Technical Rabbit Hole — TPU MXU vs. GPU Tensor Core: Instruction-Level Differences**

The TPU's MXU and NVIDIA's Tensor Core both do the same mathematical operation (matrix multiply-accumulate). But they do it very differently.

**NVIDIA Tensor Core (Volta, 2017):**
- 4×4×4 MMA: `D = A × B + C` where A, B are 4×4 FP16 matrices, C and D are 4×4 FP32 matrices.
- One Tensor Core can compute a 4×4→4×4 matrix multiply in a single cycle.
- Multiple Tensor Cores per SM: 8 per SM in Volta, 16 in Turing, 32 in Ampere, 48 in Hopper.
- Tensor Cores are embedded in the SM (Streaming Multiprocessor). The SM handles memory, scheduling, and control flow. Tensor Cores only do the math.
- **Key instruction:** `mma.sync.aligned.m16n8k16.row.col.f16.f16.f32.f32` — a CUDA PTX instruction that launches a 16×8×16 (4×4) MMA operation.

**Google TPU MXU (v1, 2016):**
- Systolic array: 256×256 grid of 8-bit multipliers.
- Data flows through the grid like blood through blood vessels (hence "MXU" — Matrix eXcitation Unit). Each multiplier receives data from its left and top neighbors, multiplies them, and routes the partial sum to its right and bottom neighbors.
- The MXU computes a full 256×256 matrix multiply in 256 clock cycles: 256 cycles × 256×256 multipliers = 16,777,216 partial products per cycle.
- **Key difference:** The MXU is *one big* systolic array. The Tensor Core is *many small.* TPU MXU: 256×256 → 16,777,216 multipliers. GPU Tensor Core: 4×4 → 256 multipliers per Tensor Core, 32 Tensor Cores per SM → 8,192 multipliers per SM, 108 SMs per GPU → 884,736 multipliers (H100).

**Systolic Arrays vs. Warp-Level SIMT:**
The systolic approach is simpler at the instruction level. One MXU instruction feeds a weight matrix and an input vector into the array, and the array computes the entire output in O(n) cycles. No scheduling. No warp management. No divergence.

The Tensor Core approach is more flexible. Each Tensor Core can operate on different data. Different SMs run different operations. The warp scheduler (4 warps per SM, 64 total threads) handles execution in parallel. The SM scheduler interleaves warps from different warps, overlapping instructions from different warps, and hiding the latency of memory accesses by switching to another warp when one warp is stalled on memory.

**The tradeoff:**
- **Systolic (TPU):** Simple, fast, but inflexible. Great for matrix multiply. Terrible for everything else. Attention requires custom MXU instructions. Activations require offloading to the TPU's scalar cores.
- **SIMT (GPU):** Flexible, schedulable, but complex. CUDA kernels can do anything. But the warp divergence, scheduling overhead, and memory coalescing requirements mean the programmer must understand the hardware to get peak performance.

For LLM inference, the systolic approach wins if the model fits. The WSE-3's systolic array processes matrix multiplications at sustained peak utilization. No scheduling overhead. No warp management. Pure throughput.

For LLM training, the GPU's SIMT wins. Training requires backpropagation, dynamic computation graphs, custom kernels, gradient accumulation. The GPU's flexibility is essential. Systolic arrays struggle with non-matrix operations common in training: attention masks, gradient clipping, activation functions, layer normalization.

The MXU is faster at matrix multiply. The Tensor Core is faster at everything else. The TPU is a specialist. The GPU is a generalist. And in ML, the generalist wins because ML is not just matrix multiply. It's matrix multiply, plus attention, plus activation, plus data loading, plus gradient clipping, plus everything else, and the GPU does it all.

---

## The Post-GPU Reality

The post-GPU reality is not a world without GPUs. It's a world where GPUs are the incumbent, and every competitor must overcome the CUDA moat to displace them.

The ASICs — TPUs, Trainiums, Inferentias, WSSEs, IPUs — are all superior at their specific workloads. But none of them are general-purpose. None of them can run existing code. None of them have decades of ecosystem maturity.

The CUDA moat is not a moat at it. The CUDA moat. It is the **sociological** moat. CUDA. It runs on CUDA because every ML framework dispatches to CUDA. It runs on CUDA because every ML paper benchmarks on CUDA. It runs on CUDA because every ML course teaches CUDA. It runs on CUDA because CUDA is the default.

The hardware wars will continue. AMD will release MI400. Intel will release Gaudi 3. AWS will release Trainium3. Google will release TPU v6. Cerebras will release WSE-4. Graphcore will release IPU-Mark 3. They'll all copy NVIDIA's API surface. They'll all claim better performance-per-dollar. And the CUDA moat will remain.

Not because the hardware is better. Because the software is better.

---

## Cross-Links

- See [Chapter 35](book_V_ch35_gpu_evolution.md) for the GPU architecture lineage that established NVIDIA's lead
- See [Chapter 36](book_V_ch36_memory_wall.md) for why memory bandwidth is the bottleneck that ASICs like Cerebras tried to solve
- See [Chapter 38](book_V_ch38_distributed_computing.md) for how TPU's ICI and NVIDIA's NVLink enable multi-chip scaling
- See [Chapter 43](book_V_ch43_economics_ai.md) for the cost analysis of running workloads on TPUs vs. GPUs
- See [Chapter 14](book_III_ch14_quantization.md) for how INT8 and FP8 support across accelerators shapes quantization strategies
- See [Chapter 16](book_III_ch16_vllm.md) for how vLLM's CUDA kernels achieve inference throughput
- See [Chapter 25](book_III_ch25_cloud-gpu-economy.md) for cloud pricing of accelerator instances

---

## References

- Google. (2016). "Improving Deep Learning Scalability via the Google TPU." *Hot Cloud*. [Google Cloud Blog](https://cloud.google.com/blog/products/compute/tpu-v1-announcements)
- Google. (2017). "TPU v2: A Deep Learning System that Scales." *HPCC*. [Google Cloud Blog](https://cloud.google.com/blog/products/compute/tpu-v2-announcements)
- Google. (2018). "TPU v3: A Deep Learning Accelerator for the Cloud." *Google Cloud Blog*. [cloud.google.com/tpu](https://cloud.google.com/tpu)
- Google. (2020). "TPU v4: The Next Generation of the TPU v4 architecture for the Cloud." *Hot Chips*. [Google Cloud Blog](https://cloud.google.com/blog/products/compute/tpu-v4-announcements)
- Google. (2022). "TPU v5p: The Pod-Optimized TPU." *Google Cloud Blog*. [cloud.google.com/tpu](https://cloud.google.com/tpu)
- Chowdhery, A., Narang, S., Devlin, J., et al. (2022). "PaLM: Scaling Language Modeling with Pathways." *arXiv:2204.02311*. [Google Research](https://ai.googleblog.com/2022/04/pathways-language-model-palm-scaling.html)
- AWS. (2019). "Announcing AWS Inferentia: Accelerated ML Inference." [AWS News Blog](https://aws.amazon.com/blogs/aws/announcing-aws-inferentia-accelerated-ml-inference/)
- AWS. (2022). "Trainium: Custom ML Training Chip for AWS." [AWS News Blog](https://aws.amazon.com/blogs/aws/trainium-custom-ml-training-chip/)
- AWS. (2024). "Trainium2: Next-Gen ML Training Processor." [AWS News Blog](https://aws.amazon.com/blogs/aws/trainium2/)
- AWS. (2025). "Inferentia3: Next-Gen ML Inference Chip." [AWS News Blog](https://aws.amazon.com/blogs/aws/inferentia3/)
- Cerebras Systems. (2017). "Introducing the Wafer-Scale Engine: The World's Largest Chip." [Cerebras Blog](https://www.cerebras.net/blog/introducing-wse/)
- Cerebras Systems. (2021). "Announcing WSE-2: The Next Generation Wafer-Scale Engine." [Cerebras Blog](https://www.cerebras.net/blog/announcing-wse-2/)
- Cerebras Systems. (2024). "Announcing WSE-3: 3rd Gen Wafer-Scale Engine." [Cerebras Blog](https://www.cerebras.net/blog/wse-3/)
- Graphcore. (2019). "The 1st Generation IPU: Architecture Overview." [Graphcore Developer](https://www.graphcore.ai/developer-resources/whitepapers)
- Graphcore. (2023). "IPU-Marker 2: Scaling the Intelligence Processing Unit." [Graphcore](https://www.graphcore.ai/news/ipu-mark-2)
- NVIDIA. (2006). "CUDA: Compute Unified Device Architecture." *SC06*. [NVIDIA Developer](https://developer.nvidia.com/cuda-zone)
- NVIDIA. (2024). "CUDA Toolkit Documentation." [NVIDIA Developer](https://developer.nvidia.com/cuda-toolkit)
- AMD. (2023). "AMD Instinct MI300 Series Accelerate Intelligence." [AMD Product Page](https://www.amd.com/en/products/accelerators/instinct/mi300)
- Dao, T., Fu, D., Ermon, S., Rudra, A., & Ressler, C. (2022). "Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations." *arXiv:2208.04603*. [OpenAI Research](https://openai.com/research/triton)
- Microsoft. (2023). "Meta's LLaMA Training on Microsoft Azure with NVIDIA GPUs." [Microsoft Azure Blog](https://azure.microsoft.com/en-us/blog/metas-llama-training-on-microsoft-azure-with-nvidia-gpus/)

---

**👤 The Human Story — The Pizza-Sized Gamble**

Sunoo Park, a physicist at Google Brain, where he led ML chip research. The company's name comes from the "cerebrum" — the outer layer of the brain where cognition happens. Park believed the industry's approach to AI hardware was wrong: cut silicon into small dies, package them, connect them with wires. The wires were the bottleneck. The packaging added latency. The interconnect added cost.

Park's insight was simple: what if one chip was the size of a pizza?

The engineering challenge was enormous. A 300mm wafer is the standard semiconductor wafer size. Making the *entire wafer* into one chip meant every transistor on the wafer had to work. A standard 300mm wafer produces ~200 dies at typical defect rates. If any die has a defect, that die is scrapped. The surviving dies are packaged and shipped.

Cerebras had to yield 100% of the wafer. If any of the 8.5 trillion transistors is defective, the entire chip fails. The solution: Cerebras designs the WSE with redundancy. The 4,096 cores include extra cores that can be remapped if adjacent cores fail. Cerebras also worked with TSMC to achieve defect density of ~2 defects per 10 trillion transistors — a record for TSMC's 7nm process.

Park's leadership style mirrored the company's engineering: long-bet, high-conviction, and relentless. Cerebras built the WSE-1 in 2017, WSE-2 in 2022, and WSE-3 in 2024, burning through $1 billion over eight years. The WSE-3 ships in 2024. Cerebras became profitable in late 2024. The WSE-3 sells at $2.5M per system ($4.5M with the required cooling infrastructure). A Cerebras system can train a 175B-parameter model in 15 days. The same model would take 60+ days on NVIDIA H100 clusters. The speedup is 4×.

The question facing Cerebras: as models grow beyond 175B parameters, the SRAM can't hold the weights. The WSE-3's 47 GB is insufficient for trillion-parameter models. Cerebras is working on WSE-4, targeting 100+ GB of on-chip SRAM. If they can achieve it, the wafer-scale approach could scale to trillion-parameter models. If they can't, the approach hits a hard ceiling at ~70B-parameter models.

The pizza analogy is apt. You can't go bigger than 18 inches. The wafer size is the ceiling. Beyond that, you need a new form factor. A new approach to packaging — silicon interposers, chiplets, or something else entirely. The pizza has room for toppings, but not for a bigger crust.