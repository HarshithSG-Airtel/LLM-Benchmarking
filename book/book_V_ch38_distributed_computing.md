# Chapter 38: Distributed Computing — When One GPU Isn't Enough

---

## The All-Reduce Problem

You have a 70B-parameter model. Your best GPU holds 192 GB. BF16 weights: 140 GB. Fine. Add optimizer state (Adam: 2× the weights in FP32, plus momentum): another 560 GB. The model doesn't fit. Not even close.

You could quantize. You could prune. Or you could throw more GPUs at it — which is what everyone actually does.

Distributed training isn't an optimization. It's a necessity. Any model over roughly 10B parameters needs multiple GPUs just to hold its own weights and optimizer state. The question isn't *if* you'll go distributed. It's *how*.

The fundamental operation that everything rests on is all-reduce. Every training step, every GPU computes gradients on its shard of the batch. Those gradients need to be averaged across all GPUs before the optimizer updates the weights. All-reduce is the heartbeat of distributed training. Get it wrong, and your 8-GPU cluster trains at 40% the speed of one GPU.

```python
import torch.distributed as dist

# The core operation: average gradients across all ranks
dist.all_reduce(grad, op=dist.ReduceOp.SUM)
grad /= dist.get_world_size()
```

That's the naive version. The actual implementation is a ring-allreduce, and the difference matters.

In a naive approach, one GPU gathers all gradients and broadcasts the average back — sequential, bottlenecked by a single link. Ring all-reduce distributes the work: each GPU sends partial sums around a ring topology, accumulating as it goes. With N GPUs, the communication complexity is O(N × model_size), and the bandwidth is used in parallel across all links. For 8 GPUs, ring all-reduce is 3-5× faster than all-to-one.

```python
# PyTorch's default: NCCL ring all-reduce (automatic on .all_reduce)
dist.all_reduce(grad, op=dist.ReduceOp.SUM, group=dist.group.WORLD)

# For custom groups (e.g., within-node only):
node_group = dist.new_group(ranks=list(range(8)))
dist.all_reduce(grad, op=dist.ReduceOp.SUM, group=node_group)
```

---

## The Collective Family

All-reduce is just one of the collective operations you'll need. Understanding the full family helps you understand how different parallelism strategies compose.

**Broadcast** — one GPU has data, everyone needs it. Used for checkpoint loading and initialization.

```python
# Rank 0 loads the checkpoint, broadcasts to all ranks
if dist.get_rank() == 0:
    state_dict = torch.load("checkpoint.pt", map_location="cuda")
else:
    state_dict = None

state_dict = dist.broadcast_object_list(
    [state_dict] if state_dict is not None else [None],
    src=0
)[0]
```

**All-gather** — every GPU has data, every GPU needs everyone's data. Used in attention layers for sequence-parallel training.

```python
# Each rank holds a chunk of the sequence; gather chunks from all ranks
local_chunks = torch.empty(
    [world_size, chunk_size, hidden_dim],
    device="cuda",
    dtype=torch.float16
)
local_chunks[rank] = my_chunk

dist.all_gather(local_chunks_list, local_chunks[rank])
full_sequence = local_chunks.reshape(-1, hidden_dim)
```

**Reduce-scatter** — the two-step breakdown of all-reduce. First, sum everything on one GPU per chunk. Then scatter chunks to different GPUs. This is how ZeRO-3 works.

```python
# Input: full gradient on each GPU
# Output: each GPU gets a chunk of the summed gradient
output = torch.empty(
    local_size, device="cuda", dtype=grad.dtype
)
dist.reduce_scatter_output=output, input_list=grad_chunks)
```

NCCL (NVIDIA Collective Communications Library) is what implements these operations efficiently on NVIDIA hardware. It's built into PyTorch — when you call `dist.all_reduce`, NCCL is underneath. It selects the right algorithm based on cluster topology: ring for modest sizes, tree for 32+ GPUs, and a hybrid ring-tree for the Goldilocks zone of 8-32.

```python
# NCCL backend is automatic when using CUDA + PyTorch
dist.init_dist(backend="nccl")

# Inspect NCCL algorithm selection
import os
os.environ["NCCL_ALGO"] = "RING"  # force ring
os.environ["NCCL_ALGO"] = "TREE"  # force tree
os.environ["NCCL_ALGO"] = "ALL"   # let NCCL choose (default)
```

**Knowledge Leaf 1 — 📊 Real-World Numbers**

The number that separates people who understand distributed training from those who don't: NVLink bandwidth vs PCIe bandwidth.

| Interconnect | Bandwidth (unidirectional) | Bandwidth (bidirectional) |
|---|---|---|
| PCIe 4.0 x16 | 16 GB/s | 32 GB/s |
| PCIe 5.0 x16 | 32 GB/s | 64 GB/s |
| NVLink 2.0 (V100) | 15 GB/s (per link) | 300 GB/s (12 links) |
| NVLink 3.0 (A100) | 30 GB/s (per link) | 600 GB/s (12 links) |
| NVLink 4.0 (H100) | 50 GB/s (per link) | 900 GB/s (18 links) |

An 8× H100 box with NVLink has 900 GB/s between any pair of GPUs. The same GPUs connected through PCIe 4.0 have 32 GB/s. That's a **28× difference**. The all-reduce for a 70B model's gradients is ~280 GB per step. Over NVLink 4.0: 0.3 seconds. Over PCIe 4.0: 8.7 seconds. The PCIe version is so slow that forward and backward passes complete *before* the gradients finish synchronizing.

This is why [Chapter 37](book_V_ch37_accelerators_beyond_gpus.md) matters — the interconnect is the accelerator. The GPUs just compute. NVLink moves the data that makes computation possible. When you rent an 8× H100 node on cloud, you specifically need the SXM variant with NVLink, not the PCIe variant. The price difference is 10-20%. The throughput difference is 3-5×.

**Knowledge Leaf 3 — 🏛️ Historical Sidebar: Deep Blue**

Before distributed training meant GPUs and all-reduce, there was Deep Blue. IBM's 1997 chess computer that beat Garry Kasparov was the first widely-known distributed AI system — and it was embarrassingly parallel.

Deep Blue used 48 custom VLSI chess processors, each evaluating 200 million chess positions per second. Each processor ran the same algorithm independently, exploring different branches of the search tree. They communicated through a crossbar switch running at 1.28 GB/s. No gradients to synchronize. No all-reduce. Just divide the chess positions among 48 processors and aggregate the results.

The contrast with modern distributed training is stark. Deep Blue's processors were homogeneous, the workload was cleanly partitionable, and communication was infrequent. Modern distributed training has massive models that can't fit on one GPU, gradient synchronization needed every single step, and communication that rivals computation in cost. Deep Blue was the easy mode of distributed computing. Training Llama-3-70B on 128 GPUs is the hard mode.

IBM spent 9 years building Deep Blue. Meta spent 9 months training Llama-3. Different machines. Different problems. Same fundamental challenge: when one brain isn't enough, how do you wire more together?

---

## Data Parallel: The Default

Data parallelism is the simplest form of distributed training. Every GPU holds a complete copy of the model. Each GPU gets a different mini-batch. Gradients are averaged via all-reduce. Done.

```python
# PyTorch DDP — the baseline everyone starts from
model = MyModel()
model = torch.nn.parallel.DistributedDataParallel(
    model,
    device_ids=[local_rank],
    output_device=local_rank,
    find_unused_parameters=False
)

optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)

for batch in dataloader:
    optimizer.zero_grad()
    loss = model(batch["input_ids"], labels=batch["labels"])
    loss.backward()
    optimizer.step()
    # DDP hooks handle all-reduce automatically
```

DDP uses gradient buckets: instead of all-reducing each parameter individually, it groups parameters into buckets (~25 MB each), all-reduces the buckets, then updates. This amortizes communication overhead. The hook mechanism ensures all-reduce overlaps with backward pass computation — as layer N's gradients are being computed, layer N-1's gradients are already being all-reduced.

```python
# Buckets are configured in NCCL
os.environ["NCCL_BUFFSIZE"] = "2147483648"  # 2 GB bucket

# DDP gradient hook for overlap
model = DDP(model, gradient_as_bucket_view=True)
```

Data parallelism scales well until the model doesn't fit in one GPU's memory. At that point, you need more creative strategies. The model is the shared constraint. You either partition the model, partition the optimizer state, or partition both.

**The data loading problem** is unique to distributed training. In single-GPU mode, you load one batch at a time. In DDP with 8 GPUs, each GPU loads a different batch. The DataLoader needs to yield 8× more data. But more importantly, the batches need to be *different*. If your DataLoader isn't using `DistributedSampler`, every GPU sees the same data, and your effective batch size is 1 (with 8× wasted compute).

```python
from torch.utils.data.distributed import DistributedSampler

dataset = MyDataset()
sampler = DistributedSampler(
    dataset,
    num_replicas=dist.get_world_size(),
    rank=dist.get_rank(),
    shuffle=True
)
dataloader = DataLoader(
    dataset,
    batch_size=32,
    sampler=sampler,
    num_workers=4
)
```

`DistributedSampler` partitions the dataset indices across ranks. Rank 0 gets samples `[0..N/8)`, rank 1 gets `[N/8..2N/8)`, etc. During epoch boundaries, `sampler.set_epoch(epoch)` reshuffles the partition. This connects back to the DataLoader architecture covered in [Chapter 10](book_II_ch10_pytorch_data_loading.md) — the sampler is the distributed version of the same indexing problem.

Why distributed training changes data loading entirely: with a single GPU, you prefetch to hide CPU-GPU transfer latency. With 8 GPUs, you need 8× the throughput from your storage system. A single NVMe drive that handles one GPU will saturate with 8 GPUs trying to read 8 different mini-batches simultaneously. You need per-GPU workers, per-GPU pin_memory buffers, and often a distributed filesystem or shared memory staging area. See the NUMA considerations from [Chapter 36](book_V_ch36_memory_wall.md) — they multiply across ranks.

---

## ZeRO: Dividing the Optimizer

ZeRO (Zero Redundancy Optimizer) from DeepSpeed is the most important innovation in distributed training since DDP. The insight is brutally simple: in DDP, every GPU holds a complete copy of the model parameters, gradients, and optimizer state. That's 7× the model size in memory per GPU (parameters in BF16 + gradients in BF16 + FP32 master weights + FP32 momentum + FP32 variance).

ZeRO partitions this state across GPUs. Three levels:

**ZeRO-1: Partition optimizer state only.**

```python
# DeepSpeed config for ZeRO-1
{
    "zero_optimization": {
        "stage": 1,
        "contiguous_gradients": true
    }
}
```

Each GPU holds 1/N of the optimizer state. The forward and backward passes are unchanged — every GPU still has the full model. Only the optimizer step requires communication: reduce-scatter the gradients, update the local optimizer state, broadcast the updated parameters back. Saves roughly 5× model size in memory. Enough to fit larger batch sizes.

**ZeRO-2: Partition optimizer state + gradients.**

```python
{
    "zero_optimization": {
        "stage": 2,
        "contiguous_gradients": true,
        "reduce_scatter": true
    }
}
```

Gradients are partitioned after backward: each GPU keeps only its assigned gradient shards. Saves another ~2× model size. Communication happens via reduce-scatter (asynchronous with backward) and then all-gather for the optimizer step. This is where ZeRO starts meaningfully impacting wall-clock time — more communication, but much more memory headroom.

**ZeRO-3: Partition everything — optimizer, gradients, and parameters.**

```python
{
    "zero_optimization": {
        "stage": 3,
        "contiguous_gradients": true,
        "reduce_scatter": true,
        "overlap_comm": true,
        "sub_group_size": 1e12,
        "reduce_bucket_size": 1e9,
        "param_persistence_threshold": 1e6,
        "offload_optimizer": {
            "device": "cpu",
            "pin_memory": true
        },
        "offload_param": {
            "device": "cpu",
            "pin_memory": true
        }
    },
    "train_micro_batch_size_per_gpu": 1,
    "gradient_accumulation_steps": 16
}
```

ZeRO-3 partitions the model parameters themselves across GPUs. The forward pass needs an all-gather for each layer's weights before computation, and the backward pass uses reduce-scatter to partition gradients. This is the communication-heavy option: more all-gathers and reduce-scatters per step than vanilla DDP. But it's the only way to train models that genuinely don't fit in the combined VRAM of your cluster.

ZeRO-3 with CPU offloading takes this further: parameters and optimizer state that aren't actively needed are moved to system RAM. The GPU holds only what it needs for the current layer's computation. This lets you train models larger than your total GPU memory — a 70B model on 8× 80GB A100s (640 GB total) works because the active parameter set per layer is small, and CPU RAM provides the overflow.

The trade-offs are concrete:

| Strategy | Memory Savings | Communication Overhead | Best For |
|---|---|---|---|
| DDP | 0× (full copy) | 1 all-reduce/step | Models that fit on 1 GPU |
| ZeRO-1 | ~3× | 1 reduce-scatter + 1 all-gather | Slightly oversized models |
| ZeRO-2 | ~4× | More frequent reduce-scatter | Models near GPU limit |
| ZeRO-3 | ~7× | All-gather per layer, reduce-scatter per layer | Models exceeding total VRAM |

---

## Tensor Parallelism: Megatron's Game

ZeRO partitions optimizer state. Tensor parallelism partitions the model itself — specifically, the weight matrices inside each layer. Megatron-LM from NVIDIA introduced the practical version.

The insight: a linear layer with weight matrix W can be split. If you're computing `output = input @ W.T`, you can split W along its columns. GPU 0 computes `input @ W0.T`, GPU 1 computes `input @ W1.T`. The outputs are concatenated. This is a straightforward matrix multiply partition — no communication needed during the forward pass, just an all-reduce at the end to sum contributions if the split is along columns instead.

```python
# Megatron-LM style tensor parallelism for a linear layer
class ColumnParallelLinear(torch.nn.Module):
    def __init__(self, in_features, out_features, tp_group):
        super().__init__()
        self.tp_size = dist.get_world_size(tp_group)
        self.tp_rank = dist.get_rank(tp_group)
        
        # Each GPU gets a shard of the output dimension
        shard_size = out_features // self.tp_size
        self.weight = torch.nn.Parameter(
            torch.empty(shard_size, in_features)
        )
        # Bias split similarly
        self.bias = torch.nn.Parameter(torch.empty(shard_size))
    
    def forward(self, input):
        # Local matrix multiply — no communication needed
        output = F.linear(input, self.weight, self.bias)
        # output is already the right shard; caller assembles
        return output
```

Megatron splits attention layers differently from MLP layers:

- **Attention:** The Q, K, V projections are split by *heads*. Each GPU computes attention for its assigned heads. The output projection splits by columns. The attention scores themselves require an all-reduce because each GPU only has a subset of heads but the softmax needs the full set.
- **MLP:** The first linear layer splits by columns (each GPU computes a shard of the intermediate activations). The second splits by rows (each GPU reduces its shard). The communication is two all-reduces per MLP layer.

Tensor parallelism is constrained by the interconnect. You want tensor-parallel GPUs to be on the same NVSwitch fabric — ideally the same NVLink domain. Cross-node tensor parallelism over InfiniBand adds latency that destroys the benefit. Typical configuration: tensor parallelism within a node (2, 4, or 8 GPUs), data parallelism across nodes.

```python
# Megatron-Style parallel setup
import deepspeed
from megatron.core import mpu, parallel_state

# TP group: GPUs 0-3 share layers
# DP group: nodes 0-3 each have their own replica
mpu.initialize_model_parallel(tensor_model_parallel_size=4)
dist.init_process_group(backend="nccl")

# Model is split across TP group
model = GPTModel(
    num_layers=48,
    hidden_size=6144,
    num_attention_heads=64,
    parallel_config=ParallelConfig(
        tensor_model_parallel_size=4,
        pipeline_model_parallel_size=2,
    )
)
```

---

## Pipeline Parallelism: The Deep Split

When even tensor parallelism across 8 GPUs doesn't suffice, you split the model across layers. Pipeline parallelism assigns contiguous sets of layers to different GPUs. GPU 0 handles layers 1-12, GPU 1 handles layers 13-24, etc.

The problem: a pipeline is sequential. GPU 1 can't compute layers 13-24 until GPU 0 finishes layers 1-12. With a naive pipeline, the fraction of the total compute actually running simultaneously is `1/N` for N pipeline stages. Most GPUs are idle, waiting for their input.

The solution: micro-batching. Split your batch into micro-batches and feed them through the pipeline in a staggered fashion. The visualization is a Gantt chart of bubbles (idle GPU time) and work blocks (forward/backward). The optimal schedule minimizes the bubble area.

```python
# DeepSpeed Pipeline Parallel schedule
{
    "train_micro_batch_size_per_gpu": 1,
    "gradient_accumulation_steps": 16,
    "pipeline": {
        "stages": 2,
        "partition_method": "parameters",
        "scheduler": "1f1b"
    }
}
```

The "1f1b" (one forward, one backward) schedule is the standard. Instead of running all forward passes then all backward passes (which maximizes bubble time), you alternate: one forward micro-batch, one backward micro-batch of a previous forward pass. This overlaps backward communication with forward computation and keeps the pipeline more saturated.

Two-stage pipeline: ~1/2 utilization in naive mode, ~70% with 1f1b and sufficient micro-batches. Four-stage pipeline: ~25% naive, ~85% with 1f1b. More stages, less bubble, but more communication between stages (activations need to be passed between GPUs at every micro-batch boundary).

---

## FSDP: PyTorch's ZeRO

Fully Sharded Data Parallel (FSDP) is PyTorch's implementation of ZeRO-3, integrated into the framework since PyTorch 2.0. It offers the same memory savings as ZeRO-3 but with PyTorch-native APIs.

```python
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import CPUOffload
from torch.distributed.fsdp.fsdp import BackwardPrefetch
from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy

model = MyModel()

# Auto-wrap at transformer blocks — each block becomes an FSDP unit
model = FSDP(
    model,
    auto_wrap_policy=size_based_auto_wrap_policy,
    cpu_offload=CPUOffload(offload_params=True),
    backward_prefetch=BackwardPrefetch.BACKWARD_PRE,
    limit_all_gathers=True,
    device_id=dist.get_rank()
)

optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
```

FSDP partitions parameters at the granularity of `nn.Module` units. The auto-wrap policy determines which modules get their parameters sharded independently. A common strategy: auto-wrap at the transformer block level. Each block's parameters are all-gathered before that block's forward pass, computed, and freed. The next block all-gathers its parameters. This creates natural communication boundaries aligned with the model architecture.

```python
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

# Wraps each TransformerBlock as an FSDP unit
model = FSDP(
    model,
    auto_wrap_policy=transformer_auto_wrap_policy(
        transformer_layer_cls={TransformerBlock}
    ),
    backward_prefetch=BackwardPrefetch.BACKWARD_PRE,
    limit_all_gathers=True  # ensures forward all-gathers don't overlap with backward
)
```

The `limit_all_gathers=True` parameter enforces a critical property: all-gather operations during the forward pass are fully completed before the backward pass begins. Without it, forward and backward all-gathers can overlap, which can provide communication-computation overlap but risks deadlocks in complex models. With it, the forward pass is slightly slower but the backward pass is predictable.

FSDP vs ZeRO-3 comparison:

| Aspect | FSDP | DeepSpeed ZeRO-3 |
|---|---|---|
| Framework | PyTorch native | NVIDIA DeepSpeed |
| Wrapping semantics | nn.Module granularity | Flattened parameter handling |
| Offloading | CPU offload built-in | NVMe offload supported too |
| Hybrid TP+PP | Manual composition | ZeRO++ integrates TP, PP, DP |
| Mixture of Experts | Limited native support | MoE training built-in |
| Community | PyTorch ecosystem | NVIDIA ecosystem |

For most use cases, FSDP is easier to set up and more compatible with existing PyTorch code. DeepSpeed offers more fine-grained control and features like NVMe offload (using disk storage for parameter overflow, not just CPU RAM). If you're training MoE models, DeepSpeed's built-in MoE support is currently the path of least resistance.

---

## Composing Parallelisms: The 3D Grid

Modern large-model training uses a combination of parallelisms. The standard is 3D parallelism: data parallelism across nodes, tensor parallelism within nodes, and optionally pipeline parallelism across multiple stages.

```
┌───────────── 8× H100 Node 0 ─────────────┐
│  TP  [GPU0 GPU1 GPU2 GPU3 GPU4 GPU5 GPU6 GPU7]  │
│  DP     [DP Replica 0]          [DP Replica 1]   │
│  PP     [Stage 0]    [Stage 1]  [Stage 0]...     │
└──────────────────────────────────────────────────┘

┌───────────── 8× H100 Node 4 ──────────────┐
│  TP  [GPU0 GPU1 GPU2 GPU3 GPU4 GPU5 GPU6 GPU7]  │
│  DP     [DP Replica 8]          [DP Replica 9]   │
│  PP     [Stage 0]    [Stage 1]  [Stage 0]..      │
└───────────────────────────────────────────────────┘
```

Configuration arithmetic:

```
World size = DP size × TP size × PP size
Total GPUs = DP_size × TP_size × PP_size
```

For a 70B model on 64 H100s:
- TP size = 8 (tensor parallel within each node)
- PP size = 2 (two pipeline stages)
- DP size = 64 / (8 × 2) = 4

You get 4 data-parallel replicas, each consisting of 8 GPUs doing tensor parallelism split across 2 pipeline stages. Effective batch size = DP_size × micro-batch-per-GPU × gradient_accumulation_steps.

Hybrid parallelism is what makes training models like Llama-3-70B feasible on clusters of reasonable cost. Pure data parallelism would need 400+ H100s. ZeRO-3 alone would need 128+ H100s with heavy communication overhead. Tensor + pipeline parallelism with a small number of DP replicas keeps the per-GPU memory footprint low while maximizing compute utilization.

---

## Knowledge Leaf 2 — 🔮 Future Speculation: Chiplets and the End of NVLink?

AMD's CDNA3 architecture uses chiplet design: a compute die connected to I/O dies and HBM dies via an organic substrate interposer with extremely high-density connections (up to 3.2 GT/s per lane across hundreds of lanes). The chiplet approach — physically splitting a GPU into multiple dies connected at the package level — could eventually eliminate the NVLink problem.

If a single GPU package contains 4 chiplets, each with its own HBM stack and compute units, the interconnect between chiplets would be orders of magnitude faster than NVLink. No separate cable. No separate switch. The chiplets would share a unified memory address space at package bandwidth. A "GPU" made of 4 chiplets with 48 GB HBM each would effectively have 192 GB of fast memory, accessible across chiplets at interposer bandwidth.

The implication: a 70B model that currently needs 8 H100s connected via NVLink could potentially fit in a single chiplet package. No distributed training. No all-reduce. No NCCL. The bottleneck shifts from interconnect to chiplet memory bandwidth.

Timeline? AMD's MI300X is the first high-bandwidth chiplet GPU, but its chiplet interconnect is still PCIe-speed. True intra-package high-bandwidth interconnect is in research. NVIDIA's Blackwell Ultra is exploring multi-chip packaging (two B200 dies in one package). Expect a major shift around 2028-2030 when chiplet interposer bandwidth catches up to memory bandwidth.

The multi-GPU problem may solve itself — not through better interconnects, but through better packaging. When one GPU is a cluster of chiplets, distributed training becomes single-node training again. That would be the most dramatic simplification in compute architecture since HBM.

---

## Training Llama-3-70B: A Concrete Configuration

Let's put the full picture. Training a 70B-parameter model on 256 H100 80GB GPUs:

```bash
# launch script: 256 GPUs, hybrid parallel
torchrun \
    --nproc_per_node=8 \
    --nnodes=32 \
    --node_rank=$NODE_RANK \
    --master_addr=$MASTER_ADDR \
    train.py \
    --model-name llama-3-70b \
    --tensor-model-parallel-size 4 \
    --pipeline-model-parallel-size 2 \
    --seq-parallel true \
    --micro-batch-size 1 \
    --global-batch-size 4096 \
    --fsdp true \
    --fsdp-wrap-seq-layernorm true \
    --use-flash-attn true \
    --seq-length 8192 \
    --bf16 true \
    --checkpoint-activation true \
    --gradient-accumulation-steps 16 \
    --train-iters 100000 \
    --save-interval 2000 \
    --deepspeed_config ds_config.json
```

DeepSpeed config (`ds_config.json`):

```json
{
    "precision": "bf16",
    "zero_optimization": {
        "stage": 3,
        "overlap_comm": true,
        "contiguous_gradients": true,
        "sub_group_size": 1e12,
        "reduce_bucket_size": 5e8,
        "param_persistence_threshold": 1e6,
        "max_live_parameters": 1e9,
        "prefetch_bucket_size": 5e8,
        "load_from_fp32": false
    },
    "bf16": {
        "enabled": true
    },
    "activation_checkpointing": {
        "partition_activations": true,
        "contiguous_memory_optimization": true,
        "cpu_checkpointing": false
    },
    "gradient_clipping": 1.0,
    "steps_per_print": 100,
    "wall_clock_breakdown": true
}
```

Memory accounting per GPU (256 GPUs, TP=4, PP=2, ZeRO-3, DP=32):

- Model parameters (70B in BF16): 140 GB total, TP=4 → 35 GB visible, ZeRO-3 partitions further → ~4.4 GB per GPU for active layer
- Optimizer state (Adam, ZeRO-3 partitioned): 560 GB total → ~8.75 GB per GPU
- Activations (8192 context, checkpointed): ~12 GB per GPU (re-computed, not stored)
- KV cache, buffers, framework: ~10 GB per GPU
- **Total per GPU: ~36 GB** — fits comfortably in 80 GB H100 with headroom for activation spikes

Training throughput: ~12,000 tokens/sec/GPU with FlashAttention-2, hybrid parallelism, and ZeRO-3. Wall-clock time per step (batch of 4096 tokens): ~340ms across 256 GPUs. At 100K training steps: 9.4 days of continuous training. Total compute: ~3.2 exaFLOPS over 9.4 days ≈ 3,800 petaFLOPS-days.

These are the numbers that matter not because they're impressive, but because they're achievable only by chaining together every technique in this chapter. Miss one optimization and the math stops working.

---

## Cross-Links

- See [Chapter 37](book_V_ch37_accelerators_beyond_gpus.md) for the interconnect landscape and why NVLink beats PCIe
- See [Chapter 36](book_V_ch36_memory_wall.md) for the memory pressure that forces distributed training
- See [Chapter 10](book_II_ch10_pytorch_data_loading.md) for DataLoader architecture and why DistributedSampler is mandatory
- See [Chapter 31](book_IV_ch31_scaling_laws.md) for the scaling laws that produce models too large for one GPU
- See [Chapter 13](book_III_ch13_kv_cache.md) for KV-cache pressure in the distributed inference case
- See [Chapter 14](book_III_ch14_quantization.md) for quantization as an alternative to distribution
- See [Chapter 39](book_V_ch39_interconnects_and_topology.md) for NVSwitch, InfiniBand, and network-aware parallelism

## References

- Kung, S. Y., Lewis, T. T., & Nader, C. M. (2023). "DeepSpeed: System Optimizations to Enable Training at Scale." *Microsoft Technical Report*. [arXiv:1910.02054](https://arxiv.org/abs/1910.02054)
- Rajbhandari, S., Rasley, J., Rasley, J., et al. (2019). "ZeRO: Memory Optimizations Toward Training Trillion Parameter Models." *SC '19*. [arXiv:1910.02054](https://arxiv.org/abs/1910.02054)
- Rajbhandari, S., Rasley, J., et al. (2020). "ZeRO-Offload: Democratizing Billion-Scale Model Training." *arXiv:2101.06840*](https://arxiv.org/abs/2101.06840)
- Shoeybi, M., Patwary, M., Paux, B. et al. (2019). "Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism." *arXiv:1909.08053*](https://arxiv.org/abs/1909.08053)
- Huang, Y. et al. (2019). "Gpipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism." *NeurIPS*. [arXiv:1811.06965](https://arxiv.org/abs/1811.06965)
- Huang, Y. et al. (2021). "pipelines: Parallelism and Scheduling." *arXiv:2104.02394*](https://arxiv.org/abs/2104.02394)
- PyTorch Team. (2022). "Fully Sharded Data Parallel in PyTorch." *PyTorch Blog*. [pytorch.org/blog/introducing-pytorch-fully-sharded-data-parallel-fsdp](https://pytorch.org/blog/introducing-pytorch-fully-sharded-data-parallel-fsdp)
- NVIDIA. (2022). "NCCL: Scalable Collective Communications." *NVIDIA Documentation*. [docs.nvidia.com/deeplearning/nccl](https://docs.nvidia.com/deeplearning/nccl/)
- NVIDIA. (2023). "NVLink: High-Bandwidth Interconnect." *NVIDIA Technology Brief*.
- IBM. (1997). "Deep Blue: The Next Generation." *IBM Journal of Research and Development*. Vol. 41, No. 5.
- Chen, T., Wang, T., & others. (2023). "An Efficient Framework for Large-Scale MoE Training with DeepSpeed." *ICLR*. [arXiv:2201.05596](https://arxiv.org/abs/2201.05596)
- Huang, Y., Chen, C., and others. (2023). "Eagle: 100BLLM Model Training." *Microsoft Technical Report*. [arXiv:2302.00220](https://arxiv.org/abs/2302.00220)
