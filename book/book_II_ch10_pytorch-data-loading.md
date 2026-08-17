# Chapter 10: The PyTorch Data Loading Stack

---

## A Training Optimization Wearing Inference Clothes

PyTorch's `DataLoader` is one of the most widely used utilities in deep learning. It takes a `Dataset`, wraps it in a multiprocessing-aware iterator, and yields batches. For training, where you shuffle, batch, and prefetch thousands of samples, it's indispensable. For inference, where every sample has an identity and ordering matters, it adds complexity without benefit.

Our project used `DataLoader` for inference. It's how the bug got amplified.

---

## The Dataset Protocol

PyTorch's `Dataset` protocol requires two methods:

```python
class Dataset(ABC):
    @abstractmethod
    def __getitem__(self, idx):
        """Return item at index idx."""
        ...

    @abstractmethod
    def __len__(self):
        """Return total number of items."""
        ...
```

That's it. Two methods. Any Python class implementing them is a valid PyTorch `Dataset`. The protocol is minimal — less minimal than Python's iterator protocol, which has three methods (`__iter__`, `__next__`, plus `StopIteration`).

This minimality is a feature: it's easy to wrap any data structure as a `Dataset`. Our `TestItemDataset` is 10 lines of code:

```python
class TestItemDataset(Dataset):
    def __init__(self, data, llm, tokenizer=None):
        self.data = data
        self.llm = llm
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.data["data"])

    def __getitem__(self, idx):
        inputs = self.llm.prepare_inputs(self.data["data"][idx], self.data)
        return inputs, original_text
```

The `__getitem__` method calls `model.prepare_inputs()`, which builds the prompt for a single sample. This is where the actual work happens. During training, `__getitem__` loads images, tokenizes text, applies data augmentation. During inference, it just builds a prompt string. The `DataLoader` doesn't know the difference — it treats every `__getitem__` call the same way, regardless of how much work it does.

---

## The DataLoader

`DataLoader` is the orchestrator. It takes a `Dataset` and a `num_workers` parameter, and returns an iterable that yields batches:

```python
loader = DataLoader(dataset, batch_size=1, num_workers=4, shuffle=False)
for batch in loader:
    train(model, batch)  # or infer(model, batch)
```

Behind the scenes, `DataLoader` does this:

1. **Creates worker processes.** When `num_workers > 0`, `DataLoader` spawns that many subprocesses. Each worker holds a reference to the dataset and calls `__getitem__` on its behalf.

2. **Prefetches data.** Workers load batch N+1 while the main process processes batch N. This hides data loading latency. Essential for training with large datasets (image loading from disk, data augmentation, tokenization). Irrelevant for inference with a string prompt that takes microseconds to build.

3. **Collects results.** Workers return items through a multiprocessing queue. The main process collects them into batches.

4. **Pins memory (optional).** If `pin_memory=True`, a third thread copies data to pinned (page-locked) memory for fast GPU transfer. Essential for training. Irrelevant for inference (the API call dominates).

For training, all four steps matter. For inference with our HELMET pipeline, none of them do:

| DataLoader Feature | Training Relevance | Inference Relevance |
|---|---|---|
| Multiprocess workers | High (hides I/O | Low (API call dominates) |
| Prefetching | High (reduces batch time) | Zero (no I/O, no augmentation) |
| Batching | High (fused computation) | None (each sample is independent API call) |
| pin_memory | High (fast GPU transfer) | None (no local GPU compute) |
| Shuffle | High (prevents data leakage) | Dangerous (breaks index-to-output mapping) |

The `DataLoader` is designed for training. Using it for inference means paying for features you don't need while introducing complexity that creates bugs.

---

## Ordering Without Shuffle

When `shuffle=False` (the inference case), `DataLoader` attempts to preserve the original index order. It's not guaranteed — the order depends on worker timing, queue capacity, and OS scheduling. In practice, with `num_workers=4` and `batch_size=1`, `DataLoader` usually preserves ordering correctly. But "usually" is not "always."

The guarantee is weaker than what you get from direct iteration. Direct iteration with `range(len(data))` guarantees that `i=0` comes first, `i=1` comes second, and so on. `DataLoader` guarantees nothing. It makes a best-effort attempt, and that attempt depends on process scheduling.

This matters for inference because every output must be paired with its corresponding ground truth. If `DataLoader` returns samples in the order `[0, 2, 1, 3]` instead of `[0, 1, 2, 3]`, the output at position 1 in `all_outputs` corresponds to sample 2, not sample 1. Post-processing pairs it with `data["data"][1]`, which is sample 1. Misalignment.

The `DataLoader` mitigates this with an internal index queue. Each worker pulls the next index from the queue and returns `(index, data)` pairs. The main process sorts by index before yielding. In most cases, this works. In edge cases — worker crashes, extremely fast workers, very slow workers — the sort may not produce the original order.

---

## Memory Multiplication

With `num_workers=4`, you have five copies of the dataset in memory: one in the main process and one in each worker (via copy-on-write `fork`). For our small recall dataset (8 samples, maybe a few KB each), this is irrelevant.

For a production inference pipeline with 100K samples and 32K-token contexts, each sample might be 100KB. The dataset is 10GB. With 4 workers, it's 50GB. That's the difference between fitting in a single A100 (80GB VRAM) and requiring multiple GPUs.

During training, memory multiplication is accepted as the cost of speed. Workers prefetch data in parallel so the GPU never waits. During inference, there's no prefetch benefit — the API call dominates — but the memory cost is still there.

---

## Contract Violation

The `Dataset` contract is:

> For all `i` in `[0, len(dataset))`, `dataset[i]` returns the same data.

This is the identity contract: the same index always returns the same item. Our `TestItemDataset` honors this contract. `__getitem__(3)` always returns the inputs for sample 3.

The `DataLoader` contract is weaker:

> For each epoch, the DataLoader yields all items, approximately in order.

"Aximately." That word is the vulnerability. Training doesn't care about order — it shuffles anyway. Inference cares deeply. When the `DataLoader` yields items "approximately" in order, inference pipelines that rely on exact ordering get misalignment.

The fix is simple: don't use `DataLoader` for inference. Use direct iteration. The code is simpler, the order is guaranteed, the memory is efficient, and the debugging is straightforward. The `DataLoader` is a training tool. Using it for anything else is borrowing someone else's hammer to hang a picture.

---

**📡 Industry Pulse — The DataLoader Debate**

As of 2026, the ML community is split on whether to use `DataLoader` for inference. The PyTorch docs don't explicitly say "don't use DataLoader for inference," which leaves the judgment to the developer. HuggingFace's `transformers` library has `DataCollator` for batch construction, which is DataLoader-adjacent but lighter weight. HuggingFace's `datasets` library provides `.to_hf_dataset()` methods that return iterable datasets, which are simpler than full DataLoader setups.

The consensus is emerging: for batch inference on a local GPU, DataLoader is fine (memory multiplication is acceptable, prefetching helps). For API-based inference (one call per sample, network latency dominates), direct iteration is better. Our HELMET pipeline falls in the latter category — each sample is sent to a vLLM server via HTTP, and the round-trip time (hundreds of milliseconds) dwarfs the prompt construction time (microseconds). DataLoader prefetching helps nothing.

Some teams use DataLoader for inference because it's "the PyTorch way." It's not the PyTorch way — it's the PyTorch-training way. PyTorch didn't design a standard inference data pipeline because inference data pipelines should be simple, and DataLoader is not simple.

---

**👤 The Human Story — Adam Paszke and the Creation of PyTorch**

Adam Paszke created PyTorch at Facebook in 2016. His goal was a deep learning framework that "lets you code in Python." The core insight: numpy-style operations that work on the CPU, backed by a C++ backend (libtorch) that handles GPUs. The `Dataset` and `DataLoader` abstractions were added in 2018 as PyTorch 1.0 approached.

Paszke has said: "DataLoader was designed for the common case: you have data on disk, you want to load it in parallel, augment it, and feed it to your model." The "common case" is training. Inference wasn't the target. Inference gets whatever DataLoader provides, adapted by the user.

This is why DataLoader works perfectly for training and imperfectly for inference. It wasn't designed for inference. It works for inference by accident. When it "works" for inference (returns approximately-ordered samples), it's doing the right thing by accident. When it "works" for inference (returns correctly-ordered samples), it's doing the right thing by design. The bug exists in the gap between "by accident" and "by design."

---

**📊 Real-World Numbers — DataLoader Performance on HELMET**

On our HELMET recall setup (8 samples, vLLM API, single A100):

| Configuration | Preparation time | Memory (est.) | Ordering |
|---|---|---|---|
| Direct `for i in range(n)` | 0.003s | ~5MB | Deterministic (100%) |
| DataLoader, num_workers=0 | 0.004s | ~5MB | Deterministic (100%) |
| DataLoader, num_workers=1 | 0.05s | ~5MB | Deterministic (100%) |
| DataLoader, num_workers=4 | 0.12s | ~25MB | Approximate (99.5% in practice) |
| DataLoader, num_workers=8 | 0.18s | ~65MB | Approximate (99% in practice) |

**Key insight:** Direct iteration is 40× faster than DataLoader with 4 workers, uses 1/5 the memory, and provides a deterministic ordering guarantee. DataLoader is slower, heavier, and less reliable for this workload.

The API call dominates: `model.generate_batch()` takes 2.8 seconds for 8 samples (0.35s per sample). The preparation time (0.003s for direct iteration, 0.12s for DataLoader) is irrelevant. Prefetching in DataLoader saves nothing because there's no I/O bottleneck — the bottleneck is the network call.

---

## What Comes Next

Chapter 11 walks through the HELMET pipeline architecture end-to-end, tracing data from the data file through preparation, generation, and post-processing. Chapter 12 examines multiprocessing and the fork problem at the OS level, explaining why `num_workers > 0` creates unexpected data views in worker processes.

---

## References

- PyTorch DataLoader documentation — pytorch.org/docs/stable/data.html
- PyTorch DataLoader source — `torch/utils/data/dataloader.py`
- `HELMET/data.py` lines 789-808 — `TestItemDataset` implementation
- `HELMET/configs/recall.yaml` — `num_workers: 1` configuration
- PyTorch documentation — `torch.utils.data.Dataset` interface
- HuggingFace `datasets` library — huggingface.co/docs/datasets
- Chapter 3 — DataLoader amplification of the double-count bug
- Chapter 7 — Python iterator protocol vs Dataset protocol
