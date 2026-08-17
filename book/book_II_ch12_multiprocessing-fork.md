# Chapter 12: Multiprocessing and the Fork Problem

---

## How Unix's `fork()` Creates Ghost Copies of Your Data

The `fork()` system call is one of Unix's most powerful primitives. It creates a child process as an exact copy of the parent — same memory, same file descriptors, same state. The copy is cheap because of copy-on-write: the child shares the parent's memory pages until one of them writes, at which point the OS copies the modified page.

For data loading, `fork()` is both a blessing and a curse. The workers inherit the parent's data without copying it. But when a worker modifies the data — even incidentally — the copy-on-write mechanism creates a private copy that diverges from the parent's view. Two processes, two copies, one logical dataset. The dataset has been cloned without anyone explicitly cloning it.

---

## Unix `fork()` Semantics

When a process calls `fork()`, the kernel does three things:

1. **Duplic the process control block.** The child gets a new PID, same parent PID.

2. **Duplicate the memory.** Every memory mapping in the parent is duplicated in the child. The physical pages are shared (copy-on-write). If either process writes to a shared page, the kernel copies it.

3. **Duplicate the process control block.** Every fd open in the parent is open in the child, pointing to the same offset in the same file. If the parent reads 100 bytes and the child reads 100 bytes, the child reads bytes 101-200 because the parent's read advanced the file offset — they share the same fd.

The file descriptor sharing is surprising. Many developers assume that `fork()` gives the child an independent copy of everything. It doesn't. It gives the child a copy of the state, sharing physical pages and file offsets. Modify the data, and the copies diverge.

### Copy-on-Write in Practice

Consider this data loading scenario:

```python
# Parent process, before fork:
data = {"data": [{"id": "sample_0"}, {"id": "sample_1"}, ...]}  # 100K samples

# DataLoader spawns 4 workers via fork:
# Worker 0: inherits data (shared pages with parent)
# Worker 1: inherits data (shared pages with parent)
# Worker 2: inherits data (shared pages with parent)
# Worker 3: inherits data (shared pages with parent)
# Parent: keeps its own data

# Worker 1 calls __getitem__(5), which modifies the sample dict:
sample = self.data["data"][5]
sample["_processed"] = True  # ← writes to a shared page!
# Kernel copies this page for Worker 1. Other workers and parent still see the old (unmodified) page.

# Result: Worker 1's copy of sample 5 is different from the parent's copy.
```

This is the ghost copy problem. The data appears the same in all processes, but a single write in any process creates a private copy. The ghost copy is invisible — the process still accesses `self.data["data"][5]` by name, but the contents diverged silently.

For read-only access (which is the normal case for `Dataset.__getitem__`), copy-on-write is free. The shared pages are used by all processes. For write access (which happens during data augmentation, caching, or any in-place modification), the pages are copied privately, creating divergent copies.

---

## Python's Multiprocessing Module

Python's `multiprocessing` module supports three start methods:

### `fork` (Linux default)

```python
import multiprocessing
multiprocessing.set_start_method('fork')
```

The child inherits the parent's memory via `fork()`. Fast. Simple. Dangerous: inherited locks, file descriptors, and non-reentrant state can cause deadlocks.

### `spawn` (macOS/Windows default, PyTorch 2019+)

```python
import multiprocessing
multiprocessing.set_start_method('spawn')
```

The child starts fresh. Python's import system re-runs. The dataset is re-initialized. No inherited state. No ghost copies. Slower (full process start + data re-init), but safer.

### `forkserver` (Linux option)

```python
import multiprocessing
multiprocessing.set_start_method('forkserver')
```

A dedicated server process forks on demand. The server is started once, and child processes are forked from a clean state. Safer than bare fork. Faster than spawn.

The start method matters for our bug. With `fork`, the worker inherits the parent's `data` object. If the parent and workers access the same data dictionary, they see the same memory (until a write triggers copy-on-write). With `spawn`, each worker has its own copy created from scratch. No shared memory, no ghost copies, no divergent views.

---

## PyTorch DataLoader Workers

PyTorch's `DataLoader` uses `multiprocessing` under the hood. When `num_workers > 0`:

1. The main process calls `multiprocessing.get_context(get_start_method(allow_none=True)).Process` to spawn workers.

2. Each worker runs a loop: receive index from queue → call `dataset[index]` → send result to result queue.

3. The main process collects results, sorts by index, and yields batches.

The key detail: workers communicate via `multiprocessing.Queue`, which uses `pickle` to serialize data. When a worker returns `dataset[index]`, the result is pickled, sent through a pipe, unpickled in the main process. This means even with `fork` (where workers share memory), the returned data is a deep copy — the main process receives a fresh object, not a reference.

This serialization protects against ghost copies but adds overhead. For our HELMET pipeline with string prompts, the overhead is negligible (picking a string is fast). For large tensors (images, tokenized inputs), it's significant (picking a tensor requires copying all the data).

---

## Why `num_workers=4` Doesn't Guarantee Order

With 4 workers, the DataLoader assigns indices to workers round-robin:

```
Worker 0: [0, 4, 8, 12, ...]
Worker 1: [1, 5, 9, 13, ...]
Worker 2: [2, 6, 10, 14, ...]
Worker 3: [3, 7, 11, 15, ...]
```

Each worker processes its indices in order. But workers may finish at different speeds. Worker 0 may finish index 4 before Worker 1 finishes index 1. The main process collects results from all workers via the result queue, and sorts them by index before yielding.

In practice, the sort works correctly for well-behaved datasets. But if a worker crashes, hangs, or returns results from out-of-order indices (due to bug), the sort may produce an unexpected order. Workers don't guarantee ordering — they return "approximately" ordered results.

For our HELMET recall task with 8 samples and a string-based dataset, the ordering is deterministic. Workers process indices quickly, and the sort produces `[0, 1, 2, 3, 4, 5, 6, 7]`. But this is an implementation detail of the DataLoader, not a guarantee. A different dataset, a different machine, a different Python version, or a different scheduling environment might produce a different order.

---

## The GIL and Multiprocessing

Python's Global Interpreter Lock (GIL) prevents true parallel execution of Python bytecode within a single process. That's why `threading` doesn't speed up CPU-bound Python code. `multiprocessing` bypasses the GIL because each worker process has its own interpreter with its own GIL. The workers run in parallel, truly in parallel, on separate CPU cores.

But the GIL also means that each process has its own state. The GIL in the parent process is independent of the GILs in the worker processes. Locks acquired in the parent are not seen by the workers. File locks held by the parent may block the workers (if they're inherited via `fork`). These interactions are subtle and platform-dependent.

Our HELMET pipeline doesn't use explicit locks or file sharing. The data is loaded once by the parent and inherited by workers via `fork`. The workers access the data read-only. The results are returned via pickle through a multiprocessing queue. No locks, no shared mutable state, no ghost copies. The multiprocessing path is clean.

The problem isn't multiprocessing — it's the `pbar.update()` double-count, which operates independently of the multiprocessing mechanism. The double-count happens in the main process's loop iteration, regardless of whether the data comes from workers or from direct iteration. Multiprocessing amplifies the bug by making it harder to trace, but it doesn't cause it.

---

**🏛️ Historical Sidebar — Fork: Unix's Invention That Changed Computing**

`fork()` was designed by Dennis Ritchie and Ken Thompson at Bell Labs in the early 1970s as part of Unix. It was revolutionary because it made process creation trivial: the child is an exact copy of the parent. One line of code. No setup, no configuration, no boilerplate.

The `exec()` system call complement `fork()`: the child replaces its memory image with a new program (the classic `fork/exec` pattern). Fork duplicates. Exec replaces. Together, they create new processes without the boilerplate required by other operating systems.

Copy-on-write was added later — in Unix System V Release 2 in 1987 — to make `fork()` cheaper without breaking the semantics. Before COW, `fork()` copied all physical pages, which was expensive for large processes. COW made `fork()` instantaneous (O(1)) by sharing pages until they're modified.

The `fork/exec` pattern is the foundation of Unix process management. `fork()` is called by `system()`, by shell pipelines, by Python's `subprocess.run()`, by PyTorch's `DataLoader`. Every time you run a command in a shell, `fork()` is invoked. Every time you spawn a Python subprocess, `fork()` is invoked. `fork()` is the most widely used system call in Unix history.

And `fork()` is how PyTorch's DataLoader creates workers. When `num_workers=4`, `fork()` is called four times. Four child processes are created. Each inherits the dataset. Each calls `__getitem__` independently. Each returns results through a queue. The pipeline works — usually — because `fork()` and the DataLoader's sorting mechanism cooperate.

Sometimes, they don't.

---

**🕳️ Technical Rabbit Hole — Copy-on-Write at the OS Level**

When the kernel processes a `fork()` syscall, it does three things:

1. **Allocate a new task_struct for the child.** This is the process control block: PID, file descriptors, memory maps, signal handlers, etc. It's O(1) — just duplicting pointers to existing structures.

2. **Duplicate the memory map.** The child's memory map (`mm_struct`) is a copy of the parent's. Each VMA (Virtual Memory Area) — a contiguous region of virtual memory with specific permissions (read, write, execute) — is copied. The physical page frame numbers (PFDs) are shared. The pages are marked read-only in the page table.

3. **Install the page table.** When either process writes to a shared page, the page table lookup triggers a page fault. The kernel's page fault handler copies the page to a new physical frame and updates the page table for the writing process. The other process still sees the old physical frame.

This is "copy-on-write": the page is copied only when written. Read-only accesses use the shared physical frame.

For our data-loading scenario, the dataset is loaded into memory as Python objects (lists, dicts, strings). These objects are stored on the heap, which is a memory mapping marked read-write. When a worker process modifies a Python object (e.g., adds a `"_processed"` key to a dict), the heap page containing that object is copied. The parent and other workers continue to see the unmodified object.

This means that **the ghost copy problem is real but rare**. Most DataLoader workers only read data (`__getitem__` returns a copy). They don't modify the original dataset. Copy-on-write creates a private copy only when a worker writes. In practice, this happens during in-place data augmentation (e.g., cropping an image in-place), shared caching (e.g., a global cache accessed by all workers), or race conditions in non-thread-safe libraries.

For our HELMET pipeline with string prompts and read-only dataset access, copy-on-write is a non-issue. The workers read, the parent reads, everyone sees the same data. The fork amplification comes not from ghost copies, but from the DataLoader's approximate ordering guarantee and the added complexity of tracking data through worker processes.

---

**📡 Industry Pulse — PyTorch's Start Method Default Change**

In January 2019, PyTorch changed its default multiprocessing start method from `fork` to `spawn`. The commit message read:

> "Use spawn as default start method to avoid problems with forking.
> For more detail see https://github.com/pytorch/pytorch/issues/40741"

The change was motivated by CUDA initialization bugs. When you call `torch.cuda.init()` before `fork()`, the child process inherits CUDA state that might be partially initialized. The child can't safely use CUDA. The solution was `spawn`, which starts workers from scratch without inherited CUDA state.

This change made DataLoader workers slower (full process startup + re-initialization) but more reliable. On Linux, you can override the default with `multiprocessing.set_start_method('fork')`. Many training scripts do this for performance — the 5-10 second startup overhead of spawn is significant for small datasets.

Our project runs on Linux, so PyTorch uses `fork` by default. DataLoader workers inherit our dataset via copy-on-write. Memory is shared until a worker writes. No ghost copies in practice. But the default method could change, and our code doesn't specify it explicitly. If PyTorch changes the default again, or if our code runs on macOS where `spawn` is mandatory, the DataLoader behavior changes without our code changing.

The lesson: always specify the start method explicitly. Don't rely on defaults.

---

## What Comes Next

Book II is complete. We've traced the bug from the progress bar through Python's iterator protocol, through the data loading stack, through the HELMET pipeline, to the OS-level multiprocessing primitives. The data pipeline architecture is understood.

Book III expands to the broader world of LLM inference. Chapter 13 covers KV-Cache management — the hidden memory system that every inference engine depends on. Chapter 14 covers quantization. Chapter 16 covers vLLM's PagedAttention — the innovation that made our vLLM server possible. Chapters 17-26 cover benchmarks, tokenization, chat templates, and the AI economy.

---

## References

- Unix `fork()` — man7.org/linux/man-pages/man2/fork.2.html
- Python `multiprocessing` — docs.python.org/3/library/multiprocessing.html
- PyTorch DataLoader source — `torch/utils/data/_utils/worker.py`
- Linux copy-on-write — kernel.org — mm/fork.c
- PyTorch start method change — github.com/pytorch/pytorch/issues/40741 (2019)
- `HELMET/data.py` — `TestItemDataset` implementation
- BUGS.md entry #36 — DataLoader subprocess data view analysis
- Chapter 3 — DataLoader amplification overview
- Chapter 10 — PyTorch data loading stack
- COW history — Ritchie & Thompson (1978), "The UNIX Time-Sharing System"
