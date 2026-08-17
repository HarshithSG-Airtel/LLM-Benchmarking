<!--
  BOOK WRITING TRACKER — MASTER FILE
  Purpose: Complete plan, guidelines, progress tracking, and recovery context
          for the multi-book series "From Silicon to Bug"

  If terminal dies, the next session should:
  1. Read this file
  2. Find the first NON-strikethrough chapter marked as [TODO]
  3. Continue writing from there

  Order: INSIDE-OUT — Start at the bug, expand outward to hardware
  This mirrors how a post-mortem works: symptom → root cause → systemic issues

  Renumbered sequentially 1→46 (was 39→17).
  Added 20 new sub-branch chapters.
  Added "Knowledge Leaves" trivia system.
-->

# 📚 "From Silicon to Bug" — Master Writing Tracker

**Started:** 2026-08-07
**Last Updated:** 2026-08-08 (ALL 5 BOOKS COMPLETE — 46/46 chapters written)
**Status:** Planning → Writing
**Working Directory:** `/mnt/tmp/B0336827/LLM-Benchmarking/book/`

---

## Quick Navigation

- [Writing Guidelines](#writing-guidelines)
- [Knowledge Leaves System](#knowledge-leaves-system)
- [Book & Chapter Structure](#book--chapter-structure)
- [Progress Dashboard](#progress-dashboard)
- [Content Sources](#content-sources)
- [Reference Index](#reference-index)
- [Cross-Link Map](#cross-link-map)

---

## Writing Guidelines

### Style Philosophy
- **Blog-adjacent, not textbook.** Each chapter reads like a deep-dive post from The Morning Paper or Aeon, not a CS lecture.
- **Tone experimentation per chapter.** Vary register: forensic, philosophical, historical narratives, technical walkthroughs, conversational.
- **Cross-links within and between books.** Every chapter that references another topic must have a Markdown backlink.
- **Start in medias res.** No "in this chapter we will..." introductions.
- **Code snippets, not code textbooks.** Show 3-10 lines that illuminate the point.
- **Real numbers from our workspace.** Actual values: 8 samples, 4 prepared, 0.25 vs 1.0 recall, `Ornith-1.0-35B`, 34GB dataset download.
- **Knowledge Leaves boxes.** Sprinkle trivia callouts (see system below) into every chapter.

### Depth Tiers

| Tier | Label | Length | Detail Level |
|------|-------|--------|-------------|
| T1 | Primer | 2-4 pages | Conceptual overview, minimal code |
| T2 | Standard | 5-8 pages | Good detail, some code, some math |
| T3 | Deep | 10-15 pages | Full code traces, state tables, proofs |
| T4 | Core | 20-30 pages | The most critical chapters. Every detail. |

### Citation Style
- **Inline attribution:** "Hsieh et al. (2024) found that..."
- **Collected at chapter end:** `[References](#references)` per chapter
- **No formal BibTeX.** URLs + author + year + title. Reader-friendly.
- **Credit the source.** Paraphrase, don't quote verbatim.

### Progress Markers
- `[TODO]` — Not started
- `[WIP]` — Writing in progress
- `[DRAFT]` — First draft written, needs review
- `<s>[DONE]</s>` — Complete and reviewed

---

## Knowledge Leaves System

**What they are:** Half-page to one-page callout boxes sprinkled throughout each chapter. Like sidebars in a magazine, but with depth.

**Types of Knowledge Leaves:**

| Type | Icon | Purpose | Example Topics |
|------|------|---------|---------------|
| **Industry Pulse** | 📡 | What's happening NOW in the industry | Current pricing, new releases, hiring trends |
| **Historical Sidebar** | 🏛️ | Context about a person, event, or company | Jensen Huang's background, OpenAI founding story |
| **Technical Rabbit Hole** | 🕳️ | Deep dive into a tangential but interesting concept | How BPE merges work, why FP8 exists |
| **Real-World Numbers** | 📊 | Actual data points from our runs or industry | TTFT numbers from our session, cloud pricing |
| **The Human Story** | 👤 | The people behind the tech | Vaswani's Google Brain team, the GPQA annotators |
| **Future Speculation** | 🔮 | Where things are heading | What comes after transformers, AGI timelines |

**Format in chapters:**
```markdown
---
**📡 Industry Pulse — [Title]**

[Half page of interesting context, ~200-400 words]

---
```

**Rules:**
- 2-3 Knowledge Leaves per chapter
- Must be relevant but NOT essential to understanding the main content
- Reader can skip them and still understand the chapter
- They should be written to be genuinely interesting — the things you'd want to read
- Cross-link to other chapters if relevant

---

## Book & Chapter Structure

### Order Rationale: Inside-Out

The reader starts at our specific bug and expands outward. Each book branch goes deeper into the foundational layers:

```
                          pbar.update()   ← Ch 1 (THE BUG)
                          /      |      \
              iterator   DataLoader   post-process misalignment
                 |          |              |
           tqdm /          PyTorch     eval.py pipeline
           SimpleProgress    |              |
          /     \          data loading   index identity
    dual-API     python          |             |
    anti-pattern  protocol     subprocess   generation loop
         \          /           |             |
          ────────┘             └─────────────┘
                 Data Pipeline Architecture
              /        |           |          \
      vLLM           benchmarks  transformer   hardware
      HF/TGI      /    |    \        |         /    \
  quantization  RULER  MMLU  GPQA   attention  GPU  memory
        \     HELMET BFCL        /   positional  vRAM  HBM
         \   /       |      scaling laws  RoPE  /      \
    cloud  chat    arms race   MoE  SSM      CUDA   Moore's
   pricing templates  race      |    |      cores  Law
         \     /        \      RLHF  MoE     /      \
            API         opensource TPU/ASIC  \    parallel
          protocol       ecosystem            SIMD/AVX
```

**Reading order:** Book I → II → III → IV → V

---

## Book I: The Bug — Where It All Collapsed

> **Tone:** Forensic, investigative, tense. Like reading an aviation accident report that turns into a thriller.

---

### Chapter 1: THE BUG — Full Execution Trace `[T4 · CORE]`
**File:** `book_I_ch01_the-bug.md`
**Tone:** Clinical detective work. Every line traced with exact values.
**Status:** <s>[DONE]</s> ✅ Written 2026-08-07

**Content Plan:**
- Start with the symptom: `ruler_recall: 0.25` when it should be `1.0`
- The model answered 100% correctly — the bug is in the evaluation, not the model
- Walk through `eval.py` lines 65-84 (preparation loop)
- Show `SimpleProgressBar.__next__()` source (line 37-43)
- Show `SimpleProgressBar.update()` source (line 77-79)
- **State table** with exact `_count` values at every step:
  - Iter 1: 0 → returns range[0] → 1 → update() → 2
  - Iter 2: 2 → returns range[2] → 3 → update() → 4
  - Iter 3: 4 → returns range[4] → 5 → update() → 6
  - Iter 4: 6 → returns range[6] → 7 → update() → 8
  - Iter 5: 8 >= 8 → StopIteration (only 4 loop bodies executed)
- Only 4 of 8 samples prepared → `all_inputs` has 4 elements
- Post-processing mismatch: `enumerate(all_outputs)` (4 items) vs `data["data"]` (8 items)
- Show diagnostic logs from BUGS.md: DATA-IDENTITY, PREP, ALL-INPUTS-TAIL, POST stages
- `ruler_recall: 0.25` = 1 match out of 4, measured against 8 total

**Knowledge Leaves (3):**
1. 📊 **Real-World Numbers** — Our actual diagnostic log output (the `***DIAG-POST` lines from BUGS.md)
2. 🕳️ **Technical Rabbit Hole** — Why Python's StopIteration isn't an error signal but a flow control mechanism
3. 👤 **The Human Story** — The debugging session: spending hours thinking the model was broken when it was actually perfect

**Sources:** `eval.py:65-84`, `model_utils.py:37-79`, `BUGS.md` entry #36, `SESSION_CONTEXT.md`

---

### Chapter 2: The Misalignment — How 4 Outputs Meet 8 Questions `[T3 · Deep]`
**File:** `book_I_ch02_the-misalignment.md`
**Tone:** Clinical data pipeline forensics
**Status:** <s>[DONE]</s> ✅ Written 2026-08-07 (pairing tables, scoring analysis, diagnostic logs)

**Content Plan:**
- Post-processing loop at `eval.py` lines 116-165
- `enumerate(all_outputs)` yields `(0, out_for_data_0), (1, out_for_data_2), ...`
- But `data["data"][idx]` pulls from the FULL 8-item list
- `out_for_data_2` paired with `data["data"][1]` — noiseless-shopper's answer evaluated against encouraging-eaglet's expected answer
- `post_process()` sees the mismatch, marks it wrong
- Index 0 happens to align correctly → 0.25, not 0.0
- Visual mapping table

**Knowledge Leaves (2):**
1. 📊 **Real-World Numbers** — The exact misalignment mapping table with our sample names
2. 🏛️ **Historical Sidebar** — The "off-by-one" bug: the most famous class of bugs in programming history

**Sources:** `eval.py:116-165`, `BUGS.md`, `HELMET/data.py`

---

### Chapter 3: The DataLoader Amplification `[T2 · Standard]`
**File:** `book_I_ch03_dataloader-amplification.md`
**Tone:** Explanatory, building toward understanding
**Status:** <s>[DONE]</s> ✅ Written 2026-08-07

**Content Plan:**
- PyTorch's `DataLoader` with `num_workers > 0`
- Subprocess spawning: `spawn` vs `fork`
- Why workers can reorder data (not guaranteed FIFO)
- Our `TestItemDataset` wrapper in `HELMET/data.py`
- Combined with double-count: doubly confused index mapping
- Why removing DataLoader entirely was right; `num_workers: 1` as defense-in-depth

**Knowledge Leaves (2):**
1. 🕳️ **Technical Rabbit Hole** — Python's multiprocessing start methods and why `spawn` is default on macOS but not Linux
2. 📡 **Industry Pulse** — How PyTorch's DataLoader design has evolved, and the debate around DataLoader in inference vs training

**Sources:** PyTorch DataLoader docs, `HELMET/data.py`, `SESSION_CONTEXT.md`

---

### Chapter 4: The Fix `[T2 · Standard]`
**File:** `book_I_ch04_the-fix.md`
**Tone:** Satisfying resolution, like closing a case
**Status:** <s>[DONE]</s> ✅ Written 2026-08-07

**Content Plan:**
- Removing `pbar.update()` from preparation loop
- Replacing DataLoader with direct `for i in range(len(data["data"]))` iteration
- Why this guarantees alignment: main process, direct indexing, no subprocess
- Remaining vulnerability: `TgiVllmModel.generate_batch()` line 586-593 still has `pbar.update()`
- `AnthropicModel.generate_batch()` line 778 also has it
- Auditing all vulnerable locations

**Knowledge Leaves (2):**
1. 👤 **The Human Story** — The "eager-to-fix" bug: how quickly we jumped from finding symptom to applying fix without full understanding
2. 📡 **Industry Pulse** — The HELMET CHANGELOG: how the batch API evolved from 2024 to 2025

**Sources:** `eval.py` current code, `model_utils.py:586-593, 778-781`, `HELMET/CHANGELOG.md`

---

### Chapter 5: Defense in Depth `[T2 · Standard]`
**File:** `book_I_ch05_defense-in-depth.md`
**Tone:** Wisdom from failure, prescriptive
**Status:** <s>[DONE]</s> ✅ Written 2026-08-07

**Content Plan:**
- Invariant checking: `assert len(all_inputs) == len(data["data"])`
- Index tagging: carry question ID through the entire pipeline
- "Source of truth" principle: one index, one meaning, everywhere
- Synthetic test datasets
- Why `StopIteration` is the silent killer
- Unit test that would have caught this

**Knowledge Leaves (2):**
1. 🏛️ **Historical Sidebar** — NASA's Mars Climate Orbiter: another case where a silent mismatch corrupted results
2. 🔮 **Future Speculation** — Property-based testing and why it's the future of ML data pipeline validation

**Sources:** `eval.py`, `BUGS.md`

---

### Chapter 6: THE PATTERN — Why This Bug Class Is Universal `[T3 · Deep]`
**File:** `book_I_ch06_the-pattern.md`
**Tone:** Philosophical, connecting dots across domains
**Status:** <s>[DONE]</s> ✅ Written 2026-08-07

**Content Plan:**
- Dual-responsibility anti-pattern: two actors, one state, no clear owner
- fork/exec in C: parent and child both manage lifecycle
- Rust borrow checker: shared + mutable can't coexist
- SQL transactions: isolation levels and phantom reads
- async/cancellation safety
- RAII vs garbage collection
- React controlled vs uncontrolled components
- Kubernetes Deployment vs StatefulSet
- Formal property: Single Responsibility Principle applied to state

**Knowledge Leaves (3):**
1. 📡 **Industry Pulse** — The Rust borrow checker's influence on ML systems: how PyTorch 2.0 uses similar concepts
2. 🏛️ **Historical Sidebar** — The Therac-25 radiation machine bug: race condition that killed patients. Dual-actor bug that caused real harm.
3. 👤 **The Human Story** — How the person who created Python's iterator protocol (Guido van Rossum) would view this bug today

**Sources:** Various systems documentation

---

## Book II: The Data Pipeline Architecture

> **Tone:** Architectural and practical. Like a systems design blog post from a senior engineer who has seen too many data bugs.

---

### Chapter 7: Python's Iterator Protocol `[T3 · Deep]`
**File:** `book_II_ch07_iterator-protocol.md`
**Tone:** Historical + technical. A 1998 design decision propagating 28 years later.
**Status:** <s>[DONE]</s> ✅ Written 2026-08-07

**Content Plan:**
- PEP 234 (2000): formalizing `__iter__` and `__next__`
- `__iter__` returns self vs new iterator
- `StopIteration` as termination signal
- `for x in y:` desugared to bytecode: `GET_ITER`, `FOR_ITER`, `POP_BLOCK`
- Iterator protocol across languages:
  - Java: explicit `hasNext()` / `next()`
  - Rust: ownership prevents dual counter ownership
  - C++: increment is separate value
- The fundamental asymmetry: `for` already advances; `update()` advances again

**Knowledge Leaves (3):**
1. 🏛️ **Historical Sidebar** — PEP 234: how the iterator protocol was designed in 2000 for a much simpler Python
2. 👤 **The Human Story** — Guido van Rossum's role in shaping Python's iteration model
3. 🕳️ **Technical Rabbit Hole** — Generator functions vs iterator classes at the CPython level

**Sources:** PEP 234, CPython bytecode docs

---

### Chapter 8: Progress Bar Libraries Through the Ages `[T2 · Standard]`
**File:** `book_II_ch08_progress-bars.md`
**Tone:** Curious, historical. A rabbit hole.
**Status:** <s>[DONE]</s> ✅ Written 2026-08-07

**Content Plan:**
- Early console progress: `\r` carriage returns, `pv`, `dialog`
- tqdm: creation, rise to dominance
- tqdm's `__iter__` source: already increments `n`
- tqdm's `update()`: also increments `n`
- **Key insight:** tqdm NEVER expects both called simultaneously. EITHER/OR, not BOTH.
- Our `SimpleProgressBar`: replacement for tqdm
- Why we replaced tqdm: log clutter (BUGS.md #26, #31)
- The design inheritance: SimpleProgressBar copied tqdm's dual API and its pitfall

**Knowledge Leaves (3):**
1. 🕳️ **Technical Rabbit Hole** — How `\r` (carriage return) works and why it creates log file chaos when captured
2. 📡 **Industry Pulse** — The war between tqdm and alive-progress and rich: who won and why
3. 🏛️ **Historical Sidebar** — The first progress bar in history: 1980s, Unix `cp` command

**Sources:** tqdm source, `model_utils.py:17-96`, `BUGS.md` #26, #31

---

### Chapter 9: The Dual-API Anti-Pattern `[T3 · Deep]`
**File:** `book_II_ch09_dual-api-anti-pattern.md`
**Tone:** Analytical, formal. The theoretical core of WHY the bug exists.
**Status:** <s>[DONE]</s> ✅ Written 2026-08-07

**Content Plan:**
- Formal specification: state machine with counter `c`
- Method A (`__next__`): precondition `c < total`, postcondition `c += 1`
- Method B (`update(n)`): precondition `c + n <= total`, postcondition `c += n`
- Invariant: exactly one of A or B per item
- Both called per iteration → invariant violated
- **Shared mutable state** problem in procedural form
- Detection: code inspection, static analysis, unit tests
- Prevention: read-only counter, separate counters, single-mode API

**Knowledge Leaves (2):**
1. 🔮 **Future Speculation** — Can static analysis ever catch this pattern automatically? Why it's hard.
2. 🕳️ **Technical Rabbit Hole** — Formal verification: how TLA+ could prove progress bar invariants

**Sources:** tqdm source, `model_utils.py` SimpleProgressBar

---

### Chapter 10: The PyTorch Data Loading Stack `[T3 · Deep]`
**File:** `book_II_ch10_pytorch-data-loading.md`
**Tone:** Technical but accessible, hands-on
**Status:** <s>[DONE]</s> ✅ Written 2026-08-07

**Content Plan:**
- `Dataset` protocol: `__len__`, `__getitem__`
- `DataLoader`: orchestrator between data and model
- Multiprocessing: `num_workers`, `worker_init_fn`, `pin_memory`
- Why DataLoader differs fundamentally from a simple `for` loop
- Contract: `__getitem__(i)` must always return same data
- Our `TestItemDataset` wrapper
- DataLoader + progress bar = more failure modes

**Knowledge Leaves (3):**
1. 📡 **Industry Pulse** — The Great DataLoader Debate: should you even use DataLoader at inference time?
2. 👤 **The Human Story** — Adam Paszke and the creation of PyTorch at Facebook (now Meta)
3. 📊 **Real-World Numbers** — Performance comparison: DataLoader with 0/1/2/4/8 workers on our HELMET setup

**Sources:** `HELMET/data.py`, PyTorch DataLoader docs

---

### Chapter 11: The HELMET Evaluation Pipeline `[T3 · Deep]`
**File:** `book_II_ch11_helmet-pipeline.md`
**Tone:** Architectural walkthrough, diagram-first
**Status:** <s>[DONE]</s> ✅ Written 2026-08-07

**Content Plan:**
- `eval.py`'s `run_test()` function, phase by phase
- **Phase 1 — Preparation (lines 57-84):** Build `all_inputs`, `all_input_texts`
- **Phase 2 — Generation (lines 103-112):** `model.generate_batch(all_inputs)` → `all_outputs`
- **Phase 3 — Post-processing (lines 116-165):** `enumerate(all_outputs)` paired with `data["data"]`
- Critical identity mapping: index `i` means the same thing in all three phases
- Diagrams: pipeline with and without the bug
- How each phase trusts the previous phase

**Knowledge Leaves (2):**
1. 📊 **Real-World Numbers** — Timeline of our debugging session from BUGS.md: how long each phase took
2. 🕳️ **Technical Rabbit Hole** — How MLflow captures the pipeline metadata in our project

**Sources:** `eval.py` full file, `BENCHMARK_OUTPUT_FORMATS.md`, `SESSION_CONTEXT.md`

---

### Chapter 12: Multiprocessing and the Fork Problem `[T2 · Standard]`
**File:** `book_II_ch12_multiprocessing-fork.md`
**Tone:** Technical deep-dive into a surprising source of data corruption
**Status:** <s>[DONE]</s> ✅ Written 2026-08-07

**Content Plan:**
- Unix `fork()` semantics: copy-on-write memory
- Python's `multiprocessing` module: `spawn` vs `fork` vs `forkserver`
- Why `spawn` is safer but slower (full process initialization)
- DataLoader workers: how they inherit state, how they can corrupt it
- The GIL: why multiprocessing bypasses it (but creates other problems)
- Our bug: why `num_workers=4` could reorder data

**Knowledge Leaves (3):**
1. 🏛️ **Historical Sidebar** — Unix's fork: one of the most influential system calls ever designed
2. 🕳️ **Technical Rabbit Hole** — Copy-on-write at the OS level: how fork doesn't actually copy memory immediately
3. 📡 **Industry Pulse** — Why PyTorch changed default start method to `spawn` in 2019

**Sources:** Python multiprocessing docs, PyTorch DataLoader

---

## Book III: LLM Inference at Scale

> **Tone:** Industry-aware, pragmatic. Written by someone who has deployed models on real hardware with real budgets.

---

### Chapter 13: KV-Cache Management — The Memory That Remembers `[T3 · Deep]`
**File:** `book_III_ch13_kv-cache.md`
**Tone:** Revealing. The hidden memory system inside every LLM.
**Status:** <s>[DONE]</s> ✅ Written 2026-08-07

**Content Plan:**
- What KV-cache is: caching past keys/values so decode doesn't recompute
- Why it grows: O(seq_len × layers × heads × head_dim)
- For 256K context on our model: how much memory?
- PagedAttention: vLLM's virtual memory for KV-cache
- KV-cache sharing in speculative decoding
- How KV-cache limits context length in practice
- Our vLLM config: `--kv-cache-dtype fp8`

**Knowledge Leaves (3):**
1. 📊 **Real-World Numbers** — KV-cache size calculation for our models: Ornith-1.0-35B at 256K context
2. 🕳️ **Technical Rabbit Hole** — How vLLM's PagedAttention works: the page table analogy
3. 🔮 **Future Speculation** — KV-cache compression strategies emerging in 2025-2026

**Sources:** `VLLM_Hosting_Commands.md`, vLLM PagedAttention paper

---

### Chapter 14: Quantization — Squeezing Precision `[T2 · Standard]`
**File:** `book_III_ch14_quantization.md`
**Tone:** Practical engineering, how to fit models on real hardware
**Status:** <s>[DONE]</s> ✅ Written 2026-08-07

**Content Plan:**
- FP32 → FP16 → BF16 → FP8 → INT8 → INT4 evolution
- Why BF16 exists: FP16's dynamic range problem, BF16 fixes it
- Post-training quantization: GPTQ, AWQ, SqueezeLLM
- SmoothQuant: per-channel smoothing for outlier prevention
- QLoRA: 4-bit quantized fine-tuning
- Our config: `--kv-cache-dtype fp8` from `VLLM_Hosting_Commands.md`
- Quantization-aware training vs post-training

**Knowledge Leaves (3):**
1. 📊 **Real-World Numbers** — FP16 vs BF16 vs FP8 vs INT4: bits, range, accuracy impact
2. 🕳️ **Technical Rabbit Hole** — Why IEEE 754 chose the format it did, and how BF16 breaks all the rules
3. 📡 **Industry Pulse** — NVIDIA Hopper's FP8 tensor cores: why NVIDIA doubled down on 8-bit

**Sources:** `VLLM_Hosting_Commands.md`, quantization papers

---

### Chapter 15: Speculative and Assisted Decoding `[T2 · Standard]`
**File:** `book_III_ch15_speculative-decoding.md`
**Tone:** Exciting new tech, speed vs quality tradeoff
**Status:** <s>[DONE]</s> ✅ Written 2026-08-07

**Content Plan:**
- Why autoregressive generation is slow: each token waits for the previous one
- Draft model + verifier: speculative decoding architecture
- Medusa (Kumar et al., 2023): multi-head prediction
- EAGLE: training a draft model with rejection sampling
- Assisted generation: small model drafts, big model verifies
- Speculative decoding in vLLM and SGLang
- How this matters for benchmark throughput

**Knowledge Leaves (3):**
1. 🔮 **Future Speculation** — Multi-token prediction (DeepSeek V3) as the evolution of speculative decoding
2. 📊 **Real-World Numbers** — Speedup numbers: 2x-3x faster with speculative decoding on real workloads
3. 🕳️ **Technical Rabbit Hole** — Rejection sampling: the Bayesian statistics technique now accelerating LLMs

**Sources:** Medusa, EAGLE papers, DeepSeek V3

---

### Chapter 16: vLLM — The Engine `[T3 · Deep]`
**File:** `book_III_ch16_vllm.md`
**Tone:** Technical architecture deep-dive
**Status:** <s>[DONE]</s> ✅ Written 2026-08-07

**Content Plan:**
- vLLM's architecture: engine → scheduler → worker → model runner
- Continuous batching: why it beats static batching
- PagedAttention: virtual memory for KV-cache
- Disaggregated serving: prefill/decode separation
- Chunked prefill
- Our specific vLLM config:
  - `--max-model-len 262144` (256K!)
  - `--kv-cache-dtype fp8`
  - `--gpu-memory-utilization 0.95`
  - `--enable-chunked-prefill`, `--enable-prefix-caching`
- Why vLLM became the default

**Knowledge Leaves (3):**
1. 👤 **The Human Story** — vLLM's origins at UC Berkeley: why a university project eclipsed commercial alternatives
2. 📡 **Industry Pulse** — vLLM vs SGLang: the 2025 inference engine war
3. 📊 **Real-World Numbers** — Our TTFT results from SESSION_CONTEXT.md: 114ms at 1 req/s → 9.8s at 32 req/s

**Sources:** `VLLM_Hosting_Commands.md`, `model_utils.py` TgiVllmModel, SESSION_CONTEXT.md

---

### Chapter 17: The Inference Infrastructure Trio — HF, vLLM, TGI `[T2 · Standard]`
**File:** `book_III_ch17_infa-structure-trio.md`
**Tone:** Practical architecture comparison
**Status:** <s>[DONE]</s> ✅ Written 2026-08-07

**Content Plan:**
- Hugging Face Transformers: model registry, AutoModel pattern
  - How `AutoModelForCausalLM.from_pretrained()` works
  - Our `HFModel` class in `model_utils.py`
  - PEFT, Accelerate, Bitsandbytes
- TGI (Text Generation Inference): router + shards, tensor-parallel serving
- vLLM: inference engine (Ch 16)
- Why our code supports both TGI and vLLM via OpenAI-compatible API

**Knowledge Leaves (2):**
1. 👤 **The Human Story** — Julien Chaumond and the founding of Hugging Face: from French startup to AI infrastructure company
2. 📡 **Industry Pulse** — The Hugging Face IPO and what it means for the open-source AI ecosystem

**Sources:** `model_utils.py`, PROJECT_NOTES.md

---

### Chapter 18: Tokenization — The Invisible Pipeline `[T2 · Standard]`
**File:** `book_III_ch18_tokenization.md`
**Tone:** Surprisingly deep for something "invisible"
**Status:** <s>[DONE]</s> ✅ Written 2026-08-07

**Content Plan:**
- BPE: how LLaMA tokenizer works (merge operations)
- Unigram, SentencePiece: alternatives
- Vocabulary tradeoffs: 32K (LLaMA-2) vs 151K (Llama-3) vs 52K (Qwen)
- Tokenization artifacts: why tokenizer choice affects benchmark results
- Our `tokenize()` function, Phi-3-small special case
- Interaction with batching and KV-cache

**Knowledge Leaves (2):**
1. 🕳️ **Technical Rabbit Hole** — How BPE compression works: the same algorithm as gzip, repurposed for language
2. ⚡ **The Bug Connection** — How tokenizer mismatches cause evaluation corruption (different from our bug, but related)

**Sources:** `model_utils.py` tokenize function

---

### Chapter 19: Chat Templates and the API Protocol War `[T2 · Standard]`
**File:** `book_III_ch19_chat-templates-api.md`
**Tone:** Industry landscape, how standards emerge (or don't)
**Status:** <s>[DONE]</s> ✅ Written 2026-08-07

**Content Plan:**
- Chat templates: how Llama-3, Qwen, Mistral format conversations differently
- jinja2 templates in TokenizerFiles.json
- Why chat template mismatches corrupt evaluation
- Our HELMET dual-mode: chat template vs completion
- OpenAI API compatibility: why it became the universal standard
- Completions vs chat endpoints: protocol differences
- Batch API: OpenAI's async batch, Anthropic's messages.batches
- How our code routes: `completions.create()` vs `chat.completions.create()`

**Knowledge Leaves (3):**
1. 🕳️ **Technical Rabbit Hole** — The jinja2 story: how a Python templating engine became the standard for LLM prompt formatting
2. 📡 **Industry Pulse** — The API compatibility arms race: why every inference server emulates OpenAI's API
3. ⚡ **The Bug Connection** — How HELMET's `--use_chat_template True` override bug (BUGS.md #16) corrupted 5 tasks

**Sources:** `model_utils.py` format_chat, `HELMET/CHANGELOG.md`, BUGS.md #16

---

### Chapter 20: The Benchmark Ecosystem `[T2 · Standard]`
**File:** `book_III_ch20_benchmark-ecosystem.md`
**Tone:** Journalistic, industry overview
**Status:** <s>[DONE]</s> ✅ Written 2026-08-07

**Content Plan:**
- LMSYS Chatbot Arena: crowdsourced pairwise, Elo
- Stanford AlpacaEval: self-rewarding, contamination detection
- HuggingFace Leaderboard
- HELM: Stanford CRFM
- How companies report (or don't report) results
- OpenAI: minimal scores; Meta, Mistral, Qwen: extensive tables
- MLflow tracking in our setup

**Knowledge Leaves (2):**
1. 📡 **Industry Pulse** — LMSYS Chatbot Arena's impact: how crowd-sourced evaluation became the gold standard
2. 👤 **The Human Story** — The LMSYS team: Berkeley PhD students who changed how the industry evaluates models

**Sources:** SESSION_CONTEXT.md, BENCHMARK_OUTPUT_FORMATS.md

---

### Chapter 21: Long-Context Benchmarks — RULER, HELMET, and Beyond `[T3 · Deep]`
**File:** `book_III_ch21_long-context-benchmarks.md`
**Tone:** Survey/review style, comparing and contrasting
**Status:** <s>[DONE]</s> ✅ Written 2026-08-07

**Content Plan:**
- RULER (Hsieh et al., 2024): context window ≠ effective utilization
- HELMET (Yen et al., 2024): 8 task categories, real-world scenarios
- LongBench, LongBench-v2, L-Eval, InfiniteBench
- Why long-context is hard: attention interference, position confusion
- NIAH methodology: how it works, why synthetic
- Our benchmark setup: 34GB download, vLLM serving

**Knowledge Leaves (3):**
1. 📊 **Real-World Numbers** — RULER tasks at different lengths: our actual accuracy numbers
2. 🕳️ **Technical Rabbit Hole** — Why "Needle In A Haystack" is a bad metaphor but a good benchmark
3. ⚡ **The Bug Connection** — Our bug was discovered in the HELMET recall benchmark — the very task that tests long-context precision

**Sources:** PROJECT_NOTES.md, HELMET/README.md, BENCHMARK_OUTPUT_FORMATS.md

---

### Chapter 22: Knowledge Benchmarks — MMLU-Pro, GPQA, and Reasoning `[T2 · Standard]`
**File:** `book_III_ch22_knowledge-benchmarks.md`
**Tone:** Analytical, comparing evaluation philosophies
**Status:** <s>[DONE]</s> ✅ Written 2026-08-07

**Content Plan:**
- MMLU-Pro: 12K questions, 14 domains, 10 choices
- GPQA: graduate-level, Google-proof, 4 subsets
- BFCL V4: function calling evaluation
- How knowledge benchmarks differ from long-context benchmarks
- Parser challenges: CoT responses need 13 regex patterns

**Knowledge Leaves (3):**
1. 📊 **Real-World Numbers** — MMLU-Pro leaderboard from README: Claude-3.5-Sonnet at 76.12%
2. 🏛️ **Historical Sidebar** — The original MMLU: how it was created and why it became the benchmark everyone hates but uses
3. ⚡ **The Bug Connection** — GPQA cache hit bug (BUGS.md #14): benchmarks completing in 4 seconds because results were cached

**Sources:** MMLU-Pro/README.md, gpqa/README.md, BUGS.md

---

### Chapter 23: The Benchmarking Arms Race `[T2 · Standard]`
**File:** `book_III_ch23_benchmarking-arms-race.md`
**Tone:** Critical, skeptical, questioning the system
**Status:** <s>[DONE]</s> ✅ Written 2026-08-07

**Content Plan:**
- Goodhart's Law: "When a measure becomes a target, it ceases to be a good measure"
- Benchmark contamination: models memorize test questions
- Detection: n-gram overlap, embedding similarity
- The rotation: MMLU → MMLU-Pro → GPQA → new
- Commercial pressure: benchmarks = marketing = funding
- Why results can be misleading

**Knowledge Leaves (3):**
1. 📡 **Industry Pulse** — OpenAI's refusal to publish benchmark numbers: what it signals about the industry
2. 🔮 **Future Speculation** — Is there a "good" benchmark? Why every benchmark eventually gets gamed
3. ⚡ **The Bug Connection** — If our benchmark can lie with `pbar.update()`, how often do real benchmarks lie?

**Sources:** PROJECT_NOTES.md

---

### Chapter 24: RLHF and the Fine-Tuning Pipeline `[T2 · Standard]`
**File:** `book_III_ch24_rlhf-fine-tuning.md`
**Tone:** Practical + philosophical. How models learn to align.
**Status:** <s>[DONE]</s> ✅ Written 2026-08-07

**Content Plan:**
- Pre-training: next-token prediction, self-supervised learning
- SFT (Supervised Fine-Tuning): instruction tuning
- RLHF details: reward model training, PPO optimization, KL-divergence penalties
- DPO, ORPO: alternatives to RLHF
- LoRA, QLoRA: parameter-efficient fine-tuning
- Why each paradigm requires different data batching strategies

**Knowledge Leaves (3):**
1. 📡 **Industry Pulse** — The R1 moment: how DeepSeek R1 changed the RLHF conversation in 2025
2. 👤 **The Human Story** — The people who label RLHF data: the invisible workforce behind every "helpful" assistant
3. 🕳️ **Technical Rabbit Hole** — How PPO works: from reinforcement learning research to LLM alignment

**Sources:** RLHF papers, HELMET/CHANGELOG.md (reasoning parser addition)

---

### Chapter 25: Quantization and the Cloud GPU Economy `[T2 · Standard]`
**File:** `book_III_ch25_cloud-gpu-economy.md`
**Tone:** Business + technical. The money in AI.
**Status:** <s>[DONE]</s> ✅ Written 2026-08-07

**Content Plan:**
- Cloud GPU pricing models: AWS, GCP, Azure, Lambda Labs, RunPod
- On-demand vs spot vs reserved instances
- Why FP8 and INT4 matter more than you think: they're about economics
- Per-token pricing on API providers (OpenAI, TogetherAI, Groq)
- Our setup costs: how much does one HELMET run cost?
- Quantization as a cost-reduction strategy

**Knowledge Leaves (3):**
1. 📊 **Real-World Numbers** — Current cloud GPU pricing: A100 vs H100 vs RTX 6000 per hour
2. 📡 **Industry Pulse** — The GPU shortage: who has chips and who doesn't in 2025-2026
3. 🔮 **Future Speculation** — Will on-premise GPUs ever make sense for companies again?

**Sources:** Cloud pricing pages, VLLM_Hosting_Commands.md

---

### Chapter 26: Open-Source vs Proprietary — The Ecosystem Split `[T2 · Standard]`
**File:** `book_III_ch26_open-source-vs-proprietary.md`
**Tone:** Landscape overview, both sides of the debate
**Status:** <s>[DONE]</s> ✅ Written 2026-08-07

**Content Plan:**
- Open-source model ecosystem: LLaMA family, Mistral, Qwen, DeepSeek
- Proprietary models: GPT-4, Claude, Gemini
- Why Mistral's open-weight model beat closed models on some benchmarks
- The licensing wars: LLaMA's license, Mistral's Apache 2.0, Meta's restrictions
- How the ecosystem drove benchmark demand
- Our models: Ornith-1.0-35B, Qwen3.5-9B, Qwen3.6-27B

**Knowledge Leaves (3):**
1. 📡 **Industry Pulse** — Meta's Llama open-sourcing strategy: why opening a model can be better than keeping it closed
2. 👤 **The Human Story** — Mistral AI: how a tiny French startup became a top-tier AI player by going open-source
3. 🕳️ **Technical Rabbit Hole** — The Hugging Face Hub: how it became the GitHub of AI models

**Sources:** PROJECT_NOTES.md, SESSION_CONTEXT.md (model list)

---

## Book IV: The Transformer Revolution

> **Tone:** Historical sweep mixed with mathematical clarity. Like a master class that tells a story.

---

### Chapter 27: Pre-Transformer ML — The Road We Traveled `[T2 · Standard]`
**File:** `book_IV_ch27_pre-transformer.md`
**Tone:** Historical narrative
**Status:** <s>[DONE]</s> ✅ Written 2026-08-08

**Content Plan:**
- Perceptrons (Rosenblatt, 1957)
- MLPs and vanishing gradient
- Backpropagation (Rumelhart et al., 1986)
- RNNs: sequential computation
- LSTMs (1997): gated memory
- CNNs: LeNet → AlexNet → VGG → ResNet
- Why RNNs couldn't scale: sequential, no parallelism
- Why CNNs couldn't scale to language: positional encoding mismatch

**Knowledge Leaves (3):**
1. 🏛️ **Historical Sidebar** — The AI Winters: two decades where funding dried up and researchers left the field
2. 👤 **The Human Story** — Geoffrey Hinton: from psychologist to "Godfather of AI"
3. 🕳️ **Technical Rabbit Hole** — The vanishing gradient problem: the mathematical reason early neural networks failed

**Sources:** Historical ML papers

---

### Chapter 28: The Encoder-Decoder Era `[T2 · Standard]`
**File:** `book_IV_ch28_encoder-decoder.md`
**Tone:** Bridge chapter, narrative momentum
**Status:** <s>[DONE]</s> ✅ Written 2026-08-08

**Content Plan:**
- Seq2seq models (Sutskever et al., 2014)
- Bahdanau attention (2014): first attention mechanism
- Luong attention (2015): additive vs multiplicative
- Why this was the stepping stone to self-attention
- The "copying" problem in machine translation

**Knowledge Leaves (2):**
1. 🏛️ **Historical Sidebar** — The "Summer of Attention" 2014-2015: when three papers changed everything
2. 👤 **The Human Story** — Dzmitry Bahdanau: the grad student whose attention mechanism became the foundation of modern AI

**Sources:** Attention papers

---

### Chapter 29: The Transformer Paper — Line by Line `[T4 · CORE]`
**File:** `book_IV_ch29_transformer-paper.md`
**Tone:** Analytical reverence mixed with critical reading
**Status:** [TODO]

**Content Plan:**
- "Attention Is All You Need" (Vaswani et al., 2017)
- Multi-head self-attention math: `Attention(Q,K,V) = softmax(QK^T / sqrt(d_k))V`
- Why Q/K/V decomposition works
- Scaled dot-product: WHY 1/√d_k matters (gradient vanishing without it)
- Multi-head: h=8 parallel functions
- Positional encoding: sine-cosine functions
- Feed-forward network per layer
- Residual connections + LayerNorm: Pre-LN vs Post-LN
- O(n²) attention complexity
- Why this led to decoder-only (GPT) and encoder-only (BERT)

**Knowledge Leaves (3):**
1. 👤 **The Human Story** — The Google Brain team that wrote "Attention Is All You Need": 8 authors, 13 pages, changed the world
2. 🕳️ **Technical Rabbit Hole** — The softmax function: why this one mathematical operation is the heart of attention
3. 🔮 **Future Speculation** — Is the transformer the final form? Or just the current local optimum?

**Sources:** Vaswani et al. 2017 paper

---

### Chapter 30: Positional Encoding Evolution `[T2 · Standard]`
**File:** `book_IV_ch30_positional-encoding.md`
**Tone:** Evolutionary narrative
**Status:** [TODO]

**Content Plan:**
- Original sine-cosine: fixed frequencies, no learned params
- Learned positional embeddings: BERT's approach
- ALiBi (2022): linear biases, no params, extrapolation-friendly
- RoPE (2021): rotary positional embeddings
  - Why RoPE won: relative position + extrapolation + no params
  - How RoPE works: rotate query/key by frequency-dependent angles
- NTK-aware scaling, YaRN, LongRoPE, UniPELT
- Why matters for our benchmarks: RULER tests at different lengths

**Knowledge Leaves (3):**
1. 🕳️ **Technical Rabbit Hole** — How rotary matrices work: the complex number connection in RoPE
2. 📡 **Industry Pulse** — Context length race: from 4K to 256K in 3 years
3. 📊 **Real-World Numbers** — Our vLLM config: `--max-model-len 262144` — 256K tokens

**Sources:** RoPE, ALiBi, YaRN papers

---

### Chapter 31: Scaling Laws `[T2 · Standard]`
**File:** `book_IV_ch31_scaling-laws.md`
**Tone:** Empirical awe, data-driven
**Status:** [TODO]

**Content Plan:**
- Kaplan et al. (2020): original scaling laws
- Hoffmann et al. (2022, Chinchilla): compute-optimal training
- N_tokens ≈ 20 × N_params rule
- Implications: more data beats bigger models
- "Just build bigger" → benchmarks become the currency

**Knowledge Leaves (2):**
1. 📊 **Real-World Numbers** — Chinchilla's compute chart: how much FLOPs to train a model
2. 🔮 **Future Speculation** — Are we hitting the wall of scaling laws? Data quality vs quantity debate

**Sources:** Kaplan 2020, Hoffmann 2022

---

### Chapter 32: Post-Transformer Architectures `[T2 · Standard]`
**File:** `book_IV_ch32_post-transformer.md`
**Tone:** Taxonometric, survey-style
**Status:** [TODO]

**Content Plan:**
- Decoder-only: GPT-1 through GPT-4 lineage
- Encoder-only: BERT → RoBERTa → DeBERTa
- Encoder-Decoder: T5, BART
- Mamba/SSMs: Gu & Dao (2023), linear-time alternative
- Hybrid: Jamba (AI21 Labs): SSM + attention
- MoE: Mixtral 8x7B, Switch Transformer, GLaM
- Why MoE scales better: compute constant, parameters grow

**Knowledge Leaves (3):**
1. 🕳️ **Technical Rabbit Hole** — How Mamba's SSM achieves O(n) vs transformer's O(n²): the math of state spaces
2. 📡 **Industry Pulse** — Jamba's release: the first production model mixing attention and SSM
3. 📊 **Real-World Numbers** — Mixtral 8x7B: 45B total params but only ~12B active per token

**Sources:** Mamba, Mixtral, Jamba papers

---

### Chapter 33: The Alignment Problem — Making Models "Helpful" `[T2 · Standard]`
**File:** `book_IV_ch33_alignment-problem.md`
**Tone:** Philosophical, contentious, real-world impact
**Status:** [TODO]

**Content Plan:**
- What "alignment" means: steering models to be helpful, harmless, honest
- Reward modeling: teaching machines what humans value
- RLHF, DPO, and the alternatives
- The sycophancy problem: models that agree rather than correct
- Benchmark gaming vs genuine capability
- How alignment interacts with evaluation

**Knowledge Leaves (3):**
1. 📡 **Industry Pulse** — The alignment debate in 2025-2026: where the field stands after 3 years of RLHF
2. 👤 **The Human Story** — The AI safety community: from academic fringe to industry necessity
3. 🔮 **Future Speculation** — Can we ever really "align" a model, or are we just training it to game our metrics?

**Sources:** Alignment research papers

---

## Book V: Hardware Foundation

> **Tone:** Ground-level physics and engineering. Where computation meets matter.

---

### Chapter 34: Moore's Law and the Parallelism Imperative `[T2 · Standard]`
**File:** `book_V_ch34_moores-law.md`
**Tone:** Big-picture, foundational
**Status:** <s>[DONE]</s> ✅ Written 2026-08-08

**Content Plan:**
- Moore's Law: the observation that started everything
- Single-core frequency scaling: why it stopped (~2005-2010)
- From IPC optimization to thread-count
- SIMD: SSE → AVX → AMX
- Why GPUs exist: parallelism as the only path left
- The butterfly effect: hardware constraints → mini-batches → DataLoader → progress bars → our bug

**Knowledge Leaves (3):**
1. 🏛️ **Historical Sidebar** — Gordon Moore: the man who observed his own company's success pattern and named it a "law"
2. 🕳️ **Technical Rabbit Hole** — Dark silicon: why you can't power every transistor at once
3. 📊 **Real-World Numbers** — CPU frequency cap: 5.5GHz is the wall we hit (and why)

**Sources:** Historical computing literature

---

### Chapter 35: GPU Evolution — From Graphics to Computation `[T3 · Deep]`
**File:** `book_V_ch35_gpu-evolution.md`
**Tone:** Historical engineering narrative
**Status:** <s>[DONE]</s> ✅ Written 2026-08-08

**Content Plan:**
- NVIDIA GeForce 256 (1999): first programmable shaders
- CUDA Architecture evolution: Kepler, Pascal, Volta, Turing, Ampere, Ada, Blackwell
- SIMT: Single Instruction, Multiple Threads
- Tensor Cores: Volta (FP16), Turing (INT8), Ampere (sparsity), Hopper (FP8)
- Our hardware: RTX 6000 Ada, A100, H100 — what specs matter

**Knowledge Leaves (3):**
1. 👤 **The Human Story** — Jensen Huang: from NVIDIA co-founder at 30 to the most powerful CEO in tech
2. 📡 **Industry Pulse** — NVIDIA's 2024-2025 stock surge: the company that "just makes GPUs" became the most valuable tech company
3. 📊 **Real-World Numbers** — Tensor Core throughput: FP8 on Hopper vs FP32 on Kepler — 500x improvement

**Sources:** NVIDIA architecture docs, VLLM_Hosting_Commands.md

---

### Chapter 36: Memory — The Wall That Stopped Everything `[T2 · Standard]`
**File:** `book_V_ch36_memory-wall.md`
**Tone:** "Ah-ha!" revelation
**Status:** <s>[DONE]</s> ✅ Written 2026-08-08

**Content Plan:**
- Compute vs memory bandwidth: memory became bottleneck ~2015 (Volta)
- HBM2/HBM3 memory hierarchy
- VRAM: why 80GB A100 vs 48GB RTX 6000 matters
- NUMA architecture
- Memory wall → mini-batches → progress tracking (full circle)
- Flash attention: memory bandwidth was THE bottleneck
- Our `--kv-cache-dtype fp8`: addressing memory constraints

**Knowledge Leaves (3):**
1. 📊 **Real-World Numbers** — Memory bandwidth per dollar: HBM vs GDDR comparison
2. 🕳️ **Technical Rabbit Hole** — How HBM stacks chips vertically: the 3D packaging that changed AI
3. 🔮 **Future Speculation** —存算一体 (compute-in-memory): is this the post-GPU paradigm?

**Sources:** HBM technology docs, Flash Attention paper

---

### Chapter 37: Accelerators Beyond GPUs `[T2 · Standard]`
**File:** `book_V_ch37_accelerators-beyond-gpus.md`
**Tone:** Survey of the competitive landscape
**Status:** <s>[DONE]</s> ✅ Written 2026-08-08

**Content Plan:**
- TPU v1-v5p: custom matrix units, ICI/NCCL interconnect
- AWS Trainium/Inferentia: ASIC approaches
- Cerebras WSE-3: single-chip monolithic wafer
- GraphCore IPU: different parallelism model
- Why GPUs won: CUDA ecosystem lock-in, software stack maturity
- The CUDA moat: why everyone copies NVIDIA's API

**Knowledge Leaves (3):**
1. 👤 **The Human Story** — Cerebras: the company that decided "what if one chip was the size of a pizza?"
2. 📡 **Industry Pulse** — AMD's MI300: the first real competitor to NVIDIA's Hopper
3. 🕳️ **Technical Rabbit Hole** — How TPU's MXU differs from GPU tensor cores at the instruction level

**Sources:** TPU, Cerebras, AWS Trainium docs

---

### Chapter 38: Distributed Computing — Making Many GPUs Work Together `[T2 · Standard]`
**File:** `book_V_ch38_distributed-computing.md`
**Tone:** Practical systems overview
**Status:** <s>[DONE]</s> ✅ Written 2026-08-08

**Content Plan:**
- MPI, NCCL, collective operations
- Data-parallel vs model-parallel vs pipeline-parallel
- ZeRO optimization (DeepSpeed): ZeRO-1/2/3
- Megatron-LM tensor parallelism
- FSDP: PyTorch's ZeRO
- Why distributed training requires different data loading patterns

**Knowledge Leaves (3):**
1. 📊 **Real-World Numbers** — NVIDIA NVLink: 500GB/s vs PCIe 4.0's 32GB/s — the bottleneck everyone ignores
2. 🔮 **Future Speculation** — Will chiplet architectures (like AMD's) solve the multi-GPU problem?
3. 🏛️ **Historical Sidebar** — Deep Blue: the first distributed AI system (for chess)

**Sources:** PyTorch distributed docs

---

### Chapter 39: Flash Attention — The Optimization That Changed Training `[T2 · Standard]`
**File:** `book_V_ch39_flash-attention.md`
**Tone:** Technical revelation, IO-aware algorithms
**Status:** <s>[DONE]</s> ✅ Written 2026-08-08

**Content Plan:**
- Why naive attention is memory-bound: O(n²) writes to HBM
- Flash Attention: tiling, recomputation, SRAM utilization
- FlashAttention-2: improved occupancy
- FlashAttention-3: Hopper-specific optimizations
- Why our code uses `--attn_implementation flash_attention_2`
- Connection to KV-cache: why FlashAttention doesn't help inference as much as training

**Knowledge Leaves (3):**
1. 👤 **The Human Story** — Tri Dao: the PhD student from MIT who made attention 3x faster without changing the algorithm
2. 📊 **Real-World Numbers** — Flash Attention speedup: 3x for training long sequences
3. 🕳️ **Technical Rabbit Hole** — IO-awareness: how thinking about memory hierarchy changed how algorithms are designed

**Sources:** Flash Attention 1/2/3 papers, `model_utils.py` HFModel

---

### Chapter 40: The Data Curation Pipeline — Where Models Get Their Knowledge `[T2 · Standard]`
**File:** `book_V_ch40_data-curation.md`
**Tone:** Revealing, how the sausage is made
**Status:** <s>[DONE]</s> ✅ Written 2026-08-08

**Content Plan:**
- Web scraping: CommonCrawl, The Pile, RefinedWeb
- Data cleaning: deduplication, profanity filtering, quality scoring
- Tokenization at scale: how you process trillions of tokens
- The "golden" datasets: what gets prioritized
- Data contamination: how test benchmarks leaked into training data
- Why our benchmark contamination matters (Ch 23)

**Knowledge Leaves (3):**
1. 📊 **Real-World Numbers** — Data sizes: Llama-3 trained on 15 trillion tokens. That's 10 petabytes of text.
2. 👤 **The Human Story** — Together AI's RefinedWeb: how one company curated the internet for AI
3. 🔮 **Future Speculation** — The "data wall": when there's no more useful text on the internet to train on

**Sources:** Data curation papers, contamination studies

---

### Chapter 41: Agentic Systems and Function Calling `[T2 · Standard]`
**File:** `book_V_ch41_agentic-systems.md`
**Tone:** The present and near-future. What LLMs actually DO in production.
**Status:** <s>[DONE]</s> ✅ Written 2026-08-08

**Content Plan:**
- From "chatbot" to "agent": the paradigm shift
- Function calling: BFCL V4's role in evaluating this
- Tool use: how models learn to call external APIs
- Web browsing, code execution, memory backends
- Our BFCL setup: 13 categories, custom evaluator
- Multi-turn memory: why models forget across turns
- Our BUGS.md entries: why live categories fail (BUGS.md #6)

**Knowledge Leaves (3):**
1. 📡 **Industry Pulse** — The 2025 shift: from LLMs to agents. AutoGPT, LangChain, CrewAI.
2. 📊 **Real-World Numbers** — BFCL V4: ~700 function call entries across categories
3. 🔮 **Future Speculation** — Will function calling replace GUIs? The "agents as OS" vision

**Sources:** BFCL docs, `gorilla/berkeley-function-call-leaderboard/README.md`, BUGS.md

---

### Chapter 42: Multimodal LLMs — Beyond Text `[T1-T2 · Primer]`
**File:** `book_V_ch42_multimodal.md`
**Tone:** Brief survey of the expanding frontier
**Status:** <s>[DONE]</s> ✅ Written 2026-08-08

**Content Plan:**
- Vision transformers (ViT): the bridge from CNNs to transformers
- CLIP: aligning images and text
- GPT-4V, Gemini, LLaVA: multimodal models
- Image understanding: our MM-TelcoBench image tasks
- Why multimodal is harder than you think
- Our MM-TelcoBench: image QA, captioning, classification

**Knowledge Leaves (2):**
1. 📊 **Real-World Numbers** — MM-TelcoBench image task results: zero accuracy on image tasks (BUGS.md #23)
2. 📡 **Industry Pulse** — The multimodal leap: how GPT-4V surprised the world by actually being able to "see"

**Sources:** MM-TelcoBench READMEs, BUGS.md

---

### Chapter 43: The Economics of AI Infrastructure `[T1-T2 · Primer]`
**File:** `book_V_ch43_economics-ai.md`
**Tone:** Money talk. The business reality behind the tech.
**Status:** <s>[DONE]</s> ✅ Written 2026-08-08

**Content Plan:**
- How much does training cost? (Llama-3: ~$7M+)
- How much does inference cost? (per 1M tokens)
- Data center power consumption: 3MW per cluster
- The GPU supply chain: TSMC → NVIDIA → cloud providers → you
- Our benchmark costs: one HELMET run on vLLM
- The economics that drove the industry to open-source

**Knowledge Leaves (3):**
1. 📊 **Real-World Numbers** — Training cost table: models from 1B to 70B params
2. 📡 **Industry Pulse** — The 2024 AI infrastructure spending: $100B+ projected across hyperscalers
3. 🔮 **Future Speculation** — Will AI training become too expensive for companies to afford? What happens when only 3 companies can train models?

**Sources:** Industry reports, SESSION_CONTEXT.md

---

### Chapter 44: Software Tooling — The Stack That Holds It Together `[T1-T2 · Primer]`
**File:** `book_V_ch44_software-tooling.md`
**Tone:** Practical, behind-the-scenes. How you actually run things.
**Status:** <s>[DONE]</s> ✅ Written 2026-08-08

**Content Plan:**
- Our environment: 4 virtual environments, Python 3.9-3.11
- CUDA versions, PyTorch versions, dependencies
- Makefile orchestration: our unified Makefile
- MLflow tracking: our unified experiment logging
- Progress monitoring: `progress_logger.py`
- Our Makefile architecture: 7 benchmarks, 38 sub-tasks
- The bugs we found in the tooling: TIMEOUT kills (#17), cache hits (#14), EOFError (#16)

**Knowledge Leaves (3):**
1. 📊 **Real-World Numbers** — Benchmark timing table from SESSION_CONTEXT.md
2. 🕳️ **Technical Rabbit Hole** — How our Makefile handles 7 benchmarks with different Python versions, CUDA, and API keys
3. ⚡ **The Bug Connection** — The Makefile timeout bug (#17): how Makefile killed processes before Python's stuck detection could fire

**Sources:** SESSION_CONTEXT.md, Makefile, BUGS.md

---

### Chapter 45: The Future of Evaluation — What Comes Next `[T1 · Primer]`
**File:** `book_V_ch45_future-evaluation.md`
**Tone:** Speculative, forward-looking
**Status:** <s>[DONE]</s> ✅ Written 2026-08-08

**Content Plan:**
- The problem with current evaluation: static benchmarks, contamination
- Dynamic evaluation: generating new test cases on-the-fly
- Real-world evaluation: live deployment metrics
- Agent evaluation: how do you benchmark an agent?
- The role of human evaluation: Chatbot Arena's success
- Our project's philosophy: comprehensive, multi-benchmark, MLflow-tracked

**Knowledge Leaves (3):**
1. 🔮 **Future Speculation** — Will benchmarks become adaptive? AI-generated benchmark vs AI
2. 📡 **Industry Pulse** — The LLM leaderboards that emerged in 2025-2026
3. 📊 **Real-World Numbers** — Our benchmark suite total runtime: ~25-30 hours

**Sources:** SESSION_CONTEXT.md, PROJECT_NOTES.md, BENCHMARK_OUTPUT_FORMATS.md

---

### Chapter 46: The Butterfly Effect — One Line, One Tree `[T1 · Primer]`
**File:** `book_V_ch46_butterfly-effect.md`
**Tone:** Closing essay. Ties everything together.
**Status:** <s>[DONE]</s> ✅ Written 2026-08-08

**Content Plan:**
- The chain: Moore's Law stalled → GPUs → parallel compute → mini-batches → DataLoader → progress bars → tqdm → SimpleProgressBar → `pbar.update()` → 0.25 recall
- Every layer of dependency in our book links to the next
- The philosophical point: complex systems are fragile at their seams
- Why understanding the full stack matters — even the progress bar
- Our bug as a microcosm of engineering at scale

**Knowledge Leaves (2):**
1. 🏛️ **Historical Sidebar** — The Great Train Robbery of 1963: how a 1-second timing error became legendary
2. ⚡ **The Bug Connection** — One line of code in the entire project: `pbar.update()` at line 68 of eval.py

**Sources:** All chapters

---

## Progress Dashboard

### Overall Progress

| Book | Chapters | Completed | In Progress | Remaining | Status |
|------|----------|-----------|-------------|-----------|--------|
| Book I: The Bug | 1-6 (6) | 6 | 0 | 0 | <s>✅ COMPLETE</s> |
| Book II: Data Pipeline | 7-12 (6) | 6 | 0 | 0 | <s>✅ COMPLETE</s> |
| Book III: Inference | 13-26 (14) | 14 | 0 | 0 | ✅ COMPLETE |
| Book IV: Transformer | 27-33 (7) | 7 | 0 | 0 | ✅ COMPLETE |
| Book V: Hardware | 34-46 (13) | 13 | 0 | 0 | ✅ COMPLETE |
| **Total** | **46 chapters** | **46** | **0** | **0** | 🎉 ALL COMPLETE |

### Chapter-Level Progress

| # | Title | Book | Tier | Status | File | % |
|---|-------|------|------|--------|------|---|
| 1 | THE BUG — Full Execution Trace | I | T4 | <s>[DONE]</s> ✅ | `book_I_ch01_the-bug.md` | 100% |
| 2 | The Misalignment | I | T3 | <s>[DONE]</s> ✅ | `book_I_ch02_the-misalignment.md` | 100% |
| 3 | The DataLoader Amplification | I | T2 | <s>[DONE]</s> ✅ | `book_I_ch03_dataloader-amplification.md` | 100% |
| 4 | The Fix | I | T2 | <s>[DONE]</s> ✅ | `book_I_ch04_the-fix.md` | 100% |
| 5 | Defense in Depth | I | T2 | <s>[DONE]</s> ✅ | `book_I_ch05_defense-in-depth.md` | 100% |
| 6 | THE PATTERN — Universal Dual-Responsibility | I | T3 | <s>[DONE]</s> ✅ | `book_I_ch06_the-pattern.md` | 100% |
| 7 | Python's Iterator Protocol | II | T3 | <s>[DONE]</s> ✅ | `book_II_ch07_iterator-protocol.md` | 100% |
| 8 | Progress Bar Libraries Through the Ages | II | T2 | <s>[DONE]</s> ✅ | `book_II_ch08_progress-bars.md` | 100% |
| 9 | The Dual-API Anti-Pattern | II | T3 | <s>[DONE]</s> ✅ | `book_II_ch09_dual-api-anti-pattern.md` | 100% |
| 10 | The PyTorch Data Loading Stack | II | T3 | <s>[DONE]</s> ✅ | `book_II_ch10_pytorch-data-loading.md` | 100% |
| 11 | The HELMET Evaluation Pipeline | II | T3 | <s>[DONE]</s> ✅ | `book_II_ch11_helmet-pipeline.md` | 100% |
| 12 | Multiprocessing and the Fork Problem | II | T2 | <s>[DONE]</s> ✅ | `book_II_ch12_multiprocessing-fork.md` | 100% |
| 13 | KV-Cache Management | III | T3 | <s>[DONE]</s> ✅ | `book_III_ch13_kv-cache.md` | 100% |
| 14 | Quantization | III | T2 | <s>[DONE]</s> ✅ | `book_III_ch14_quantization.md` | 100% |
| 15 | Speculative and Assisted Decoding | III | T2 | <s>[DONE]</s> ✅ | `book_III_ch15_speculative-decoding.md` | 100% |
| 16 | vLLM — The Engine | III | T3 | <s>[DONE]</s> ✅ | `book_III_ch16_vllm.md` | 100% |
| 17 | The Inference Infrastructure Trio | III | T2 | <s>[DONE]</s> ✅ | `book_III_ch17_infrastructure-trio.md` | 100% |
| 18 | Tokenization | III | T2 | <s>[DONE]</s> ✅ | `book_III_ch18_tokenization.md` | 100% |
| 19 | Chat Templates and the API Protocol War | III | T2 | <s>[DONE]</s> ✅ | `book_III_ch19_chat-templates-api.md` | 100% |
| 20 | The Benchmark Ecosystem | III | T2 | <s>[DONE]</s> ✅ | `book_III_ch20_benchmark-ecosystem.md` | 100% |
| 21 | Long-Context Benchmarks | III | T3 | <s>[DONE]</s> ✅ | `book_III_ch21_long-context-benchmarks.md` | 100% |
| 22 | Knowledge Benchmarks | III | T2 | <s>[DONE]</s> ✅ | `book_III_ch22_knowledge-benchmarks.md` | 100% |
| 23 | The Benchmarking Arms Race | III | T2 | <s>[DONE]</s> ✅ | `book_III_ch23_benchmarking-arms-race.md` | 100% |
| 24 | RLHF and Fine-Tuning | III | T2 | <s>[DONE]</s> ✅ | `book_III_ch24_rlhf-fine-tuning.md` | 100% |
| 25 | Quantization and Cloud GPU Economy | III | T2 | <s>[DONE]</s> ✅ | `book_III_ch25_cloud-gpu-economy.md` | 100% |
| 26 | Open-Source vs Proprietary | III | T2 | <s>[DONE]</s> ✅ | `book_III_ch26_open-source-vs-proprietary.md` | 100% |
| 27 | Pre-Transformer ML | IV | T2 | <s>[DONE]</s> ✅ | `book_IV_ch27_pre-transformer.md` | 100% |
| 28 | The Encoder-Decoder Era | IV | T2 | <s>[DONE]</s> ✅ | `book_IV_ch28_encoder-decoder.md` | 100% |
| 29 | The Transformer Paper — Line by Line | IV | T4 | <s>[DONE]</s> ✅ | `book_IV_ch29_transformer-paper.md` | 100% |
| 30 | Positional Encoding Evolution | IV | T2 | <s>[DONE]</s> ✅ | `book_IV_ch30_positional-encoding.md` | 100% |
| 31 | Scaling Laws | IV | T2 | <s>[DONE]</s> ✅ | `book_IV_ch31_scaling-laws.md` | 100% |
| 32 | Post-Transformer Architectures | IV | T2 | <s>[DONE]</s> ✅ | `book_IV_ch32_post-transformer.md` | 100% |
| 33 | The Alignment Problem | IV | T2 | <s>[DONE]</s> ✅ | `book_IV_ch33_alignment-problem.md` | 100% |
| 34 | Moore's Law | V | T2 | <s>[DONE]</s> ✅ | `book_V_ch34_moores-law.md` | 100% |
| 35 | GPU Evolution | V | T3 | <s>[DONE]</s> ✅ | `book_V_ch35_gpu-evolution.md` | 100% |
| 36 | Memory — The Wall | V | T2 | <s>[DONE]</s> ✅ | `book_V_ch36_memory-wall.md` | 100% |
| 37 | Accelerators Beyond GPUs | V | T2 | <s>[DONE]</s> ✅ | `book_V_ch37_accelerators-beyond-gpus.md` | 100% |
| 38 | Distributed Computing | V | T2 | <s>[DONE]</s> ✅ | `book_V_ch38_distributed-computing.md` | 100% |
| 39 | Flash Attention | V | T2 | <s>[DONE]</s> ✅ | `book_V_ch39_flash-attention.md` | 100% |
| 40 | Data Curation Pipeline | V | T2 | <s>[DONE]</s> ✅ | `book_V_ch40_data-curation.md` | 100% |
| 41 | Agentic Systems and Function Calling | V | T2 | <s>[DONE]</s> ✅ | `book_V_ch41_agentic-systems.md` | 100% |
| 42 | Multimodal LLMs | V | T1-T2 | <s>[DONE]</s> ✅ | `book_V_ch42_multimodal.md` | 100% |
| 43 | Economics of AI Infrastructure | V | T1-T2 | <s>[DONE]</s> ✅ | `book_V_ch43_economics-ai.md` | 100% |
| 44 | Software Tooling | V | T1-T2 | <s>[DONE]</s> ✅ | `book_V_ch44_software-tooling.md` | 100% |
| 45 | Future of Evaluation | V | T1 | <s>[DONE]</s> ✅ | `book_V_ch45_future-evaluation.md` | 100% |
| 46 | The Butterfly Effect | V | T1 | <s>[DONE]</s> ✅ | `book_V_ch46_butterfly-effect.md` | 100% |

---

## Content Sources

| File | Lines | Content | Relevant Chapters |
|------|-------|---------|-------------------|
| `SESSION_CONTEXT.md` | 652 | Bug diagnosis, vLLM config, benchmarks, MLflow | ALL, esp. 1-4, 11, 16, 20 |
| `BUGS.md` | 940+ | 36 bugs with root cause analysis | 1-6, 8, 19, 22, 44 |
| `PROJECT_NOTES.md` | 1136 | Project history, benchmark rationale | ALL |
| `README.md` | 206 | Project overview, venvs, Makefile targets | 16, 17, 20 |
| `BENCHMARK_OUTPUT_FORMATS.md` | 765 | JSON schema for all 7 benchmarks | 11, 20-22, 25 |
| `VLLM_Hosting_Commands.md` | 23 | 4 vLLM serve commands with flags | 13, 14, 16, 39 |
| `HELMET/README.md` | 601 | HELMET paper, tasks, setup | 11, 19, 21 |
| `HELMET/CHANGELOG.md` | 30 | HELMET feature history | 4, 19, 24 |
| `HELMET/eval.py` | 274 | The bug's home | 1, 2, 3, 4, 11 |
| `HELMET/model_utils.py` | 1400+ | All model classes, SimpleProgressBar | 8, 9, 16, 17, 18 |
| `MMLU-Pro/README.md` | 103 | MMLU-Pro details, leaderboard | 22, 23 |
| `gpqa/README.md` | 67 | GPQA dataset, evaluation | 22, 23 |
| `mm_telco/` READMEs | Various | MM-TelcoBench tasks | 42 |

---

## Reference Index

| Chapters | Paper/Resource | Year | Authors |
|----------|---------------|------|---------|
| 8, 9 | tqdm source analysis | Ongoing | Sauradip (creator) |
| 7 | PEP 234 | 2000 | Phillip J. Eby |
| 13, 16 | PagedAttention | 2023 | Kwon et al. (vLLM team) |
| 14 | GPTQ | 2022 | Frantar et al. |
| 14 | AWQ | 2023 | Lin et al. |
| 15 | Medusa | 2023 | Kumar et al. |
| 15 | EAGLE | 2024 | Xiao et al. |
| 21 | RULER | 2024 | Hsieh, Sun, Kriman et al. |
| 21 | HELMET | 2024/2025 | Yen, Gao, Hou et al. |
| 22 | MMLU-Pro | 2024 | Wang, Ma, Zhang et al. |
| 22 | GPQA | 2023 | Rein, Hou, Stickland et al. |
| 24 | RLHF | 2022 | Ouyang et al. |
| 27 | Backpropagation | 1986 | Rumelhart, Hinton, Williams |
| 28 | Bahdanau Attention | 2014 | Bahdanau, Cho, Bengio |
| 29 | Attention Is All You Need | 2017 | Vaswani et al. |
| 30 | RoPE | 2021 | Xiong et al. |
| 30 | ALiBi | 2022 | Press et al. |
| 31 | Scaling Laws | 2020 | Kaplan et al. |
| 31 | Chinchilla | 2022 | Hoffmann et al. |
| 32 | Mamba/SSM | 2023 | Gu & Dao |
| 34 | Moore's Law | 1965 | Gordon Moore |
| 35 | CUDA Architecture | 2008 | NVIDIA |
| 36 | Flash Attention | 2022 | Dao et al. |
| 39 | Flash Attention 2 | 2023 | Dao |
| 45 | Chatbot Arena | 2023 | Lianmin Zheng et al. |

---

## Cross-Link Map

```
Book I (The Bug):
  1 → 7, 8, 9, 2, 4, 11
  2 → 1, 11
  3 → 10, 2, 12
  4 → 8, 1, 5
  5 → 9, 1, 6
  6 → 5, 9

Book II (Data Pipeline):
  7 → 1, 8, 9
  8 → 7, 9, 1
  9 → 6, 8, 1
  10 → 11, 3, 12, 38
  11 → 10, 1, 2, 16
  12 → 10, 3, 3, 38

Book III (Inference):
  13 → 16, 14, 39, 15
  14 → 13, 25, 35
  15 → 13, 16, 32
  16 → 13, 17, 21, 35
  17 → 16, 18, 26
  18 → 17, 13, 29
  19 → 18, 17, 23
  20 → 21, 22, 23
  21 → 20, 23, 16, 11
  22 → 20, 23
  23 → 21, 22, 40
  24 → 26, 33, 21
  25 → 14, 36, 43
  26 → 17, 43

Book IV (Transformer):
  27 → 28, 29
  28 → 29, 30
  29 → 30, 31, 32, 18
  30 → 29, 21, 39
  31 → 29, 43, 23
  32 → 29, 15
  33 → 24, 23, 45

Book V (Hardware):
  34 → 35, 36, 37
  35 → 34, 36, 16, 39
  36 → 34, 35, 13, 39
  37 → 35, 38
  38 → 37, 10, 36
  39 → 29, 36, 16
  40 → 23, 24, 31
  41 → 22, 42
  42 → 41, 26
  43 → 25, 26, 35
  44 → 1, 2, 3
  45 → 23, 20, 46
  46 → 1, ALL chapters
```

---

## Knowledge Leaves Inventory

Track how many Knowledge Leaves exist per chapter and type:

| Chapter | 📡 | 🏛️ | 🕳️ | 📊 | 👤 | 🔮 | ⚡ | Total |
|---------|----|-----|-----|----|-----|-----|-----|-------|
| 1 | — | — | 1 | 1 | 1 | — | — | 3 |
| 2 | — | 1 | — | 1 | — | — | — | 2 |
| 3 | 1 | — | 1 | — | — | — | — | 2 |
| 4 | 1 | — | — | — | 1 | — | — | 2 |
| 5 | — | 1 | — | — | — | 1 | — | 2 |
| 6 | 1 | 1 | — | — | 1 | — | — | 3 |
| 7 | — | 1 | 1 | — | 1 | — | — | 3 |
| 8 | 1 | 1 | 1 | — | — | — | — | 3 |
| 9 | — | — | 1 | — | — | 1 | — | 2 |
| 10 | 1 | 1 | — | 1 | 1 | — | — | 3 |
| 11 | — | — | 1 | 1 | — | — | — | 2 |
| 12 | 1 | 1 | 1 | — | — | — | — | 3 |
| 13 | — | — | 1 | 1 | — | 1 | — | 3 |
| 14 | 1 | — | 1 | 1 | — | — | — | 3 |
| 15 | — | — | 1 | 1 | — | 1 | — | 3 |
| 16 | — | 1 | — | 1 | 1 | — | — | 3 |
| 17 | — | 1 | — | — | 1 | — | — | 2 |
| 18 | — | — | 1 | — | — | — | 1 | 2 |
| 19 | 1 | — | 1 | — | — | — | 1 | 3 |
| 20 | 1 | — | — | — | 1 | — | — | 2 |
| 21 | — | — | 1 | 1 | — | — | 1 | 3 |
| 22 | — | 1 | — | 1 | — | — | 1 | 3 |
| 23 | 1 | — | — | — | — | 1 | 1 | 3 |
| 24 | 1 | — | 1 | — | 1 | — | — | 3 |
| 25 | — | — | 1 | 1 | — | 1 | — | 3 |
| 26 | 1 | 1 | 1 | — | 1 | — | — | 4 |
| 27 | — | 1 | 1 | — | 1 | — | — | 3 |
| 28 | 1 | — | — | — | 1 | — | — | 2 |
| 29 | 1 | — | 1 | — | 1 | 1 | — | 4 |
| 30 | 1 | — | 1 | 1 | — | — | — | 3 |
| 31 | — | — | 1 | 1 | — | 1 | — | 3 |
| 32 | — | — | 1 | 1 | — | 1 | — | 3 |
| 33 | 1 | 1 | — | — | 1 | 1 | — | 4 |
| 34 | — | 1 | 1 | 1 | — | — | — | 3 |
| 35 | 1 | — | — | 1 | 1 | — | — | 3 |
| 36 | — | — | 1 | 1 | — | 1 | — | 3 |
| 37 | — | 1 | 1 | — | 1 | — | — | 3 |
| 38 | 1 | 1 | — | 1 | — | 1 | — | 3 |
| 39 | — | — | 1 | 1 | 1 | — | — | 3 |
| 40 | 1 | 1 | — | 1 | 1 | 1 | — | 4 |
| 41 | — | — | 1 | 1 | — | 1 | — | 3 |
| 42 | 1 | — | — | 1 | — | — | — | 2 |
| 43 | 1 | — | — | 1 | — | 1 | — | 3 |
| 44 | 1 | — | 1 | 1 | — | — | 1 | 3 |
| 45 | 1 | — | — | 1 | — | 1 | — | 3 |
| 46 | 1 | — | — | — | — | — | 1 | 2 |
| **Total** | **19** | **15** | **20** | **20** | **19** | **13** | **7** | **~113** |

---

## Loose Ends & Follow-Ups

- [ ] Fetch actual research papers for citation context (Transformer, RULER, HELMET, Chinchilla, FlashAttention)
- [ ] Collect actual benchmark performance numbers from our runs for chapters 20-22
- [ ] Determine current cloud GPU pricing for chapter 43 (fetch live data)
- [ ] Add an introductory essay that ties all 5 books together (~5 pages, written last)
- [ ] Create an appendix with full diagnostic log output from the debugging session
- [ ] Decide which Knowledge Leaves need fact-checking before writing (industry pulse items may be time-sensitive)

---

## Session Log

| Date | Action | Chapters Touched | Notes |
|------|--------|-----------------|-------|
| 2026-08-07 | Tracker created | — | Initial 28 chapters |
| 2026-08-07 | Renumbered + expanded | ALL | 28 → 46 chapters, added Knowledge Leaves system |
| 2026-08-07 | Chapter 1 written | 1 | Full execution trace, state table, diagnostic evidence, 3 Knowledge Leaves |
| 2026-08-07 | Chapters 2-6 written | 2-6 | Misalignment, DataLoader, Fix, Defense, Pattern — Book I complete |
| 2026-08-07 | Chapters 7-12 written | 7-12 | Iterator Protocol, Progress Bars, Dual-API, DataLoader, HELMET Pipeline, Fork — Book II complete |
| 2026-08-07 | Chapters 13-26 written | 13-26 | KV-Cache, Quantization, Speculative Decoding, vLLM, Tokenization, Chat Templates, Benchmarks, RLHF, GPU Economy — Book III complete |
| 2026-08-07 | Chapters 27-33 written | 27-33 | Pre-Transformer ML, Encoder-Decoder, Transformer Paper, Positional Encoding, Scaling Laws, Post-Transformer, Alignment — Book IV complete |
| 2026-08-08 | Chapters 34-46 written | 34-46 | Moore's Law, GPU Evolution, Memory Wall, Accelerators, Distributed Computing, Flash Attention, Data Curation, Agentic Systems, Multimodal, Economics, Tooling, Future of Evaluation, Butterfly Effect — ALL 46/46 chapters complete |
