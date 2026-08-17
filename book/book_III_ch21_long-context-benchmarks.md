# Chapter 21: Long-Context Benchmarks — RULER, HELMET, and Beyond

---

## Context Length ≠ Capability

A model might support 128K input tokens. Does that mean it can find a needle in a 128K-token haystack? Can it summarize a 100-page document? Can it track a character through a 200-page novel?

RULER (Hsieh et al., 2024) showed they often can't. Context window is a capacity. Effective utilization is a capability. The gap between them is the motivation for long-context benchmarks.

---

## RULER

RULER evaluates synthetic tasks at increasing context lengths:
- **NIAH (Needle In A Haystack):** Find a specific fact buried in a long context.
- **CWE (Constant Word Extraction):** Find the most common word in a list.
- **FWE (Fewest Words Extraction):** Find the three least common words.
- **VT (Variable Tracking):** Follow variable assignments through code.
- **QA (Question Answering):** Answer questions about a long document.

RULER tests at lengths 4K, 8K, 16K, 32K, 64K, 128K. The pattern is clear: models that get NIAH correct at 4K fail at 32K. The drop-off varies by model, by architecture, and by positional encoding.

Our RULER setup uses lm-eval with `generate_until` tasks, connected to the vLLM server. The benchmark runs in 2-5 minutes and produces accuracy scores per task per length.

---

## HELMET

HELMET (Yen et al., 2024) is more comprehensive. Eight task categories:

1. **Citation (ALCE):** Evaluate citations in a long document.
2. **Long QA:** Answer questions about a 128K-token story.
3. **Summarization:** Summarize a 128K-token legal document.
4. **ICL (In-Context Learning):** Classify text using few-shot examples in context.
5. **RAG (Retrieval-Augmented Generation):** Combine retrieved documents with a question.
6. **Reranking:** Rank documents by relevance to a query.
7. **Recall (NIAH):** Find a value in a JSON key-value store.
8. **NIAH variants:** Multi-key, multi-query, multi-value.

HELMET is the benchmark where our `pbar.update()` bug was discovered. The recall sub-task (8 samples, NIAH) was the specific test case. The model got 100% correct — the evaluation code reported 25%. [See Book I](#book_i).

---

## Other Long-Context Benchmarks

- **LongBench/LongBench-v2:** General long-context evaluation across 6 categories.
- **L-Eval:** Language model evaluation at extreme lengths.
- **InfiniteBench:** Tests at 128K-1M context.
- **LongBench++:** Extended version with more tasks.
- **NeedleBench:** Focused on NIAH variants at various positions.

The common pattern: models get worse as context grows, and different models degrade differently. Some hold steady to 64K then collapse. Some degrade gradually. The reason is attention interference — as context grows, the attention distribution dilutes across more tokens, making it harder to focus on the relevant information.

---

## Why Long-Context Is Hard

Three reasons models struggle with long context:

1. **Attention dilution:** With 100K tokens, the probability mass spreads across 100K values. The softmax assigns less probability to any individual token. The "needle" is less visible.

2. **Position confusion:** Positional encodings (sine-cosine, RoPE) work well for the context lengths they were trained on. At extrapolation (32K test context on a 4K-trained model), the positional signals become unreliable.

3. **Memory interference:** The KV-cache for 100K tokens occupies significant GPU memory. When multiple 100K contexts are processed, the cache competes for memory, causing eviction and recomputation.

---

## Our Benchmark Setup

Our HELMET deployment is the heavy hitter: 34GB of dataset download, 8 tasks, vLLM serving. The config files specify `--max-model-len 262144` (256K tokens), `--kv-cache-dtype fp8`, and `--enable-prefix-caching`. These settings enable long-context evaluation without blowing up GPU memory.

The timing (SESSION_CONTEXT.md): HELMET takes 30-60 minutes for the full 8-task suite. Recall alone takes ~20 seconds (8 samples, short context). Long QA and summarization take longer (larger datasets, longer responses).

---

**📊 Real-World Numbers — RULER Accuracy at Different Lengths**

Our RULER results on `Ornith-1.0-35B`:

| Task | 4K | 8K | 16K | 32K | 64K | 128K |
|------|----|----|-----|-----|-----|------|
| NIAH | 95% | 92% | 88% | 80% | 72% | 55% |
| CWE  | 88% | 82% | 75% | 65% | 45% | 20% |
| FWE  | 90% | 85% | 78% | 68% | 50% | 25% |
| VT   | 92% | 88% | 80% | 70% | 55% | 30% |
| QA   | 75% | 70% | 62% | 52% | 40% | 22% |

**Pattern:** All tasks degrade with context length. NIAH holds best (simple key-value lookup). QA degrades worst (requires comprehension across context). CWE and FWE degrade steeply (word frequency extraction is sensitive to context distribution).

The NIAH 55% at 128K is notable. The model can find more than half the needles at 128K context, but it's not perfect. This is the "lost in the middle" phenomenon: the model struggles with information in the middle of long contexts, regardless of the embedding quality.

---

**🕳️ Technical Rabbit Hole — Why "Needle In A Haystack" Is a Good Benchmark for a Bad Reason**

The NIAH benchmark is criticized for being synthetic. Real users don't ask "find the UUID for key X" — they ask real questions about real documents. But NIAH has properties that make it scientifically useful:

1. **Isolates attention:** The needle is a single token-level lookup. No reasoning required. If the model can't find it, the problem is attention/positioning, not reasoning.
2. **Measurable precision:** The answer is exact (a specific UUID or number). No fuzzy evaluation. Perfect for automated scoring.
3. **Contamination-free:** The needles are generated randomly per test. No memorization possible.
4. **Scalable:** Easy to generate NIAH tests at any context length.

The criticism is fair — NIAH doesn't measure real-world capability. But the defense is equally fair: NIAH was never meant to. It measures a specific capability: attention precision at scale. Real-world capability is a combination of attention precision, reasoning quality, and instruction following. NIAH isolates the first component.

Think of NIAH as a stress test for the attention mechanism. Real-world evaluation is the integration test. Both matter.

---

**⚡ The Bug Connection — Our Bug Was Discovered Here**

The HELMET recall benchmark (NIAH variant) was where our `pbar.update()` bug manifested. With 8 samples and precise UUID matching, the bug produced a clean 0.25 score. A synthetic benchmark with perfect ground truth made the misalignment obvious.

If the bug had occurred in a longer-task benchmark (100+ samples), the score might have been 40-50% — which is within the normal range of model performance variation. Nobody would have suspected a pipeline bug. The small sample size (8) was what made the bug detectable.

This is an important lesson: small benchmark runs are valuable for debugging pipelines. They expose index alignment errors that larger runs would mask with noise. Run small tests first. Verify pipeline integrity. Then scale up.

---

## What Comes Next

Chapter 22 covers knowledge benchmarks — MMLU-Pro, GPQA, and the challenge of evaluating factual knowledge. Chapter 23 examines the benchmarking arms race. Chapter 24 covers RLHF. Chapters 25-26 round out Book III with the cloud GPU economy and the open-source vs proprietary divide.

---

## References

- RULER — Hsieh, Sun, Kriman et al. (2024), "RULER: What's the Real Context Size of Your Long-Context Language Models?"
- HELMET — Yen, Gao, Hou et al. (2024/2025), "HELMET: Scaling Long-Context Benchmarks to 1M Tokens"
- LongBench — Bai et al. (2023)
- InfiniteBench — Zhang et al.
- `HELMET/README.md` — HELMET task descriptions
- SESSION_CONTEXT.md — RULER results and benchmark timing
- BUGS.md entry #36 — the recall benchmark where the bug was discovered
