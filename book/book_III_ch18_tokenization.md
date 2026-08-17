# Chapter 18: Tokenization — The Invisible Pipeline

---

## How Text Becomes Numbers

Before a model can process text, the text must be converted to numbers. The process is called tokenization. It's the first step in the pipeline, the one that rarely gets attention, and the one that silently affects every metric.

Tokenization is not "split the text into words." Modern LLM tokenizers don't use words. They use a merge-based algorithm called Byte-Pair Encoding (BPE), which starts with individual characters and repeatedly merges the most common pairs.

---

## BPE — Compression as Tokenization

BPE was originally a data compression algorithm (Schahram Dehne, 1994). The idea: scan the text for the most common adjacent pair of symbols, replace them with a new symbol, repeat. Each replacement reduces the text length. After enough rounds, the text is encoded efficiently.

LLM tokenizers repurpose BPE. Instead of compressing, they encode. The "symbols" are subword tokens. The "merges" define the vocabulary. LLaMA-3's tokenizer has 151,643 tokens. Each token is either a single character or a frequently occurring subword sequence.

For example, the word "unbelievable" might be tokenized as:
- "un" + "be" + "liev" + "able" (4 tokens)
- or "unbeliev" + "able" (2 tokens, if those merges exist)

The vocabulary size determines granularity. LLaMA-2 had 32K tokens (coarser, more multi-character tokens). LLaMA-3 has 151K (finer, more single-character and short tokens). Qwen has 52K (middle ground).

More tokens in the vocabulary = fewer tokens per input = shorter sequences = faster inference. But more tokens in the vocabulary = larger embedding table = more model parameters. The tradeoff is clear: bigger vocabulary saves tokens but adds parameters.

---

## Tokenization Artifacts

Tokenization introduces subtle artifacts:

1. **Whitespace handling.** Different tokenizers handle whitespace differently. Some include leading space in the token (" hello"), others include trailing space ("hello "). Our HELMET code has a special case for `Phi3SmallTokenizer` (line 1043 in `model_utils.py`):
   ```python
   if "Phi3SmallTokenizer" in str(type(tokenizer)):
       buffer = 64 if max_length == 131072 else 0
   ```
   The 64-token buffer compensates for Phi-3's RoPE implementation issue at 128K context.

2. **Special tokens.** Tokens like `<bos>`, `<eos>`, `<pad>`, `<unk>` are reserved for specific purposes. Different models use different special tokens. Using the wrong special token breaks the model's expectations.

3. **Unicode handling.** How do you tokenize a Korean hanja character? An emoji? A mathematical formula? Modern BPE tokenizers use byte-level BPE, which handles any UTF-8 byte sequence. But the resulting tokens might be meaningless byte fragments.

---

## Interaction with Batching and KV-Cache

Tokenization affects KV-cache directly. The KV-cache size is proportional to the number of tokens. A model with 151K tokens might tokenize the same input into 49% fewer tokens than a model with 32K tokens. That's 49% less KV-cache memory. 49% less prefill time. 49% less throughput cost.

When batching multiple sequences, tokenization determines the maximum sequence length. If 100K of 128K tokens are shared prefix (system prompt), and the remaining 28K are unique per sequence, the KV-cache is dominated by the shared prefix. Prefix caching (Chapter 16) helps by reusing the shared KV-cache.

---

## Our Tokenization Setup

Our vLLM server handles tokenization. The model weights include the tokenizer configuration (`tokenizer_config.json`, `tokenizer.json`, `merges.txt`). vLLM loads these files when the model starts and handles all tokenization requests.

For our `TgiVllmModel` class, when using vLLM (not TGI), we don't need a local tokenizer:

```python
# vLLM server handles tokenization - no local tokenizer needed for chat/completion
```

This is simpler than the HF path, where we load the tokenizer locally. But it means we can't inspect token counts without querying the server. The server returns `input_len` in the API response, which `model_utils.py` captures:

```python
return {
    "output": text,
    "input_len": output.usage.prompt_tokens,
    "output_len": output.usage.completion_tokens,
    "input_text": prompt or str(inputs)[:1000],
}
```

---

**🕳️ Technical Rabbit Hole — Byte-Pair Encoding is Data Compression in Disguise**

BPE compression works as follows:
1. Start with a vocabulary of all single bytes (256 symbols).
2. Scan the corpus for the most frequent adjacent pair.
3. Replace every occurrence of that pair with a new symbol.
4. Repeat until the desired vocabulary size is reached.
5. Encode: replace the original text with the sequence of merged symbols.

This is identical to Huffman coding, but with a different merge order. Huffman coding merges the least frequent symbols first (to assign shortest codes to most frequent symbols). BPE merges the most frequent pairs first (to reduce text length by collapsing common patterns).

Both are lossless. BPE is used as a tokenizer because:
1. The resulting tokens have semantic meaning ("ing", "ed", "s" are English morphemes, not random bytes).
2. The merge order encodes frequency — common tokens get merged early, rare tokens stay as character fragments.
3. The reverse is possible — you can decode the tokens back to the original text.

The "bug connection": `model_utils.py` line 1043 shows that different tokenizers handle context length differently. The Phi-3-small tokenizer needs a 64-token buffer at 128K context. Without the buffer, the model's positional encoding overflows, and the model generates garbage. Tokenization is invisible until it breaks.

---

**⚡ The Bug Connection — Tokenizer Mismatch as a Silent Corruption**

Here's a real scenario: you train a model with a 32K-token BPE tokenizer. You evaluate it with a 151K-token BPE tokenizer. The same input "hello world" is tokenized differently:
- 32K tokenizer: ["he", "llo", " wor", "ld"] (4 tokens)
- 151K tokenizer: ["hello ", "world"] (2 tokens)

The model weights are designed for 32K tokens. The input has 2 tokens instead of 4. The positional encoding places "hello world" at positions [0, 1] instead of [0, 1, 2, 3]. The model receives different positional signals. The output is wrong. No crash. No error. Just wrong results.

This is structurally similar to our `pbar.update()` bug: the data flowing through the pipeline looks correct, but it's shifted or compressed in a way that breaks the invariant. Tokenizer mismatch is an invisible data corruption, just like the double-count was an invisible index corruption.

Our project doesn't have a tokenizer mismatch bug — the vLLM server and our code both use the model's native tokenizer. But tokenizer mismatch is a common cause of benchmark score discrepancies, and it's worth knowing about.

---

## What Comes Next

Chapter 19 covers chat templates and API compatibility — how every model formats conversations differently, why jinja2 templating became the standard, and how our code supports both chat and completion modes. Chapter 20 surveys the benchmark ecosystem. Chapter 21 focuses on long-context benchmarks: RULER, HELMET, and the challenge of evaluating models at 256K context.

---

## References

- Byte-Pair Encoding — Dehne (1994), Gage (1994)
- SentencePiece — Kudo & Richardson (2018)
- `model_utils.py` lines 1002-1063 — `tokenize()` function implementation
- `model_utils.py` line 1043 — Phi-3-small special case
- LLaMA tokenizer documentation — meta-llama.github.io
- HuggingFace Tokenizer docs — huggingface.co/docs/transformers/tokenizer_summary
- Chapter 6 — Index Identity Invariant (similar invariant at tokenization layer)
