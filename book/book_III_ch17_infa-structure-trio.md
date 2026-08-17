# Chapter 17: The Inference Infrastructure Trio — HF, vLLM, TGI

---

## Three Ways to Serve a Model

When you want to run an LLM in production, you have three main options:

1. **HuggingFace Transformers** — load the model locally, run it in-process, use the Python API.
2. **vLLM** — run a server, connect via HTTP, get high-throughput serving.
3. **TGI (Text Generation Inference)** — run a server, connect via HTTP, get tensor-parallel serving.

Our codebase supports all three. `model_utils.py` contains classes for `HFModel`, `TgiVllmModel`, `OpenAIModel`, and more. The `TgiVllmModel` class is our most-used model — it connects to the vLLM server via the OpenAI-compatible API.

---

## HuggingFace Transformers

HuggingFace Transformers is the model registry and inference library that started it all. `AutoModelForCausalLM.from_pretrained()` loads a model from HuggingFace Hub. `pipeline("text-generation")` generates text. It's simple, it's direct, it's ubiquitous.

Our `HFModel` class in `model_utils.py` (lines 1065-1224) wraps Transformers:

```python
class HFModel(LLM):
    def __init__(self, **kwargs):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            config=config,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
```

It loads the model locally, runs inference on the local GPU, and returns generated text. It's the most direct path from model weights to generation. No network overhead. No API calls. Just PyTorch tensors flowing through a neural network.

The tradeoff: no batching, no continuous scheduling, no PagedAttention. The KV-cache is managed by Transformers, which does static allocation. For a single inference call, Transformers is fine. For serving 128 concurrent requests, you need vLLM or TGI.

Transformers is also the foundation for PEFT, Accelerate, and Bitsandbytes — the libraries that enable parameter-efficient fine-tuning, multi-GPU training, and 4-bit quantization. Even when you're not serving with Transformers, you're probably using one of its ecosystem tools.

---

## TGI — Text Generation Inference

TGI is HuggingFace's production serving solution. It's built on Rust for performance, with a PyTorch backend for model execution. The architecture separates the router (load balancing, request management) from the shards (model execution on GPUs).

TGI supports:
- Tensor parallelism (run a model across multiple GPUs)
- Pipeline parallelism (split layers across GPUs)
- Speculative decoding (with a draft model)
- Continuous batching
- HuggingFace ecosystem integration

TGI is mature and battle-tested. It powers HuggingFace's Inference API — the service that serves thousands of models at huggingface.co. It's the industrial-grade answer to "how do I serve transformers in production?"

Our `TgiVllmModel` class supports TGI mode by checking the model name for the "tgi:" prefix:

```python
if "tgi" in model_name:
    model_name = model_name[model_name.index(":")+1:]
    self.model_name = "tgi"
    self.tokenizer = AutoTokenizer.from_pretrained(model_name)
```

For TGI, we need a local tokenizer. For vLLM, we don't — the server handles tokenization. This is a subtle but important difference: TGI requires more local setup, vLLM is simpler.

---

## vLLM — The Fast Lane

vLLM (Chapter 16) is the fastest inference engine for single-GPU serving. PagedAttention, continuous batching, and chunked prefill make it more efficient than TGI for most workloads. Its OpenAI-compatible API (`/v1/completions`, `/v1/chat/completions`) makes it drop-in compatible with OpenAI clients.

Our setup uses vLLM exclusively. All HELMET, RULER, GPQA, BFCL, and MMLU-Pro benchmarks connect to the vLLM server via HTTP. The `model_utils.py` `TgiVllmModel` class handles the HTTP calls:

```python
self.model.completions.create(
    model=self.model_name,
    prompt=prompt_str,
    max_tokens=self.generation_max_length,
    temperature=self.temperature,
    top_p=self.top_p,
    stop=stop,
    seed=self.seed,
)
```

This is the OpenAI completions API. The same code that calls OpenAI's GPT-4 also calls our vLLM server. The only difference is the `base_url`. This API compatibility is a feature of our infrastructure design — one codebase, multiple backends.

---

## Why Our Code Supports Multiple Backends

The reason `model_utils.py` supports HF, TGI, vLLM, OpenAI, Anthropic, Together, and Gemini models is that HELMET was designed as a benchmarking framework for many models across many providers. The same evaluation script (`eval.py`) can run against any backend.

For our project, only `TgiVllmModel` is actively used (for the local vLLM server). The other model classes are inherited from HELMET and not modified. They're there for future expansion — if we add OpenAI GPT-4 or Anthropic Claude evaluation, we'd just uncomment the class and add the API key.

The abstraction layer (`LLM` base class with `prepare_inputs()` and `generate()`) makes this possible. Each model class implements the same interface. The evaluation code doesn't know whether the model is local or remote, FP16 or INT4, Transformer or Mamba. It just calls `model.generate()` and gets a string back.

---

**👤 The Human Story — HuggingFace: From French Startup to AI Infrastructure**

HuggingFace was founded in 2016 by Julien Chaumond, Anthony Moore, and Clément Delangue in Paris. The original product was a chatbot platform — a Discord where users could create AI companions. It was fun but not commercially viable.

The pivot came in 2018: HuggingFace released the `transformers` library. It was a Python wrapper around PyTorch models — load a BERT model, fine-tune it, generate text. It was simple, well-documented, and free. It quickly became the standard interface for NLP models.

By 2020, HuggingFace was the GitHub of AI. 100K models on the Hub. 100K datasets. Millions of downloads per week. By 2023, HuggingFace was valued at $3 billion. By 2026, HuggingFace has an active IPO process and is one of the most valuable AI infrastructure companies.

The lesson: infrastructure wins. HuggingFace didn't build the best model — they built the best model registry. They didn't build the fastest inference server — they built the model loading standard. Infrastructure is the foundation that everyone builds on.

---

**📡 Industry Pulse — The HuggingFace IPO and What It Signals**

HuggingFace's planned IPO is one of the most watched tech events of 2026. The valuation question: is AI infrastructure worth $10B? $30B? $100B?

The argument for high valuation: HuggingFace is the "GitHub of AI." Every ML researcher uses the Hub. Every company that uses open-source models goes through HuggingFace. It's the network effect winner — the more models on the Hub, the more users; the more users, the more models.

The argument for caution: HuggingFace's revenue comes from enterprise hosting and paid API access. The core library is free. The Hub is free. The datasets are free. The monetization is on the edges, not the core. Compare to GitHub: GitHub makes money from paid developer plans and enterprise security. HuggingFace needs a similar monetization path.

The IPO outcome will signal whether AI infrastructure can be profitable on its own. If HuggingFace IPO succeeds at a high valuation, we'll see more infrastructure startups. If it fails, we'll see consolidation — HuggingFace acquired by Meta, Google, or Amazon.

---

## What Comes Next

Chapter 18 covers tokenization — how text becomes numbers, why BPE tokenizers are compression algorithms in disguise, and why vocabulary size matters. Chapter 19 covers chat templates and API compatibility. Chapters 20-26 cover the benchmark ecosystem, long-context evaluation, knowledge benchmarks, the benchmarking arms race, RLHF, cloud GPU economics, and open-source vs proprietary models.

---

## References

- HuggingFace Transformers — huggingface.co/docs/transformers
- TGI documentation — huggingface.co/docs/text-generation-inference
- vLLM documentation — docs.vllm.ai
- `model_utils.py` — HFModel (lines 1065-1224), TgiVllmModel (lines 461-593)
- SESSION_CONTEXT.md — setup instructions and vLLM configuration
- Chapter 16 — vLLM architecture deep-dive
