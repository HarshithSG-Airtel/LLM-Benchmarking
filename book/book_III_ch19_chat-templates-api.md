# Chapter 19: Chat Templates and the API Protocol War

---

## Every Model Formats Conversations Differently

Chat models don't receive raw text. They receive structured conversations formatted according to a specific template. The template tells the model which parts are system instructions, which parts are user messages, and which parts are assistant responses.

Three templates, three models, three different formats:

**Llama-3:**
```
<|begin_of_text|><|start_header_id|>system<|end_header_id|>
System instruction<|eot_id|><|start_header_id|>user<|end_header_id|>
User question<|eot_id|><|start_header_id|>assistant<|end_header_id|>
```

**Qwen (our model):**
```
<|im_start|>system
System instruction<|im_end|>
<|im_start|>user
User question<|im_end|>
<|im_start|>assistant
```

**Mistral:**
```
<s>[INST] System instruction
User question [/INST]
```

The same conversation looks completely different in each format. If you send a Llama-3 formatted conversation to Qwen, the model generates garbage. The special tokens don't match. The positional encoding is confused. The model can't parse the conversation structure.

---

## Jinja2 Templates

HuggingFace stores the chat template in the tokenizer config (`tokenizer_config.json`):
```json
{
  "chat_template": "jinja2:{{ bos_token }}{% for message in messages %} {{ chat_template(message) }}{% endfor %}"
}
```

The template is a Jinja2 string — the same templating engine used by Python web frameworks. Any model's chat template is just a Jinja2 string that formats messages with special tokens.

HuggingFace's `apply_chat_template()` method applies the Jinja2 template to a list of messages:
```python
tokenizer.apply_chat_template(
    messages=[
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Hello."}
    ],
    tokenize=False,
    add_generation_prompt=True
)
```

This returns the formatted string with all special tokens. It's the standard way to format conversations for HuggingFace models. Our `model_utils.py` uses this for tokenizers that support it, and falls back to manual formatting otherwise.

---

## Our Dual-Mode: Chat vs Completion

Our HELMET pipeline supports two modes:

**Chat mode (`use_chat_template=True`):** The template wraps user input in conversation format.
```python
prompt = format_chat(prompt_text, system_message=self.system_message)
# Returns: [{"role": "user", "content": "Extract the value..."}]
```

**Completion mode (`use_chat_template=False`):** The raw prompt is sent directly.
```python
prompt_text = data.get("prompt_template", data["user_template"]).format(**test_item)
# Returns: "{context}\n\nExtract the value...\nCorresponding value:"
```

The HELMET Makefile had a bug (BUGS.md #16) where `--use_chat_template True` was hard-coded in all targets, overriding the YAML config values. This corrupted 5 tasks (ICL, RAG, rerank, recall, NIAH) that need completion mode. The fix was removing the hard-coded override.

---

## OpenAI API Compatibility

The OpenAI API became the de facto standard for LLM serving. Every inference server — vLLM, TGI, SGLang, TensorRT-LLM, Ollama — implements `/v1/completions` and `/v1/chat/completions`. Our code calls these endpoints:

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

This works against OpenAI's GPT-4 and our vLLM server without code changes. The only difference is `base_url`. This API compatibility is one of the most important standardizations in the industry — it decouples the client code from the serving infrastructure.

The completions endpoint (`/v1/completions`) takes raw text. The chat endpoint (`/v1/chat/completions`) takes structured messages. Our `TgiVllmModel` uses the completions endpoint — it sends the formatted prompt as raw text, and vLLM server applies the chat template internally.

---

## The Batch API

OpenAI and Anthropic both offer batch APIs for async processing. The batch API lets you upload a file of 100K requests, the service processes them asynchronously, and you download the results later. It's cheaper and faster for non-real-time workloads.

Our `OpenAIModel` class implements the batch API:
```python
def batch_api(self, inputs, batch_file, **kwargs):
    # Write batch file in OpenAI format
    # Upload to OpenAI
    # Poll for completion
    # Download results
```

The batch API polls every 30 seconds for status, logs progress every 5 minutes. This is the model's "slow but cheap" path — useful for benchmarking large datasets where real-time isn't needed.

Our `AnthropicModel` also has a batch API implementation. Both handle batching, but the formats differ: OpenAI uses `/v1/completions`, Anthropic uses `/v1/messages`. The code handles both.

---

**🕳️ Technical Rabbit Hole — Jinja2: From Web Development to LLM Protocols**

Jinja2 is a Python templating engine created in 2007 by Armin Ronacher (who also created Flask, Werkzeug, and Whoosh). It was designed for web development — inserting data into HTML templates.

The syntax is clean:
```jinja2
{% for message in messages %}
  <{{ message.role }}> {{ message.content }} </{{ message.role }}>
{% endfor %}
```

LLM frameworks adopted Jinja2 for chat templates because:
1. It's expressive enough to handle any conversation format.
2. It's widely available (every Python environment has it).
3. It's safe — templates can't execute arbitrary Python code.
4. It's well-documented and battle-tested.

The irony: a web development tool from 2007 became the standard for formatting LLM conversations in 2024. The same engine that renders HTML email templates now formats the prompts that run the AI industry.

---

**📡 Industry Pulse — The API Compatibility Arms Race**

By 2026, nearly every inference server implements OpenAI API compatibility. This is both a blessing and a curse. Blessing: one client code path works for all servers. Curse: the industry is locked into OpenAI's API design, even though OpenAI's API has limitations (e.g., no streaming of tool call choices, no batch cancel API).

The OpenAI API was designed for GPT-3 (2020). It predates chat models, function calling, JSON mode, and structured generation. The chat API (`/v1/chat/completions`) is a layer on top of the original completions API (`/v1/completions`). Each addition is backward-compatible but adds complexity.

OpenAI's API is now the standard because the network effects are too strong. Every library, framework, and IDE integration targets OpenAI's API first. Alternative APIs (Anthropic, Google) are secondary. The inference servers that implement OpenAI compatibility get adopted. The ones that don't don't.

---

**⚡ The Bug Connection — HELMET's Chat Template Override (BUGS.md #16)**

BUGS.md entry #16 documented a silent corruption: the HELMET Makefile hard-coded `--use_chat_template True` for all 8 tasks. This overrode the per-task YAML config, which set `use_chat_template: false` for ICL, RAG, rerank, recall, and NIAH.

The result: 5 tasks received chat-formatted prompts when they expected completion-mode prompts. The chat wrapper added system message formatting that changed the model's input distribution. The evaluation results were still valid — the model got scores — but they weren't comparable across tasks or consistent with the published HELMET methodology.

The fix was removing the hard-coded override from the Makefile. After the fix, each task used its config's value. The evaluation results changed slightly (because the correct prompt format was used), but they became consistent with the HELMET paper's methodology.

This bug is a different class from the `pbar.update()` bug — it's not an index misalignment. But it highlights a systemic issue: configuration overrides create silent corruption. When a Makefile overrides a YAML config, the evaluation results look valid but represent a different experimental setup. The system didn't crash. The results were wrong. Just like with the double-count.

---

## What Comes Next

Chapter 20 surveys the benchmark ecosystem — LMSYS Chatbot Arena, AlpacaEval, HuggingFace Leaderboards, and the problem of benchmark contamination. Chapter 21 dives into long-context benchmarks: RULER, HELMET, and the challenge of evaluating models at extreme context lengths.

---

## References

- HuggingFace chat template docs — huggingface.co/docs/transformers/chat_templating
- OpenAI API documentation — platform.openai.com/docs
- Anthropic API documentation — docs.anthropic.com
- Jinja2 documentation — jinja.palletsprojects.com
- `model_utils.py` lines 100-116 — `format_chat()` function
- `HELMET/Makefile` — the `--use_chat_template True` override bug (BUGS.md #16)
- BUGS.md entry #16 — chat template override fix
- SESSION_CONTEXT.md — model configuration details
