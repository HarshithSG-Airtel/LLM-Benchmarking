# Chapter 41: Agentic Systems — When the Model Starts Making Calls

---

## The Function Call That Changed Everything

The model receives a prompt: *"What's the weather in San Francisco right now?"*

In 2023, the model hallucinates a temperature. It guesses. It makes something up. The answer is plausible, confident, and wrong. The model doesn't know the weather. The model doesn't have a way to *find out*.

In 2025, the model emits a JSON-structured function call: `get_current_weather(location="San Francisco", unit="celsius")`. The system executes it. The result — `"72°F, partly cloudy"` — gets fed back into the model. The model synthesizes: "It's currently 72°F and partly cloudy in San Francisco."

The difference is not more parameters. It is not a better training dataset. It is a **structural change in how the model interfaces with the world**. The model stopped being a closed-system text generator and started being a component in an execution loop.

This is the shift from chatbot to agent. And the single hardest question in this shift is: *how do you benchmark whether the model actually calls the right function with the right arguments?*

---

## Function Calling: The Bridge Between Tokens and Actions

Function calling is the mechanism. The model learns to emit structured tool invocations alongside — or instead of — natural language text. The format varies:

- **OpenAI-style:** JSON blocks in the message stream with `{"type": "function_call", "function": {"name": "...", "arguments": "..."}}`
- **Anthropic-style:** XML-tagged `<thinking>` and `<tool_use>` blocks
- **Open-source:** Free-form text with function signatures, often requiring regex extraction

Our [Chapter 19](book_III_ch19_chat-templates-api.md) covers how chat templates make or break this pipeline. An oss model that wasn't fine-tuned on function-calling formats will produce garbled output. The function signature gets embedded in the system prompt. The model either recognizes the pattern or it doesn't. And the evaluation pipeline needs to parse whatever comes out.

This is why our BFCL setup uses a **custom evaluator** (`bfcl_eval_custom_evaluator.py`) with regex-based extraction instead of the original AST parser. The AST approach assumes valid Python. Open-source models produce things like `get_weather(location='San Fran', units='C')` — close, but not parseable by `ast.literal_eval`. Our regex extraction catches the intent even when the formatting is imperfect.

---

## BFCL V4: The Benchmark That Measures Action, Not Knowledge

[Chapter 22](book_III_ch22_knowledge-benchmarks.md) covers what BFCL V4 is at a high level. Here, we go into the production details — the actual numbers, the failures, the things that break in a live benchmarking environment.

**The dataset:** ~700 function call entries across 13 categories. The categories break down into four groups:

| Category | Examples | Entries | Difficulty |
|----------|----------|---------|------------|
| Non-live | `simple_python`, `parallel`, `multiple` | ~200 | Baseline |
| Live | `live_simple`, `live_parallel`, `live_multiple` | ~150 | Broken (see below) |
| Multi-turn | `multi_turn_base`, `multi_turn_miss_func`, `multi_turn_miss_param`, `long_context` | ~250 | Hard |
| Agentic | `web_search_base`, `memory_kv`, `memory_vector` | ~100 | Requires keys |

We run all 13. We get results from 8. The live categories **always fail**.

This is not a bug — it's a design limitation of the benchmark. The live categories (BUGS.md #6) test against real-world APIs: Uber's ride estimation, live weather services, actual stock tickers. Our vLLM server is isolated. It doesn't have network access to call Uber's API. The model generates the correct function call. The evaluation can't execute it. The score is `null`.

The workaround is straightforward: skip live categories. But the *existence* of live categories reveals something deeper about the gap between benchmarking and production. In production, your agent *does* call external APIs. It does hit rate limits. It does get 502 errors. The benchmark measures whether the model *can* produce the call. It doesn't measure whether the model can *recover* when the call fails.

---

## Tool Use: How the Model Learns to Call APIs

The training signal for function calling is specific. You don't train on natural language. You train on **trajectories**:

```
User: "Book me a flight from SFO to JFK on December 25th."
Model: {"function": "search_flights", "arguments": {"origin": "SFO", "destination": "JFK", "date": "2025-12-25"}}
System: {"flights": [{"id": "FL123", "price": 350, ...}]}
Model: "I found flights from SFO to JFK on December 25th. The cheapest is $350..."
```

This is a four-step loop: user intent → model tool call → tool execution → model synthesis. Each step introduces failure modes:

1. **Tool selection error:** The model calls `search_hotels` instead of `search_flights`. The function name is wrong.
2. **Argument extraction error:** The model calls `search_flights` but passes `"origin": "San Francisco"` instead of `"origin": "SFO"`. The argument is wrong.
3. **Tool execution error:** The API returns 500. The model receives an error message and needs to retry or inform the user.
4. **Synthesis error:** The tool returns correct data, but the model misreports it in the final answer.

BFCL V4 primarily measures steps 1 and 2. It verifies that the function name is correct and that the arguments match the expected values (case-sensitive matching is another pain point — BUGS.md #7 documents the grader rejecting `"Weather"` vs `"weather"`).

The multi-turn categories measure something harder: statefulness. In `multi_turn_miss_func`, the model needs to recognize that the user's second turn *depends* on the first turn's result. In `long_context`, the function definition itself spans thousands of tokens and the model must find the right function among dozens of candidates.

---

## Multi-Turn Memory: Why Models Forget Across Turns

Here's a multi-turn sequence that trips up most models:

```
Turn 1:
User: "Set my reminder for 3 PM tomorrow."
Model: calls set_reminder(time="3 PM", date="tomorrow")
System: {"reminder_id": "REM_4829", "status": "confirmed"}

Turn 2:
User: "What reminders do I have?"
Model: calls get_reminders()
System: {"reminders": [{"id": "REM_4829", "time": "3 PM", ...}]}

Turn 3:
User: "Can you cancel that one?"
```

"What reminders do I have?" → "Can you cancel *that one*." The model must track that "that one" refers to `REM_4829`. In a fresh 5-turn conversation with 3 interleaved tool calls, the reference resolution gets ambiguous. The KV-cache holds the tokens. But the model's *reasoning* about which entity "that one" refers to... that's not in the KV-cache. That's a reasoning failure, not a memory failure.

This distinction matters for benchmarking. Our HELMET benchmarks measure memory capacity — can the model recall a token from position 131,072 in a 131,072-token context? But multi-turn function calling measures something different: can the model maintain *referential coherence* across turns where intermediate tool outputs change the conversation state?

BFCL's `multi_turn_miss_func` and `multi_turn_miss_param` categories test this. The model provides a tool call in turn N. The system returns a result. In turn N+1, the user asks a follow-up that references the tool's output. The model must parse the tool output, remember the relevant fields, and use them correctly in the next call.

Our results show that even 35B-parameter models drop 15-30% accuracy on multi-turn versus single-turn function calling. Not because they can't call functions. Because they lose track of *which* function output is relevant.

---

## The Agentic Stack: Beyond Function Calling

Function calling is just one layer of the agentic stack. A production agentic system has at least three subsystems that the benchmark doesn't fully capture:

**Web browsing.** The model needs to understand HTML, extract information from pages, navigate links, and handle JavaScript-rendered content. BFCL's `web_search_base` category tests the simplest case: the model emits a search query, the system returns structured results. It doesn't test rendering, scrolling, or multi-page navigation.

**Code execution.** The model writes code. A sandbox runs it. The output feeds back into the model. This is the pattern behind tools like LangChain's `PythonREPLTool` and E2B's code sandboxing. The model must produce syntactically correct code, handle runtime errors, and iterate. BFCL's `simple_python` category touches this, but the sandbox interaction loop is harder than any single category measures.

**Memory backends.** This is the production reality: agents need persistent state. Vector databases for semantic memory. Key-value stores for factual memory. Graph databases for relationship memory. BFCL's `memory_kv` and `memory_vector` categories simulate these backends in a test harness. In production, you're talking about Redis, Pinecone, or PostgreSQL with pgvector — real infrastructure with real latency characteristics.

The agentic categories in BFCL are the closest benchmark gets to production. They require a SerpAPI key (BUGS.md #6, second entry). They test actual API interaction patterns. And they fail for different reasons than the non-live categories: not because the format is wrong, but because the external dependency is missing.

---

## Our BFCL Setup: The Production Pipeline

Running BFCL V4 in our pipeline is the most fragile benchmark we have. Here's why, and how we handle it:

The Makefile target `run-bfclv4` orchestrates 7 sub-benchmarks. Each sub-benchmark runs generation first (model produces function calls), then evaluation (grader checks correctness). The generation step calls our vLLM server. The evaluation step runs locally with our custom evaluator.

Three things went wrong before we got it stable:

1. **Progress bar flooding** (BUGS.md #10, #11): The BFCL tqdm bars update every 0.2 seconds. Across ~700 entries, that's 1400 progress updates. Each update produces a carriage-return line. In a log file, every line gets duplicated. We changed `mininterval` from 0.2s to 30s across three files: `_llm_response_generation.py`, `eval_runner.py`, and the custom evaluator.

2. **Verbose log clutter** (BUGS.md #6, #11 in v2 logs): `base_handler.py` prints per-test status messages (`ID: base_X, Turn: Y, Step: Z`) to stdout. Multi-turn tests multiply this: 250 entries × 3-5 turns = 750+ lines. We commented out 6 `print()` statements across lines 239, 297, 308, 533, 591, 602. Verbose output still goes to `_multi_turn_verbose.log` for debugging.

3. **BFCL blocking the entire suite** (BUGS.md #13): BFCL runs for 60-90 minutes. When it ran first, a stuck multi-turn test blocked the entire benchmark suite. We moved BFCL from position 1 to position 8 in our execution order. Now GPQA, RULER, and HELMET complete quickly. If BFCL hangs, only BFCL is affected.

These are not algorithm failures. They are *operational* failures. The benchmark works in isolation. The benchmark fails in orchestration. This is the difference between running a benchmark on your laptop and running it in a 9-benchmark pipeline that executes weekly.

---

## The SerpAPI Gate

The agentic categories require a `SERPAPI_API_KEY` in the `.env` file. Without it, `web_search_base` produces empty results. The benchmark doesn't fail — it silently gets zero scores. We document this in BUGS.md, but it's worth noting here: the best benchmark in the world is useless if you don't have the key to run it.

This is a production metaphor. Your agent needs API keys. Your agent needs rate limit budgets. Your agent needs infrastructure. BFCL generates the right function call. But the function call is meaningless without the credential to execute it. The benchmark measures the model's ability to *ask*. Not its ability to *do*.

---

📡 **Industry Pulse — The 2025 Shift: From LLMs to Agents**

The vocabulary changed in 2025. It's not about "LLMs" anymore. It's about "agents." The shift isn't semantic. It reflects a real architectural evolution.

In early 2024, the dominant framework was LangChain — a library of utility classes for chaining prompts together. AutoGPT was the flash-in-the-pan that demonstrated autonomous goal-seeking: give a model a goal, let it call tools until it's done. CrewAI, LangGraph, and DSPy represent the maturing phase: structured agent workflows with explicit role definitions, handoff protocols, and evaluation hooks.

The common thread is that the model is no longer the endpoint. It's the *controller*. The model decides which tool to call. The tool produces data. The model processes the data. The model decides the next action. The loop continues until the task is complete or the model says it's done.

BFCL V4 measures the first step of this loop: does the model choose the right tool with the right arguments? It doesn't measure the full loop — the retry logic, the error recovery, the termination condition. Those are production problems that benchmarks haven't caught up to yet.

---

📊 **Real-World Numbers — The BFCL V4 Scorecard**

Our BFCL V4 runs produce per-category scores that tell a specific story. From our production data:

| Category | Typical Score (35B) | Failure Mode |
|----------|-------------------|--------------|
| `simple_python` | 75-85% | Argument formatting |
| `parallel` | 60-70% | Missing one of multiple calls |
| `multiple` | 55-65% | Call ordering errors |
| `live_*` (all) | N/A | No external API access |
| `multi_turn_base` | 50-60% | State tracking |
| `multi_turn_miss_func` | 40-50% | Forgot the right function |
| `multi_turn_miss_param` | 35-45% | Wrong parameter from prior turn |
| `long_context` | 30-40% | Can't find function in long schema |
| `web_search_base` | 45-55% | With SerpAPI key |
| `memory_kv` | 40-50% | Key-value retrieval |
| `memory_vector` | 35-45% | Semantic search matching |

The drop from `simple_python` (75-85%) to `long_context` (30-40%) is the clearest signal. When the function schema is short and simple, the model performs well. When the schema is long, the model can't find the right function among dozens of candidates. This is a retrieval problem, not a generation problem. The next generation of function calling benchmarks needs to measure this gap explicitly.

---

🔮 **Future Speculation — Will Function Calling Replace GUIs?**

Here's the vision that keeps agentic-system researchers up at night: the GUI becomes irrelevant.

The argument goes like this. Every GUI interaction is a sequence of structured actions: click here, type that, scroll down, submit. These actions have semantics. "Click the Search button" means "initiate a search with the current query." If a model can emit `{"action": "click", "target": "search_button"}`, it can automate any GUI workflow.

But the more direct path is: skip the GUI entirely. If the backend exposes APIs, the model calls the API. If the backend doesn't expose APIs, wrap it in an API. The API is the abstraction layer. Function calls are the interface. The model is the user.

Microsoft's Copilot+ PCs are testing this. Apple's Intelligence layer tests this. The "agents as OS" vision imagines a system where you don't install apps — you install *functions*. Your agent knows what functions are available. Your agent knows how to compose them. You give the agent a goal. The agent decomposes it into function calls. The system executes.

This is not sci-fi. It is the logical endpoint of the trajectory started by OpenAI's function calling API (March 2023), Anthropic's tool use (May 2024), and Google's function calling in Gemini. The models are getting better at it. The frameworks are getting better at orchestrating it. The only remaining question is whether the benchmarks can keep up.

BFCL V4 is the current standard. It has ~700 entries. It covers 13 categories. It takes 60-90 minutes to run. It misses live categories. It can't test multi-agent scenarios. It can't test error recovery.

The next benchmark will need to. And it will probably look less like a dataset and more like a sandbox.

---

## Cross-Links

- [Chapter 19: Chat Templates and API Compatibility](book_III_ch19_chat-templates-api.md) — How chat templates format function calling payloads
- [Chapter 22: Knowledge Benchmarks](book_III_ch22_knowledge-benchmarks.md) — BFCL V4 overview and positioning among benchmarks
- [Chapter 40: Inference Engine Architecture](book_V_ch40_inference_engines.md) — The inference infrastructure that serves these models
- [Chapter 42: Multimodal Systems](book_V_ch42_multimodal.md) — When agents need to see, not just read

---

## References

- BFCL V4 — gorilla/berkeley-function-call-leaderboard (Gorilla Project, Berkeley)
- `bfcl_eval_custom_evaluator.py` — Our regex-based evaluator, custom for oss model compatibility
- `base_handler.py` — BFCL's model handler, patched for verbose logging (BUGS.md #6, #11)
- BUGS.md #6 — BFCL V4 Live Categories Not Working (known limitation)
- BUGS.md #7 — BFCL V4 Case Sensitivity (open issue)
- BUGS.md #10 — BFCL Progress Bar Too Frequent (fixed)
- BUGS.md #11 — BFCL Verbose Logs Cluttering Master Log (fixed)
- BUGS.md #13 — BFCL Stuck Blocks Entire Benchmark Suite (mitigated)
- AutoGPT — Significant Gravitas, 2023
- LangChain — Harrison Chase et al., 2022-present
- CrewAI —joaomdmoura, 2024
- OpenAI Function Calling API — March 2023
- Anthropic Tool Use — May 2024
