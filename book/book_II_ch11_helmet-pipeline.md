# Chapter 11: The HELMET Evaluation Pipeline

---

## Three Phases, One Invariant, Zero Assertions

The HELMET evaluation pipeline is a three-phase pipeline that transforms raw data into benchmark scores. Each phase trusts the previous phase. No phase validates its assumptions. When Phase 1 produces wrong output, Phase 2 and Phase 3 process it honestly and produce wrong scores.

This chapter maps the full pipeline. Not the individual functions — those are in the code — but the data flow: how samples move from the JSONL file through preparation to the final JSON output.

---

## Phase 1 — Preparation

**Input:** JSONL data file (e.g., `test_k1800_dep6.jsonl`)
**Output:** `all_inputs[]` and `all_input_texts[]`

The preparation phase starts with `load_data()`, which reads the JSONL file and returns a `data` dictionary:

```python
data = load_data(args, dataset, test_file, demo_file)
# data = {
#     "data": [sample_0, sample_1, ... sample_7],
#     "prompt_template": "{context}\n\nExtract the value...",
#     "system_template": "Corresponding value:",
#     "post_process": <function post_process at 0x...>,
# }
```

The `data["data"]` list has 8 samples. Each sample has a `context` (a wall of JSON key-value pairs), a `question` (a specific key to find), and an `answer` (the expected value).

The preparation loop (fixed code):

```python
pbar = smart_tqdm(range(len(data["data"])), desc="Preparing inputs", interval=120)
for i in pbar:
    test_item = data["data"][i]
    inputs = model.prepare_inputs(test_item, data)
    all_inputs.append(inputs)
    all_input_texts.append(input_text)
```

`model.prepare_inputs()` formats the sample into a prompt. For `TgiVllmModel`, this returns a string:

```
# For sample 0 (icy-codepage):
{"key_1": "value_1", ..., "icy-codepage": "3034706", ...}

Extract the value corresponding to the specified key in the JSON object below.
Key: icy-codepage
Corresponding value:
```

The preparation loop produces `all_inputs[0]` through `all_inputs[7]`.

**Invariant at Phase 1 output:** `all_inputs[i]` corresponds to `data["data"][i]`.

This invariant is never checked. The code assumes it's true because the loop iterates `range(len(data["data"]))` sequentially. With the bug (double-count from `pbar.update()`), the invariant was violated: `all_inputs` had only 4 elements, corresponding to indices 0, 2, 4, 6. The invariant — that `all_inputs[i]` corresponds to `data["data"][i]` — was broken for `i ≥ 1`.

---

## Phase 2 — Generation

**Input:** `all_inputs[]`
**Output:** `all_outputs[]`

The generation phase calls the model:

```python
if isinstance(model, OpenAIModel) and not isinstance(model, TgiVllmModel):
    all_outputs = model.generate_batch(all_inputs, batch_file=output_path+".batch")
else:
    all_outputs = model.generate_batch(all_inputs)
```

For our setup (`TgiVllmModel`), `generate_batch()` iterates `all_inputs` and calls `self.generate()` for each one:

```python
# TgiVllmModel.generate_batch:
for inp, p in zip(inputs, prompt):
    outputs.append(self.generate(inputs=inp, prompt=p, **kwargs))
    pbar.update()
```

Each `generate()` call makes an HTTP request to the vLLM server:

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

The vLLM server processes the prompt, runs the model, and returns the generated text. The `generate()` method wraps it in a dictionary:

```python
{
    "output": "3034706",
    "input_len": 1800,
    "output_len": 2,
    "input_text": "...icy-codepage...",
    "system_fingerprint": None,
}
```

**With the bug:** `all_inputs` had 4 elements. `generate_batch()` made 4 API calls. `all_outputs` had 4 elements.

**Without the bug:** `all_inputs` has 8 elements. `generate_batch()` makes 8 API calls. `all_outputs` has 8 elements.

**Invariant at Phase 2 output:** `all_outputs[i]` corresponds to `all_inputs[i]`.

This invariant is maintained by the generation loop. Each prompt goes to the API, each response comes back in order. The model doesn't reorder outputs. The API doesn't reorder responses. `all_outputs[3]` is the response to `all_inputs[3]`. Always.

---

## Phase 3 — Post-Processing

**Input:** `all_outputs[]`, `data["data"]`
**Output:** JSON output file with metrics

The post-processing loop pairs each output with its ground truth:

```python
for idx, output in enumerate(all_outputs):
    test_item = data["data"][idx]
    input_text = all_input_texts[idx]

    if output is None:
        continue

    # Apply system prompt for non-chat mode
    if not args.use_chat_template:
        prepend_text = data["system_template"].format(**test_item)
        output["output"] = prepend_text + output["output"]

    # Extract thoughts for thinking mode
    # ...

    mets, others = data['post_process'](output, test_item)
    for k, v in mets.items():
        metrics[k].append(v)

    result = {**test_item, **output}
    results.append(result)
```

The post_process function (recall task):

```python
def post_process(output, example):
    prediction = output["output"]
    answer = example["answer"]
    mets = calculate_metrics(prediction, answer)
    parsed_pred = parse_output(prediction, "corresponding value:")
    new_mets = calculate_metrics(parsed_pred, answer)
    mets = {k: max(v, new_mets[k]) for k, v in mets.items()}
    return mets, {"parsed_output": parsed_pred}
```

`calculate_metrics()` compares `prediction` against `answer` using exact match and substring match. If they match, `recall = 1.0`. If not, `recall = 0.0`.

**Invariant at Phase 3 input:** `all_outputs[idx]` contains the model's response to `data["data"][idx]`.

**With the bug:**
- `all_outputs[0]` → response to `data["data"][0]` ✓ (icy-codepage answers icy-codepage)
- `all_outputs[1]` → response to `data["data"][2]` ✗ (noiseless-shopper's answer paired with encouraging-eaglet's ground truth)

**Without the bug:**
- `all_outputs[0]` → response to `data["data"][0]` ✓
- `all_outputs[1]` → response to `data["data"][1]` ✓
- ... all aligned

---

## The Critical Identity Mapping

The critical mapping is:

```
data["data"][i]  →  preparation  →  all_inputs[i]  →  generation  →  all_outputs[i]  →  post_process  →  data["data"][i]
```

Notice that `data["data"][i]` appears at both ends. The pipeline starts with `data["data"][i]`, builds a prompt, sends it to the model, gets a response, and compares the response against `data["data"][i]`. The identity of `i` must be preserved throughout.

The identity mapping is the pipeline's central invariant. It's not written in the code. It's not asserted. It's not tested. It's implied by the structure: the loop iterates by index, and everyone uses the same index. When the preparation loop skips every other index, the invariant breaks silently.

---

## Pipeline with the Bug (ASCII Diagram)

```
data["data"]:    [0, 1, 2, 3, 4, 5, 6, 7]     ← 8 samples
                ↓
Preparation     [0, _, 2, _, 4, _, 6, _]       ← only even indices prepared
                ↓ (double-count: _count advances by 2)
all_inputs:    [0, 2, 4, 6]                      ← 4 inputs

all_outputs:   [0, 2, 4, 6]                      ← 4 responses
                ↓
Post-process:  enumerate(all_outputs)
  idx=0: output[0] vs data[0]  → MATCH (0 vs 0) ✓
  idx=1: output[1] vs data[1]  → MISMATCH (2 vs 1) ✗
  idx2: output[2] vs data[2]  → MISMATCH (4 vs 2) ✗
  idx=3: output[3] vs data[3]  → MISMATCH (6 vs 3) ✗

Final: 1/4 = 0.25
```

## Pipeline without the Bug (ASCII Diagram)

```
data["data"]:    [0, 1, 2, 3, 4, 5, 6, 7]     ← 8 samples
                ↓
Preparation     [0, 1, 2, 3, 4, 5, 6, 7]      ← all indices prepared
                ↓ (single-count: _count advances by 1)
all_inputs:    [0, 1, 2, 3, 4, 5, 6, 7]        ← 8 inputs

all_outputs:   [0, 1, 2, 3, 4, 5, 6, 7]        ← 8 responses
                ↓
Post-process:  enumerate(all_outputs)
  idx=0: output[0] vs data[0]  → MATCH (0 vs 0) ✓
  idx=1: output[1] vs data[1]  → MATCH (1 vs 1) ✓
  ...
  idx=7: output[7] vs data[7]  → MATCH (7 vs 7) ✓

Final: 8/8 = 1.0
```

The difference is one line of code (`pbar.update()`), but the effect cascades through all three phases.

---

## Trust Between Phases

Each phase trusts the previous phase implicitly:

- **Phase 2 trusts Phase 1:** `generate_batch()` iterates `all_inputs`. It doesn't check that `all_inputs` has all the data. It generates responses for whatever inputs it receives.

- **Phase 3 trusts Phase 2:** `enumerate(all_outputs)` pairs each output with `data["data"][idx]`. It assumes `all_outputs` has `len(data["data"])` elements. It doesn't check.

- **Nobody trusts Phase 3 to check itself:** After post-processing, `averaged_metrics` is computed from `metrics`. If `metrics[k]` has 4 elements instead of 8, the average is correct for those 4 elements but wrong for the full dataset.

This trust chain is standard in software. Each component assumes its inputs are correct. It's efficient — checking every input adds overhead. But it's a vulnerability: a bug in Phase 1 is invisible to Phase 2 and Phase 3. The error propagates silently to the final score.

Adding assertions between phases breaks this blind trust:

```python
# Between Phase 1 and Phase 2:
assert len(all_inputs) == len(data["data"]), "Preparation dropped samples"

# Between Phase 2 and Phase 3:
assert len(all_outputs) == len(all_inputs), "Generation dropped responses"

# Inside Phase 3:
assert len(results) >= len(data["data"]) * 0.9, "Post-processing lost samples"
```

These assertions cost microseconds. They catch bugs that cost hours to debug. They're the single most valuable addition to the pipeline.

---

**📊 Real-World Numbers — Debugging Session Timeline**

The debugging session that uncovered this bug followed this timeline (from BUGS.md):

| Phase | Activity | Time |
|---|---|---|
| Discovery | Noticed `ruler_recall: 0.25` in logs | ~5 min |
| Hypothesis 1 | Tested model directly via API → correct | ~15 min |
| Hypothesis 2 | Verified data file (8 samples, all valid) | ~10 min |
| Instrumentation | Added 4 diagnostic print stages to code | ~20 min |
| Rerun | Ran with diagnostic prints, captured output | ~5 min |
| Analysis | Read logs, traced counter through iterations | ~30 min |
| Root cause | Identified `pbar.update()` double-count | ~5 min |
| Fix | Removed `pbar.update()`, removed DataLoader | ~20 min |
| Verification | Ran recall task, confirmed `ruler_recall: 1.0` | ~5 min |
| **Total** | | **~4 hours** |

Without the diagnostic prints, the root cause would have taken longer to find. The diagnostic prints were placed at the right stages — DATA-IDENTITY, PREP, ALL-INPUTS-TAIL, POST — to narrow the search quickly. A length assertion between Phase 1 and Phase 2 would have reduced the timeline to 30 minutes: assert fires immediately, developer looks at the preparation loop, sees `pbar.update()`, removes it.

---

**🕳️ Technical Rabbit Hole — MLflow and Pipeline Metadata**

Our project uses MLflow to track benchmark results. MLflow captures metrics (scores), parameters (hyperparameters), and artifacts (output files). It doesn't capture pipeline state — it doesn't know that `all_inputs` had 4 elements when `data["data"]` had 8. MLflow records the final score and the configuration, but not the intermediate data that produced the score.

This is a gap in MLflow's model: it assumes the pipeline is correct and records the results. It doesn't validate the pipeline's internal invariants. If you run HELMET with the double-count bug and log to MLflow, MLflow records `ruler_recall: 0.25` and `model: Ornith-1.0-35B`. It looks like a legitimate result for a weak model. It's actually a legitimate result for a strong model with a broken pipeline.

MLflow's role is experiment tracking, not data quality. It's not designed to catch pipeline bugs. But in a full-quality ML infrastructure, the pipeline validation step would run before results are logged. A CI pipeline that verifies data identity (sample `i` in = sample `i` out) would reject the buggy results before they reach MLflow.

Our project doesn't have a CI pipeline for HELMET. The benchmarks are run manually via `make run-helmet-recall`. Without CI, the defense-in-depth checks from Chapter 5 (assertions, unit tests, property-based tests) exist only in the code, not in the workflow. The workflow gap is just as dangerous as the code gap.

---

## What Comes Next

Chapter 12 examines multiprocessing and the fork problem — how Unix's `fork()` system call creates worker processes with shared-but-mutable memory, and how this creates data corruption scenarios that are harder to debug than the progress bar bug. Then Book III begins, expanding from the data pipeline to the broader world of LLM inference at scale.

---

## References

- `HELMET/eval.py` — full pipeline: `run_test()` function (lines 30-215)
- `HELMET/eval.py` lines 57-84 — Phase 1: Preparation
- `HELMET/eval.py` lines 103-112 — Phase 2: Generation
- `HELMET/eval.py` lines 116-165 — Phase 3: Post-processing
- `HELMET/data.py` — `load_data()`, `post_process()`, `calculate_metrics()`
- `BENCHMARK_OUTPUT_FORMATS.md` — JSON output schema
- `SESSION_CONTEXT.md` — debugging session evidence
- BUGS.md entry #36 — full diagnostic output
- Chapter 1 — Phase 1 preparation trace
- Chapter 2 — Phase 3 post-processing misalignment
- Chapter 5 — defense-in-depth checks between phases
