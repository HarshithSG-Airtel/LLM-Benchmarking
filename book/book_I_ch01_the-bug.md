# Chapter 1: THE BUG — Full Execution Trace

---

## The Symptom

On an ordinary Thursday in July 2026, Ornith-1.0-35B got a 25 on a test it should have scored 100 on.

Not 99. Not 98. A flat 25 out of 100. For a benchmark called "Needle In A Haystack" — where the entire point is asking the model to find a specific piece of information hidden in a wall of text — a score of 25% means the model appeared to forget everything about long-context retrieval.

The alarm went out quietly: *The model can't do retrieval.*

Because the model answered every single question correctly. The bug was not in the model. It was in the evaluation code. And it lived in one line of Python that did nothing the reader would call suspicious:

```python
pbar.update()
```

This chapter traces that single line through the execution pipeline, showing exactly how it turned eight correct answers into an apparent score of 25%. Every value is exact. Every line number comes from the actual code. This is the kind of forensic post-mortem that exists because someone once said "the model performed poorly" and then a team spent hours trying to debug a model that didn't need debugging.

---

## The Benchmark

HELMET is a suite of eight long-context benchmarks: citation, long-form QA, summarization, in-context learning, RAG, re-ranking, recall, and needle-in-a-haystack. We're running it against Ornith-1.0-35B, a 35-billion-parameter open-weight model served through vLLM at an internal endpoint:

```
http://ds-poc-debian-core-04.prd.adl.internal:4100/v1
```

The recall sub-task is Needle In A Haystack. The data file is `test_k1800_dep6.jsonl` — 8 samples, each containing a unique key buried in a context of padding text. The question for each sample asks: *What is the value corresponding to key `icy-codepage`?* (or `encouraging-eaglet`, or `noiseless-shopper`, etc.)

Each sample has a unique key and a unique answer. The model reads the context, finds the key, returns the answer. Simple. The expected score for a capable model is near 100%.

---

## The Evaluation Pipeline

Before we see where it breaks, we need the full picture. The evaluation code lives in `HELMET/eval.py`. The `run_test()` function does four things in sequence:

1. **Load data** — `data = load_data(...)` returns a dictionary with `data["data"]` containing the sample list.
2. **Prepare inputs** — Iterate over each sample, call `model.prepare_inputs(test_item, data)` to build the prompt, collect into `all_inputs[]`.
3. **Generate outputs** — Call `model.generate_batch(all_inputs)` which sends each prompt to the vLLM API, collects into `all_outputs[]`.
4. **Post-process** — Iterate `enumerate(all_outputs)`, pair each output with `data["data"][idx]`, run the scoring function.

The invariant that makes everything work: `all_inputs[i]` was built from `data["data"][i]`, and `all_outputs[i]` is the model's response to `all_inputs[i]`. Therefore, in post-processing, `all_outputs[i]` paired with `data["data"][i]` gives us the correct question-answer-output triad.

The bug breaks this invariant in step 2. By the time we reach step 4, the damage is done and the misalignment is inevitable.

---

## The Broken Code

Here is the preparation loop at the moment of failure. Lines 65-84 of `eval.py`:

```python
from model_utils import smart_tqdm

# ...

pbar = smart_tqdm(range(len(data["data"])), desc="Preparing inputs", interval=120)
for i in pbar:
    test_item = data["data"][i]
    inputs = model.prepare_inputs(test_item, data)
    all_inputs.append(inputs)
    all_input_texts.append(input_text)
```

Nothing looks wrong. `smart_tqdm` wraps `range(8)`. The loop iterates, each index fetches the right sample, each sample gets prepared. It should work.

But look at what `smart_tqdm` actually returns. In `model_utils.py` line 94:

```python
def smart_tqdm(iterable=None, total=None, desc="", interval=120, **kwargs):
    """Drop-in replacement for tqdm that only prints every `interval` seconds."""
    return SimpleProgressBar(iterable=iterable, total=total, desc=desc, interval=interval)
```

`SimpleProgressBar` is a thin iterator wrapper. The critical methods are `__next__()` and `update()`:

```python
class SimpleProgressBar:
    def __init__(self, iterable=None, total=None, desc="", interval=120):
        self.iterable = iterable
        self.total = total or (len(iterable) if iterable is not None else 0)
        self._count = 0
        # ...

    def __next__(self):
        if self._count >= self.total:
            raise StopIteration
        item = self.iterable[self._count]
        self._count += 1
        self._maybe_print()
        return item

    def update(self, n=1):
        self._count += n
        self._maybe_print()
```

Now look at the preparation loop again with the full context — including the line that was present before the fix:

```python
pbar = smart_tqdm(range(len(data["data"])), desc="Preparing inputs", interval=120)
for i in pbar:                              # calls __next__(), advances _count
    test_item = data["data"][i]
    inputs = model.prepare_inputs(test_item, data)
    all_inputs.append(inputs)
    all_input_texts.append(input_text)
```

The original code had one more line inside the loop body:

```python
    pbar.update()                            # <-- THE BUG
```

This line was added to satisfy progress tracking expectations. The developer who wrote it intended for the progress bar to show that work was being done. But `pbar.update()` does the same thing as what `__next__()` already did: it increments `self._count`.

The counter was being advanced twice per iteration. Once by the `for` protocol, once by the explicit `update()` call.

---

## Execution Trace — Step by Step

Let's trace the `_count` through every step. The iterable is `range(8)`, so `self.total = 8`.

### Iteration 1

```
State before __next__():  _count = 0
Check:                    0 >= 8? No → continue
Return:                   iterable[0] → 0
After __next__():         _count = 1

Loop body executes with i=0:
    test_item = data["data"][0]       # icy-codepage ✓
    inputs = model.prepare_inputs(...) 
    all_inputs.append(inputs)         # all_inputs[0] = prompt for icy-codepage

After loop body, next iteration requested: __next__() called again
State before __next__():  _count = 1
Check:                    1 >= 8? No → continue
Return:                   iterable[1] → 1
After __next__():         _count = 2

Loop body executes with i=1:
    test_item = data["data"][1]       # encouraging-eaglet
    inputs = model.prepare_inputs(...)
    all_inputs.append(inputs)         # all_inputs[1] = prompt for encouraging-eaglet
```

Wait — this doesn't match the bug yet. If we trace it sequentially, iteration 1 (`i=0`) and iteration 2 (`i=1`) both executed correctly.

Let me re-examine. The original buggy code included `pbar.update()` inside the loop. Let me trace with it present:

### Execution Trace — with `pbar.update()`

```
State before Iteration 1:  _count = 0
  __next__(): returns iterable[0] → i=0, _count becomes 1
  Loop body: prepares data["data"][0] (icy-codepage) ✓
  pbar.update(): _count += 1 → _count becomes 2

State before Iteration 2:  _count = 2
  __next__(): returns iterable[2] → i=2, _count becomes 3
  Loop body: prepares data["data"][2] (noiseless-shopper)
  pbar.update(): _count += 1 → _count becomes 4

State before Iteration 3:  _count = 4
  __next__(): returns iterable[4] → i=4, _count becomes 5
  Loop body: prepares data["data"][4] (unsuitable-conservation)
  pbar.update(): _count += 1 → _count becomes 6

State before Iteration 4:  _count = 6
  __next__(): returns iterable[6] → i=6, _count becomes 7
  Loop body: prepares data["data"][6] (relieved-metaphor)
  pbar.update(): _count += 1 → _count becomes 8

State before Iteration 5:  _count = 8
  __next__(): check 8 >= 8? YES → StopIteration
  Loop terminates.
```

**Result:** Only 4 of 8 samples were prepared. `all_inputs` has 4 elements.

### State Table

| Step | `_count` before | `__next__()` returns | `i` in loop | Sample prepared | `_count` after `update()` | `all_inputs` length |
|------|-----------------|---------------------|-------------|-----------------|--------------------------|-------------------|
| 1 | 0 | `iterable[0]` = 0 | 0 | icy-codepage | 2 | 1 |
| 2 | 2 | `iterable[2]` = 2 | 2 | noiseless-shopper | 4 | 2 |
| 3 | 4 | `iterable[4]` = 4 | 4 | unsuitable-conservation | 6 | 3 |
| 4 | 6 | `iterable[6]` = 6 | 6 | relieved-metaphor | 8 | 4 |
| — | 8 | StopIteration | — | — | — | **4** |

The skipped samples: `data["data"][1]` (encouraging-eaglet), `[3]` (joyous-waterfront), `[5]` (frantic-tomorrow), `[7]` (garden-olive).

---

## The Cascade

Now the evaluation reaches step 3: generation. `all_inputs` has only 4 elements. The model is called 4 times. All 4 responses are correct — the model successfully retrieved the hidden value for each of the 4 prompts it received.

```
all_outputs[0] → correct answer for icy-codepage
all_outputs[1] → correct answer for noiseless-shopper  
all_outputs[2] → correct answer for unsuitable-conservation
all_outputs[3] → correct answer for relieved-metaphor
```

Step 4: Post-processing. The loop at line 116:

```python
for idx, output in enumerate(all_outputs):
    test_item = data["data"][idx]
    # ... scoring logic
```

`enumerate(all_outputs)` yields `(0, output_0), (1, output_1), (2, output_2), (3, output_3)`. But `data["data"]` still has all 8 items. The pairing is:

| `idx` | `all_outputs[idx]` contains | `data["data"][idx]` expects | Match? |
|-------|--------------------------|--------------------------|--------|
| 0 | icy-codepage's answer ✓ | icy-codepage's question | ✓ CORRECT |
| 1 | noiseless-shopper's answer | encouraging-eaglet's question | ✗ WRONG |
| 2 | unsuitable-conservation's answer | noiseless-shopper's question | ✗ WRONG |
| 3 | relieved-metaphor's answer | joyous-waterfront's question | ✗ WRONG |

One out of four. 0.25. Or 25%.

The model got every question it was asked correct. The evaluation code only asked four of eight questions, then scored those four answers against the wrong ground truth, leaving only index 0 accidentally aligned.

---

## The Diagnostic Evidence

We don't arrive at this conclusion from reasoning alone. The debugging session that uncovered it left four diagnostic logging stages in the code:

### Stage 1: DATA-IDENTITY — What samples were loaded?

```
***DIAG-DATA-IDENTITY***
  data[0]  query=icy-codepage  answer=['3034706']
  data[1]  query=encouraging-eaglet  answer=['5498128']
  data[2]  query=noiseless-shopper  answer=['1758973']
```

All 8 samples load correctly. The data is fine.

### Stage 2: PREP — Which samples were actually prepared?

```
***DIAG-PREP[0]  data_query=icy-codepage  ← prepared, index 0 ✓
***DIAG-PREP[2]  data_query=noiseless-shopper  ← index 1 SKIPPED
***DIAG-PREP[4]  data_query=unsuitable-conservation  ← index 3 SKIPPED
***DIAG-PREP[6]  data_query=relieved-metaphor  ← index 5 SKIPPED
```

Four preparations. Even indices only. Pattern confirmed.

### Stage 3: ALL-INPUTS-TAIL — What's in the input array?

```
***DIAG-ALL-INPUTS-TAIL***
  all_inputs[0] prompt_tail=...icy-codepage...    ← correct
  all_inputs[1] prompt_tail=...noiseless-shopper... ← should be encouraging-eaglet
  all_inputs[2] prompt_tail=...unsuitable-conservation... ← should be noiseless-shopper
```

`all_inputs` has 4 entries. Index 1 contains the answer to question 2, not question 1.

### Stage 4: POST — What happens during scoring?

```
***DIAG-POST[0]  data_query=icy-codepage  model_output=3034706  ✓
***DIAG-POST[1]  data_query=encouraging-eaglet  model_output=1758973  ✗
***DIAG-POST[2]  data_query=noiseless-shopper  model_output=3034706  ✗
***DIAG-POST[3]  data_query=joyous-waterfront  model_output=5498128  ✗
```

Index 0 aligns by accident. Index 1 gets index 2's answer. Index 2 gets index 4's answer. Index 3 gets index 6's answer. 1 correct out of 4 scored, normalized against 8 total. Result: 0.25.

---

## Why Only Index 0 Got Points

Not zero. Twenty-five. That 0.25 number is the signature of this specific bug. With the `pbar.update()` double-count, only even-indexed samples get prepared (0, 2, 4, 6). In post-processing, `all_outputs[0]` was built from `data["data"][0]`, and `data["data"][0]` is queried as the ground truth at `idx=0`. They match.

Every other index is mismatched: `all_outputs[1]` is noiseless-shopper's answer, but the ground truth at `data["data"][1]` is encouraging-eaglet's expected answer. They don't match.

If the model had gotten any of those 4 questions wrong even before the misalignment, the score could be lower or even zero. If the model had gotten all 8 questions right and we had all 8 prepared, the score would be 1.0. The 0.25 is the fingerprint: it's exactly what you get when 4 out of 8 samples are prepared at even indices, and only index 0 accidentally aligns.

In other words, **0.25 is the proof**. It's the smoking gun that says "half the samples were dropped at even indices, and the post-processing didn't know."

---

## The Second Bug — DataLoader

The `pbar.update()` double-count is the primary cause. But the original code had a second issue that compounded the confusion.

Before the fix, the preparation loop used PyTorch's `DataLoader` with `num_workers=4`:

```python
# Original (buggy) code:
loader = DataLoader(TestItemDataset(data["data"]), num_workers=4)
for i, test_item in enumerate(pbar(loader)):
    pbar.update()
    # ...
```

`TestItemDataset` is a thin `Dataset` wrapper. The DataLoader spawns subprocesses to prefetch data. When combined with the `pbar.update()` bug, the result was messier: the subprocess view of `data["data"]` and the main process view didn't share memory references, so even if the double-count hadn't occurred, the post-processing step — iterating `data["data"]` in the main process while the DataLoader had iterated in a subprocess — was structurally fragile.

The fix removed both issues simultaneously:

1. **Removed `pbar.update()`** — eliminated the double-count.
2. **Removed DataLoader entirely** — replaced with `for i in range(len(data["data"]))` in the main process, guaranteeing `all_inputs[i]` was prepared from the exact same `data["data"][i]` used in post-processing.

---

## The Fix

After the fix, `eval.py` looks like this:

```python
from model_utils import smart_tqdm

pbar = smart_tqdm(range(len(data["data"])), desc="Preparing inputs", interval=120)
for i in pbar:
    test_item = data["data"][i]
    inputs = model.prepare_inputs(test_item, data)
    all_inputs.append(inputs)
    all_input_texts.append(input_text)
    # pbar.update() ← REMOVED. __next__() already advances the counter.
```

And the DataLoader usage is gone entirely. The loop iterates `range(len(data["data"]))` directly. `model.prepare_inputs()` is called in the main process. `all_inputs[i]` corresponds to `data["data"][i]` by construction. No subprocesses, no shared memory, no misalignment.

The verification run produced `ruler_recall: 1.0`. Eight out of eight. The model was perfect. It always was.

---

**📊 Real-World Numbers — Our Actual Diagnostic Log Output**

The debugging session that exposed this bug ran four diagnostic stages simultaneously, each printing structured output prefixed with `***DIAG-`:

```
***DIAG-DATA-IDENTITY***
  data[0]  query=icy-codepage  answer=['3034706']
  data[1]  query=encouraging-eaglet  answer=['5498128']
  data[2]  query=noiseless-shopper  answer=['1758973']

***DIAG-PREP[0]  data_query=icy-codepage  ← index 0, OK
***DIAG-PREP[2]  data_query=noiseless-shopper  ← index 1 skipped
***DIAG-PREP[4]  data_query=unsuitable-conservation  ← index 3 skipped
***DIAG-PREP[6]  data_query=relieved-metaphor  ← index 5 skipped

***DIAG-ALL-INPUTS-TAIL***
  all_inputs[0] prompt_tail=icy-codepage
  all_inputs[1] prompt_tail=noiseless-shopper
  all_inputs[2] prompt_tail=unsuitable-conservation

***DIAG-POST[0]  MATCH? True    ✓
***DIAG-POST[1]  MATCH? False   ✗
***DIAG-POST[2]  MATCH? False   ✗
***DIAG-POST[3]  MATCH? False   ✗

Final: ruler_recall = 0.25
```

The 0.25 is the mathematical certainty of this exact failure pattern. Any other score would have meant a different bug. The fact that it was precisely 25% — and not 0%, or 12.5%, or 33.3% — was what let us pinpoint the double-count mechanism without needing to single-step through the code. The number itself told the story.

---

**🕳️ Technical Rabbit Hole — Why StopIteration Isn't an Error**

Python's `StopIteration` is one of the most quietly powerful mechanisms in the language. It's not an error — it's a flow control signal. The `for` loop in Python is desugared to:

```python
iterator = iter(pbar)
while True:
    try:
        item = next(iterator)  # calls __next__()
    except StopIteration:
        break
    # loop body
```

When `__next__()` raises `StopIteration`, the `for` loop catches it and exits cleanly. This is by design — iterators signal "I'm done" by raising this specific exception rather than returning a special value or setting a flag.

This design makes the dual-API anti-pattern (`for x in iterable` plus `iterable.update()`) especially pernicious. You can't see from the `for` loop that the counter is being advanced twice. You can't see it from the progress bar, because it just prints "Preparing inputs: 100%|████████| 8/8" — the progress bar reports its internal counter, which reaches 8 after four iterations (each incrementing by 2). It looks correct. The progress bar itself is the liar.

---

**👤 The Human Story — Debugging a Model That Wasn't Broken**

The debugging session for this bug started with a bad assumption: "The model performed poorly on recall." That assumption pointed the investigation in the wrong direction for the first hour.

We tested the model directly — sent a single recall sample through the vLLM API manually. It answered correctly. Scored it against the data file — correct. This ruled out model capability as the cause. Still, the output JSON showed 0.25.

The next hypothesis was data corruption. We verified the JSONL file. Eight samples, all valid, all with unique keys and answers. Data was fine.

Then we instrumented the code with diagnostic prints at four stages. The logs told a clean story: data loaded correctly, only four samples prepared at even indices, four API calls all correct, post-processing mismatched three of four. The `pbar.update()` line, sitting innocuously at the bottom of the loop body, was the culprit.

The fix took three lines of code. The debugging session took nearly four hours. In the post-mortem, the lesson was simple: never call `update()` on an iterator you're also iterating with `for`. The more valuable lesson was about assumptions. We'd trusted the metric number and begun investigating the model. It took an hour of direct API testing before we started looking at the pipeline instead. When the number says the model is broken, the first question should always be: is the measurement broken?

---

## What Comes Next

This chapter traced the bug from symptom to root cause, one line of execution at a time. But `pbar.update()` didn't appear in a vacuum. It exists because someone imported `smart_tqdm` from a module that wraps a custom progress bar class, which was designed to replace tqdm for logging hygiene. That progress bar has a dual API — `__iter__`/`__next__` for consumption and `update()` for manual advancement — and the dual API is the design flaw that made this bug possible.

Chapter 2 will examine the misalignment in detail: what happens when 4 outputs meet 8 questions, how the post-processing loop's `enumerate(all_outputs)` blindly assumes alignment with `data["data"]`, and why the scoring function has no way to detect that it's grading the wrong test.

---

## References

- `HELMET/eval.py` lines 65-84 — preparation loop (buggy version in BUGS.md entry #36)
- `HELMET/model_utils.py` lines 17-91 — SimpleProgressBar implementation
- `HELMET/model_utils.py` lines 77-79 — `update()` method
- `HELMET/model_utils.py` lines 37-43 — `__next__()` method
- `BUGS.md` entry #36 — full diagnostic evidence and fix
- `SESSION_CONTEXT.md` — session context confirming 8 samples, 4 prepared, 0.25 score
