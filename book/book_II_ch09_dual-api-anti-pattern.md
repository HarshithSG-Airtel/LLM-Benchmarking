# Chapter 9: The Dual-API Anti-Pattern

---

## Two Methods, One Counter, Zero Coordination

The progress bar's API is simple. Two methods advance the same counter. The caller uses both. The counter advances twice. The iteration terminates early.

This chapter formalizes the problem. Not with code examples — we've seen enough of those — but with state machines, invariants, and formal verification. Because the dual-API anti-pattern isn't just a Python progress bar problem. It's a formal class of concurrency bugs, and the tools exist to detect it.

---

## State Machine Specification

Let's define the progress bar as a state machine:

```
State = { count: int, total: int }
Initial State: { count: 0, total: N }
Terminal State: { count: N, total: N } (or count > N — overcount)

Actions:
  __next__() : { c < N } → { c := c + 1, return iterable[c] }
  update(n)  : { c + n ≤ N } → { c := c + n }

Termination:
  __next__() when c ≥ N → raise StopIteration
```

The expected behavior: N iterations, N calls to `__next__()`, counter reaches N, iteration terminates.

The buggy behavior: N/2 iterations, N/2 calls to `__next__()`, N/2 calls to `update()`, counter reaches N, iteration terminates early.

The state machine doesn't distinguish between the two. From the state machine's perspective, both are valid: the counter advances N times total. The problem isn't in the state machine — it's in the protocol violation. The caller violates the invariant that exactly one method advances the counter per item.

---

## The Invariant

The invariant is:

> For every item consumed from the iterable, exactly one of { `__next__()`, `update(1)` } is invoked.

In temporal logic:
```
∀i ∈ [0, N): consumed(i) → (next_called(i) ⊕ update_called(i))
```

Where `⊕` is exclusive-or. Both methods must not be called for the same item. At least one must be called. When both are called (as in the buggy code), the invariant is violated.

The state machine doesn't enforce this invariant. There's no lock, no flag, no assertion. The counter is a simple integer that accepts increments from any caller. In a system that enforces the invariant, you'd write:

```python
def __next__(self):
    assert not self._update_called_this_item, \
        "update() was called for this item. __next__() should not also advance."
    # ... advance and return

def update(self, n=1):
    assert not self._next_called_this_item, \
        "__next__() was called for this item. update() should not also advance."
    # ... advance
```

But this requires tracking per-item state, which adds overhead. The simpler approach is to prevent both methods from existing:

```python
class SafeProgressBar:
    def __iter__(self):
        for item in self.iterable:
            yield item
            self._count += 1
            self._maybe_print()
    # No update() method. Users who need manual advance get an ImportError.
```

Or, if backward compatibility with tqdm is required:

```python
def update(self, n=1):
    if self._being_iterated:
        raise RuntimeError(
            "Called update() on a progress bar that's being iterated with `for`. "
            "Remove this call — `__next__()` already advances the counter."
        )
    self._count += n
```

---

## Detection

Three ways to detect the dual-API anti-pattern at different stages:

### Static Analysis

A linter that flags `update()` calls inside a `for x in pbar:` loop:

```python
# Bad: update() inside for loop that iterates the same object
for x in pbar:
    do_work(x)
    pbar.update()  # LINT ERROR: dual-advance detected

# Good: update() without for loop
pbar = ProgressBar(total=N)
while not done:
    do_work()
    pbar.update()
```

This is detectable with dataflow analysis. The linter needs to:
1. Identify `for` loops where the iterable is a progress bar object.
2. Identify `update()` calls inside the loop body.
3. Check if the `update()` targets the same progress bar object.

This is hard to do correctly in Python because the object variable might be aliased (`bar = pbar; for x in bar: ... pbar.update()`). Flow-sensitive analysis handles this, but it's expensive. Static analysis catches the easy cases. The hard cases need runtime checks.

### Runtime Assertion

```python
class DualSafeProgressBar:
    def __next__(self):
        # ... advance _count
        self._nextround = True
        return item

    def update(self, n=1):
        if _nextround:
            import warnings
            warnings.warn(
                "Possible dual-advance: update() called after __next__() "
                "advanced the counter. This likely means both are being used "
                "in the same loop iteration.",
                UserWarning, stacklevel=2
            )
        self._count += n
        self._nextround = False
```

This catches the pattern with a warning, not an error. Warnings are noisy in production. But a warning during development is exactly what's needed — it tells the developer "you're using the dual-API incorrectly" without crashing the pipeline.

### Unit Test

```python
def test_no_dual_advance():
    bar = SimpleProgressBar(range(10))
    with patch.object(bar, '_count', create=True) as mock_count:
        with patch.object(mock_count, '__iadd__', side_effect=lambda x: (_ for _ in ()).throw(
            RuntimeError(f"_count was incremented by {x}")
        )):
            # If both __next__ and update increment _count, this raises
            for x in bar:
                bar.update()  # Should raise: dual advance detected
```

The test is a property-based test: it verifies that `_count` is incremented exactly once per iteration. If it's incremented twice, the test fails.

---

## Prevention

### Read-Only Counter

The simplest prevention: make `update()` a no-op when the progress bar is being iterated.

```python
def update(self, n=1):
    """No-op when used with `for`. Present for tqdm API compatibility."""
    pass
```

This sacrifices the dual-mode flexibility. But dual-mode was the source of the bug. Removing one mode eliminates the anti-pattern.

### Separate Counters

```python
class DualModeProgressBar:
    def __init__(self, iterable=None, total=None):
        self._iter_count = 0        # managed by __next__
        self._manual_count = 0      # managed by update
        self.total = total

    def __next__(self):
        if self._iter_count >= self.total:
            raise StopIteration
        item = self.iterable[self._iter_count]
        self._iter_count += 1
        self._maybe_print(self._iter_count)
        return item

    def update(self, n=1):
        self._manual_count += n
        self._maybe_print(self._manual_count)

    def _maybe_print(self, count=None):
        if count is None:
            count = self._iter_count + self._manual_count
        # Use whichever counter is active
```

This separates the two advance paths. But it's more complex, and the print display still shows a combined count that might be confusing.

### API Mode Selection

```python
class SingleModeProgressBar:
    ITERATOR_MODE = "iterator"
    MANUAL_MODE = "manual"

    def __init__(self, iterable=None, total=None, mode=None):
        if mode is None:
            mode = ITERATOR_MODE if iterable is not None else MANUAL_MODE
        self.mode = mode
        self._count = 0

    def __next__(self):
        assert self.mode == ITERATOR_MODE, \
            "Cannot use __next__() in manual mode. Use update() only."
        # ... advance

    def update(self, n=1):
        assert self.mode == MANUAL_MODE, \
            "Cannot use update() in iterator mode. Use `for x in bar:` only."
        # ... advance
```

This is the cleanest solution: the API forces you to declare which mode you're using, and prevents mixing. But it's a breaking change from tqdm's API, so adoption would be difficult.

---

## Why Nobody Fixed tqdm

tqm has 190K GitHub stars and 2 billion downloads. Changing its API is impossible — every project that uses `for x in pbar: pbar.update()` would break. The dual-API is baked into the ecosystem.

The correct response is defensive: write linters, add warnings, and document the pattern. tqdm's documentation could say: "WARNING: Do not call `update()` inside a `for x in tqdm(iterable):` loop. The `for` loop already advances the counter."

It doesn't say that. Not yet. Nobody filed that documentation issue because the bug only manifests in obscure scenarios — benchmark pipelines where progress bars are used for logging, not for display. In the common case (terminal display), the bug is invisible. The progress bar shows 100%, the loop terminates, and you never notice that half the items were skipped.

---

**🔮 Future Speculation — Static Analysis for ML Pipelines**

Can static analysis catch the dual-advance pattern automatically? It's hard for three reasons:

1. **Dynamic typing.** Python's type system doesn't track which objects are iterators. A variable named `pbar` might be a progress bar, and static analysis would need to resolve the type through the `smart_tqdm()` wrapper chain.

2. **Aliasing.** The progress bar might be passed as an argument to a function, where `update()` is called. Static analysis would need to trace the variable through call chains.

3. **Importability.** `smart_tqdm()` returns `SimpleProgressBar`, which is defined locally. Static analysis tools that only parse `import tqdm as tqdm` wouldn't recognize the custom class.

The solution is type annotations + mypy plugins. If `SimpleProgressBar` is annotated with a special `@dual_advance_risk` decorator, a custom mypy plugin could flag `update()` calls inside `for x in bar:` loops. This is possible with current tooling. Nobody has built it yet, because the bug is rare outside of progress bars.

But if ML pipelines start using automated static analysis — as some large teams do for critical infrastructure — the dual-advance pattern would be one of the first things caught. It's a simple dataflow property. The tooling exists. The motivation doesn't, because the bug only appears in evaluation code, not production serving code.

---

**🕳️ Technical Rabbit Hole — TLA+ and Progress Bars**

TLA+ (Temporal Logic of Actions) is a formal specification language created by Leslie Lamport. It's used at Amazon, Microsoft, and others to verify distributed systems. You can specify a progress bar in TLA+:

```tla
SPECIFICATION Init /\ [] [Next]_<<count, total>>
INVARIANT count <= total
LIVENESS <> (count = total)
```

The invariant `count <= total` is violated when `update()` is called after `__next__()` has already advanced, pushing `count` beyond `total` before all items are consumed. TLA+'s model checker would find this in seconds.

Formal verification is heavyweight. It's not practical for most Python projects. But for critical systems — medical devices, flight controllers, voting machines — it catches the exact class of dual-actor bugs that our progress bar exhibited. The Therac-25 would have been caught by TLA+. So would the Mars Climate Orbiter. So would our `pbar.update()` benchmark bug, if we'd bothered to specify the progress bar as a formal state machine.

The lesson is: the tools exist to prevent this class of bugs. They're heavyweight, which is why most projects don't use them. But for any system where wrong numbers cause real consequences — lost spacecraft, killed patients, corrupted benchmark results — the formal tools are worth the investment.

Even without TLA+, a simple length assertion (`assert len(all_inputs) == len(data["data"])`) provides a lightweight form of formal verification. It checks one invariant, in one place, with one line of code. And it's the line that would have saved us four hours of debugging.

---

## What Comes Next

Chapter 10 covers PyTorch's data loading stack — how the `DataLoader` orchestrates data through multiprocessing workers, why it's designed for training, and why using it for inference is a mismatch. Chapter 11 traces the HELMET pipeline from end to end. Chapter 12 examines the fork problem in multiprocessing.

---

## References

- tqdm source — `tqdm/std.py`: `update()` and `iter()` methods
- `HELMET/model_utils.py` — SimpleProgressBar implementation (lines 17-96)
- TLA+ Specification Language — lamport.azurewebsites.net/tla/tla.html
- PEP 484 — Type Hints (Guido van Rossum et al., 2015)
- Mypy documentation — mypy.readthedocs.io
- Temporal Logic — Manna (1993), Lamport (1994)
- Chapter 5 — SRPS property and length assertion checks
- Chapter 7 — Python iterator protocol specification
