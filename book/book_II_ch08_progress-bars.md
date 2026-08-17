# Chapter 8: Progress Bar Libraries Through the Ages

---

## How `\r` Became the Most Common Log File Destroyer

Every data scientist has opened a log file and seen this:

```
100%|████████████████████████████████████| 8/8 [00:02<00:00,  3.00it/s]
```

Except instead of one line, there are hundreds of them, each overwriting the previous one, sometimes concatenated on the same line, sometimes garbled beyond recognition. The log file is unreadable. This is the legacy of the progress bar — a tool designed for human consumption on a terminal, accidentally deployed to machines that capture its output to files.

Our project was a victim. BUGS.md entries #26 and #31 document the log clutter from tqdm's carriage returns. The fix was replacing tqdm with `SimpleProgressBar` — a custom progress bar that only prints every 120 seconds. The fix was correct for logging. It inherited tqdm's dual-API. And the dual-API is where the bug lives.

---

## The Ancestry of Progress Bars

### Unix `pv` (2000s)

`pv` (pipe viewer) displays data progress as it flows through a pipe. It was inspired by the `cat` command — you pipe data through `pv` to see how much has been processed. It uses `\r` carriage returns to overwrite the progress line.

### Python `progressbar` (mid-2000s)

The first Python progress bar library. It provided `ProgressBar` with `update(count)` as the primary API. You called `update()` manually to advance the bar. There was no iterator protocol support. The dual-API problem didn't exist yet, because there was no iterator mode.

### tqdm (2015)

`tqdm` — "progress bar in Arabic, from taqaddum (taqadum). It means 'progress.'" — was created by Sauradip. It quickly became the de facto standard for Python progress bars. It provides two usage modes:

**Mode 1: Iterator wrapper**
```python
for x in tqdm(iterable):      # tqdm is the iterator
    pass                       # counter advances automatically
```

**Mode 2: Manual update**
```python
pbar = tqdm(total=100)
while not done:
    pbar.update(1)              # counter advances manually
```

Both modes advance the internal counter `self.n`. The `__iter__` wrapper increments `self.n` in `__next__`. The `update()` method increments `self.n` directly. **tqdm never expects both modes to be active simultaneously.** The documentation doesn't explicitly say "don't use both," but the design makes it clear: you use one or the other. The dual-API is intentional. The anti-pattern is user error.

### `SimpleProgressBar` (Our Project, July 2026)

Our `SimpleProgressBar` was designed as a tqdm replacement to log-friendly progress reporting. It copied tqdm's dual-API by deliberate design:

```python
class SimpleProgressBar:
    def __init__(self, iterable=None, total=None, desc="", interval=120):
        self.iterable = iterable
        self.total = total or (len(iterable) if iterable is not None else 0)
        self._count = 0

    def __next__(self):
        if self._count >= self.total:
            raise StopIteration
        item = self.iterable[self._count]
        self._count += 1         # advances counter
        self._maybe_print()
        return item

    def update(self, n=1):
        self._count += n         # advances counter
        self._maybe_print()
```

Both methods advance `self._count`. The dual-API was inherited from tqdm. The dual-API anti-pattern was inherited from tqdm. The bug was inherited from tqdm.

This doesn't make tqdm bad. tqdm is the wrong tool for the `for x in pbar: pbar.update()` pattern. Our project applied the tqdm dual-API to the iterator mode, and the anti-pattern emerged.

---

## Why tqdm Dominated

tqdm won the progress bar wars because it solved three problems better than anyone else:

1. **Speed overhead.** tqdm adds ~1.5s of startup overhead. Per-iteration overhead is negligible (0.4ns/iter). Libraries like `alive-progress` and `rich` have higher overhead. For tight loops, tqdm is fast enough.

2. **Notebook support.** tqdm renders as an HTML widget in Jupyter notebooks. `rich` does this too, but tqdm was first. `alive-progress` has notebook support but it's less polished.

3. **Ecosystem embedding.** HuggingFace `datasets`, PyTorch Lightning, fastai, scikit-learn — all of them use tqdm. Once tqdm is in the ecosystem, every project that wants "familiar progress bars" pulls it in. The network effects make tqdm the default.

By 2026, tqdm has been downloaded 2 billion times. It's in 75% of Python projects on GitHub. It's the standard. Replacing it means writing your own progress bar — which is what we did.

---

## The `\r` Problem

tqdm writes progress updates using `\r` (carriage return, ASCII character 13). The `\r` moves the cursor to the beginning of the line without advancing to the next line. On a terminal, the next print overwrites the previous one. The result is a single line that smoothly updates:

```
50%|█████████     | 4/8 [00:01<00:01,  3.99it/s]\r
80%|█████████████ | 6/8 [00:01<00:00,  4.10it/s]\r
100%|████████████| 8/8 [00:02<00:00,  3.99it/s]\r\n
```

Each line ends with `\r`, which repositions the cursor. The next print overwrites. The final `\n` (newline) is printed when the bar closes, ending the line cleanly.

**The problem:** When a subprocess's stdout is captured via `subprocess.PIPE`, the `\r` is preserved in the captured output. When `logger.info()` writes this captured output to a log file, the `\r` causes the cursor to return to the start of the line. The next `logger.info()` call appends to the same line. The result is garbled, concatenated output:

```
2026-07-26 18:17:25 - root - INFO - 10%|█         | 0/8 [00:00<??,?.??it/s]50%|█████ | 4/8 [00:01<???,?.??it
```

BUGS.md entry #31 documents this exact problem. The fix was to strip `\r` from captured output. But the broader problem remained: even if you strip `\r`, tqdm produces a line every 0.2 seconds by default, which clutters log files.

Our `SimpleProgressBar` addressed this by only printing every `interval` seconds (default: 120). The result is log-friendly: one progress line every two minutes, no `\r` issues, clean output.

But the fix for logging hygiene inherited the anti-pattern from tqdm. The two problems — log formatting and iteration correctness — are unrelated. We fixed one and accidentally preserved the other.

---

**🕳️ Technical Rabbit Hole — The Carriage Return: From Typewriters to Progress Bars**

The `\r` (carriage return) character originated in mechanical typewriters. When you typed, the carriage holding the paper moved one position to the right after each character. At the end of the line, you cranked the carriage return lever to move the carriage back to the left margin. The `\r` character represents this mechanical action: "return the carriage."

Teletypes and terminals inherited this behavior. `\r` returns the cursor to column 0. `\n` (line feed) advances the paper one line. Together, `\r\n` moves to the next line. Separately, they move the cursor horizontally or vertically.

Progress bars use `\r` alone to overwrite a line without advancing. This is elegant for human display but destructive for log files, which expect `\n`-terminated lines with no in-line control characters.

When log files are parsed by tools like `grep`, `awk`, or Python's `logging` module, `\r` causes silent corruption. The tool reads the line, encounters `\r` in the middle, and treats everything after it as an overwrite of the beginning of the same line. In a text editor, the rendered line may look garbled or truncated. In a log aggregation system (like ELK or Splunk), the `\r` splits the line incorrectly, creating two log entries from one.

This is why many frameworks (including our `SimpleProgressBar`) avoid `\r` entirely. They use `\n`-terminated progress lines with timestamps, giving clean, parseable output. The tradeoff is visual: a terminal doesn't get the smooth, animated progress bar. But the log file gets something correct and searchable. For batch processing pipelines — where log files are the primary artifact, not the terminal display — this is the right trade.

---

**📡 Industry Pulse — The Progress Bar Wars of 2024**

As of 2026, the Python progress bar landscape is:

| Library | Weekly Downloads | Notebook | Speed Overhead | Key Feature |
|---------|-----------------|----------|----------------|-------------|
| tqdm | 45M | ✅ HTML | 1.5s startup | Ecosystem king |
| rich | 18M | ✅ | 2.5s startup | Full terminal UI |
| alive-progress | 1M | ✅ | 3s startup | Animated bars |
| progress | 300K | ❌ | Low | Minimalist |

Rich is gaining ground because it provides a full terminal UI — not just progress bars, but tables, markdown, syntax highlighting, and structured logging. Many projects are replacing "tqdm + click + colorama" with just "rich."

But tqdm remains the standard for ML frameworks because of network effects. PyTorch Lightning imports tqdm. HuggingFace Trainer imports tqdm. Transformers imports tqdm. Even if you pip uninstall tqdm, these frameworks will reinstall it.

The "war" is settling. tqdm wins ML. Rich wins general CLI. Nobody else wins much.

---

**🏛️ Historical Sidebar — The First Progress Bar**

The first documented progress bar appears in 1983, in the Unix `cp` command of the AmigaOS operating system. The AmigaOS `copy` command displayed two lines: a source→destination line and a progress bar showing percentage complete. It used fixed-width character blocks (`█`, `░`) to represent progress — the same characters our `SimpleProgressBar` uses today.

Before that, long operations in Unix (compilation, file copying) produced no visual feedback at all. You waited, and hoped. The AmigaOS progress bar was revolutionary because it gave users a sense of how much time remained.

The AmigaOS `copy` command used a single-threaded approach: it copied one block, updated the display, copied the next block. There was no dual-API. The counter advanced only once per block. The progress bar was correct by construction — until 2026, when someone added a second advance method and broke the invariant.

---

## What Comes Next

Chapter 9 formalizes the dual-API anti-pattern using state machine notation, proving mathematically why the pattern produces wrong results. Chapers 10-12 cover the PyTorch data loading stack, the HELMET pipeline architecture, and the fork problem in multiprocessing.

---

## References

- tqdm GitHub: github.com/tqdm/tqdm — ~190K stars, 2B downloads
- tqdm source: `tqdm/std.py` — `__iter__` and `update()` implementation
- `HELMET/model_utils.py` lines 17-96 — `SimpleProgressBar` full implementation
- BUGS.md entries #26, #31 — tqdm log clutter documentation
- AmigaOS documentation — first progress bar (1983)
- CPython docs: PEP 234 — iterator protocol specification
