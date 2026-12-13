"""Common machinery for chat-style benchmarks.

A benchmark = load items -> query model -> score each sample -> aggregate with CIs.
The engine handles resume, error accounting, truncation accounting and validity:

  * errors count as WRONG and are reported (n_errors); error rate > MAX_ERROR_RATE => INVALID
  * truncated (finish_reason=length) samples count as wrong and are reported (truncated_pct)
"""
from __future__ import annotations

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from llmbench.client import Client, Completion, gather_progress
from llmbench.stats import mean_ci
from llmbench.store import Run

MAX_ERROR_RATE = 0.02


@dataclass
class Item:
    id: str                       # unique per sample; repeats are "<qid>#<r>"
    messages: list[dict]
    ref: Any                      # whatever the scorer needs
    max_tokens: int | None = None
    request: dict = field(default_factory=dict)   # extra request fields (seed, tools, ...)
    subset: str = ""              # for per-subset breakdown (e.g. difficulty, length)


class Bench:
    name = "base"
    field = ""                    # scorecard field (see config/fields.yaml)
    primary = "accuracy"          # name of the headline metric
    cpu_heavy_scoring = False     # True -> score in a thread pool (code execution)
    score_workers = 16

    def __init__(self, opts: dict):
        self.opts = opts or {}
        self.repeats = int(self.opts.get("repeats", 1))
        self.limit = self.opts.get("limit")

    # -- to implement
    def items(self, model) -> list[Item]:
        raise NotImplementedError

    def score(self, item: Item, c: Completion) -> dict:
        """Return {'score': float in [0,1], ...extra fields saved with the sample}."""
        raise NotImplementedError

    # -- helpers
    def expand_repeats(self, base: list[Item], seed0: int = 1234) -> list[Item]:
        out = []
        for it in base:
            for r in range(self.repeats):
                req = dict(it.request)
                req.setdefault("seed", seed0 + r)
                out.append(Item(id=f"{it.id}#{r}", messages=it.messages, ref=it.ref,
                                max_tokens=it.max_tokens, request=req, subset=it.subset))
        return out

    # -- engine
    async def run(self, client: Client, run: Run, model) -> list[dict]:
        items = self.items(model)
        if self.opts.get("max_tokens"):          # per-bench budget (suite) overrides the model default
            for it in items:
                it.max_tokens = it.max_tokens or int(self.opts["max_tokens"])
        done = {k: v for k, v in run.load_samples(self.name).items() if v.get("error") is None}
        todo = [it for it in items if it.id not in done]
        print(f"[{self.name}] {len(items)} samples ({len(done)} cached, {len(todo)} to run)", flush=True)
        t0 = time.monotonic()
        loop = asyncio.get_running_loop()
        pool = ThreadPoolExecutor(self.score_workers) if self.cpu_heavy_scoring else None

        async def one(it: Item) -> dict:
            c = await client.chat(it.messages, max_tokens=it.max_tokens, **it.request)
            if c.error:
                s = {"score": 0.0}
            elif pool:
                s = await loop.run_in_executor(pool, self.score, it, c)
            else:
                s = self.score(it, c)
            if c.truncated:
                s["score"] = 0.0
            row = {"id": it.id, "subset": it.subset, **s, "error": c.error, "truncated": c.truncated,
                   "completion": c.to_json()}
            run.append_samples(self.name, [row])
            return row

        try:
            await gather_progress((one(it) for it in todo), self.name)
        finally:
            if pool:
                pool.shutdown(wait=True)
        samples = run.load_samples(self.name)
        rows = [samples[it.id] for it in items if it.id in samples]
        metrics = self.aggregate(rows, n_expected=len(items))
        for m in metrics:
            m.setdefault("wall_min", round((time.monotonic() - t0) / 60, 2))
        return metrics

    def aggregate(self, rows: list[dict], n_expected: int) -> list[dict]:
        return standard_metrics(self.name, self.field, self.primary, rows, n_expected)


def standard_metrics(bench: str, field: str, primary: str, rows: list[dict], n_expected: int) -> list[dict]:
    n = len(rows)
    n_err = sum(1 for r in rows if r.get("error"))
    n_trunc = sum(1 for r in rows if r.get("truncated"))
    missing = n_expected - n
    scores = [float(r["score"]) for r in rows] + [0.0] * missing     # missing == wrong
    groups = [r["id"].split("#", 1)[0] for r in rows] + [f"missing{i}" for i in range(missing)]
    m, lo, hi = mean_ci(scores, groups)
    err_rate = (n_err + missing) / max(n_expected, 1)
    status = "ok" if err_rate <= MAX_ERROR_RATE else "INVALID"
    toks = [r["completion"]["completion_tokens"] for r in rows if r.get("completion")]
    base = {"bench": bench, "field": field, "n": n_expected, "n_errors": n_err + missing,
            "truncated_pct": round(100 * n_trunc / max(n_expected, 1), 2), "status": status,
            "mean_completion_tokens": round(sum(toks) / len(toks)) if toks else 0}
    out = [{**base, "metric": primary, "primary": True, "value": m, "ci_low": lo, "ci_high": hi}]
    # per-subset breakdown
    subsets = sorted({r.get("subset") for r in rows if r.get("subset")})
    for s in subsets:
        sr = [r for r in rows if r.get("subset") == s]
        sm, slo, shi = mean_ci([float(r["score"]) for r in sr], [r["id"].split("#", 1)[0] for r in sr])
        out.append({**base, "metric": f"{primary}[{s}]", "primary": False, "value": sm,
                    "ci_low": slo, "ci_high": shi, "n": len(sr)})
    return out
