"""RULER-style needle-in-a-haystack, generated locally, sized with the server's own tokenizer.

Replaces the HELMET/RULER path, which sent raw prompts to /v1/completions (no chat template)
and grew its token budget across datasets. Tasks (RULER definitions):
  niah_single     1 needle, retrieve its value
  niah_multikey   4 needles with different keys, retrieve one (3 distractors)
  niah_multivalue 1 key with 4 values, retrieve all 4
Score = fraction of expected values present in the answer (RULER recall).
"""
from __future__ import annotations

import asyncio
import random
import re

from llmbench.client import Client, Completion
from llmbench.runners.base import Bench, Item
from llmbench.store import Run

# RULER "noise" haystack: repeating, information-free filler.
FILLER = ("The grass is green. The sky is blue. The sun is yellow. Here we go. "
          "There and back again. ")
WORDS = ("amber basil cedar delta ember fable garnet harbor indigo jasper kestrel lumen meadow "
         "nectar onyx pepper quartz raven sable tundra umber velvet willow xenon yarrow zephyr").split()


def _key(rng: random.Random) -> str:
    return "-".join(rng.sample(WORDS, 2))


def _val(rng: random.Random) -> str:
    return str(rng.randint(1_000_000, 9_999_999))


class LongContextNIAH(Bench):
    name, field, primary = "ruler_niah", "long_context", "recall"

    def __init__(self, opts):
        super().__init__(opts)
        self.lengths = [int(x) for x in self.opts.get("lengths", [32768, 65536, 131072])]
        self.per_cell = int(self.opts.get("per_cell", 20))
        self.tasks = self.opts.get("tasks", ["niah_single", "niah_multikey", "niah_multivalue"])
        self._tok_per_filler: float | None = None

    async def run(self, client: Client, run: Run, model) -> list[dict]:
        # calibrate filler size with the real tokenizer (exact, model-specific)
        n = await client.tokenize_len(FILLER * 200)
        self._tok_per_filler = n / 200
        return await super().run(client, run, model)

    def items(self, model) -> list[Item]:
        out = []
        # leave room for the answer (+ thinking) inside the model's context window
        self.lengths = [L for L in self.lengths if model.context_len - L - 1024 >= 2048]
        for L in self.lengths:
            mt = min(model.max_tokens, model.context_len - L - 1024)
            for task in self.tasks:
                for i in range(self.per_cell):
                    rng = random.Random(f"{task}-{L}-{i}")
                    it = self._make(task, L, i, rng)
                    it.max_tokens = mt
                    out.append(it)
        if self.limit:
            out = out[: int(self.limit)]
        return out

    def _make(self, task: str, L: int, i: int, rng: random.Random) -> Item:
        reps = int((L - 400) / (self._tok_per_filler or 21.0))
        hay = [FILLER] * reps
        if task == "niah_single":
            k = _key(rng); vals = [_val(rng)]; needles = [(k, vals[0])]
        elif task == "niah_multikey":
            keys = [_key(rng) for _ in range(4)]
            vs = [_val(rng) for _ in range(4)]
            needles = list(zip(keys, vs)); k = keys[0]; vals = [vs[0]]
        else:
            k = _key(rng); vals = [_val(rng) for _ in range(4)]; needles = [(k, v) for v in vals]
        for nk, nv in needles:
            pos = rng.randint(0, len(hay))
            hay.insert(pos, f" One of the special magic numbers for {nk} is: {nv}. ")
        many = "all the special magic numbers" if task == "niah_multivalue" else "the special magic number"
        prompt = ("Some special magic numbers are hidden within the following text. Make sure to memorize "
                  "it. I will quiz you about the numbers afterwards.\n" + "".join(hay) +
                  f"\nWhat is {many} for {k} mentioned in the provided text? "
                  "Answer with just the number(s).")
        return Item(id=f"{task}-{L}-{i}", subset=f"{task}@{L // 1024}k", ref=vals, max_tokens=None,
                    messages=[{"role": "user", "content": prompt}])

    def score(self, item: Item, c: Completion) -> dict:
        found = set(re.findall(r"\d{7}", c.content))
        hit = sum(1 for v in item.ref if v in found)
        return {"score": hit / len(item.ref), "gold": item.ref}

    def aggregate(self, rows, n_expected):
        out = super().aggregate(rows, n_expected)
        # also roll up by length (across tasks)
        from llmbench.stats import mean_ci
        base = {k: v for k, v in out[0].items() if k not in ("metric", "primary", "value", "ci_low", "ci_high", "n")}
        for L in self.lengths:
            tag = f"@{L // 1024}k"
            sr = [r for r in rows if r.get("subset", "").endswith(tag)]
            if sr:
                m, lo, hi = mean_ci([r["score"] for r in sr])
                out.append({**base, "metric": f"recall{tag}", "primary": False, "value": m,
                            "ci_low": lo, "ci_high": hi, "n": len(sr)})
        return out
