"""GPQA-Diamond, MMLU-Pro (multiple choice) and AIME (integer answers)."""
from __future__ import annotations

import csv
import random

import pandas as pd

from llmbench import fetch
from llmbench.client import Completion
from llmbench.extract import int_answer, mcq_letter
from llmbench.runners.base import Bench, Item

MCQ_INSTR = ("Think step by step, then give your final answer on the last line in exactly this "
             "format: 'ANSWER: X' where X is one of {letters}.")


def _mcq_prompt(question: str, options: list[str], letters: str) -> str:
    opts = "\n".join(f"{letters[i]}) {o}" for i, o in enumerate(options))
    return f"{question.strip()}\n\n{opts}\n\n" + MCQ_INSTR.format(letters=", ".join(letters))


class GPQADiamond(Bench):
    """198 graduate-level science MCQs (Diamond split, not gpqa_main as before).
    Each repeat uses a different (seeded) option order, removing position bias."""
    name, field, primary = "gpqa_diamond", "reasoning", "accuracy"

    def items(self, model) -> list[Item]:
        fetch.fetch_gpqa()
        rows = list(csv.DictReader(open(fetch.DATA / "gpqa" / "gpqa_diamond.csv", encoding="utf-8")))
        if self.limit:
            rows = rows[: int(self.limit)]
        out = []
        for i, r in enumerate(rows):
            choices = [r["Correct Answer"], r["Incorrect Answer 1"], r["Incorrect Answer 2"], r["Incorrect Answer 3"]]
            for rep in range(self.repeats):
                order = list(range(4))
                random.Random(f"gpqa-{i}-{rep}").shuffle(order)
                opts = [choices[j].strip() for j in order]
                gold = "ABCD"[order.index(0)]
                out.append(Item(id=f"q{i:03d}#{rep}", ref=gold, subset=r.get("High-level domain", ""),
                                messages=[{"role": "user", "content": _mcq_prompt(r["Question"], opts, "ABCD")}],
                                request={"seed": 1234 + rep}))
        return out

    def score(self, item: Item, c: Completion) -> dict:
        pred = mcq_letter(c.content, "ABCD")
        return {"score": float(pred == item.ref), "pred": pred, "gold": item.ref}


class MMLUPro(Bench):
    """MMLU-Pro, fixed stratified sample (frac per subject, seed 42), 10 options A-J, zero-shot CoT.
    Reported as a micro average over all sampled questions (+ per-subject breakdown)."""
    name, field, primary = "mmlu_pro", "knowledge", "accuracy"

    def items(self, model) -> list[Item]:
        fetch.fetch_hf("mmlu_pro")
        df = pd.read_parquet(fetch.path("mmlu_pro", "data/test-00000-of-00001.parquet"))
        frac = float(self.opts.get("frac", 0.2))
        df = (df.groupby("category", group_keys=False)[df.columns.tolist()]
                .apply(lambda g: g.sample(frac=frac, random_state=42)).sort_values("question_id"))
        if self.limit:
            df = df.head(int(self.limit))
        letters = "ABCDEFGHIJ"
        out = []
        for r in df.itertuples():
            opts = list(r.options)
            L = letters[: len(opts)]
            out.append(Item(id=f"q{r.question_id}", ref=r.answer, subset=r.category,
                            messages=[{"role": "user", "content": _mcq_prompt(r.question, opts, L)}]))
        return self.expand_repeats(out)

    def score(self, item: Item, c: Completion) -> dict:
        pred = mcq_letter(c.content, "ABCDEFGHIJ")
        return {"score": float(pred == item.ref), "pred": pred, "gold": item.ref}


class AIME(Bench):
    """AIME 2025 + 2026 (30 problems each), integer answers, n repeats (default 4)."""
    name, field, primary = "aime", "reasoning", "accuracy"
    INSTR = "Solve the problem. Put the final answer (an integer from 0 to 999) in \\boxed{}."

    def items(self, model) -> list[Item]:
        out = []
        for year in self.opts.get("years", [2025, 2026]):
            key = f"aime_{year}"
            try:
                fetch.fetch_hf(key)
            except Exception as e:
                print(f"  [aime] skipping {year}: {e}")
                continue
            df = pd.read_parquet(fetch.path(key, "data/train-00000-of-00001.parquet"))
            for r in df.itertuples():
                pid = getattr(r, "problem_idx", None) or r.Index
                out.append(Item(id=f"{year}-{pid}", ref=int(str(r.answer).strip()), subset=str(year),
                                messages=[{"role": "user", "content": f"{r.problem}\n\n{self.INSTR}"}]))
        if self.limit:
            out = out[: int(self.limit)]
        return self.expand_repeats(out)

    def score(self, item: Item, c: Completion) -> dict:
        pred = int_answer(c.content)
        return {"score": float(pred == item.ref), "pred": pred, "gold": item.ref}
