"""MM-TelcoBench text tasks (ported from benchmarks/bench_mm_telco.py with its bugs fixed).

Fixes vs the old script:
* answers are read from `content` only, with last-match `ANSWER:` extraction (the old
  `strip_thinking_blocks` was a no-op and its lowercase patterns never matched -> picked "A")
* NER prompt lists the valid labels (it asked for a free-text type, then exact-matched)
* random fixed-seed samples instead of the first N rows
* errors count as wrong instead of leaving the denominator
"""
from __future__ import annotations

import ast
import csv
import json
import random
import re

from llmbench.client import Completion
from llmbench.extract import mcq_letter, mcq_letters_multi, strip_think
from llmbench.paths import REPO
from llmbench.runners.base import Bench, Item

ROOT = REPO / "mm_telco"
FILES = {
    "mcq": "Multiple_Choice_Telecom_Question_Answering/MCQ_TelcoBench_V2_10k.csv",
    "5g_faults": "5G_Faults_Multi_Correct_MCQs/5G Faults Multi_Correct MCQ Benchmark .csv",
    "ner_type": "Named_Entity_TypeClassification/clean_1000_entities.csv",
}
# canonical NER labels (case/format variants in the CSV are folded onto these)
NER_ALIASES = {"networkfunction": "Network Function", "network function": "Network Function",
               "state": "State", "protocol": "Protocol", "protocol/procedure": "Procedure"}


def _rows(task: str) -> list[dict]:
    with open(ROOT / FILES[task], encoding="utf-8", errors="replace") as f:
        return list(csv.DictReader(f))


def _answer_list(raw: str) -> list[str]:
    for parse in (json.loads, ast.literal_eval):
        try:
            v = parse(raw)
            return list(v) if isinstance(v, (list, tuple)) else [str(v)]
        except Exception:
            pass
    return re.findall(r"Option\s+\d+", raw) or [raw]


def _opt_letter(s: str) -> str:
    n = re.sub(r"[^0-9]", "", str(s))
    return "ABCDEF"[int(n) - 1] if n else str(s).strip()


def _canon(label: str) -> str:
    l = re.sub(r"\s+", " ", label.strip())
    return NER_ALIASES.get(l.lower(), l)


class MMTelco(Bench):
    name, field, primary = "mm_telco", "domain_telco", "accuracy"

    def items(self, model) -> list[Item]:
        tasks = self.opts.get("tasks", {"mcq": 300, "5g_faults": 356, "ner_type": 300})
        out: list[Item] = []
        for task, n in tasks.items():
            rows = _rows(task)
            rng = random.Random(42)
            if n and n < len(rows):
                rows = rng.sample(rows, n)
            out += getattr(self, f"_items_{task}")(rows)
        if self.limit:
            out = out[: int(self.limit)]
        return self.expand_repeats(out)

    def _items_mcq(self, rows):
        out = []
        for i, r in enumerate(rows):
            opts = [r[f"Option {k}"] for k in range(1, 5) if r.get(f"Option {k}")]
            gold = _opt_letter(_answer_list(r["Answer"])[0])
            body = "\n".join(f"{'ABCD'[k]}) {o}" for k, o in enumerate(opts))
            q = (f"{r['Question']}\n\n{body}\n\nGive your final answer on the last line as "
                 "'ANSWER: X' where X is one of A, B, C, D.")
            out.append(Item(id=f"mcq-{r.get('') or i}", subset="mcq", ref=("one", gold),
                            messages=[{"role": "user", "content": q}]))
        return out

    def _items_5g_faults(self, rows):
        out = []
        for i, r in enumerate(rows):
            opts = [(k, r[f"Option {k}"]) for k in range(1, 7) if r.get(f"Option {k}")]
            gold = {_opt_letter(a) for a in _answer_list(r["Answer"])}
            L = "ABCDEF"[: len(opts)]
            body = "\n".join(f"{L[j]}) {o}" for j, (_, o) in enumerate(opts))
            q = (f"{r['Question']}\n\n{body}\n\nMore than one option may be correct. Give your final "
                 f"answer on the last line as 'ANSWER: ' followed by ALL correct letters separated by "
                 f"commas (from {', '.join(L)}).")
            out.append(Item(id=f"5g-{i}", subset="5g_faults", ref=("multi", gold),
                            messages=[{"role": "user", "content": q}]))
        return out

    def _items_ner_type(self, rows):
        labels = sorted({_canon(r["entity_type"]) for r in _rows("ner_type")})
        out = []
        for i, r in enumerate(rows):
            q = (f"In 3GPP telecom specifications, classify the entity '{r['name']}'"
                 f"{' (' + r['full_form'] + ')' if r.get('full_form') else ''}.\n"
                 f"Context: {r.get('context', '')[:1500]}\n\nAllowed types: {'; '.join(labels)}.\n"
                 "Give your final answer on the last line as 'ANSWER: <type>' using exactly one allowed type.")
            out.append(Item(id=f"ner-{i}", subset="ner_type", ref=("label", _canon(r["entity_type"])),
                            messages=[{"role": "user", "content": q}]))
        return out

    def score(self, item: Item, c: Completion) -> dict:
        kind, gold = item.ref
        if kind == "one":
            pred = mcq_letter(c.content, "ABCD")
            return {"score": float(pred == gold), "pred": pred, "gold": gold}
        if kind == "multi":
            pred = mcq_letters_multi(c.content, "ABCDEF")
            return {"score": float(pred == gold), "pred": sorted(pred or []), "gold": sorted(gold)}
        m = re.findall(r"(?i:answer)\s*[:：]\s*\**([^\n*]+)", strip_think(c.content))
        pred = _canon(m[-1].strip().strip(".'\"")) if m else None
        return {"score": float(pred is not None and pred.lower() == gold.lower()), "pred": pred, "gold": gold}
