"""IFEval (541 prompts, 25 verifiable instruction types), scored with Google's reference code.

Per-sample score = mean(prompt-level strict, instruction-level strict fraction) so paired
comparisons work; exact prompt/instruction strict + loose accuracies are reported too.
"""
from __future__ import annotations

import json
import sys

from llmbench import fetch
from llmbench.client import Completion
from llmbench.paths import CACHE
from llmbench.runners.base import Bench, Item, standard_metrics

PYLIB = CACHE / "pylib"      # langdetect, immutabledict (see scripts/restore_cache.sh)


def _registry():
    if str(PYLIB) not in sys.path:
        sys.path.append(str(PYLIB))
    import nltk
    from pathlib import Path
    home_nltk = Path.home() / "nltk_data"
    if home_nltk.exists() and str(home_nltk) not in nltk.data.path:
        nltk.data.path.append(str(home_nltk))
    from llmbench.third_party.ifeval import instructions_registry
    return instructions_registry.INSTRUCTION_DICT


def _variants(resp: str) -> list[str]:
    r = resp.split("\n")
    first, last, both = "\n".join(r[1:]).strip(), "\n".join(r[:-1]).strip(), "\n".join(r[1:-1]).strip()
    return [resp, resp.replace("*", ""), first, last, both,
            first.replace("*", ""), last.replace("*", ""), both.replace("*", "")]


def check(prompt: str, ids: list[str], kwargs: list[dict], resp: str) -> tuple[list[bool], list[bool]]:
    reg = _registry()
    strict, loose = [], []
    for iid, kw in zip(ids, kwargs):
        inst = reg[iid](iid)
        inst.build_description(**{k: v for k, v in (kw or {}).items() if v is not None})
        args = inst.get_instruction_args()
        if args and "prompt" in args:
            inst.build_description(prompt=prompt)
        strict.append(bool(resp.strip()) and bool(inst.check_following(resp)))
        loose.append(any(v.strip() and inst.check_following(v) for v in _variants(resp)))
    return strict, loose


class IFEval(Bench):
    name, field, primary = "ifeval", "instruction_following", "score"
    cpu_heavy_scoring = True
    score_workers = 8

    def items(self, model) -> list[Item]:
        fetch.fetch_hf("ifeval")
        _registry()   # fail fast if deps are missing
        out = []
        for line in open(fetch.path("ifeval", "ifeval_input_data.jsonl")):
            d = json.loads(line)
            out.append(Item(id=f"k{d['key']}", ref=d,
                            messages=[{"role": "user", "content": d["prompt"]}]))
        if self.limit:
            out = out[: int(self.limit)]
        return self.expand_repeats(out)

    def score(self, item: Item, c: Completion) -> dict:
        d = item.ref
        strict, loose = check(d["prompt"], d["instruction_id_list"], d["kwargs"], c.content)
        return {"score": 0.5 * float(all(strict)) + 0.5 * sum(strict) / len(strict),
                "strict": strict, "loose": loose}

    def aggregate(self, rows, n_expected):
        out = standard_metrics(self.name, self.field, self.primary, rows, n_expected)
        base = {k: v for k, v in out[0].items() if k not in ("metric", "primary", "value", "ci_low", "ci_high")}
        ok = [r for r in rows if "strict" in r]
        for kind in ("strict", "loose"):
            p = sum(all(r[kind]) for r in ok) / max(n_expected, 1)
            ins = sum(sum(r[kind]) for r in ok) / max(sum(len(r[kind]) for r in ok), 1)
            out.append({**base, "metric": f"prompt_{kind}", "primary": False, "value": p})
            out.append({**base, "metric": f"inst_{kind}", "primary": False, "value": ins})
        return out
