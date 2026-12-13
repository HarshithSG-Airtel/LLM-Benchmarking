"""LiveCodeBench code generation (release v5+v6 problems, filtered by contest date).

pass@1 per sample, executed in the local sandbox (no Docker). Use `date_from` to keep only
problems released after a model's training cutoff (contamination control).
"""
from __future__ import annotations

import base64
import io
import json
import pickle
import zlib
from pathlib import Path

from llmbench import fetch
from llmbench.client import Completion
from llmbench.extract import code_block
from llmbench.runners.base import Bench, Item
from llmbench.sandbox import run_python

DRIVER = (Path(__file__).parent / "lcb_driver.py").read_text()
MARK = "@@LLMBENCH_RESULT@@"

SYSTEM = ("You are an expert Python programmer. You will be given a question (problem specification) "
          "and will generate a correct Python program that matches the specification and passes all tests.")
FMT_STDIN = ("### Format: Read the inputs from stdin solve the problem and write the answer to stdout "
             "(do not directly test on the sample inputs). Enclose your code within delimiters as follows. "
             "Ensure that when the python program runs, it reads the inputs, runs the algorithm and writes "
             "output to STDOUT.\n```python\n# YOUR CODE HERE\n```\n\n")
FMT_STARTER = ("### Format: You will use the following starter code to write the solution to the problem "
               "and enclose your code within delimiters.\n```python\n{starter}\n```\n\n")


class _NoGlobals(pickle.Unpickler):
    """The private tests are a pickled JSON *string*. Refuse anything that needs a global:
    a dataset file must never be able to execute code on this box."""

    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"blocked global {module}.{name}")


def _decode_tests(s: str) -> list[dict]:
    try:
        return json.loads(s)
    except Exception:
        raw = _NoGlobals(io.BytesIO(zlib.decompress(base64.b64decode(s.encode())))).load()
        return json.loads(raw)


class LiveCodeBench(Bench):
    name, field, primary = "livecodebench", "coding_gen", "pass@1"
    cpu_heavy_scoring = True
    score_workers = 24

    def items(self, model) -> list[Item]:
        fetch.fetch_hf("livecodebench")
        date_from = str(self.opts.get("date_from", "2025-01-01"))
        date_to = str(self.opts.get("date_to", "9999"))
        out = []
        for f in fetch.HF_FILES["livecodebench"][1]:
            for line in open(fetch.path("livecodebench", f)):
                p = json.loads(line)
                if not (date_from <= p["contest_date"][:10] <= date_to):
                    continue
                starter = p.get("starter_code") or ""
                user = f"### Question:\n{p['question_content']}\n\n"
                user += FMT_STARTER.format(starter=starter) if starter.strip() else FMT_STDIN
                user += "### Answer: (use the provided format with backticks)\n\n"
                out.append(Item(id=p["question_id"], subset=p["difficulty"],
                                ref={"private": p["private_test_cases"], "public": p["public_test_cases"],
                                     "metadata": p.get("metadata") or "{}", "functional": bool(starter.strip())},
                                messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]))
        out.sort(key=lambda it: it.id)
        if self.limit:
            out = out[: int(self.limit)]
        return self.expand_repeats(out)

    def score(self, item: Item, c: Completion) -> dict:
        code = code_block(c.content)
        if not code:
            return {"score": 0.0, "status": "no_code"}
        ref = item.ref
        tests = _decode_tests(ref["public"]) + _decode_tests(ref["private"])
        meta = json.loads(ref["metadata"]) if isinstance(ref["metadata"], str) else ref["metadata"]
        job = {"code": code, "tests": [{"input": t["input"], "output": t["output"]} for t in tests],
               "mode": "functional" if ref["functional"] else "stdin",
               "func_name": meta.get("func_name"), "per_test_s": float(self.opts.get("per_test_s", 6))}
        budget = min(30 + job["per_test_s"] * len(tests), float(self.opts.get("max_problem_s", 300)))
        r = run_python(DRIVER, stdin=json.dumps(job), timeout_s=budget)
        res = None
        for line in reversed(r.stdout.splitlines()):
            if line.startswith(MARK):
                res = json.loads(line[len(MARK):])
                break
        if res is None:
            status = "timeout" if r.timed_out else "crash"
            return {"score": 0.0, "status": status, "detail": r.stderr[-300:]}
        return {"score": float(res["status"] == "pass"), "status": res["status"],
                "passed": res["passed"], "total": res["total"]}
