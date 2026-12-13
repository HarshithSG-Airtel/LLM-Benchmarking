"""BFCL v4 tool use, generated AND graded by the official vendored bfcl_eval.

Replaces bfcl_eval_custom_evaluator.py, which (a) never scored agentic/memory categories,
(b) counted inference errors as correct on irrelevance, (c) dropped missing entries from the
denominator and (d) scanned for the newest run instead of the one requested.

Score = official per-category accuracy; headline = unweighted mean of the selected categories
(BFCL's own section averaging). Raw BFCL outputs live inside the run dir.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from llmbench.client import Client
from llmbench.runners.base import Bench
from llmbench.store import Run

LAUNCH = Path(__file__).with_name("bfcl_launch.py")
DEFAULT_CATS = ["non_live", "live", "multi_turn"]   # web_search needs SERPAPI_API_KEY; memory is slow


class BFCL(Bench):
    name, field, primary = "bfcl_v4", "tool_use", "accuracy"

    async def run(self, client: Client, run: Run, model) -> list[dict]:
        cats = self.opts.get("categories", DEFAULT_CATS)
        if "web_search" in cats and not os.environ.get("SERPAPI_API_KEY"):
            print("  [bfcl] dropping web_search: SERPAPI_API_KEY not set")
            cats = [c for c in cats if c != "web_search"]
        registry = re.sub(r"[^A-Za-z0-9._-]", "_", model.key) + ("-FC" if model.tool_mode == "fc" else "")
        work = run.dir / "bfcl"
        work.mkdir(exist_ok=True)
        env = dict(os.environ, OPENAI_BASE_URL=model.base_url, OPENAI_API_KEY=model.api_key or "EMPTY",
                   BFCL_PROJECT_ROOT=str(work))
        temp = float(model.sampling.get("temperature", 0.001))
        threads = str(self.opts.get("threads", model.concurrency))
        base = [sys.executable, str(LAUNCH), registry, model.served_name, model.tool_mode, "--"]
        t0 = time.monotonic()
        gen = base + ["generate", "--model", registry, "--test-category", ",".join(cats),
                      "--temperature", str(temp), "--num-threads", threads, "--skip-server-setup",
                      "--result-dir", str(work / "result")]
        if self.limit:
            gen += ["--limit", str(int(self.limit))]
        ev = base + ["evaluate", "--model", registry, "--test-category", ",".join(cats),
                     "--result-dir", str(work / "result"), "--score-dir", str(work / "score")]
        if self.limit:
            ev += ["--partial-eval"]
        log = (work / "bfcl.log").open("a")
        for cmd in (gen, ev):
            step = cmd[len(base)]
            print(f"  [bfcl] {step} {','.join(cats)} ...", flush=True)
            rc = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=work).returncode
            if rc != 0:
                raise RuntimeError(f"bfcl {step} exited {rc}; see {work / 'bfcl.log'}")
        return self._collect(work / "score", registry, cats, (time.monotonic() - t0) / 60)

    def _collect(self, score_dir: Path, registry: str, cats: list[str], wall: float) -> list[dict]:
        rows, n_tot = [], 0
        for f in sorted(score_dir.rglob("*_score.json")):
            if registry not in str(f):
                continue
            head = json.loads(f.open().readline())
            cat = re.sub(r"^BFCL_v\d+_|_score\.json$", "", f.name)
            n = int(head.get("total_count", 0))
            n_tot += n
            rows.append({"bench": self.name, "field": self.field, "metric": f"accuracy[{cat}]",
                         "primary": False, "value": float(head["accuracy"]), "n": n,
                         "ci_low": None, "ci_high": None})
        if not rows:
            raise RuntimeError(f"no BFCL score files for {registry} under {score_dir}")
        # headline: unweighted mean over categories (BFCL convention)
        mean = sum(r["value"] for r in rows) / len(rows)
        head = {"bench": self.name, "field": self.field, "metric": self.primary, "primary": True,
                "value": mean, "n": n_tot, "n_errors": 0, "truncated_pct": 0.0, "status": "ok",
                "ci_low": None, "ci_high": None, "wall_min": round(wall, 2),
                "categories": [r["metric"][9:-1] for r in rows]}
        return [head] + rows
