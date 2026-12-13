"""Serving performance via vLLM's own `vllm bench serve` (random dataset, fixed lengths).

Replaces benchmarks/bench_perf.py, which computed throughput as tokens / MEAN latency
(~N x too high under concurrency) and sent ~100-token prompts for --input-len 512.
Reported, not weighted into the quality score.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time

from llmbench.client import Client
from llmbench.runners.base import Bench
from llmbench.store import Run

KEEP = ["request_throughput", "output_throughput", "total_token_throughput",
        "mean_ttft_ms", "p99_ttft_ms", "mean_tpot_ms", "p99_tpot_ms", "mean_itl_ms", "p99_itl_ms",
        "mean_e2el_ms", "completed", "failed"]


class Perf(Bench):
    name, field, primary = "perf", "perf", "output_throughput"

    async def run(self, client: Client, run: Run, model) -> list[dict]:
        vllm = shutil.which("vllm")
        cmd0 = [vllm] if vllm else [sys.executable, "-m", "vllm.entrypoints.cli.main"]
        root = model.base_url.rsplit("/v1", 1)[0]
        out_dir = run.dir / "perf"
        out_dir.mkdir(exist_ok=True)
        rows = []
        t0 = time.monotonic()
        for shape in self.opts.get("shapes", [[1024, 256]]):
            isl, osl = shape
            for conc in self.opts.get("concurrency", [1, 8, 32, 64]):
                n = max(int(self.opts.get("prompts_per_conc", 8)) * conc, 16)
                fn = f"perf_in{isl}_out{osl}_c{conc}.json"
                cmd = cmd0 + ["bench", "serve", "--backend", "openai-chat", "--base-url", root,
                              "--endpoint", "/v1/chat/completions", "--model", model.served_name,
                              "--dataset-name", "random", "--random-input-len", str(isl),
                              "--random-output-len", str(osl), "--ignore-eos", "--num-prompts", str(n),
                              "--max-concurrency", str(conc), "--percentile-metrics", "ttft,tpot,itl,e2el",
                              "--metric-percentiles", "50,99", "--save-result", "--result-dir", str(out_dir),
                              "--result-filename", fn]
                print(f"  [perf] in={isl} out={osl} concurrency={conc} prompts={n}", flush=True)
                with (out_dir / "perf.log").open("a") as log:
                    rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
                if rc != 0:
                    raise RuntimeError(f"vllm bench serve exited {rc}; see {out_dir / 'perf.log'}")
                res = json.loads((out_dir / fn).read_text())
                tag = f"in{isl}/out{osl}@c{conc}"
                for k in KEEP:
                    if k in res:
                        rows.append({"bench": self.name, "field": self.field, "metric": f"{k}[{tag}]",
                                     "primary": False, "value": float(res[k]), "n": n})
        wall = round((time.monotonic() - t0) / 60, 2)
        # headline: output throughput at the highest concurrency of the first shape
        hi = [r for r in rows if r["metric"].startswith("output_throughput[")]
        head = dict(hi[-1]) if hi else {"value": float("nan")}
        head.update({"bench": self.name, "field": self.field, "metric": self.primary, "primary": True,
                     "status": "ok", "n_errors": int(sum(r["value"] for r in rows if r["metric"].startswith("failed["))),
                     "truncated_pct": 0.0, "wall_min": wall})
        return [head] + rows
