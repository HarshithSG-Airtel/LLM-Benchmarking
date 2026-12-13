"""Results store: plain files on the durable disk, one directory per run.

results/runs/<run_id>/
  meta.json          model config, suite, git sha, server info, timings
  metrics.jsonl      one row per (bench, metric) -> what reports read (small; commit it)
  samples/<bench>.jsonl   one row per sample (id, score, completion) -> resume + paired compare
"""
from __future__ import annotations

import datetime as dt
import json
import subprocess
from pathlib import Path
from typing import Iterator

from llmbench.paths import REPO, RESULTS

RUNS = RESULTS / "runs"


def git_sha() -> str:
    try:
        sha = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--", "llmbench"],
                               capture_output=True, text=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def new_run_id(model_key: str, suite: str) -> str:
    ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{ts}_{model_key}_{suite}".replace("/", "_")


class Run:
    def __init__(self, run_id: str):
        self.id = run_id
        self.dir = RUNS / run_id
        (self.dir / "samples").mkdir(parents=True, exist_ok=True)

    # ---- meta
    @property
    def meta_path(self) -> Path:
        return self.dir / "meta.json"

    def meta(self) -> dict:
        return json.loads(self.meta_path.read_text()) if self.meta_path.exists() else {}

    def update_meta(self, **kv) -> None:
        m = self.meta()
        m.update(kv)
        self.meta_path.write_text(json.dumps(m, indent=2, default=str))

    # ---- samples (append-only; last row per id wins)
    def samples_path(self, bench: str) -> Path:
        return self.dir / "samples" / f"{bench}.jsonl"

    def load_samples(self, bench: str) -> dict[str, dict]:
        p = self.samples_path(bench)
        out: dict[str, dict] = {}
        if p.exists():
            for line in p.open():
                if line.strip():
                    r = json.loads(line)
                    out[r["id"]] = r
        return out

    def append_samples(self, bench: str, rows: list[dict]) -> None:
        with self.samples_path(bench).open("a") as f:
            for r in rows:
                f.write(json.dumps(r, default=str) + "\n")

    # ---- metrics (rewritten per bench so reruns replace old rows)
    @property
    def metrics_path(self) -> Path:
        return self.dir / "metrics.jsonl"

    def metrics(self) -> list[dict]:
        if not self.metrics_path.exists():
            return []
        return [json.loads(l) for l in self.metrics_path.open() if l.strip()]

    def put_metrics(self, bench: str, rows: list[dict]) -> None:
        keep = [r for r in self.metrics() if r["bench"] != bench]
        with self.metrics_path.open("w") as f:
            for r in keep + rows:
                f.write(json.dumps(r, default=str) + "\n")


def iter_runs() -> Iterator[Run]:
    if RUNS.exists():
        for d in sorted(RUNS.iterdir()):
            if (d / "meta.json").exists():
                yield Run(d.name)


def find_run(spec: str) -> Run:
    """Accept a full run id, a unique prefix, or a model key (-> that model's latest run)."""
    runs = list(iter_runs())
    exact = [r for r in runs if r.id == spec]
    if exact:
        return exact[0]
    pref = [r for r in runs if r.id.startswith(spec)]
    if len(pref) == 1:
        return pref[0]
    by_model = [r for r in runs if r.meta().get("model_key") == spec]
    if by_model:
        return by_model[-1]
    raise SystemExit(f"no unique run matches {spec!r}")
