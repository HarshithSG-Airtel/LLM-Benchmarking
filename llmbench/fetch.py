"""Download every dataset the suite needs into CACHE (/mnt/tmp, wiped on reboot).

Idempotent: re-running only fetches what is missing. This is what scripts/restore_cache.sh
calls after a VM reboot. Total ~1 GB.
"""
from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

from llmbench.paths import DATA, REPO

HF_FILES = {
    # name: (repo_id, [files])
    "livecodebench": ("livecodebench/code_generation_lite", ["test5.jsonl", "test6.jsonl"]),
    "mmlu_pro": ("TIGER-Lab/MMLU-Pro", ["data/test-00000-of-00001.parquet"]),
    "aime_2025": ("MathArena/aime_2025", ["data/train-00000-of-00001.parquet"]),
    "aime_2026": ("MathArena/aime_2026", ["data/train-00000-of-00001.parquet"]),
    "ifeval": ("google/IFEval", ["ifeval_input_data.jsonl"]),
}
# GPQA ships password-protected inside the vendored repo (password published in gpqa/README.md)
GPQA_ZIP = REPO / "gpqa" / "dataset.zip"
GPQA_PASSWORD = b"deserted-untie-orchid"


def path(name: str, file: str) -> Path:
    return DATA / name / file


def fetch_hf(name: str) -> None:
    from huggingface_hub import hf_hub_download

    repo, files = HF_FILES[name]
    for f in files:
        dst = path(name, f)
        if dst.exists() and dst.stat().st_size > 0:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        print(f"  downloading {repo}/{f}", flush=True)
        tmp = hf_hub_download(repo_id=repo, filename=f, repo_type="dataset",
                              cache_dir=str(DATA / ".hf"))
        shutil.copyfile(tmp, dst)
    shutil.rmtree(DATA / ".hf", ignore_errors=True)   # don't keep a second copy


def fetch_gpqa() -> None:
    dst = DATA / "gpqa" / "gpqa_diamond.csv"
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(GPQA_ZIP) as z:
        name = next(n for n in z.namelist() if n.endswith("gpqa_diamond.csv"))
        dst.write_bytes(z.read(name, pwd=GPQA_PASSWORD))


def fetch_all(only: list[str] | None = None) -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    targets = only or (list(HF_FILES) + ["gpqa"])
    for t in targets:
        print(f"[fetch] {t}", flush=True)
        try:
            fetch_gpqa() if t == "gpqa" else fetch_hf(t)
        except Exception as e:  # keep going; report at the end
            print(f"  FAILED {t}: {e}", flush=True)
    print(f"[fetch] cache at {DATA}")
