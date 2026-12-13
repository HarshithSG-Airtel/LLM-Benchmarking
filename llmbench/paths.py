"""Where things live. Source + results are durable (repo on /); caches are disposable (/mnt/tmp)."""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PKG = REPO / "llmbench"
CONFIG = PKG / "config"
RESULTS = Path(os.environ.get("LLMBENCH_RESULTS", REPO / "results"))
# /mnt/tmp is wiped on VM reboot: only re-downloadable data goes here (see scripts/restore_cache.sh).
CACHE = Path(os.environ.get("LLMBENCH_CACHE", "/mnt/tmp/llmbench-cache"))
DATA = CACHE / "data"
