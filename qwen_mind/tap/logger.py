"""Append-only JSONL logger for tapped exchanges.

One file per day: data/tap_YYYY-MM-DD.jsonl
Each record captures one OpenCode<->Qwen exchange, including Qwen's
reasoning trace and per-token top-k logprobs (the raw signal of
"how it thinks").
"""
import json
import time
from datetime import datetime, timedelta
from pathlib import Path

from . import config


class TapLogger:
    def __init__(self, data_dir: Path = None):
        self.data_dir = Path(data_dir) if data_dir else config.DATA_DIR
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._fh = None
        self._current_day = None
        self.request_count = 0
        self._last_prune = time.time()

    def _file_for(self, day_str: str) -> Path:
        return self.data_dir / f"tap_{day_str}.jsonl"

    def _rotate(self):
        day = datetime.now().strftime("%Y-%m-%d")
        if day != self._current_day:
            if self._fh is not None:
                self._fh.close()
            self._current_day = day
            self._fh = open(self._file_for(day), "a", buffering=1)

    def prune(self, now=None):
        """Delete files older than RETENTION_DAYS. Called lazily (~hourly)."""
        now = time.time() if now is None else now
        if now - self._last_prune < 3600:
            return
        self._last_prune = now
        cutoff = datetime.now() - timedelta(days=config.RETENTION_DAYS)
        for f in self.data_dir.glob("tap_*.jsonl"):
            try:
                day = f.stem.replace("tap_", "")
                if datetime.strptime(day, "%Y-%m-%d") < cutoff:
                    f.unlink()
            except ValueError:
                continue

    def write(self, record: dict):
        self._rotate()
        self.prune()
        self.request_count += 1
        record["n"] = self.request_count
        self._fh.write(json.dumps(record, ensure_ascii=False) + "\n")
