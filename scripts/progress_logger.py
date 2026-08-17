#!/usr/bin/env python3
"""
Progress Logger for benchmark sub-tasks.

Tracks per-sub-benchmark progress.
Used by run_all_benchmarks.py for orchestration.

Usage:
    logger = ProgressLogger(name="HELMET citation", progress_interval=300)
    logger.start()
    # ... run sub-benchmark, call logger.update() to reset stuck timer ...
    result = logger.stop()
    print(result)  # {"name": "HELMET citation", "status": "completed", "duration": 123.4}
"""

import time
from datetime import datetime


class ProgressLogger:
    """Track progress of a single benchmark sub-task."""

    def __init__(self, name, progress_interval=300):
        """
        Args:
            name: Human-readable name (e.g., "HELMET citation")
            progress_interval: Seconds between progress updates (default 300 = 5 min)
        """
        self.name = name
        self.progress_interval = progress_interval
        self.start_time = None
        self.end_time = None
        self.last_progress_time = None
        self.status = "pending"  # pending | running | completed | failed
        self.error_message = None
        self._running = False

    def start(self):
        """Mark sub-benchmark as started."""
        self.start_time = time.time()
        self.last_progress_time = self.start_time
        self.status = "running"
        self._running = True
        return self

    def update(self, message=""):
        """Called when sub-benchmark makes progress (resets stuck timer)."""
        self.last_progress_time = time.time()

    def stop(self, success=True, error_message=None):
        """Mark sub-benchmark as done."""
        self.end_time = time.time()
        self.status = "completed" if success else "failed"
        self.error_message = error_message
        self._running = False
        return self.result()

    def result(self):
        """Return structured result dict."""
        duration = 0
        if self.start_time and self.end_time:
            duration = self.end_time - self.start_time
        elif self.start_time:
            duration = time.time() - self.start_time

        return {
            "name": self.name,
            "status": self.status,
            "duration": round(duration, 1),
            "error": self.error_message,
        }

    def __str__(self):
        """Human-readable status string."""
        if self.status == "pending":
            return f"[{self.name}] PENDING"
        if self.status == "running":
            elapsed = time.time() - self.start_time if self.start_time else 0
            return f"[{self.name}] RUNNING ({int(elapsed)}s elapsed)"
        if self.status == "completed":
            return f"[{self.name}] COMPLETED ({self.result()['duration']}s)"
        if self.status == "failed":
            return f"[{self.name}] FAILED - {self.error_message}"
        return f"[{self.name}] UNKNOWN"