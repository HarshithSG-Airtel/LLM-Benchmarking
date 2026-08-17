import time
import sys

class BenchmarkProgress:
    """
    Tracks benchmark progress and prints status updates at regular intervals.
    Works in both interactive and piped/redirected modes.
    """
    
    def __init__(self, name, total=None, total_items=None, interval=120):
        """
        Args:
            name: Benchmark name for display (e.g., "GPQA", "HELMET")
            total: Total number of items to process
            total_items: Alias for total (for backward compatibility)
            interval: Seconds between status updates (default: 120 = 2 minutes)
        """
        self.name = name
        self.total = total if total is not None else total_items
        self.interval = interval
        self.last_print = time.time()
        self.count = 0
        self.start_time = time.time()
    
    def update(self, n=1):
        """Update progress counter and print if interval elapsed."""
        self.count += n
        now = time.time()
        elapsed = now - self.start_time
        
        if now - self.last_print >= self.interval:
            pct = (self.count / self.total * 100) if self.total and self.total > 0 else 0
            eta = ((elapsed / self.count) * (self.total - self.count)) if self.count > 0 and self.total > self.count else 0
            
            print(
                f"[{self.name}] {self.count}/{self.total} ({pct:.1f}%) | "
                f"Elapsed: {int(elapsed)}s | "
                f"ETA: {int(eta)}s",
                flush=True
            )
            self.last_print = now
    
    def get_status(self):
        """Get current status string without printing."""
        elapsed = time.time() - self.start_time
        pct = (self.count / self.total * 100) if self.total and self.total > 0 else 0
        eta = ((elapsed / self.count) * (self.total - self.count)) if self.count > 0 and self.total > self.count else 0
        return f"[{self.name}] {self.count}/{self.total} ({pct:.1f}%) | Elapsed: {int(elapsed)}s | ETA: {int(eta)}s"