import tracemalloc
import os
import platform

class MemoryTracker:
    def __init__(self):
        self.peak_mb = 0.0
        self.mode = None
        self._psutil = None
        self._resource = None

        try:
            import psutil
            self._psutil = psutil
            self.mode = "psutil"

        except Exception:
            try:
                import resource

                self._resource = resource
                self.mode = "resource"
            except Exception:
                self.mode = "tracemalloc"

    def start(self):
        if self.mode == "tracemalloc" and not tracemalloc.is_tracing():
            tracemalloc.start()

    def sample(self):
        rss_mb = None

        if self.mode == "psutil":
            try:
                process = self._psutil.Process(os.getpid())
                rss_mb = process.memory_info().rss/(1024 * 1024)
            except Exception:
                rss_mb = None
        elif self.mode == "resource":
            try:
                usage = self._resource.getrusage(self._resource.RUSAGE_SELF)
                rss = usage.ru_maxrss
                if platform.system() == "Darwin":
                    rss_mb = rss / (1024 * 1024)
                else:
                    rss_mb = rss / 1024
            except Exception:
                rss_mb = None
        else:
            current, peak = tracemalloc.get_traced_memory()
            rss_mb = peak / (1024 * 1024)

        if rss_mb is not None:
            self.peak_mb=max(self.peak_mb, rss_mb)

    def finish(self):
        if self.mode == "tracemalloc" and tracemalloc.is_tracing():
            tracemalloc.stop()