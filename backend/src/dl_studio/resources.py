"""RAM and CPU sampler for training runs (Phase 24B).

A small background thread looks at this process every fraction of a second and remembers
the peak memory and the CPU use. psutil is optional: when it is not installed the summary
says "available: false" and the numbers are None, so training never fails because of it.
Only numbers about OUR OWN process are read.
"""
import os
import threading
import time

try:
    import psutil
except ImportError:  # the studio still works, only the benchmark numbers are missing
    psutil = None

MB = 1024 * 1024


class ResourceSampler:
    """Use as a context manager: with ResourceSampler() as sampler: ... sampler.summary()"""

    def __init__(self, interval_seconds: float = 0.2) -> None:
        self._interval = max(0.05, float(interval_seconds))
        self._process = psutil.Process(os.getpid()) if psutil is not None else None
        self._cores = (psutil.cpu_count(logical=True) or 1) if psutil is not None else 1
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._started = 0.0
        self._stopped = 0.0
        self._rss: list[int] = []
        self._cpu: list[float] = []
        self._start_rss: int | None = None

    @property
    def available(self) -> bool:
        return self._process is not None

    def _sample(self) -> None:
        try:
            self._rss.append(self._process.memory_info().rss)
            # percent of ONE core (can go above 100); divided by the cores below
            self._cpu.append(self._process.cpu_percent(interval=None))
        except Exception:  # a failed sample must never break training
            pass

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            self._sample()

    def __enter__(self) -> "ResourceSampler":
        self._started = time.perf_counter()
        if self._process is not None:
            try:
                self._start_rss = self._process.memory_info().rss
                self._process.cpu_percent(interval=None)  # the first call only sets the baseline
            except Exception:
                self._start_rss = None
            self._thread = threading.Thread(target=self._run, name="dl-resources", daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *_exc) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._process is not None:
            self._sample()  # one last look, so even a very short run has a number
        self._stopped = time.perf_counter()

    def summary(self, threads: int | None = None) -> dict:
        end = self._stopped or time.perf_counter()
        result: dict = {
            "available": self.available,
            "wall_seconds": round(end - self._started, 3),
            "threads": threads,
            "cpu_cores": self._cores,
            "samples": len(self._rss),
            "start_rss_mb": None,
            "peak_rss_mb": None,
            "avg_cpu_percent": None,
            "peak_cpu_percent": None,
        }
        if not self.available or not self._rss:
            return result
        if self._start_rss is not None:
            result["start_rss_mb"] = round(self._start_rss / MB, 1)
        result["peak_rss_mb"] = round(max(self._rss) / MB, 1)
        if self._cpu:
            # percent of the WHOLE machine (100 = every core busy)
            result["avg_cpu_percent"] = round(sum(self._cpu) / len(self._cpu) / self._cores, 1)
            result["peak_cpu_percent"] = round(max(self._cpu) / self._cores, 1)
        return result