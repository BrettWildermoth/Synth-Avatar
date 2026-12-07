"""Shared spike helpers: timing, GPU logging, results output. Stdlib only.

Use from any spike venv:
    import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "common"))
    from bench import Timer, GpuLogger, stats, save_results
"""
from __future__ import annotations

import csv
import json
import platform
import statistics
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

GPU_FIELDS = [
    "memory.used", "memory.total", "utilization.gpu", "temperature.gpu",
    "power.draw", "clocks.sm", "clocks.mem", "pstate", "clocks_throttle_reasons.active",
]


def now() -> float:
    return time.perf_counter()


@dataclass
class Timer:
    """Named timestamps within one run: t.mark('stt_done'); t.deltas() -> ms since start."""
    t0: float = field(default_factory=now)
    marks: dict[str, float] = field(default_factory=dict)

    def mark(self, name: str) -> float:
        self.marks[name] = now()
        return self.marks[name]

    def deltas(self) -> dict[str, float]:
        return {k: (v - self.t0) * 1000.0 for k, v in self.marks.items()}


def stats(samples_ms: list[float]) -> dict[str, float]:
    s = sorted(samples_ms)
    if not s:
        return {}
    p90 = s[min(len(s) - 1, int(round(0.9 * (len(s) - 1))))]
    return {"n": len(s), "median": statistics.median(s), "p90": p90,
            "min": s[0], "max": s[-1], "mean": statistics.fmean(s)}


def run_bench(fn, n: int = 10, warmup: int = 2) -> dict[str, float]:
    """Call fn() warmup+n times; return stats of the timed calls in ms."""
    for _ in range(warmup):
        fn()
    out = []
    for _ in range(n):
        t = now(); fn(); out.append((now() - t) * 1000.0)
    return stats(out)


def gpu_snapshot() -> dict[str, str]:
    q = ",".join(GPU_FIELDS)
    r = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, check=True)
    return dict(zip(GPU_FIELDS, (v.strip() for v in r.stdout.strip().splitlines()[0].split(","))))


class GpuLogger:
    """Background nvidia-smi poller -> CSV. `with GpuLogger(path) as g: ...; g.peak_mib`."""

    def __init__(self, path: str | Path, interval_s: float = 0.25):
        self.path, self.interval = Path(path), interval_s
        self.peak_mib = 0.0
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", newline="") as f:
            w = csv.writer(f); w.writerow(["t_s", *GPU_FIELDS])
            t0 = now()
            while not self._stop.is_set():
                try:
                    s = gpu_snapshot()
                    w.writerow([f"{now() - t0:.2f}", *s.values()]); f.flush()
                    self.peak_mib = max(self.peak_mib, float(s["memory.used"]))
                except Exception as e:  # keep logging through transient failures
                    w.writerow([f"{now() - t0:.2f}", f"error: {e}"])
                self._stop.wait(self.interval)

    def __enter__(self):
        self._th.start(); return self

    def __exit__(self, *exc):
        self._stop.set(); self._th.join()


def environment() -> dict:
    env = {"python": platform.python_version(), "platform": platform.platform()}
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,power.limit",
                            "--format=csv,noheader"], capture_output=True, text=True)
        env["gpu"] = r.stdout.strip()
    except FileNotFoundError:
        env["gpu"] = "nvidia-smi not found"
    try:
        import torch  # type: ignore
        env["torch"] = torch.__version__
        env["torch_cuda"] = torch.version.cuda
        env["cudnn"] = torch.backends.cudnn.version()
    except Exception:
        pass
    try:
        from importlib.metadata import distributions
        env["packages"] = sorted(f"{d.metadata['Name']}=={d.version}" for d in distributions())
    except Exception:
        pass
    return env


def save_results(path: str | Path, results: dict) -> Path:
    """Write results + environment + idle GPU snapshot as JSON."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "environment": environment(),
               "gpu_at_save": _safe(gpu_snapshot), "results": results}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _safe(fn):
    try:
        return fn()
    except Exception as e:
        return f"error: {e}"


if __name__ == "__main__":
    # Self-test: environment, a GPU snapshot, and a 2 s logger run.
    print(json.dumps({k: v for k, v in environment().items() if k != "packages"}, indent=2))
    print(gpu_snapshot())
    with GpuLogger(Path(__file__).parent / "_selftest_gpu.csv") as g:
        time.sleep(2)
    print("peak MiB:", g.peak_mib, "| run_bench(sleep 10ms):", run_bench(lambda: time.sleep(0.01), n=5))
