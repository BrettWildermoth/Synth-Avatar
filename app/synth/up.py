"""`synth up`: call mode from one terminal (phase 4 follow-up).

  app\\.venv\\Scripts\\synth up                 bus (if needed) + window + voice + call + ears + transcript console
  ... up --windows                              each service in its own console window instead of one prefixed log
  ... up --no-window --no-transcript            leave pieces out

One terminal: every child's output is prefixed `[voice ]`, `[call  ]`, `[ears  ]`, `[window]`; transcript lines are
left bare so the conversation stays readable. Ctrl-C stops everything. A child that exits is reported and restarted
once, so a failed Kokoro or Whisper load shows up instead of a silent gap. The ears run from their own venv
(app/ears/.venv, CUDA 12 wheels); `~/.synth/up.json` may override `ears` (path to that venv's synth.exe) and `skip`.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import IO

CFG = Path.home() / ".synth" / "up.json"
SERVICES = ("window", "voice", "call", "ears", "transcript")
WIDTH = max(len(s) for s in SERVICES if s != "transcript")


def ears_exe() -> Path:
    name = "synth.exe" if sys.platform == "win32" else "synth"
    return Path(__file__).resolve().parents[1] / "ears" / ".venv" / ("Scripts" if sys.platform == "win32" else "bin") / name


def config() -> dict:
    cfg = {"ears": None, "skip": []}
    try:
        cfg.update(json.loads(CFG.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        pass
    return cfg


def commands(skip: tuple[str, ...] | list[str] = (), ears: str | Path | None = None,
             exe: str = sys.executable) -> dict[str, list[str]]:
    """name -> argv for each service not in `skip`, in start order."""
    me = [exe, "-m", "synth.cli"]
    all_ = {
        "window": me + ["window"],
        "voice": me + ["voice"],
        "call": me + ["call"],
        "ears": [str(ears or ears_exe()), "ears"],
        "transcript": me + ["console", "--transcript"],
    }
    return {k: v for k, v in all_.items() if k not in skip}


def prefix(name: str, line: str) -> str:
    return line if name == "transcript" else f"[{name:<{WIDTH}}] {line}"


def _pump(name: str, pipe: IO[str], out: IO[str]) -> None:
    for line in pipe:
        out.write(prefix(name, line.rstrip("\r\n")) + "\n")
        out.flush()
    pipe.close()


def run(cmds: dict[str, list[str]], windows: bool = False, restarts: int = 1, out: IO[str] = sys.stdout) -> None:
    """Start every command, keep them running until Ctrl-C (or until all have exited past their restart budget)."""
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    left = dict.fromkeys(cmds, restarts)
    procs: dict[str, subprocess.Popen] = {}

    def start(name: str) -> None:
        argv = cmds[name]
        if not Path(argv[0]).exists() and not any(Path(p, argv[0]).exists() for p in os.environ.get("PATH", "").split(os.pathsep)):
            out.write(f"[{name}] not found: {argv[0]}  (ears: cd app/ears && uv sync)\n")
            out.flush()
            return
        if windows:
            flags = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
            procs[name] = subprocess.Popen(argv, env=env, creationflags=flags)
        else:
            p = subprocess.Popen(argv, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                 encoding="utf-8", errors="replace", bufsize=1)
            procs[name] = p
            threading.Thread(target=_pump, args=(name, p.stdout, out), daemon=True, name=f"synth-up-{name}").start()

    for name in cmds:
        start(name)
    try:
        while procs:
            time.sleep(0.25)
            for name, p in list(procs.items()):
                code = p.poll()
                if code is None:
                    continue
                del procs[name]
                if left[name] > 0:
                    left[name] -= 1
                    out.write(f"[{name}] exited ({code}); restarting\n")
                    start(name)
                else:
                    out.write(f"[{name}] exited ({code})\n")
                out.flush()
    except KeyboardInterrupt:
        out.write("\nstopping\n")
    finally:
        for p in procs.values():
            if p.poll() is None:
                p.terminate()
        for p in procs.values():
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()


def main(windows: bool = False, skip: tuple[str, ...] = ()) -> None:
    from .bus import ensure_running
    cfg = config()
    if not ensure_running():
        raise SystemExit("bus not running and could not be started")
    cmds = commands(tuple(skip) + tuple(cfg["skip"]), cfg["ears"])
    print("synth up:", ", ".join(cmds), "(Ctrl-C stops all)", flush=True)
    run(cmds, windows=windows)
