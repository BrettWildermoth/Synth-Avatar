"""`synth up`: call mode from one terminal (phase 4 follow-up).

  app\\.venv\\Scripts\\synth up                 bus (if needed) + face + voice + call + ears + transcript console
  ... up --windows                              each service in its own console window instead of one prefixed log
  ... up --sprite                               the phase 2 sprite window instead of the LivePortrait face
  ... up --no-window --no-transcript            leave pieces out

One terminal: every child's output is prefixed `[voice ]`, `[call  ]`, `[ears  ]`, `[window]`; transcript lines are
left bare so the conversation stays readable. **Esc** (in this terminal or in the avatar window), `q` or Ctrl-C stops
everything cleanly: a `shutdown` event goes on the bus, each service closes itself (the call core ends the Agent SDK
subprocess, the voice closes its stream, the ears release the key hook and the mic, the window saves its position) and
the launcher waits up to GRACE s before killing a straggler. The bus stays up (the MCP server shares it). A child that
exits on its own with an error is reported and restarted once, so a failed Kokoro or Whisper load shows up instead of a
silent gap. The ears run from their own venv (app/ears/.venv, CUDA 12 wheels); `~/.synth/up.json` may override `ears`
(path to that venv's synth.exe) and `skip`.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import IO, Callable

CFG = Path.home() / ".synth" / "up.json"
SERVICES = ("face", "window", "voice", "call", "ears", "transcript")
WIDTH = max(len(s) for s in SERVICES if s != "transcript")
GRACE = 5.0                                      # s to wait for a clean exit after `shutdown`
QUIT_ON = ("face", "window")                     # a clean exit (Esc in the window) of these stops everything
OWN_VENV = ("face", "ears")                      # services with their own venv under app/<name>/


def venv_exe(name: str) -> Path:
    exe = "synth.exe" if sys.platform == "win32" else "synth"
    return Path(__file__).resolve().parents[1] / name / ".venv" / ("Scripts" if sys.platform == "win32" else "bin") / exe


def ears_exe() -> Path:
    return venv_exe("ears")


def config() -> dict:
    cfg = {"ears": None, "face": None, "skip": []}
    try:
        cfg.update(json.loads(CFG.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        pass
    return cfg


def commands(skip: tuple[str, ...] | list[str] = (), ears: str | Path | None = None,
             exe: str = sys.executable, face: str | Path | None = None) -> dict[str, list[str]]:
    """name -> argv for each service not in `skip`, in start order. Default: the LivePortrait face; skip it and keep
    `window` for the sprite."""
    me = [exe, "-m", "synth.cli"]
    all_ = {
        "face": [str(face or venv_exe("face")), "face"],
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


def _quit_key_pressed() -> bool:
    """Esc or q typed in this terminal (Windows console only; silently never elsewhere or when not a tty)."""
    if sys.platform != "win32" or not sys.stdin.isatty():
        return False
    import msvcrt
    hit = False
    while msvcrt.kbhit():
        hit |= msvcrt.getwch() in ("\x1b", "q", "Q")
    return hit


def bus_shutdown() -> None:
    from .bus import post
    from .events import make
    try:
        post("/event", make("shutdown", "up"))
    except OSError:
        pass


def run(cmds: dict[str, list[str]], windows: bool = False, restarts: int = 1, out: IO[str] = sys.stdout,
        stop: Callable[[], None] = bus_shutdown, grace: float = GRACE, quit_on: tuple[str, ...] = QUIT_ON) -> None:
    """Start every command; run until Esc / q / Ctrl-C, a clean exit of a `quit_on` service, or until every child has
    exited past its restart budget. Then `stop()` (the bus `shutdown`), wait `grace` s, kill what is left."""
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    left = dict.fromkeys(cmds, restarts)
    procs: dict[str, subprocess.Popen] = {}
    new_group = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)   # Ctrl-C reaches the launcher, not the children

    def start(name: str) -> None:
        argv = cmds[name]
        if not Path(argv[0]).exists() and not any(Path(p, argv[0]).exists() for p in os.environ.get("PATH", "").split(os.pathsep)):
            hint = f"  ({name}: cd app/{name} && uv sync)" if name in OWN_VENV else ""
            out.write(f"[{name}] not found: {argv[0]}{hint}\n")
            out.flush()
            return
        if windows:
            flags = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
            procs[name] = subprocess.Popen(argv, env=env, creationflags=flags)
        else:
            p = subprocess.Popen(argv, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                 encoding="utf-8", errors="replace", bufsize=1, creationflags=new_group)
            procs[name] = p
            threading.Thread(target=_pump, args=(name, p.stdout, out), daemon=True, name=f"synth-up-{name}").start()

    for name in cmds:
        start(name)
    why = None
    try:
        while procs and why is None:
            time.sleep(0.25)
            if _quit_key_pressed():
                why = "Esc"
                break
            for name, p in list(procs.items()):
                code = p.poll()
                if code is None:
                    continue
                del procs[name]
                if code == 0 and name in quit_on:
                    why = f"{name} closed"
                    break
                if left[name] > 0 and code != 0:
                    left[name] -= 1
                    out.write(f"[{name}] exited ({code}); restarting\n")
                    start(name)
                else:
                    out.write(f"[{name}] exited ({code})\n")
                out.flush()
    except KeyboardInterrupt:
        why = "Ctrl-C"
    if procs:
        out.write(f"\n{why}: stopping {', '.join(procs)}\n")
        out.flush()
        stop()
        t0 = time.time()
        while procs and time.time() - t0 < grace:
            for name, p in list(procs.items()):
                if p.poll() is not None:
                    out.write(f"[{name}] stopped ({time.time() - t0:.1f} s)\n")
                    del procs[name]
            time.sleep(0.1)
        for name, p in procs.items():
            p.kill()
            out.write(f"[{name}] killed after {grace:.0f} s\n")
        out.flush()
    out.write("synth up: done\n")
    out.flush()


def main(windows: bool = False, skip: tuple[str, ...] = ()) -> None:
    from .bus import ensure_running
    cfg = config()
    if not ensure_running():
        raise SystemExit("bus not running and could not be started")
    skip = tuple(skip) + tuple(cfg["skip"])
    if "face" not in skip and "window" not in skip:
        skip += ("window",)
    cmds = commands(skip, cfg["ears"], face=cfg["face"])
    print("synth up:", ", ".join(cmds), "— Esc / q / Ctrl-C stops all", flush=True)
    run(cmds, windows=windows)
