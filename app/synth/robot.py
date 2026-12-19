"""`synth robot`: the avatar window (R2, D32) = the Godot project app/robot/ run by the Godot 4.8 exe in tools/godot/.

  synth robot                       the window (Esc quits; from `synth up` that stops every service)
  synth robot --screenshot out.png  write a PNG after 2 s and quit (no window interaction needed)
  synth robot --bench 300           print timings for 300 frames and quit
  synth robot --windowed --no-top   with a title bar, not always on top
  synth robot --fullscreen          start fullscreen (F toggles it; remembered in robot.json)
  synth robot --screenshot w.png --size 1920x1080 --scene moon   a still at the fullscreen framing

Godot loads the body (`assets/robot/synth.glb`) at runtime with GLTFDocument, so there is no editor import step: the
project folder needs only its scripts. Everything the window reads from the bus is handled in app/robot/bus.gd
(the same rules as the earlier windows), the Look table in look.gd, the screen face in face.gd.
Config ~/.synth/robot.json (written by the window): pos, top, borderless; optional godot (exe path), glb, bus, scene,
camera {distance, aim, height, fov}, idle_moves, dance_disco and dance_camera (D46: cut to the disco for a dance,
music-video camera while dancing; both default true).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parent
PROJECT = APP / "robot"
GLB = ROOT / "assets" / "robot" / "synth.glb"
BACKPLATES = ROOT / "assets" / "source" / "backplates"     # Gemini pictures behind the locations (D42)
GODOT_DIR = ROOT / "tools" / "godot"
CFG = Path.home() / ".synth" / "robot.json"


def load_cfg() -> dict:
    try:
        return json.loads(CFG.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def godot_exe(cfg: dict | None = None, godot_dir: Path = GODOT_DIR, env: dict | None = None) -> Path | None:
    """The Godot executable: `godot` in robot.json, else SYNTH_GODOT, else the console build in tools/godot/
    (its stdout reaches `synth up`), else any Godot exe there, else `godot` on PATH."""
    env = os.environ if env is None else env
    cfg = cfg or {}
    for cand in (cfg.get("godot"), env.get("SYNTH_GODOT")):
        if cand:
            return Path(cand)
    if godot_dir.is_dir():
        exes = sorted(godot_dir.glob("Godot_v*_console.exe")) or sorted(godot_dir.glob("Godot_v*.exe"))
        if exes:
            return exes[-1]
    for p in env.get("PATH", "").split(os.pathsep):
        for name in ("godot.exe", "godot"):
            if p and Path(p, name).exists():
                return Path(p, name)
    return None


def argv(exe: Path | str, glb: Path | str = GLB, project: Path = PROJECT, screenshot: str | None = None,
         bench: int | None = None, windowed: bool = False, top: bool | None = None, bus: str | None = None,
         demo: bool = False, state: str | None = None, emotion: str | None = None, gesture: str | None = None,
         at: float | None = None, scene: str | None = None, transcript: bool | None = None,
         backplates: bool | None = None, plates_dir: Path | str = BACKPLATES, fullscreen: bool = False,
         size: str | None = None, loop: str | None = None, bpm: float | None = None) -> list[str]:
    a = [str(exe), "--path", str(project), "--", f"--glb={glb}", f"--backplates={plates_dir}"]
    if fullscreen:
        a.append("--fullscreen")
    if size:
        a.append(f"--size={size}")
    if backplates is False:
        a.append("--no-backplates")
    if transcript is not None:
        a.append(f"--transcript={int(transcript)}")
    if demo:
        a.append("--demo")
    if loop:                                                         # preview a looping dance clip, no bus needed
        a += [f"--loop={loop}", f"--bpm={bpm or 120}"]
    for k, v in (("state", state), ("emotion", emotion), ("gesture", gesture), ("at", at), ("scene", scene)):
        if v is not None and (k != "at" or gesture):
            a.append(f"--{k}={v}")
    if screenshot:
        a.append(f"--screenshot={Path(screenshot).resolve()}")
    if bench:
        a.append(f"--bench={bench}")
    if windowed:
        a.append("--windowed")
    if top is False:
        a.append("--no-top")
    if bus:
        a.append(f"--bus={bus}")
    return a


def run(screenshot: str | None = None, bench: int | None = None, windowed: bool = False, top: bool | None = None,
        demo: bool = False, state: str | None = None, emotion: str | None = None, gesture: str | None = None,
        at: float | None = None, scene: str | None = None, transcript: bool | None = None,
        backplates: bool | None = None, fullscreen: bool = False, size: str | None = None,
        loop: str | None = None, bpm: float | None = None) -> int:
    cfg = load_cfg()
    exe = godot_exe(cfg)
    if exe is None or not Path(exe).exists():
        sys.exit(f"Godot not found (looked in {GODOT_DIR}, SYNTH_GODOT, PATH, robot.json 'godot'): download Godot 4.8 "
                 f"win64 from github.com/godotengine/godot/releases into tools/godot/")
    glb = Path(cfg.get("glb") or GLB)
    if not glb.exists():
        sys.exit(f"{glb} missing: cd tools/robot && .venv\\Scripts\\python build_synth.py --no-render")
    a = argv(exe, glb, screenshot=screenshot, bench=bench, windowed=windowed, top=top, bus=cfg.get("bus"), demo=demo,
             state=state, emotion=emotion, gesture=gesture, at=at, scene=scene, transcript=transcript, backplates=backplates,
             fullscreen=fullscreen, size=size, loop=loop, bpm=bpm)
    return subprocess.call(a)
