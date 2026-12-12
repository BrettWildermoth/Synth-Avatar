"""`synth face`: the LivePortrait avatar window (phase 5). Run from app/face/.venv.

  synth face [--top/--no-top] [--windowed]      keys as the sprite window: Esc quit · T always-on-top · B border · drag
  synth face --bench 150 [--out face.png]       headless: time the states (idle live, idle cached, speaking, happy),
                                                 write a strip of stills; no bus, no window

~/.synth/face.json: pos / top / borderless (remembered), lp_repo, engine, template (model locations, see rig.py
DEFAULT_PATHS) and moods {name: {gain, source}} (driver.DEFAULT_MOODS). Bus client, Look and caption drawing are
the sprite window's.
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np

from ..bus import HOST, PORT
from ..window import BusClient, draw_caption
from .driver import FPS, DEFAULT_MOODS, Driver, Params

log = logging.getLogger("synth.face")
CFG = Path.home() / ".synth" / "face.json"


def load_cfg() -> dict:
    try:
        return json.loads(CFG.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_cfg(d: dict) -> None:
    CFG.parent.mkdir(parents=True, exist_ok=True)
    CFG.write_text(json.dumps(d, indent=1), encoding="utf-8")


def build(cfg: dict):
    """Rig + Driver from the config; logs the load times."""
    from .rig import Rig
    moods = {**DEFAULT_MOODS, **cfg.get("moods", {})}
    paths = {k: cfg[k] for k in ("lp_repo", "engine", "template") if k in cfg}
    rig = Rig(moods, paths)
    drv = Driver(moods, sources={m for m in moods if moods[m].get("source") and m in rig.sources}, n_template=rig.n_template)
    ls = rig.load_s
    log.info("loaded in %.1f s (models %.1f, sources %.1f, template %.1f, engine %.1f); sources %s; loop %d frames",
             ls["total"], ls["models"], ls["sources"], ls["template"], ls["engine"], ", ".join(rig.sources), drv.n)
    return rig, drv


class Stats:
    """fps / live-vs-cached / render ms over a window, logged every `every` s."""

    def __init__(self, every: float = 10.0):
        self.every, self.t0, self.n, self.live, self.ms = every, time.perf_counter(), 0, 0, []

    def add(self, ms: float, cached: bool) -> str | None:
        self.n += 1
        self.live += 0 if cached else 1
        self.ms.append(ms)
        dt = time.perf_counter() - self.t0
        if dt < self.every:
            return None
        line = (f"{self.n / dt:.1f} fps, live {100 * self.live / max(1, self.n):.0f} %, "
                f"frame {np.median(self.ms):.1f} ms median / {max(self.ms):.0f} max")
        self.__init__(self.every)
        return line


def run(top: bool | None = None, borderless: bool | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    cfg = load_cfg()
    top = cfg.get("top", True) if top is None else top
    borderless = cfg.get("borderless", True) if borderless is None else borderless
    rig, drv = build(cfg)
    client = BusClient(drv, f"ws://{HOST}:{PORT}")
    client.start()
    import pygame
    pygame.init()
    kwargs = dict(borderless=borderless, always_on_top=top)
    if "pos" in cfg:
        kwargs["position"] = tuple(cfg["pos"])
    win = pygame.Window("Synth", (480, 800), **kwargs)
    surf = win.get_surface()
    font = pygame.font.SysFont("segoeui,arial", 20)
    clock = pygame.time.Clock()
    stats = Stats()
    drag = None
    running = True
    for _ in range(5):                                              # warm-up
        rig.composite(rig.frame(Params(t=0.0, index=0)), Params(t=0.0, index=0))
    rig.sync()
    log.info("ready")
    while running and not client.quit:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                running = False
            elif e.type == pygame.KEYDOWN and e.key == pygame.K_t:
                top = not top
                win.always_on_top = top
            elif e.type == pygame.KEYDOWN and e.key == pygame.K_b:
                borderless = not borderless
                win.borderless = borderless
            elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                drag = e.pos
            elif e.type == pygame.MOUSEBUTTONUP and e.button == 1:
                drag = None
            elif e.type == pygame.MOUSEMOTION and drag is not None:
                x, y = win.position
                win.position = (x + e.pos[0] - drag[0], y + e.pos[1] - drag[1])
        now = time.time()
        p = drv.params(client.snapshot(), now)
        t0 = time.perf_counter()
        cached = p.cacheable and p.index in rig.cache
        img = rig.composite(rig.frame(p), p)
        ms = (time.perf_counter() - t0) * 1000
        surf.blit(pygame.image.frombuffer(img.tobytes(), (img.shape[1], img.shape[0]), "RGB"), (0, 0))
        if p.caption:
            draw_caption(pygame, surf, font, p.caption, p.caption_alpha)
        if not client.connected:
            surf.blit(font.render("bus not connected", True, (255, 120, 120)), (12, 10))
        win.flip()
        line = stats.add(ms, cached)
        if line:
            log.info("%s, cache %d/%d", line, len(rig.cache), drv.n)
        clock.tick(FPS)
    save_cfg({**cfg, "pos": list(win.position), "top": top, "borderless": borderless})
    win.destroy()
    pygame.quit()
    log.info("closed")


def bench(n: int = 150, out: str | None = None) -> dict:
    """Headless timing of the states; optionally a strip of stills (idle, speaking 'ah', speaking wide, happy idle,
    happy speaking, thinking)."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    cfg = load_cfg()
    rig, drv = build(cfg)
    res = {"load_s": rig.load_s}
    scenes = {
        "idle live": ({"state": "idle"}, 0.0),
        "idle cached": ({"state": "idle"}, 0.0),
        "speaking": ({"state": "speaking", "speaking": "u"}, 0.6),
        "happy idle": ({"state": "idle", "emotion": "happy"}, 0.0),
        "happy speaking": ({"state": "speaking", "speaking": "u", "emotion": "happy"}, 0.6),
    }
    t = 1000.0
    for name, (snap, level) in scenes.items():
        ms = []
        if name == "idle cached":                                   # fill the loop cache first
            while len(rig.cache) < drv.n:
                t += 1 / FPS
                p = drv.params(snap, t)
                rig.composite(rig.frame(p), p)
        for i in range(n):
            t += 1 / FPS
            if level:
                drv.mouth(level * (0.5 + 0.5 * np.sin(i / 3)), t, 0.5 * np.sin(i / 7))
            p = drv.params(snap, t)
            t0 = time.perf_counter()
            rig.composite(rig.frame(p), p)
            rig.sync()
            ms.append((time.perf_counter() - t0) * 1000)
        ms = ms[5:]
        res[name] = dict(median=float(np.median(ms)), max=float(max(ms)), fps=float(1000 / np.mean(ms)),
                         cache=len(rig.cache))
        log.info("%-15s %.1f ms median, %.1f max, %.1f fps (cache %d)", name, res[name]["median"], res[name]["max"],
                 res[name]["fps"], len(rig.cache))
    if out:
        from PIL import Image
        stills = []
        for name, (snap, level) in list(scenes.items()) + [("thinking", ({"state": "thinking"}, 0.0))]:
            drv2 = Driver(drv.moods, drv.sources, rig.n_template, t0=0.0)
            for k, (lvl, sh) in enumerate(((0.0, 0.0), (level, 0.0), (level, 0.8))):
                if name.startswith("idle") and k:
                    continue
                if not level and k:
                    continue
                tt = 2.0 + k
                drv2.mouth(lvl, tt, sh)
                p = drv2.params(snap, tt)
                p.fade_from, p.fade_mix = None, 1.0
                stills.append(rig.composite(rig.frame(p), p))
        Image.fromarray(np.concatenate(stills, 1)).save(out)
        res["out"] = out
    return res
