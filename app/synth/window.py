"""The sprite avatar window (phase 2): pygame-ce, 480x800, borderless, draws the Look frame at 30 fps from the bus.

  synth window [--top/--no-top] [--windowed]      keys: Esc quit · T always-on-top · B border · drag to move
  synth render --state thinking --out x.png       headless still, for checking the look

Rendering per frame: plate (piping off) -> face sprite at the fixed face rectangle -> mouth overlay (RGBA, lower face,
cross-faded by the Look's opening) -> glow layer tinted by the state
(luminance x colour x gain x chase profile, additive) -> caption. ~8 ms per frame (numpy glow tint on 480x800), so 30 fps leaves headroom.
"""
from __future__ import annotations

import json
import math
import os
import threading
import time
from pathlib import Path

import numpy as np

from .assets import OUT as ASSETS
from .bus import HOST, PORT
from .events import Snapshot
from .look import Frame, Look, say_ttl

CFG = Path.home() / ".synth" / "window.json"
FPS = 30


class Renderer:
    """Draws a Frame onto a pygame Surface. Created after pygame is initialised."""

    def __init__(self, assets: Path = ASSETS):
        import pygame
        self.pg = pygame
        self.m = json.loads((assets / "manifest.json").read_text(encoding="utf-8"))
        self.size = tuple(self.m["size"])
        self.plate = pygame.image.load(str(assets / self.m["plate"])).convert()
        self.faces = {n: pygame.image.load(str(assets / "faces" / f"{n}.png")).convert() for n in self.m["faces"]}
        for n in self.m.get("overlays", ()):                                 # RGBA mouth overlays, lower face only
            self.faces[n] = pygame.image.load(str(assets / "faces" / f"{n}.png")).convert_alpha()
        self.rect = tuple(self.m["face_rect"])
        glow = np.asarray(pygame.surfarray.pixels3d(pygame.image.load(str(assets / self.m["glow"])).convert()), dtype=np.float32)
        self.lum = glow.max(2) / 255.0                                       # (W, H) in pygame's axis order
        self.rows = np.arange(self.size[1], dtype=np.float32) / self.size[1]  # 0 top .. 1 bottom
        self.font = pygame.font.SysFont("segoeui,arial", 20)
        self._glow_surf = pygame.Surface(self.size)

    def glow_surface(self, f: Frame):
        prof = np.full(self.size[1], f.gain, dtype=np.float32)
        if f.chase is not None:
            d = self.rows - f.chase
            prof *= 0.35 + 0.65 * np.exp(-(d * d) / (2 * 0.08 ** 2)) * 1.0
        col = np.asarray(f.glow, dtype=np.float32) / 255.0
        rgb = self.lum[:, :, None] * prof[None, :, None] * col[None, None, :] * 255.0
        self.pg.surfarray.blit_array(self._glow_surf, np.clip(rgb, 0, 255).astype(np.uint8))
        return self._glow_surf

    def draw(self, surf, f: Frame) -> None:
        surf.blit(self.plate, (0, 0))
        face = self.faces.get(f.face, self.faces["base"])
        if f.face_prev is not None and f.face_mix < 1.0:              # expression cross-fade
            surf.blit(self.faces.get(f.face_prev, self.faces["base"]), self.rect[:2])
            face.set_alpha(int(255 * f.face_mix))
            surf.blit(face, self.rect[:2])
            face.set_alpha(255)
        else:
            surf.blit(face, self.rect[:2])
        if f.mouth_open > 0:                                          # continuous mouth: closed -> small -> ah / oo
            small, ah, oo = self.faces["mouth_small"], self.faces["mouth_ah"], self.faces["mouth_oo"]
            if f.mouth_open < 0.5:
                small.set_alpha(int(255 * f.mouth_open / 0.5))
                surf.blit(small, self.rect[:2])
            else:
                small.set_alpha(255)
                surf.blit(small, self.rect[:2])
                a, w = (f.mouth_open - 0.5) / 0.5, f.mouth_oo         # wide = (1-w) ah + w oo, at strength a
                ah.set_alpha(int(255 * a * (1 - w) / max(1e-6, 1 - a * w)))
                surf.blit(ah, self.rect[:2])
                if w > 0:
                    oo.set_alpha(int(255 * a * w))
                    surf.blit(oo, self.rect[:2])
        surf.blit(self.glow_surface(f), (0, 0), special_flags=self.pg.BLEND_RGB_ADD)
        if f.caption:
            draw_caption(self.pg, surf, self.font, f.caption, f.caption_alpha)


def draw_caption(pg, surf, font, text: str, alpha: float) -> None:
    """Up to three wrapped lines in a translucent box at the bottom of `surf` (shared with the face window)."""
    W, H = surf.get_size()
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if font.size(t)[0] > W - 40 and cur:
            lines.append(cur)
            cur = w
        else:
            cur = t
    lines.append(cur)
    lines = lines[-3:]
    h = len(lines) * 26 + 16
    box = pg.Surface((W - 20, h), pg.SRCALPHA)
    box.fill((0, 0, 0, int(150 * alpha)))
    for i, l in enumerate(lines):
        img = font.render(l, True, (240, 244, 255))
        img.set_alpha(int(255 * alpha))
        box.blit(img, ((box.get_width() - img.get_width()) // 2, 8 + i * 26))
    surf.blit(box, (10, H - h - 14))


class BusClient(threading.Thread):
    """Keeps a Snapshot in step with the bus; feeds mouth levels and captions into the Look. Reconnects."""

    def __init__(self, look: Look, uri: str = f"ws://{HOST}:{PORT}"):
        super().__init__(daemon=True, name="synth-bus-client")
        self.look, self.uri = look, uri
        self.snap = Snapshot()
        self.lock = threading.Lock()
        self.connected = False
        self.quit = False                                             # `shutdown` from the bus (synth up, Esc)

    def run(self) -> None:
        from websockets.sync.client import connect
        while not self.quit:
            try:
                with connect(self.uri) as ws:
                    self.connected = True
                    for raw in ws:
                        self.handle(json.loads(raw), time.time())
            except Exception:
                pass
            self.connected = False
            time.sleep(2)

    def handle(self, ev: dict, now: float) -> None:
        t = ev.get("type")
        if t == "shutdown":
            self.quit = True
            return
        with self.lock:
            if t == "snapshot":
                s = Snapshot()
                for k, v in ev.items():
                    if hasattr(s, k) and k not in ("v", "type", "ts", "source"):
                        setattr(s, k, v)
                self.snap = s
            elif t == "mouth":
                self.look.mouth(float(ev["level"]), now, float(ev.get("shape", 0.0)))
            elif t == "say":
                self.look.caption(ev["text"], say_ttl(ev["text"]), now)
            elif t == "summary":
                self.look.caption(ev["text"], say_ttl(ev["text"]), now)
            elif t == "caption":
                self.look.caption(ev["text"], (ev.get("ttl_ms") or 5000) / 1000, now)
            else:
                try:
                    self.snap.apply(ev, now)
                except KeyError:
                    pass

    def snapshot(self) -> dict:
        with self.lock:
            return self.snap.current()


def _load_cfg() -> dict:
    try:
        return json.loads(CFG.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save_cfg(d: dict) -> None:
    CFG.parent.mkdir(parents=True, exist_ok=True)
    CFG.write_text(json.dumps(d), encoding="utf-8")


def run(top: bool | None = None, borderless: bool | None = None) -> None:
    import pygame
    pygame.init()
    cfg = _load_cfg()
    top = cfg.get("top", True) if top is None else top
    borderless = cfg.get("borderless", True) if borderless is None else borderless
    look = Look()
    client = BusClient(look)
    client.start()
    rend = None
    kwargs = dict(borderless=borderless, always_on_top=top)
    if "pos" in cfg:
        kwargs["position"] = tuple(cfg["pos"])
    win = pygame.Window("Synth", (480, 800), **kwargs)
    surf = win.get_surface()
    rend = Renderer()
    clock = pygame.time.Clock()
    drag = None
    running = True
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
        f = look.frame(client.snapshot(), now)
        rend.draw(surf, f)
        if not client.connected:
            img = rend.font.render("bus not connected", True, (255, 120, 120))
            surf.blit(img, (12, 10))
        win.flip()
        clock.tick(FPS)
    _save_cfg({"pos": list(win.position), "top": top, "borderless": borderless})
    win.destroy()
    pygame.quit()


def render_still(snap: dict, out: Path, now: float | None = None, look: Look | None = None) -> None:
    """Headless render of one frame (SDL dummy driver) for tests and look checks."""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import pygame
    pygame.init()
    pygame.display.set_mode((1, 1))
    rend = Renderer()
    f = (look or Look()).frame(snap, time.time() if now is None else now)
    surf = pygame.Surface(rend.size)
    rend.draw(surf, f)
    pygame.image.save(surf, str(out))
    pygame.quit()
