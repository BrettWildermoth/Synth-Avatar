"""State machine: bus snapshot + time -> what the sprite window draws (docs/01-design-spec.md section 3.4).

Pure and testable: no pygame here. `Look.frame(snapshot, now)` returns a Frame; `mouth()` / `caption()` feed the
transient inputs that are not in the snapshot.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

CYAN = (80, 220, 255)
MOOD = {"happy": (255, 190, 80), "puzzled": (190, 120, 255), "concerned": (255, 140, 60)}
RED = (255, 60, 60)
BLINK_SEQ = (("halfblink", 0.04), ("blink", 0.08), ("halfblink", 0.04))
MOUTH_HOLD = 0.3                                # s without a mouth event -> closed
MOUTH_FLOOR, MOUTH_SPAN = 0.35, 0.50            # level -> opening: (level - floor) / span, clipped, ^MOUTH_GAMMA
MOUTH_GAMMA = 1.0                               # (Brett picked this "B" setting from a side-by-side, 2026-12-09)
MOUTH_SMOOTH_S = 0.04                           # one-pole on the drawn opening: avoids 30 Hz steps
OO_FULL, OO_NONE = -0.35, 0.0                   # shape <= -0.35 -> all "oo", >= 0 -> all "ah", blended between
OO_SMOOTH_S = 0.06                              # (a threshold flipped the lips 7 times a second)
FACE_FADE = 0.1                                 # s cross-fade when the face sprite changes (not for blinks)
CAPTION_FADE = 0.5


@dataclass
class Frame:
    face: str = "base"
    glow: tuple = CYAN
    gain: float = 0.7                           # 0..1 glow brightness
    chase: float | None = None                  # 0..1 phase of a light travelling down the piping, None = steady
    mouth_open: float = 0.0                     # 0 closed .. 1 fully open; the window cross-fades the mouth sprites
    mouth_oo: float = 0.0                       # 0 open "ah" .. 1 rounded "oo" at the top of the range
    face_prev: str | None = None                # fading from this face ...
    face_mix: float = 1.0                       # ... with this much of the new face (1 = done)
    caption: str | None = None
    caption_alpha: float = 0.0


class Look:
    def __init__(self, rng: random.Random | None = None):
        self.rng = rng or random.Random()
        self.next_blink = 0.0
        self.blink_start: float | None = None
        self.mouth_level, self.mouth_shape, self.mouth_at = 0.0, 0.0, -1e9
        self.open_drawn, self.oo_drawn, self.open_at = 0.0, 0.0, None
        self.last_face, self.fade_from, self.fade_at = None, None, -1e9
        self.captions: list[tuple[str, float]] = []   # (text, until)

    # -- transient inputs ------------------------------------------------------------------------------------------
    def mouth(self, level: float, now: float, shape: float = 0.0) -> None:
        self.mouth_level = max(0.0, min(1.0, level))
        self.mouth_shape = max(-1.0, min(1.0, shape))
        self.mouth_at = now

    def caption(self, text: str, ttl_s: float, now: float) -> None:
        self.captions = [(t, u) for t, u in self.captions if u > now] + [(text, now + ttl_s)]

    # -- frame -------------------------------------------------------------------------------------------------------
    def _blink_face(self, now: float) -> str | None:
        if self.blink_start is None:
            if self.next_blink == 0.0:
                self.next_blink = now + self.rng.uniform(3.0, 5.0)
            if now < self.next_blink:
                return None
            self.blink_start = now
        t = now - self.blink_start
        for name, dur in BLINK_SEQ:
            if t < dur:
                return name
            t -= dur
        self.blink_start, self.next_blink = None, now + self.rng.uniform(3.0, 5.0)
        return None

    def frame(self, snap: dict, now: float) -> Frame:
        st = snap.get("state", "idle")
        em = snap.get("emotion", "neutral")
        if snap.get("emotion_until") and now >= snap["emotion_until"]:
            em = "neutral"
        f = Frame()
        # face
        face = "thinking" if st in ("thinking", "working") else "base"
        if em in MOOD:
            face = em
        if st == "error":
            face = "concerned"
        speaking = st == "speaking" or snap.get("speaking")
        if speaking and (face in MOOD or face == "thinking"):
            face = f"{face}_talk"                                   # expression in the eyes, neutral mouth between words
        level = self.mouth_level if (speaking and now - self.mouth_at < MOUTH_HOLD) else 0.0
        target = max(0.0, min(1.0, (level - MOUTH_FLOOR) / MOUTH_SPAN)) ** MOUTH_GAMMA
        oo = max(0.0, min(1.0, (OO_NONE - self.mouth_shape) / (OO_NONE - OO_FULL)))
        if self.open_at is None or now - self.open_at > 1.0:
            self.open_drawn, self.oo_drawn = target, oo
        else:
            dt = now - self.open_at
            self.open_drawn += (1 - math.exp(-dt / MOUTH_SMOOTH_S)) * (target - self.open_drawn)
            self.oo_drawn += (1 - math.exp(-dt / OO_SMOOTH_S)) * (oo - self.oo_drawn)
        self.open_at = now
        f.mouth_open = self.open_drawn if self.open_drawn > 0.01 else 0.0
        f.mouth_oo = self.oo_drawn
        if st == "sleeping":
            face = "blink"
        else:
            b = self._blink_face(now)
            if b:
                face = b
        if face != self.last_face:                                   # cross-fade between expressions, not blinks
            if self.last_face is not None and face not in ("blink", "halfblink") and self.last_face not in ("blink", "halfblink"):
                self.fade_from, self.fade_at = self.last_face, now
            self.last_face = face
        mix = (now - self.fade_at) / FACE_FADE
        if self.fade_from is not None and mix < 1.0:
            f.face_prev, f.face_mix = self.fade_from, max(0.0, mix)
        f.face = face
        # piping
        if st == "error":
            f.glow, f.gain = RED, 0.75 + 0.25 * math.sin(now * 2 * math.pi / 0.8)
        elif st == "sleeping":
            f.glow, f.gain = CYAN, 0.15
        elif em in MOOD:
            f.glow, f.gain = MOOD[em], 0.9
        elif st == "listening":
            f.glow, f.gain = CYAN, 1.0
        elif st in ("thinking", "working"):
            period = 1.2 if st == "thinking" else 0.6
            f.glow, f.gain, f.chase = CYAN, 0.9, (now / period) % 1.0
        elif st == "speaking" or speaking:
            f.glow, f.gain = CYAN, 0.9
        else:                                                       # idle: slow pulse
            f.glow, f.gain = CYAN, 0.7 + 0.2 * math.sin(now * 2 * math.pi / 3.0)
        # caption: the most recent live one
        self.captions = [(t, u) for t, u in self.captions if u > now]
        if self.captions:
            text, until = self.captions[-1]
            f.caption, f.caption_alpha = text, min(1.0, (until - now) / CAPTION_FADE)
        return f


def say_ttl(text: str) -> float:
    """How long a spoken line stays on screen before the voice exists: ~ reading speed."""
    return 2.0 + len(text) / 15.0
