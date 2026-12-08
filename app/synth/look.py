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
MOUTH_SMALL, MOUTH_OPEN = 0.15, 0.45           # mouth level thresholds
MOUTH_HOLD = 0.3                                # s without a mouth event -> closed
CAPTION_FADE = 0.5


@dataclass
class Frame:
    face: str = "base"
    glow: tuple = CYAN
    gain: float = 0.7                           # 0..1 glow brightness
    chase: float | None = None                  # 0..1 phase of a light travelling down the piping, None = steady
    caption: str | None = None
    caption_alpha: float = 0.0


class Look:
    def __init__(self, rng: random.Random | None = None):
        self.rng = rng or random.Random()
        self.next_blink = 0.0
        self.blink_start: float | None = None
        self.mouth_level, self.mouth_at = 0.0, -1e9
        self.oo = False
        self._was_open = False
        self.captions: list[tuple[str, float]] = []   # (text, until)

    # -- transient inputs ------------------------------------------------------------------------------------------
    def mouth(self, level: float, now: float) -> None:
        if level > MOUTH_OPEN and not self._was_open:
            self.oo = not self.oo                     # alternate ah / oo per loud syllable
        self._was_open = level > MOUTH_OPEN
        self.mouth_level, self.mouth_at = max(0.0, min(1.0, level)), now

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
        level = self.mouth_level if (speaking and now - self.mouth_at < MOUTH_HOLD) else 0.0
        if level > MOUTH_OPEN:
            face = "mouth_oo" if self.oo else "mouth_ah"
        elif level > MOUTH_SMALL:
            face = "mouth_small"
        if st == "sleeping":
            face = "blink"
        elif level <= MOUTH_SMALL:
            b = self._blink_face(now)
            if b:
                face = b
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
