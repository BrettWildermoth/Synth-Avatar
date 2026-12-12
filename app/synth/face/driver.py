"""Pure per-frame driver for the LivePortrait face (phase 5): bus snapshot + mouth events + time -> Params.

No torch or pygame here, so it is tested in the app venv. The rig (rig.py) turns a Params into pixels.

Rules (the sprite Look's, carried over):
  head      the 'talking' motion template at 0.6x, ping-pong, indexed by wall time (dropped frames do not slow it)
  eyes      blinks on a fixed schedule over the loop (seeded, 3-5 s apart, 40/80/40 ms), so a frame is a pure
            function of its loop index and the neutral idle loop can be cached; sleeping = eyes closed
  mouth     D2 template mouth: `mouth` level (the voice's DAC-time vowel-band envelope) smoothed 40 ms, held 0.3 s,
            shape (-1 narrow .. +1 wide) smoothed 60 ms, a 1.5 deg nod on a 300 ms low-pass of the level
  mood      emotion / thinking / error -> a mood. Idle + the mood has its own source (happy, D27): that Gemini
            variant is the LivePortrait source, cross-faded in over 150 ms. Speaking, or no source: the base source
            plus the mood's upper-face keypoint delta (gain x ramp over 300 ms). Brett 2026-12-12: the Gemini happy
            art reads best, the exp x2 upper-only delta is good while talking, full-face deltas look mischievous.
  piping    glow colour / gain / chase and the caption come from the sprite Look unchanged
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from ..look import Look

FPS = 25
EYE_OPEN = 0.35                                 # retarget_eye target (spike D19)
BLINK = ((0.5, 1), (0.0, 2), (0.5, 1))          # (eye factor, frames) = 40 / 80 / 40 ms at 25 fps
LOOP_HALF = 200                                 # template frames used; the loop is the ping-pong (2 * half - 2)
MOUTH_HOLD = 0.3                                # s without a mouth event -> closed
MOUTH_SMOOTH_S, SHAPE_SMOOTH_S, NOD_SMOOTH_S = 0.04, 0.06, 0.3
NOD_DEG = 1.5
FADE_S = 0.15                                   # source cross-fade
MOOD_RAMP_S = 0.3                               # mood delta ramp in / out
DEFAULT_MOODS = {                               # gain on the measured exp delta (upper face); source = use the variant itself
    "happy": {"gain": 2.0, "source": True},
    "thinking": {"gain": 1.0, "source": False},
    "puzzled": {"gain": 1.0, "source": False},
    "concerned": {"gain": 1.0, "source": False},
}


def loop_len(template_frames: int, half: int = LOOP_HALF) -> int:
    h = min(template_frames, half)
    return max(1, 2 * h - 2)


def ping_pong(n_template: int, half: int = LOOP_HALF) -> list[int]:
    """Template frame for each loop index: 0..h-1 then h-2..1."""
    h = min(n_template, half)
    return list(range(h)) + list(range(h - 2, 0, -1))


def blink_schedule(n: int, seed: int = 0, gap: tuple[float, float] = (3.0, 5.0)) -> list[int]:
    """Loop indices where a blink starts: 3-5 s apart (seeded, fixed), none within the last 4 frames of the loop."""
    rng = random.Random(seed)
    out, i = [], int(rng.uniform(*gap) * FPS)
    while i < n - 4:
        out.append(i)
        i += int(rng.uniform(*gap) * FPS)
    return out


def blink_eye(index: int, starts: list[int]) -> float:
    """Eye-open factor (1 open .. 0 closed) at a loop index under the blink schedule."""
    for s in starts:
        d = index - s
        if 0 <= d < 4:
            for factor, frames in BLINK:
                if d < frames:
                    return factor
                d -= frames
    return 1.0


@dataclass
class Params:
    t: float                                    # s since start (body layer clock)
    index: int                                  # loop index (pose + blink schedule)
    eye: float = 1.0                            # x EYE_OPEN
    mouth: float = 0.0                          # D2 opening 0..1
    shape: float = 0.0                          # -1 narrow .. +1 wide
    nod: float = 0.0                            # 0..1
    source: str = "base"                        # LivePortrait source to render
    moods: dict = field(default_factory=dict)   # mood -> alpha on its upper-face delta (base source only)
    fade_from: str | None = None                # previous source during a cross-fade ...
    fade_mix: float = 1.0                       # ... with this much of the new one
    glow: tuple = (80, 220, 255)
    gain: float = 0.7
    chase: float | None = None
    caption: str | None = None
    caption_alpha: float = 0.0
    cacheable: bool = False                     # pure function of index: the neutral idle loop frame


class Driver:
    """Feed `mouth()` / `caption()` (the window's BusClient calls these) and ask `params(snapshot, now)` per frame."""

    def __init__(self, moods: dict | None = None, sources: set[str] | frozenset[str] = frozenset(),
                 n_template: int = LOOP_HALF, t0: float | None = None):
        self.moods = {k: dict(DEFAULT_MOODS.get(k, {"gain": 1.0, "source": False}), **v)
                      for k, v in (moods or DEFAULT_MOODS).items()}
        self.sources = set(sources)                 # mood names with a prepared LivePortrait source
        self.n = loop_len(n_template)
        self.blinks = blink_schedule(self.n)
        self.look = Look()
        self.t0 = t0
        self.level, self.shape_in, self.mouth_at = 0.0, 0.0, -1e9
        self.mouth_drawn, self.shape_drawn, self.nod_drawn, self.at = 0.0, 0.0, 0.0, None
        self.alpha = {m: 0.0 for m in self.moods}
        self.source, self.fade_from, self.fade_at = "base", None, -1e9

    # -- transient inputs ------------------------------------------------------------------------------------------
    def mouth(self, level: float, now: float, shape: float = 0.0) -> None:
        self.level = max(0.0, min(1.0, level))
        self.shape_in = max(-1.0, min(1.0, shape))
        self.mouth_at = now

    def caption(self, text: str, ttl_s: float, now: float) -> None:
        self.look.caption(text, ttl_s, now)

    # -- per frame ---------------------------------------------------------------------------------------------------
    @staticmethod
    def mood_of(snap: dict, now: float, moods: dict) -> tuple[str | None, bool]:
        """(mood or None, speaking) from a bus snapshot, the sprite Look's rules."""
        st = snap.get("state", "idle")
        em = snap.get("emotion", "neutral")
        if snap.get("emotion_until") and now >= snap["emotion_until"]:
            em = "neutral"
        mood = em if em in moods else None
        if mood is None and st in ("thinking", "working") and "thinking" in moods:
            mood = "thinking"
        if st == "error" and "concerned" in moods:
            mood = "concerned"
        return mood, bool(st == "speaking" or snap.get("speaking"))

    def params(self, snap: dict, now: float) -> Params:
        if self.t0 is None:
            self.t0 = now
        t = now - self.t0
        p = Params(t=t, index=int(math.floor(t * FPS + 1e-6)) % self.n)
        st = snap.get("state", "idle")
        mood, speaking = self.mood_of(snap, now, self.moods)
        dt = 0.0 if self.at is None else min(1.0, max(0.0, now - self.at))   # clamped: clock jumps, long stalls
        self.at = now
        # mouth
        level = self.level if (speaking and now - self.mouth_at < MOUTH_HOLD) else 0.0
        k = lambda tau: 1 - math.exp(-dt / tau) if dt else 1.0   # noqa: E731
        self.mouth_drawn += k(MOUTH_SMOOTH_S) * (level - self.mouth_drawn)
        self.shape_drawn += k(SHAPE_SMOOTH_S) * ((self.shape_in if level > 0 else 0.0) - self.shape_drawn)
        self.nod_drawn += k(NOD_SMOOTH_S) * (level - self.nod_drawn)
        p.mouth = self.mouth_drawn if self.mouth_drawn > 0.01 else 0.0
        p.shape = self.shape_drawn if abs(self.shape_drawn) > 0.01 else 0.0
        p.nod = self.nod_drawn if self.nod_drawn > 0.01 else 0.0
        # source and mood deltas
        want = mood if (mood and self.moods[mood]["source"] and mood in self.sources and not speaking) else "base"
        if want != self.source:
            self.fade_from, self.fade_at, self.source = self.source, now, want
        mix = (now - self.fade_at) / FADE_S
        if self.fade_from is not None and mix < 1.0 - 1e-6:
            p.fade_from, p.fade_mix = self.fade_from, max(0.0, mix)
        else:
            self.fade_from = None
        p.source = self.source
        step = dt / MOOD_RAMP_S if dt else 1.0
        for m, cfg in self.moods.items():
            target = cfg["gain"] if (m == mood and self.source == "base") else 0.0
            a = self.alpha[m]
            a = min(target, a + cfg["gain"] * step) if target > a else max(target, a - cfg["gain"] * step)
            self.alpha[m] = a
            if a > 1e-3:
                p.moods[m] = a
        # eyes
        p.eye = 0.0 if st == "sleeping" else blink_eye(p.index, self.blinks)
        # piping and caption from the sprite Look (its own face/mouth logic is unused here)
        f = self.look.frame(snap, now)
        p.glow, p.gain, p.chase, p.caption, p.caption_alpha = f.glow, f.gain, f.chase, f.caption, f.caption_alpha
        p.cacheable = (p.source == "base" and not p.moods and p.mouth == 0.0 and p.shape == 0.0 and p.nod == 0.0
                       and p.fade_from is None and st != "sleeping")
        return p
