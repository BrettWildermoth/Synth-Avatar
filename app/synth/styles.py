"""Dance styles: which looping clip suits the music (D44).

The clips live in the robot project (`app/robot/mocap_clips.json`, retargeted from motion capture by
`tools/robot/retarget.py`) plus the hand-made `dance` of gestures.gd. Each dance carries its native tempo, an energy
figure (0..1, how lively the source motion is) and `auto` (False = only on request: a dance that belongs to one song).

A clip is authored at one move per half second and played at `live bpm / 120 x mult(...)`; `mult` lets it run in half
or double time when that is closer to the tempo it was captured at (mocap stretched far looks like slow motion).
`Chooser` picks for the music listener: the best fit of tempo and energy, held for a few phrases, rotated among the
clips that fit about as well, changed early when the music changes section. The robot window does the switch on a
phrase boundary (main.gd).
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

CLIPS = Path(__file__).resolve().parents[1] / "robot" / "mocap_clips.json"
DEFAULT = "dance"                                        # the hand-made clip in gestures.gd
BUILTIN = {DEFAULT: {"bpm": 120.0, "energy": 0.4, "auto": True, "about": "the hand-made robot dance"}}
MULTS = (1.0, 0.5, 2.0)                                  # in order of preference on a tie


def _meta() -> dict:
    """The clip file's metadata, re-read when the file changes: a running bus then accepts a clip built after it
    started (the robot window itself still loads its clips at start)."""
    try:
        return _read(CLIPS.stat().st_mtime_ns)
    except OSError:
        return {}


@lru_cache(maxsize=1)
def _read(_mtime: int) -> dict:
    try:
        d = json.loads(CLIPS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {n: {k: v for k, v in c.items() if k != "tracks"} for n, c in d.items() if isinstance(c, dict)}


def dances() -> dict[str, dict]:
    """Every dance style: name -> {bpm, energy, auto, about}."""
    out = dict(BUILTIN)
    out.update({n: c for n, c in _meta().items() if c.get("kind") == "dance"})
    return out


def shots(kind: str | None = None) -> list[str]:
    """Mocap one-shot clips; kind 'idle' or 'talk', None = all."""
    return [n for n, c in _meta().items() if c.get("kind") in ("idle", "talk") and kind in (None, c.get("kind"))]


def mult(bpm: float, native: float) -> float:
    """Half, normal or double time: whichever plays the clip closest to its native tempo."""
    if native <= 0:
        return 1.0
    return min(MULTS, key=lambda m: round(abs(math.log2(bpm * m / native)), 6))


def cost(bpm: float, energy: float, clip: dict) -> float:
    """How badly a clip suits the music: 0 = perfect. Half an octave of stretch costs 1, as does a full swing of energy."""
    native = float(clip.get("bpm", 120.0))
    stretch = abs(math.log2(bpm * mult(bpm, native) / native))
    return stretch / 0.5 + abs(energy - float(clip.get("energy", 0.4)))


class Chooser:
    """Pick a style for the music. `pick()` is called about once a second while the beat is locked."""

    def __init__(self, clips: dict[str, dict] | None = None, hold_beats: float = 32.0, min_beats: float = 16.0,
                 margin: float = 0.45):
        self.clips = {n: c for n, c in (clips if clips is not None else dances()).items() if c.get("auto", True)}
        self.hold_beats, self.min_beats, self.margin = hold_beats, min_beats, margin
        self.style: str | None = None
        self.beats = 0.0                                 # beats danced in the current style
        self.last_t: float | None = None
        self.recent: list[str] = []                      # styles before this one, newest last

    def reset(self) -> None:
        """The music stopped: the next lock starts from the best fit again."""
        self.style, self.beats, self.last_t = None, 0.0, None

    def ranked(self, bpm: float, energy: float) -> list[tuple[float, str]]:
        return sorted((cost(bpm, energy, c), n) for n, c in self.clips.items())

    def pick(self, bpm: float, energy: float, now: float, section: bool = False) -> str:
        if not self.clips:
            return DEFAULT
        if self.last_t is not None:
            self.beats += max(0.0, now - self.last_t) * bpm / 60.0
        self.last_t = now
        ranked = self.ranked(bpm, energy)
        best = ranked[0][0]
        fits = [n for c, n in ranked if c <= best + self.margin]
        if self.style is None:
            return self._set(fits[0])
        due = self.beats >= self.hold_beats or (section and self.beats >= self.min_beats)
        if self.style not in fits and self.beats >= self.min_beats:      # the music moved away from this style
            due = True
        if not due:
            return self.style
        others = [n for n in fits if n != self.style]
        if not others:
            self.beats = 0.0                             # nothing else fits: carry on, look again after a hold
            return self.style
        fresh = [n for n in others if n not in self.recent[-2:]]
        return self._set((fresh or others)[0])

    def _set(self, name: str) -> str:
        if self.style:
            self.recent = (self.recent + [self.style])[-4:]
        self.style, self.beats = name, 0.0
        return name
