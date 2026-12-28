"""Active / idle attention and the dance gate (D47).

Brett's process (2026-12-19): PTT or "Hey Synth" -> active; in active mode every utterance is a prompt and the clock
restarts at the end of each answer; 30 s without a prompt -> idle; idle for 30 s with music playing -> dance.

Lives in the bus, next to the quiet Keeper. `Attention` is pure: `observe(ev, snap, now)` for every event the bus
publishes and `tick(now, snap)` once a second; both return the events to publish (a `mode` event, source "bus").
`allows_dance(now, snap)` is the gate the bus applies to the music listener's `dance` events (asked-for dances pass).

Config (`~/.synth/quiet.json`): active_s 30 (0 = idle as soon as he has answered), dance_idle_s 30 (0 = dance as soon
as he is idle). The ears read the mode from the snapshot and the `mode` events: in idle mode only the wake phrase or
a press of the key gets through. `synth send mode active|idle` forces it.
"""
from __future__ import annotations

import time

from .events import make

DEFAULTS = {"active_s": 30.0, "dance_idle_s": 30.0}
BUSY = ("listening", "thinking", "speaking")        # a prompt is being handled: the active clock waits
WAKES = ("interrupt", "heard")                       # a press of the key, or an utterance the ears let through
QUIET_RESETS = ("heard", "interrupt", "say", "speech", "session", "gesture", "dance", "state", "listen", "model")


class Attention:
    def __init__(self, cfg: dict | None = None, now: float | None = None):
        c = {**DEFAULTS, **(cfg or {})}
        self.active_s = float(c["active_s"])
        self.dance_idle_s = float(c["dance_idle_s"])
        now = time.time() if now is None else now
        self.active = False
        self.since = now                              # when the mode last changed
        self.last_prompt = now                        # last heard / press / end of an answer
        self.quiet_since = now                        # last event that was not the music listener's
        self.dance_ok: bool | None = None             # the gate's last answer (the bus logs each change)

    @property
    def mode(self) -> str:
        return "active" if self.active else "idle"

    def _ev(self, **f) -> dict:
        return make("mode", "bus", **f)

    @staticmethod
    def _busy(snap) -> bool:
        return getattr(snap, "state", "idle") in BUSY or bool(getattr(snap, "speaking", None))

    def observe(self, ev: dict, snap, now: float | None = None) -> list[dict]:
        """Called after the bus applied `ev` to the snapshot. Returns the mode event when the mode changed."""
        now = time.time() if now is None else now
        t = ev.get("type")
        src = ev.get("source")
        if t == "mode":
            if src != "bus":                          # forced from the CLI: take it, no echo
                self.active, self.since, self.last_prompt = ev.get("mode") == "active", now, now
            return []
        if src == "beat" or t in ("beat", "mouth", "snapshot"):
            return []                                 # music, mouth levels: not Brett, not Claude
        if t == "presence":                           # the eyes (D48): leaving the desk idles him at once
            if ev.get("present") is False and self.active:
                self.active, self.since = False, now
                return [self._ev(mode="idle")]
            return []
        if ev.get("by") == "quiet" and t == "state" and ev.get("state") == "sleeping":
            return []                                 # the nap / quiet hours falling: not activity either
        if t in QUIET_RESETS:
            self.quiet_since = now
        if t == "speech" and ev.get("phase") == "end":
            self.last_prompt = now                    # the answer is done: 30 s from here
        if t in WAKES:
            self.last_prompt = now
            if not self.active:
                self.active, self.since = True, now
                return [self._ev(mode="active")]
        return []

    def tick(self, now: float, snap) -> list[dict]:
        if not self.active:
            return []
        if self._busy(snap):
            self.last_prompt = now                    # thinking / speaking: the clock waits for the answer to end
            return []
        if now - self.last_prompt >= self.active_s:
            self.active, self.since = False, now
            return [self._ev(mode="idle")]
        return []

    def allows_dance(self, now: float, snap) -> bool:
        """May a dance from the music listener play now? Idle mode, state idle, awake, idle long enough."""
        ok = (not self.active and getattr(snap, "state", "idle") == "idle" and not getattr(snap, "asleep", None)
              and now - max(self.since, self.quiet_since) >= self.dance_idle_s)
        self.dance_ok = ok
        return ok

    def why(self, now: float, snap) -> str:
        """A short reason for the gate's answer, for the log."""
        if self.active:
            return "active"
        st = getattr(snap, "state", "idle")
        if st != "idle":
            return f"state {st}"
        if getattr(snap, "asleep", None):
            return "asleep"
        idle = now - max(self.since, self.quiet_since)
        return f"idle {idle:.0f} s" + ("" if idle >= self.dance_idle_s else f" of {self.dance_idle_s:.0f}")
