"""Quiet hours and the long-idle nap (D41, the last phase 7 item): the spec's `sleeping` state = "long idle / quiet hours".

Lives in the bus (always up, owns the snapshot). `Keeper` is pure: `observe(ev, snap)` for every event the bus
publishes, `tick(now, snap)` every few seconds; both return the events to publish (source "bus", `by: "quiet"`).

Quiet hours (`~/.synth/quiet.json`: enabled, from "22:00", to "07:00", idle_minutes 20):
  enter   -> mute true, listen false, state sleeping. Hook / MCP states arriving meanwhile are turned into sleeping.
  Brett   -> `listen true` (a tap of Right Ctrl), a `heard` or `state listening` wakes her: unmute (unless the mute was
             his own, set before the window), ears open, idle; she stays awake until the next window starts.
  exit    -> mute false (same rule), listen true, state idle.
  `quiet` {on} event: `synth send quiet off` disables the schedule (and wakes her), `on` re-enables it.
Nap: outside quiet hours, `idle_minutes` with no heard / say / state change / session / speech -> state sleeping; ears
stay open and nothing is muted, so the next event of those kinds wakes her (state idle if it did not bring a state).
Eyes (D48): `presence` present=false for `away_minutes` -> the same nap; present=true wakes her and counts as
activity (no idle nap while Brett sits at the desk). Presence does nothing during quiet hours.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from .events import make

CFG = Path.home() / ".synth" / "quiet.json"
DEFAULTS = {"enabled": True, "from": "22:00", "to": "07:00", "idle_minutes": 20, "away_minutes": 5}
ACTIVITY = ("heard", "say", "session", "speech", "gesture", "dance")
BY = "quiet"


def config() -> dict:
    cfg = dict(DEFAULTS)
    try:
        cfg.update(json.loads(CFG.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        pass
    return cfg


def _minutes(hhmm: str) -> int:
    h, m = str(hhmm).split(":")
    return int(h) * 60 + int(m)


class Keeper:
    def __init__(self, cfg: dict | None = None, now: float | None = None):
        c = {**DEFAULTS, **(cfg or {})}
        self.enabled = bool(c["enabled"])
        self.start, self.end = _minutes(c["from"]), _minutes(c["to"])
        self.idle_s = float(c["idle_minutes"]) * 60
        self.away_s = float(c["away_minutes"]) * 60                  # D48: away from the desk this long -> nap
        self.away_since: float | None = None
        self.quiet = False                                           # inside the window and enforcing it
        self.napping = False
        self.awake_override = False                                  # Brett woke her inside the window
        self.hand_muted = False                                      # the mute was his, not ours: keep it on exit
        self.last_activity = time.time() if now is None else now

    # -- state -------------------------------------------------------------------------------------------------------
    @property
    def asleep(self) -> str | None:
        return "quiet" if self.quiet else ("nap" if self.napping else None)

    def in_window(self, now: float) -> bool:
        if not self.enabled or self.start == self.end:
            return False
        t = time.localtime(now)
        m = t.tm_hour * 60 + t.tm_min
        if self.start < self.end:
            return self.start <= m < self.end
        return m >= self.start or m < self.end                       # wraps midnight

    @staticmethod
    def _own(ev: dict) -> bool:
        return ev.get("by") == BY

    def _ev(self, type: str, **f) -> dict:
        return make(type, "bus", by=BY, **f)

    # -- the bus calls these ---------------------------------------------------------------------------------------
    def filter(self, ev: dict) -> dict:
        """While quiet, a state from the hooks / MCP keeps her asleep (Brett's own listening passes: it wakes her)."""
        if self.quiet and ev.get("type") == "state" and not self._own(ev) and ev.get("state") != "sleeping" \
                and ev.get("state") != "listening":
            ev = {**ev, "state": "sleeping", "detail": ev.get("detail")}
        return ev

    def observe(self, ev: dict, snap, now: float | None = None) -> list[dict]:
        """Called after the bus applied `ev` to the snapshot. Returns follow-up events."""
        now = time.time() if now is None else now
        t = ev.get("type")
        out: list[dict] = []
        if self._own(ev):
            return out
        if t == "quiet":
            self.enabled = bool(ev["on"])
            if not self.enabled and self.quiet:
                out += self._wake(snap, now)
            return out
        if t == "mute":
            self.hand_muted = bool(ev["muted"])
            return out
        woke_by_brett = (t == "listen" and ev.get("open")) or t == "heard" or (t == "state" and ev.get("state") == "listening")
        if self.quiet:
            if woke_by_brett:
                self.awake_override = True
                out += self._wake(snap, now, keep_state=t != "listen")
            return out
        if t == "presence":                                          # the eyes (D48)
            present = ev.get("present")
            if present is False:
                if self.away_since is None:
                    self.away_since = now
                return out
            self.away_since = None
            if present:                                              # at the desk: no idle nap while he sits there
                self.last_activity = now
                if self.napping:
                    self.napping = False
                    out.append(self._ev("state", state="idle"))
            return out
        if t in ACTIVITY or (t == "state" and ev.get("state") != "sleeping") or (t == "listen" and ev.get("open")):
            self.last_activity = now
            if self.napping:
                self.napping = False
                if t != "state":
                    out.append(self._ev("state", state="idle"))
        return out

    def tick(self, now: float, snap) -> list[dict]:
        out: list[dict] = []
        inside = self.in_window(now)
        if not inside:
            self.awake_override = False
        if inside and not self.quiet and not self.awake_override:
            self.quiet, self.napping = True, False
            self.hand_muted = bool(getattr(snap, "muted", False))
            out += [self._ev("mute", muted=True), self._ev("listen", open=False), self._ev("state", state="sleeping")]
        elif self.quiet and not inside:
            out += self._wake(snap, now)
        elif not self.quiet and not self.napping and self.away_s > 0 and self.away_since is not None \
                and now - self.away_since >= self.away_s:
            self.napping = True                                      # nobody at the desk (D48)
            out.append(self._ev("state", state="sleeping"))
        elif not self.quiet and not self.napping and self.idle_s > 0 and now - self.last_activity >= self.idle_s \
                and getattr(snap, "state", "idle") == "idle":
            self.napping = True
            out.append(self._ev("state", state="sleeping"))
        return out

    def _wake(self, snap, now: float, keep_state: bool = False) -> list[dict]:
        self.quiet = False
        self.last_activity = now
        out = []
        if not self.hand_muted:
            out.append(self._ev("mute", muted=False))
        if not getattr(snap, "ears_open", True):
            out.append(self._ev("listen", open=True))
        if not keep_state:
            out.append(self._ev("state", state="idle"))
        return out
