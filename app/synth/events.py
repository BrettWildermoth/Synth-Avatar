"""Event schema v0 (docs/01-design-spec.md section 4) and the bus snapshot.

Every event is a flat JSON object: {"v": 0, "type": ..., "ts": wall seconds, "source": who sent it, ...}.
Displays ignore unknown types. The latest `state` wins; `emotion` decays after `ttl_ms`; `mouth` is only valid
between speech start and end.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any

from .styles import dances, shots

V = 0
STATES = ("idle", "listening", "thinking", "working", "speaking", "happy", "puzzled", "concerned", "error", "sleeping")
EMOTIONS = ("neutral", "happy", "puzzled", "concerned")
GESTURES = ("wave", "nod", "shrug", "point", "bounce", "beat", "nod_small",   # robot clips (R3, D34)
            *shots())                                                         # + the mocap one-shots (idle, talk; D44)
SCENES = ("studio", "moon", "beach", "city", "office", "factory", "disco")    # robot locations (O10, D37)
MODELS = ("haiku", "sonnet", "opus")                                          # call-mode model switching (D39)
SOURCES = ("hook", "mcp", "core", "display", "cli", "bus")

# type -> required fields (beyond v / type / ts / source)
REQUIRED: dict[str, tuple[str, ...]] = {
    "state": ("state",),               # + optional ttl_ms (revert to idle), detail (e.g. tool name), session_id
    "emotion": ("emotion",),           # + ttl_ms
    "caption": ("text",),              # + ttl_ms
    "speech": ("phase", "utt_id"),     # phase start|end, + text on start
    "mouth": ("utt_id", "level"),      # level 0..1, 30-60 Hz while speaking; + shape, rms (the ears' echo reference)
    "mute": ("muted",),
    "say": ("text", "utt_id"),         # request to speak (MCP speak tool); the core turns it into speech events
    "notify": ("kind",),               # Claude Code Notification: kind = notification_type, + text
    "summary": ("text",),              # first sentence of Claude's last reply (Stop hook); spoken or not per config
    "session": ("phase",),             # Claude Code session start|end, + session_id, detail
    "snapshot": ("state",),            # bus -> new client: current snapshot
    "heard": ("text", "utt_id"),       # ears: what was said (+ ms); speaker + speaker_score (D49 B), voice_id of an
                                       # unrecognised voice (D49 C)
    "transcript": ("role", "text"),    # call core: role user | synth | screen (detail shown, not spoken) | note (D49 C)
    "interrupt": (),                   # ears: Brett pressed to talk -> voice stops, core cancels
    "shutdown": (),                    # launcher (synth up, Esc): every service closes itself and exits; the bus stays
    "gesture": ("name",),              # robot: play a one-shot clip (GESTURES)
    "dance": (),                       # robot: dance for `seconds` (default 16, 0 stops) at `bpm` (default 120) (D35);
                                       # + style = a looping clip (styles.dances(); from the music listener or asked, D44)
    "beat": ("bpm",),                  # robot: live tempo from a music listener (later); + t0 = wall time of a downbeat
    "scene": ("name",),                # robot: switch the location (SCENES)
    "listen": ("open",),               # ears: always-listening open / closed (D38); the robot dims the ear rings
    "model": ("name",),                # call core: switch the model (MODELS); from core = announcement, + reason (D39)
    "quiet": ("on",),                  # bus: quiet-hours schedule on / off (D41); `synth send quiet off`
    "mode": ("mode",),                 # bus: attention active | idle (D47); idle = the ears need the wake phrase
    "presence": ("present",),          # eyes: someone at the desk (bool; null = camera closed) + since, away_s (D48),
                                       # who: a name / "unknown" / null (D49)
    "watch": ("on",),                  # eyes: camera open / closed (D48); `synth send watch off`
    "enrol": ("name",),                # cli / core -> eyes / ears: capture NAME's prototypes for `seconds`; kind face (default) |
                                       # voice (D49); voice_id = enrol the held embeddings of that voice, seed = start the
                                       # face set from the held unrecognised frames (the introduction, D49 C)
    "enrolled": ("name",),             # eyes / ears: the capture is done, + kind, count (D49)
}


def make(type: str, source: str, **fields: Any) -> dict:
    """Build an event with v and ts filled in."""
    ev = {"v": V, "type": type, "ts": time.time(), "source": source}
    ev.update(fields)
    return ev


def validate(ev: Any) -> str | None:
    """Return an error message, or None if the event is acceptable to the bus."""
    if not isinstance(ev, dict):
        return "event must be an object"
    if ev.get("v") != V:
        return f"unsupported version {ev.get('v')!r}"
    t = ev.get("type")
    if not isinstance(t, str) or not t:
        return "missing type"
    for f in REQUIRED.get(t, ()):
        if f not in ev:
            return f"{t}: missing {f}"
    if t == "state" and ev["state"] not in STATES:
        return f"unknown state {ev['state']!r}"
    if t == "emotion" and ev["emotion"] not in EMOTIONS:
        return f"unknown emotion {ev['emotion']!r}"
    if t == "gesture" and ev["name"] not in GESTURES and ev["name"] not in shots():   # shots(): re-read on change
        return f"unknown gesture {ev['name']!r}"
    if t == "scene" and ev["name"] not in SCENES:
        return f"unknown scene {ev['name']!r}"
    if t == "model" and ev["name"] not in MODELS:
        return f"unknown model {ev['name']!r}; one of {', '.join(MODELS)}"
    if t in ("dance", "beat") and "bpm" in ev and not (isinstance(ev["bpm"], (int, float)) and 40 <= ev["bpm"] <= 240):
        return f"{t}: bpm must be 40..240"
    if t == "dance" and "seconds" in ev and not (isinstance(ev["seconds"], (int, float)) and ev["seconds"] >= 0):
        return "dance: seconds must be >= 0"
    if t == "dance" and "style" in ev and ev["style"] not in dances():
        return f"unknown dance style {ev['style']!r} (one of: {', '.join(dances())})"
    if t == "speech" and ev["phase"] not in ("start", "end"):
        return f"speech: bad phase {ev['phase']!r}"
    if t == "mouth" and not (isinstance(ev["level"], (int, float)) and 0 <= ev["level"] <= 1):
        return "mouth: level must be 0..1"
    if t == "mute" and not isinstance(ev["muted"], bool):
        return "mute: muted must be a bool"
    if t == "listen" and not isinstance(ev["open"], bool):
        return "listen: open must be a bool"
    if t == "quiet" and not isinstance(ev["on"], bool):
        return "quiet: on must be a bool"
    if t == "mode" and ev["mode"] not in ("active", "idle"):
        return f"unknown mode {ev['mode']!r}"
    if t == "presence" and ev["present"] is not None and not isinstance(ev["present"], bool):
        return "presence: present must be a bool or null"
    if t == "watch" and not isinstance(ev["on"], bool):
        return "watch: on must be a bool"
    if t == "presence" and ev.get("who") is not None and not isinstance(ev["who"], str):
        return "presence: who must be a string or null"
    if t in ("enrol", "enrolled") and not isinstance(ev["name"], str):
        return f"{t}: name must be a string"
    if t == "enrol" and ev.get("kind", "face") not in ("face", "voice"):
        return "enrol: kind must be face or voice"
    if t in ("heard", "transcript") and ev.get("speaker") is not None and not isinstance(ev["speaker"], str):
        return f"{t}: speaker must be a string or null"
    if t in ("heard", "enrol") and ev.get("voice_id") is not None and not isinstance(ev["voice_id"], str):
        return f"{t}: voice_id must be a string"
    return None


@dataclass
class Snapshot:
    """What a display needs to draw right now. Kept by the bus, sent to every new client."""
    state: str = "idle"
    state_since: float = field(default_factory=time.time)
    state_detail: str | None = None
    emotion: str = "neutral"
    emotion_until: float | None = None
    muted: bool = False
    speaking: str | None = None       # utt_id while speech is in progress
    caption: str | None = None
    caption_until: float | None = None
    session_id: str | None = None     # last Claude Code session that produced a state event
    ears_open: bool = True            # always-listening ears open (D38)
    model: str | None = None          # the call core's current model (D39)
    quiet_hours: bool = True          # the schedule is enabled (D41)
    asleep: str | None = None         # "quiet" (hours), "nap" (long idle) or None; set by the bus
    mode: str = "idle"                # attention (D47): active = every word is a prompt; idle = wake phrase first
    mode_since: float = field(default_factory=time.time)
    present: bool | None = None       # eyes (D48): at the desk / away / unknown (no eyes, camera closed)
    present_since: float | None = None
    who: str | None = None            # eyes (D49): who is at the desk: a name, "unknown", or None
    watching: bool = True             # the camera is open (`watch` event)
    clients: int = 0

    def apply(self, ev: dict, now: float | None = None) -> None:
        now = time.time() if now is None else now
        t = ev["type"]
        if t == "state":
            if ev["state"] != self.state:
                self.state_since = now
            self.state = ev["state"]
            self.state_detail = ev.get("detail")
            if ev.get("session_id"):
                self.session_id = ev["session_id"]
        elif t == "emotion":
            self.emotion = ev["emotion"]
            self.emotion_until = now + ev["ttl_ms"] / 1000 if ev.get("ttl_ms") else None
        elif t == "mute":
            self.muted = ev["muted"]
        elif t == "speech":
            self.speaking = ev["utt_id"] if ev["phase"] == "start" else None
        elif t == "caption":
            self.caption = ev["text"]
            self.caption_until = now + ev["ttl_ms"] / 1000 if ev.get("ttl_ms") else None
        elif t == "listen":
            self.ears_open = ev["open"]
        elif t == "model" and ev.get("source") == "core":
            self.model = ev["name"]
        elif t == "mode":
            if ev["mode"] != self.mode:
                self.mode_since = now
            self.mode = ev["mode"]
        elif t == "presence":
            if ev["present"] != self.present:
                self.present_since = now
            self.present = ev["present"]
            self.who = ev.get("who") if ev["present"] else None
        elif t == "watch":
            self.watching = ev["on"]

    def current(self, now: float | None = None) -> dict:
        """Snapshot with expired emotion / caption cleared."""
        now = time.time() if now is None else now
        d = asdict(self)
        if self.emotion_until is not None and now >= self.emotion_until:
            d["emotion"], d["emotion_until"] = "neutral", None
        if self.caption_until is not None and now >= self.caption_until:
            d["caption"], d["caption_until"] = None, None
        return d

    def event(self) -> dict:
        return make("snapshot", "bus", **self.current())
