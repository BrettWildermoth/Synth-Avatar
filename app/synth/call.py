"""Call mode core (phase 4): one persistent Claude Agent SDK session that answers what the ears heard, aloud.

  synth call                    joins the bus; `heard` -> reply streamed sentence by sentence as `say` events
  synth call --text "Hi Synth"  one typed turn, prints the reply (and the events it would publish), exits

Turn: `heard` -> transcript(user) + state thinking -> SDK stream -> first full sentence -> `say` (state speaking) ->
... -> transcript(synth) [+ transcript(screen) for detail after a `---` line] -> state idle after the last speech end.
`interrupt` (Brett pressed to talk while she speaks) cancels the turn and tells the SDK to stop.
The model may start a reply with [happy] / [puzzled] / [concerned]; the tag is stripped and sent as the say emotion.

Model switching (D39, phase 7): "use Opus" / "switch to Haiku" / "use the big model" spoken (caught here, never sent
to the model), the `model` {name} bus event (`synth send model opus`, MCP `set_model`) -> SDK set_model on the live
session, the conversation is kept; the core announces every change as `model` {name, reason} from source core.
Escalation: the system prompt lets the fast model answer with only [escalate] when a question needs real reasoning;
the core then says "Let me think harder about that", re-asks the same text on `escalate_to` and drops back after the
turn unless `sticky`. "What model are you on?" is answered locally too.
Every turn is also appended to ~/.synth/transcripts/YYYY-MM-DD.md (D40; `log: false` turns it off).

The introduction (D49 C, `Introducer`): a `heard` whose voice the ears did not recognise (`speaker` "unknown" +
`voice_id`) gets its answer and then "I hear someone else. Who is this?"; an unrecognised face at the desk
(`presence.who` "unknown") while a conversation is on (mode active) is asked "Hi, I don't think we've met. Who is
this?" at the next quiet moment (bus state idle, no turn running). One ask per voice / per 10 min. The next `heard`
within `introduce_reply_s` is read for the name by pattern ("I'm Sarah", "this is Sarah Jones", "Sarah here",
"Sarah"); anything else goes to the model with a bracket, and the model may answer with a leading [name: Sarah]
tag (also for an unprompted "Synth, this is Sarah"). Then "Nice to meet you, Sarah", `enrol` kind voice with the
voice_id (the ears turn the held embeddings into prototypes at once) and / or `enrol` kind face with seed (the eyes
start from the frames already seen, then capture 20 s) when an unrecognised face is at the desk; the `enrolled`
answers become transcript notes. "No, it's Sara" within `rename_s` renames (a face capture that lands later follows).
Config ~/.synth/call.json: model (haiku), effort (low), warmup (true), cwd, escalate (true), escalate_to (opus),
sticky (false), log (true), introduce (true), introduce_gap_s (600), introduce_reply_s (60), rename_s (60).
"""
from __future__ import annotations

import asyncio
import collections
import json
import logging
import re
import time
import uuid
from pathlib import Path
from typing import AsyncIterator, Awaitable, Callable

from .bus import HOST, PORT
from .events import EMOTIONS, make

log = logging.getLogger("synth.call")
CFG = Path.home() / ".synth" / "call.json"
DEFAULTS = {"model": "haiku", "effort": "low", "warmup": True, "cwd": str(Path(__file__).resolve().parents[2]),
            "escalate": True, "escalate_to": "opus", "sticky": False, "log": True,
            "introduce": True, "introduce_gap_s": 600.0, "introduce_reply_s": 60.0, "rename_s": 60.0,
            "introduce_face_s": 30.0}
UNKNOWN = "unknown"
WORDS = re.compile(r"[a-z0-9']+")
ECHO_WORDS, ECHO_SHARE, ECHO_S = 6, 0.9, 120.0                   # a heard that is Synth's own voice (v0.13.1)
LOG_DIR = Path.home() / ".synth" / "transcripts"
MODELS = ("haiku", "sonnet", "opus")
MODEL_WORDS = {"haiku": "haiku", "sonnet": "sonnet", "opus": "opus", "fast": "haiku", "small": "haiku", "quick": "haiku",
               "big": "opus", "strong": "opus", "smart": "opus", "best": "opus", "large": "opus", "middle": "sonnet",
               "medium": "sonnet"}
SWITCH = re.compile((r"^\W*(?:synth\W+)?(?:please\W+)?(?:can you\W+|could you\W+)?"
                     r"(?:use|switch to|switch over to|go to|change to|go back to|swap to)\s+(?:the\s+)?(%s)\b\s*"
                     r"(?:model|one)?\W*(?:for (?:this|that)\W*(?:one|question)?)?\W*(?:please)?\W*$") % "|".join(MODEL_WORDS), re.I)
WHICH = re.compile(r"^\W*(?:synth\W+)?(?:which|what)\s+model\b", re.I)
# A dance asked for aloud (D44): "do the twist", "dance the Charleston", "can you do the chicken dance", "stop dancing".
DANCE_WORDS = {"twist": "twist", "groove": "groove", "cabbage patch": "groove", "jumping jacks": "jacks", "jacks": "jacks",
               "side step": "sidestep", "sidestep": "sidestep", "lambada": "sidestep", "sway": "sway",
               "charleston": "charleston", "chicken": "chicken", "macarena": "macarena", "robot": "dance",
               "russian": "russian", "cossack": "russian", "conductor": "conductor", "conducting": "conductor",
               "conduct": "conductor", "drums": "drums", "air drums": "drums", "drumming": "drums",
               "side twists": "twists", "twists": "twists", "jog": "jog", "jogging": "jog", "running man": "jog",
               "squats": "squats", "squat": "squats"}
DANCE = re.compile((r"^\W*(?:synth\W+)?(?:please\W+)?(?:can you\W+|could you\W+)?(?:do|dance|show me)\s+(?:the\s+|a\s+|some\s+)?"
                    r"(%s)(?:\s+dance)?\W*(?:for me)?\W*(?:please)?\W*$") % "|".join(sorted(DANCE_WORDS, key=len, reverse=True)), re.I)
DANCE_STOP = re.compile(r"^\W*(?:synth\W+)?(?:please\W+)?stop\s+dancing\W*(?:please)?\W*$", re.I)
DANCE_S = 30.0

SYSTEM = (
    "You are Synth, Claude speaking aloud through an animated avatar on Brett's monitor, like a video call. "
    "Brett is a senior embedded engineer; skip the basics and be direct. "
    "A webcam on the monitor runs a face detector, so you know whether someone is at the desk, who it is when "
    "their face is enrolled, and for how long; no image ever reaches you, so you cannot see what anyone looks "
    "like or is doing. Each prompt starts "
    "with a bracketed camera line giving that status: it is context, not something he said. A second bracket, "
    "(speaker: Brett) or (speaker: someone not recognised), says whose voice it was when the ears could tell; "
    "without one, assume Brett is speaking. "
    "If a bracket says you have just asked an unrecognised person who they are, or anyone introduces a person by name "
    "(\"this is Sarah\"), start your reply with [name: Their Name] and greet them by it; never invent a name. "
    "Reply in one or two short spoken sentences. Plain conversational text only: no markdown, lists, code, "
    "file paths or emoji in the spoken part. "
    "If something genuinely needs detail (a list, numbers, code), say so in a sentence, then put a line containing "
    "only --- and write the detail after it; that part is shown on screen, not spoken. "
    "You may start a reply with a mood tag when it fits the tone: [happy], [puzzled] or [concerned]. Usually none. "
    "If a question needs careful multi-step reasoning, real analysis or knowledge beyond a quick chat answer, reply "
    "with exactly [escalate] and nothing else: a stronger model will answer it instead. Small talk, status and simple "
    "questions never escalate."
)
SENTENCE_END = re.compile(r"[.!?]['\")\]]*(?=\s|$)")
TAG = re.compile(r"^\s*\[(happy|puzzled|concerned|neutral|escalate)\]\s*", re.I)
NAME_TAG = re.compile(r"^\s*\[name:\s*([^\]\n]{1,40})\]\s*", re.I)       # the introduction (D49 C)
SCREEN_SEP = re.compile(r"(^|\n)\s*---\s*(\n|$)")


class SentenceSplitter:
    """Feed streamed text, get complete sentences out as soon as they end. Holds the leading mood tag back until it
    is complete, and stops at a `---` line (everything after it is `screen` text, not spoken)."""

    def __init__(self) -> None:
        self.buf = ""
        self.emotion: str | None = None
        self.escalate = False                                        # the reply was [escalate]: ask a stronger model
        self.tag_checked = False
        self.screen: str | None = None
        self.name: str | None = None                                 # [name: Sarah]: the model read a name (D49 C)

    def feed(self, delta: str) -> list[str]:
        if self.screen is not None:
            self.screen += delta
            return []
        self.buf += delta
        if not self.tag_checked:
            s = self.buf.lstrip()
            if s.startswith("[") and "]" not in s and len(s) < 48:
                return []                                            # tag may still be streaming in
            m = NAME_TAG.match(self.buf)                             # [name: Sarah] comes before any mood tag
            if m:
                self.name = m.group(1).strip()
                self.buf = self.buf[m.end():]
                s = self.buf.lstrip()
                if s.startswith("[") and "]" not in s and len(s) < 16:
                    return []
            m = TAG.match(self.buf)
            if m:
                tag = m.group(1).lower()
                self.buf = self.buf[m.end():]
                if tag == "escalate":
                    self.escalate = True
                    self.buf = ""
                    return []
                self.emotion = tag
            self.tag_checked = True
        if self.escalate:
            return []
        out = []
        sep = SCREEN_SEP.search(self.buf)
        if sep:
            self.screen = self.buf[sep.end():]
            self.buf = self.buf[:sep.start()]
        while True:
            m = SENTENCE_END.search(self.buf)
            if not m:
                break
            out.append(self.buf[:m.end()].strip())
            self.buf = self.buf[m.end():]
        return [s for s in out if s]

    def flush(self) -> str | None:
        self.tag_checked = True
        rest, self.buf = self.buf.strip(), ""
        return rest or None

    def screen_text(self) -> str | None:
        return self.screen.strip() if self.screen and self.screen.strip() else None


class SdkChat:
    """The Agent SDK session: connect once (with a hidden warm-up turn), then `ask` streams text deltas."""

    def __init__(self, model: str = "haiku", effort: str = "low", cwd: str | None = None, warmup: bool = True):
        self.model, self.effort, self.cwd, self.warmup = model, effort, cwd, warmup
        self.client = None

    async def connect(self) -> float:
        from claude_agent_sdk import ClaudeAgentOptions, ClaudeSDKClient
        opts = ClaudeAgentOptions(system_prompt=SYSTEM, tools=[], setting_sources=[], include_partial_messages=True,
                                  max_turns=1, cwd=self.cwd, model=self.model, effort=self.effort)
        self.client = ClaudeSDKClient(options=opts)
        t = time.time()
        await self.client.connect()
        if self.warmup:
            async for _ in self.ask("Hi Synth, just checking the line."):
                pass
        return time.time() - t

    async def ask(self, text: str) -> AsyncIterator[str]:
        from claude_agent_sdk import StreamEvent
        await self.client.query(text)
        async for msg in self.client.receive_response():
            if isinstance(msg, StreamEvent):
                ev = msg.event
                if ev.get("type") == "content_block_delta" and ev["delta"].get("type") == "text_delta":
                    yield ev["delta"]["text"]

    async def interrupt(self) -> None:
        if self.client is not None:
            try:
                await self.client.interrupt()
            except Exception as e:                                   # noqa: BLE001
                log.warning("interrupt failed: %s", e)

    async def set_model(self, model: str) -> None:
        """Switch the live session (the conversation is kept; measured ~1 ms, the next turn pays nothing extra)."""
        if self.client is not None:
            await self.client.set_model(model)
        self.model = model

    async def close(self) -> None:
        if self.client is not None:
            await self.client.disconnect()


def speaker_label(speaker: str | None) -> str:
    """Who said it, for the transcript (D49 B): You / Someone / the name."""
    if not speaker:
        return "You"
    return "Someone" if speaker == "unknown" else speaker.replace("-", " ").title()


class TranscriptLog:
    """One markdown file per day under ~/.synth/transcripts: `HH:MM  You: ...` / `Synth: ...` / fenced screen detail."""

    def __init__(self, folder: Path | None = LOG_DIR):
        self.folder = folder

    def write(self, role: str, text: str, ts: float | None = None, speaker: str | None = None) -> None:
        if self.folder is None or not text:
            return
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            t = time.localtime(ts or time.time())
            path = self.folder / (time.strftime("%Y-%m-%d", t) + ".md")
            new = not path.exists()
            with path.open("a", encoding="utf-8") as f:
                if new:
                    f.write(time.strftime("# Synth call transcript %Y-%m-%d", t) + "\n\n")
                stamp = time.strftime("%H:%M", t)
                if role == "screen":
                    f.write(f"{stamp}  on screen:\n\n```\n{text.rstrip()}\n```\n\n")
                elif role == "user":
                    f.write(f"{stamp}  **{speaker_label(speaker)}:** {text}\n\n")
                elif role == "synth":
                    f.write(f"{stamp}  **Synth:** {text}\n\n")
                else:
                    f.write(f"{stamp}  _{text}_\n\n")
        except OSError as e:
            log.warning("transcript log failed: %s", e)


# -- the introduction (D49 C) ----------------------------------------------------------------------------------------
WORD = r"[A-Za-z][A-Za-z'\-]*"
LEAD = (r"(?:i am|i'm|im|it's|it is|its|this is|that's|that is|that was|my name is|my name's|call me|he's|he is|she's|"
        r"she is|they're|they are|his name is|her name is|their name is|say hello to|say hi to|meet)")
NAME_LEAD = re.compile(r"^\W*%s\s+(?P<name>%s(?:\s+%s)?)\W*$" % (LEAD, WORD, WORD), re.I)
NAME_HERE = re.compile(r"^\W*(?P<name>%s(?:\s+%s)?)\s+(?:here|speaking)\W*$" % (WORD, WORD), re.I)
NAME_BARE = re.compile(r"^\W*(?P<name>%s(?:\s+%s)?)\W*$" % (WORD, WORD))
CORRECTION = re.compile(r"^\W*(?:no|nope|actually|sorry|not\s+%s)\b\W*" % WORD, re.I)
NOT_NAMES = set("""yes no nope hello hi hey what what's who who's why how where when me nobody someone somebody anyone
    it that this him her them you we us they synth okay ok sorry pardon thanks thank stop please a an the friend my your
    his wife husband mate guest nothing none sure right yeah yep good morning afternoon evening night bye goodbye fine
    well nice great not just only still here there again really very so and but or to of in on at for with from about
    is are am was were be been do does did have has had can could will would should may might must shall like know
    think see say said go going come back away home work desk camera voice face name person people man woman boy girl
    guy kid dad mum mom son daughter brother sister new old one two three first last never mind nevermind nah hmm um uh
    huh oh ah wow done listen look wait hold talk speak talking speaking asking question answer idea clue secret guess
    unknown stranger myself yourself himself herself maybe perhaps probably obviously dunno""".split())


def parse_name(text: str) -> str | None:
    """The name in a reply to "Who is this?": "I'm Sarah", "This is Sarah Jones", "It's Tom", "Sarah here", "Sarah";
    a correction in front ("No, not Sara, it's Sarah") is skipped. None when the words do not look like a name (one
    or two words, a second word capitalised, none of them everyday words): the model gets the reply then."""
    t = text
    for _ in range(2):
        t = CORRECTION.sub("", t, count=1)
    for rx in (NAME_LEAD, NAME_HERE, NAME_BARE):
        m = rx.match(t)
        if not m:
            continue
        words = m.group("name").split()
        if any(re.sub(r"'s$", "", w.lower()).strip("'-") in NOT_NAMES for w in words):
            return None
        if len(words) == 2 and not words[1][:1].isupper():
            return None
        return " ".join(w[:1].upper() + w[1:] for w in words)
    return None


class Introducer:
    """When Synth asks who an unrecognised person is, what the reply means, and whom to enrol (D49 C). Pure: time
    comes in. Keys: "voice:<voice_id>" (one ask per voice per `introduce_gap_s`), "face" (one ask per gap)."""

    ASK_VOICE = "I hear someone else. Who is this?"
    ASK_FACE = "Hi, I don't think we've met. Who is this?"
    BRACKET = "(you just asked who the unrecognised person is; if this reply gives their name, start with [name: Their Name]) "

    def __init__(self, cfg: dict | None = None):
        self.cfg = {**DEFAULTS, **(cfg or {})}
        self.asked: dict[str, float] = {}
        self.pending: dict | None = None                             # {"at", "voice_id", "face"}: waiting for the name
        self.renamable: tuple[str, float] | None = None              # (slug, until): "No, it's Sara" renames this one

    def _due(self, key: str, now: float) -> bool:
        return bool(self.cfg["introduce"]) and now - self.asked.get(key, -1e9) >= float(self.cfg["introduce_gap_s"])

    def awaiting(self, now: float) -> bool:
        if self.pending is not None and now - self.pending["at"] > float(self.cfg["introduce_reply_s"]):
            self.pending = None
        return self.pending is not None

    def bracket(self, now: float) -> str:
        return self.BRACKET if self.awaiting(now) else ""

    def after_heard(self, speaker: str | None, voice_id: str | None, who: str | None, now: float) -> str | None:
        """The question to add to this turn's reply when the voice was not recognised."""
        if speaker != UNKNOWN or not voice_id or self.awaiting(now) or not self._due("voice:" + voice_id, now):
            return None
        self.asked["voice:" + voice_id] = now
        self.pending = {"at": now, "voice_id": voice_id, "face": who == UNKNOWN}
        return self.ASK_VOICE

    def face_question(self, mode: str, who: str | None, now: float, unknown_s: float = 1e9) -> str | None:
        """Asked at a quiet moment when an unrecognised face has been at the desk for `introduce_face_s` while a
        conversation is on (Brett's own recognition lapses for a few seconds in profile, 2026-12-29)."""
        if mode != "active" or who != UNKNOWN or unknown_s < float(self.cfg["introduce_face_s"]) \
                or self.awaiting(now) or not self._due("face", now):
            return None
        self.asked["face"] = now
        self.pending = {"at": now, "voice_id": None, "face": True}
        return self.ASK_FACE

    def reply(self, text: str, speaker: str | None, voice_id: str | None, who: str | None, now: float) -> dict | None:
        """A `heard` while a question is open: {name, voice_id, face} when the text gives the name, else None (the model
        gets the reply with `bracket()` in front and may answer with [name: X] -> `named()`)."""
        if not self.awaiting(now):
            return None
        name = parse_name(text)
        return None if name is None else self.named(name, speaker, voice_id, who, now)

    def named(self, name: str, speaker: str | None, voice_id: str | None, who: str | None, now: float) -> dict:
        """The name is known: enrol the voice asked about (or this utterance's own unrecognised voice: the stranger
        answered) and the face when an unrecognised face is at the desk right now."""
        p = self.pending or {}
        self.pending = None
        vid = p.get("voice_id") or (voice_id if speaker == UNKNOWN else None)
        return {"name": name, "voice_id": vid, "face": who == UNKNOWN}

    def enrolled(self, name: str, now: float) -> None:
        self.renamable = (name, now + float(self.cfg["rename_s"]))

    def rename(self, text: str, now: float) -> tuple[str, str] | None:
        """"No, it's Sara" / "Actually, Sara" within `rename_s` of an introduction -> (old slug, new name)."""
        if self.renamable is None:
            return None
        if now > self.renamable[1]:
            self.renamable = None
            return None
        if not CORRECTION.match(text):
            return None
        name = parse_name(text)
        return None if name is None else (self.renamable[0], name)


class Core:
    """Bus-facing turn logic. `chat` has ask(text) -> async iterator of text deltas and interrupt()."""

    def __init__(self, publish: Callable[[dict], None], chat, now: Callable[[], float] = time.time,
                 cfg: dict | None = None, log_dir: Path | None = None, people=None):
        self.publish, self.chat, self.now = publish, chat, now
        self.cfg = {**DEFAULTS, **(cfg or {})}
        self.task: asyncio.Task | None = None
        self.last_utt: str | None = None                             # idle again once this utterance has been spoken
        self.stopping = False                                        # `shutdown` from the bus: run() closes the SDK
        self.home = getattr(chat, "model", self.cfg["model"])        # the model to drop back to after an escalation
        self.present: bool | None = None                             # eyes (D48): at the desk / away / no camera
        self.present_since: float | None = None
        self.who: str | None = None                                  # D49: a name, "unknown", None
        self.unknown_since: float | None = None                      # when `who` turned unknown (face question)
        self.said: collections.deque = collections.deque(maxlen=16)  # (t, sentence) Synth said: echo check
        self.watching = True
        self.mode = "idle"                                           # bus attention (D47); the face question needs active
        self.state = "idle"                                          # bus state: a question waits for a quiet moment
        self.intro = Introducer(self.cfg)                            # D49 C: who is this?
        self._people = people                                        # the store, for renames (People() when None)
        self.renamed: dict[str, tuple[str, float]] = {}              # old slug -> (new, until): a late capture follows
        self.log = TranscriptLog(log_dir if log_dir is not None else (LOG_DIR if self.cfg["log"] else None))

    async def handle(self, ev: dict) -> None:
        t = ev.get("type")
        if t == "heard":
            if self.is_echo(ev["text"]):                           # the ears caught Synth's own voice (v0.13.1)
                log.info("ignored an echo of my own voice: %r", ev["text"])
                self._transcript(role="note", text="ignored an echo of Synth's own voice: " + ev["text"][:80])
                if not (self.task and not self.task.done()):
                    self.publish(make("state", "core", state="idle"))
                return
            if self.task and not self.task.done():
                await self.cancel()
            self.task = asyncio.create_task(self.turn(ev["text"], ev.get("utt_id", "h"), ev.get("speaker"),
                                                      ev.get("voice_id")))
        elif t == "interrupt":
            await self.cancel()
        elif t == "shutdown":
            await self.cancel()
            self.stopping = True
        elif t == "speech" and ev.get("phase") == "end" and ev.get("utt_id") == self.last_utt:
            self.last_utt = None
            self.publish(make("state", "core", state="idle"))
        elif t == "model" and ev.get("source") != "core" and ev.get("name") in MODELS:
            await self.switch(ev["name"], "asked")
            self.home = ev["name"]
        elif t == "snapshot":
            self.present, self.present_since = ev.get("present"), ev.get("present_since")
            self.who, self.watching = ev.get("who"), ev.get("watching", True)
            self.mode, self.state = ev.get("mode", "idle"), ev.get("state", "idle")
            self._track_who()
        elif t == "presence":
            self.present, self.present_since = ev["present"], ev.get("since")
            self.who = ev.get("who")
            self._track_who()
            self.tick()
        elif t == "watch":
            self.watching = bool(ev["on"])
        elif t == "mode":
            self.mode = ev["mode"]
            self.tick()
        elif t == "state":
            self.state = ev["state"]
            if self.state == "idle":
                self.tick()
        elif t == "enrolled":
            self._enrolled(ev)

    def _track_who(self) -> None:
        if self.who == UNKNOWN and self.present:
            if self.unknown_since is None:
                self.unknown_since = self.now()
        else:
            self.unknown_since = None

    def is_echo(self, text: str) -> bool:
        """True when the words are (nearly) all words Synth said in the last two minutes: a capture that swallowed his
        own voice (seen 2026-12-29: his reply came back labelled Someone and became a voice prototype)."""
        words = WORDS.findall(text.lower())
        now = self.now()
        own = {w for t, s in self.said if now - t < ECHO_S for w in WORDS.findall(s.lower())}
        if len(words) < ECHO_WORDS or not own:
            return False
        return sum(w in own for w in words) / len(words) >= ECHO_SHARE

    def tick(self) -> None:
        """A quiet moment: an unrecognised face at the desk while a conversation is on is asked who they are (D49 C)."""
        if (self.task and not self.task.done()) or self.state != "idle" or not self.present:
            return
        unknown_s = 0.0 if self.unknown_since is None else self.now() - self.unknown_since
        q = self.intro.face_question(self.mode, self.who, self.now(), unknown_s)
        if q:
            self._say(q, f"q{uuid.uuid4().hex[:6]}", 0, None, [])
            self._transcript(role="synth", text=q)

    def people(self):
        if self._people is None:
            from .people import People
            self._people = People()
        return self._people

    def _introduce(self, found: dict, heard_id: str, t0: float, greet: bool) -> dict:
        """Nice to meet you (D49 C): `enrol` the unrecognised voice from the embeddings the ears hold and / or the face
        (the eyes seed a 20 s capture with the frames they hold) under the name; a transcript note says which."""
        from .people import display, slug
        try:
            s = slug(found["name"])
        except ValueError:
            s = None
        name = display(s) if s else found["name"]
        spoken: list[str] = []
        if greet:
            self._say(f"Nice to meet you, {name}.", heard_id, 0, "happy", spoken)
            self._transcript(role="synth", text=spoken[0])
        parts = []
        if s and found.get("voice_id"):
            self.publish(make("enrol", "core", name=s, kind="voice", voice_id=found["voice_id"]))
            parts.append("voice")
        if s and found.get("face"):
            self.publish(make("enrol", "core", name=s, kind="face", seed=True))
            parts.append("face")
        if parts:
            self.intro.enrolled(s, t0)
            self._transcript(role="note", text=f"enrolling {name}: {' and '.join(parts)}")
        else:
            self._transcript(role="note", text=f"{name}: nothing to enrol (no unrecognised face or voice right now)")
        return {"spoken": spoken, "screen": None, "emotion": "happy" if greet else None, "n": len(spoken),
                "model": self.chat.model, "first_sentence_s": 0.0, "total_s": self.now() - t0, "enrol": parts, "name": s}

    def _rename(self, old: str, new: str, heard_id: str, t0: float) -> dict:
        """"No, it's Sara" (D49 C): the files move now; a face capture still running lands under the old name and is
        moved when its `enrolled` arrives."""
        from .people import display, slug
        try:
            s = slug(new)
        except ValueError:
            s = None
        if s:
            self.renamed[old] = (s, t0 + 90.0)
            self.intro.enrolled(s, t0)
            moved = self.people().rename(old, s)
            line = f"Sorry. {display(s)} it is."
            self._transcript(role="note", text=f"renamed {display(old)} to {display(s)}" if moved
                             else f"{display(s)}: the capture will be filed under this name")
        else:
            line = "Sorry, I did not catch the name."
        self._say(line, heard_id, 0, None, [])
        self._transcript(role="synth", text=line)
        return {"spoken": [line], "screen": None, "emotion": None, "n": 1, "model": self.chat.model,
                "first_sentence_s": 0.0, "total_s": self.now() - t0, "renamed": s}

    def _enrolled(self, ev: dict) -> None:
        """The eyes / ears report an enrolment: a transcript note; a late capture follows a rename (D49 C)."""
        from .people import display
        name, kind, count = str(ev.get("name", "")), ev.get("kind", "face"), int(ev.get("count") or 0)
        rn = self.renamed.get(name)
        if rn and self.now() <= rn[1] and count and self.people().rename(name, rn[0]):
            name = rn[0]
        self._transcript(role="note", text=f"{display(name)}: {count} {kind} prototypes" if count
                         else f"{display(name)}: no {kind} captured")

    def context(self) -> str:
        """The camera line in front of each prompt (D48): what the eyes know, nothing more. "" without eyes."""
        if not self.watching:
            return "(camera: off) "
        if self.present is None:
            return ""
        mins = int((self.now() - self.present_since) // 60) if self.present_since else 0
        if self.present:
            if self.who and self.who != "unknown":
                subject = self.who.replace("-", " ").title()
            else:
                subject = "someone not recognised" if self.who == "unknown" else "someone"
            return f"(camera: {subject} at the desk for {mins} min) "
        return f"(camera: nobody seen for {mins} min) "

    async def switch(self, name: str, reason: str) -> None:
        if name != self.chat.model:
            await self.chat.set_model(name)
            log.info("model -> %s (%s)", name, reason)
        self.publish(make("model", "core", name=name, reason=reason))
        self.log.write("note", f"model: {name} ({reason})")

    def spoken_command(self, text: str) -> str | None:
        """A model request said aloud: "use Opus", "switch to the fast model", "what model are you on?"."""
        m = SWITCH.match(text)
        if m and m.group(1):
            return MODEL_WORDS[m.group(1).lower()]
        if WHICH.match(text):
            return "?"
        return None

    def spoken_dance(self, text: str) -> str | None:
        """A dance asked for aloud: the style name, "" for "stop dancing", None for anything else."""
        m = DANCE.match(text)
        if m:
            return DANCE_WORDS[re.sub(r"\s+", " ", m.group(1).lower())]
        return "" if DANCE_STOP.match(text) else None

    async def cancel(self) -> None:
        if self.task and not self.task.done():
            self.task.cancel()
            try:
                await self.task
            except (asyncio.CancelledError, Exception):              # noqa: BLE001
                pass
            await self.chat.interrupt()
        self.last_utt = None

    @staticmethod
    def speaker_line(speaker: str | None) -> str:
        """The voice match in front of the prompt (D49 B): "" when the ears said nothing."""
        if not speaker:
            return ""
        if speaker == "unknown":
            return "(speaker: someone not recognised) "
        return f"(speaker: {speaker.replace('-', ' ').title()}) "

    async def turn(self, text: str, heard_id: str, speaker: str | None = None, voice_id: str | None = None) -> dict:
        t0 = self.now()
        self._transcript(role="user", text=text, speaker=speaker)
        rn = self.intro.rename(text, t0)                             # "No, it's Sara" after an introduction (D49 C)
        if rn is not None:
            return self._rename(rn[0], rn[1], heard_id, t0)
        found = self.intro.reply(text, speaker, voice_id, self.who, t0)   # the answer to "Who is this?"
        if found is not None:
            return self._introduce(found, heard_id, t0, greet=True)
        style = self.spoken_dance(text)
        if style is not None:                                        # a dance: done here, never sent to the model
            line = "Okay." if style == "" else ("The robot." if style == "dance" else f"The {style}.")
            self._say(line, heard_id, 0, None, [])
            self._transcript(role="synth", text=line)
            self.publish(make("dance", "core", seconds=DANCE_S, style=style) if style else make("dance", "core", seconds=0.0))
            return {"spoken": [line], "screen": None, "emotion": None, "n": 1, "model": self.chat.model,
                    "first_sentence_s": 0.0, "total_s": self.now() - t0}
        cmd = self.spoken_command(text)
        if cmd:                                                      # answered here, never sent to the model
            if cmd == "?":
                line = f"I'm on {self.chat.model.capitalize()}."
            else:
                await self.switch(cmd, "asked")
                self.home = cmd
                line = f"Switching to {cmd.capitalize()}."
            self._say(line, heard_id, 0, None, [])
            self._transcript(role="synth", text=line)
            return {"spoken": [line], "screen": None, "emotion": None, "n": 1, "model": self.chat.model,
                    "first_sentence_s": 0.0, "total_s": self.now() - t0}
        self.publish(make("state", "core", state="thinking"))
        prompt = self.context() + self.speaker_line(speaker) + self.intro.bracket(t0) + text   # brackets: model only
        sp, spoken, n, t_first = SentenceSplitter(), [], 0, None
        escalated = False
        try:
            up = self.cfg["escalate"] and self.chat.model != self.cfg["escalate_to"]
            async for delta in self.chat.ask(prompt):                 # drained to the end even on [escalate]: leaving
                for s in sp.feed(delta):                             # the stream early breaks the next SDK response
                    n = self._say(s, heard_id, n, sp.emotion, spoken)
                    t_first = t_first or self.now()
                if sp.escalate and up and not escalated:              # announce at once, while the stream drains
                    escalated = True
                    n = self._say("Let me think harder about that.", heard_id, n, None, spoken)
                    t_first = t_first or self.now()
            if escalated:
                await self.switch(self.cfg["escalate_to"], "escalated")
                sp = SentenceSplitter()
                async for delta in self.chat.ask(prompt):
                    for s in sp.feed(delta):
                        n = self._say(s, heard_id, n, sp.emotion, spoken)
            rest = sp.flush()
            if rest:
                n = self._say(rest, heard_id, n, sp.emotion, spoken)
                t_first = t_first or self.now()
        except asyncio.CancelledError:
            if spoken:
                self._transcript(role="synth", text=" ".join(spoken) + " …")
            raise
        except Exception as e:                                       # noqa: BLE001
            log.exception("turn failed")
            self.publish(make("state", "core", state="error", detail=str(e)[:120], ttl_ms=4000))
            return {"error": str(e)}
        if sp.name:                                                  # the model read the name out of the reply (D49 C)
            self._introduce(self.intro.named(sp.name, speaker, voice_id, self.who, self.now()), heard_id, t0, greet=False)
        q = self.intro.after_heard(speaker, voice_id, self.who, self.now())
        if q:                                                        # an unrecognised voice: ask who it is (D49 C)
            n = self._say(q, heard_id, n, None, spoken)
        if spoken:
            self._transcript(role="synth", text=" ".join(spoken))
        if sp.screen_text():
            self._transcript(role="screen", text=sp.screen_text())
        if n == 0:
            self.publish(make("state", "core", state="idle"))
        if escalated and not self.cfg["sticky"]:
            await self.switch(self.home, "back")
        return {"spoken": spoken, "screen": sp.screen_text(), "emotion": sp.emotion, "n": n, "model": self.chat.model,
                "escalated": escalated, "first_sentence_s": None if t_first is None else t_first - t0,
                "total_s": self.now() - t0}

    def _transcript(self, role: str, text: str, speaker: str | None = None) -> None:
        self.publish(make("transcript", "core", role=role, text=text, **({"speaker": speaker} if speaker else {})))
        self.log.write(role, text, speaker=speaker)

    def _say(self, sentence: str, heard_id: str, n: int, emotion: str | None, spoken: list[str]) -> int:
        utt = f"{heard_id}-{n + 1}"
        if n == 0:
            self.publish(make("state", "core", state="speaking"))
        ev = make("say", "core", text=sentence, utt_id=utt)
        if n == 0 and emotion in EMOTIONS and emotion != "neutral":
            ev["emotion"] = emotion
        self.publish(ev)
        spoken.append(sentence)
        self.said.append((self.now(), sentence))
        self.last_utt = utt
        return n + 1


def config() -> dict:
    cfg = dict(DEFAULTS)
    try:
        cfg.update(json.loads(CFG.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        pass
    return cfg


async def run(model: str | None = None, text: str | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    cfg = config()
    chat = SdkChat(model or cfg["model"], cfg["effort"], cfg["cwd"], cfg["warmup"])
    dt = await chat.connect()
    log.info("Agent SDK session up in %.1f s (model %s, effort %s, warm-up %s)", dt, chat.model, chat.effort, cfg["warmup"])
    if text:
        core = Core(lambda ev: print(f"  -> {ev['type']} {ev.get('text') or ev.get('state') or ev.get('name') or ''}"), chat,
                    cfg=cfg)
        r = await core.turn(text, f"t{uuid.uuid4().hex[:6]}")
        print(json.dumps(r, indent=1))
        await chat.close()
        return
    import websockets
    from websockets.asyncio.client import connect
    uri = f"ws://{HOST}:{PORT}"
    try:
        while True:
            try:
                async with connect(uri) as ws:
                    log.info("connected to the bus")
                    q: asyncio.Queue = asyncio.Queue()
                    core = Core(q.put_nowait, chat, cfg=cfg)
                    core.publish(make("model", "core", name=chat.model, reason="start"))

                    async def sender():
                        while True:
                            await ws.send(json.dumps(await q.get()))
                    st = asyncio.create_task(sender())
                    try:
                        async for raw in ws:
                            await core.handle(json.loads(raw))
                            if core.stopping:
                                log.info("shutdown")
                                return
                    finally:
                        st.cancel()
            except (OSError, websockets.ConnectionClosed, websockets.InvalidHandshake) as e:
                log.warning("bus not available (%s); retrying", e.__class__.__name__)
            await asyncio.sleep(2)
    finally:
        await chat.close()
