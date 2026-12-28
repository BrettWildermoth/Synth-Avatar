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
Config ~/.synth/call.json: model (haiku), effort (low), warmup (true), cwd, escalate (true), escalate_to (opus),
sticky (false), log (true).
"""
from __future__ import annotations

import asyncio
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
            "escalate": True, "escalate_to": "opus", "sticky": False, "log": True}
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

    def feed(self, delta: str) -> list[str]:
        if self.screen is not None:
            self.screen += delta
            return []
        self.buf += delta
        if not self.tag_checked:
            s = self.buf.lstrip()
            if s.startswith("[") and "]" not in s and len(s) < 16:
                return []                                            # tag may still be streaming in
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


class Core:
    """Bus-facing turn logic. `chat` has ask(text) -> async iterator of text deltas and interrupt()."""

    def __init__(self, publish: Callable[[dict], None], chat, now: Callable[[], float] = time.time,
                 cfg: dict | None = None, log_dir: Path | None = None):
        self.publish, self.chat, self.now = publish, chat, now
        self.cfg = {**DEFAULTS, **(cfg or {})}
        self.task: asyncio.Task | None = None
        self.last_utt: str | None = None                             # idle again once this utterance has been spoken
        self.stopping = False                                        # `shutdown` from the bus: run() closes the SDK
        self.home = getattr(chat, "model", self.cfg["model"])        # the model to drop back to after an escalation
        self.present: bool | None = None                             # eyes (D48): at the desk / away / no camera
        self.present_since: float | None = None
        self.who: str | None = None                                  # D49: a name, "unknown", None
        self.watching = True
        self.log = TranscriptLog(log_dir if log_dir is not None else (LOG_DIR if self.cfg["log"] else None))

    async def handle(self, ev: dict) -> None:
        t = ev.get("type")
        if t == "heard":
            if self.task and not self.task.done():
                await self.cancel()
            self.task = asyncio.create_task(self.turn(ev["text"], ev.get("utt_id", "h"), ev.get("speaker")))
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
        elif t == "presence":
            self.present, self.present_since = ev["present"], ev.get("since")
            self.who = ev.get("who")
        elif t == "watch":
            self.watching = bool(ev["on"])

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

    async def turn(self, text: str, heard_id: str, speaker: str | None = None) -> dict:
        t0 = self.now()
        self._transcript(role="user", text=text, speaker=speaker)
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
        prompt = self.context() + self.speaker_line(speaker) + text  # the camera / speaker lines are for the model only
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
