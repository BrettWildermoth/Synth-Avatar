"""Phase 4 + D39: the call core — sentence splitter, mood tag, screen detail, turn event order, interrupt, model switching."""
import asyncio
import time

import pytest

from synth.call import Core, SentenceSplitter
from synth.console import transcript_line
from synth.events import validate


def test_splitter_sentences_and_tag():
    sp = SentenceSplitter()
    assert sp.feed("[hap") == []                                     # tag still streaming: held back
    assert sp.feed("py] Build pa") == []
    assert sp.feed("ssed, Brett. Flash") == ["Build passed, Brett."]
    assert sp.emotion == "happy"
    assert sp.feed("ing now! Then") == ["Flashing now!"]
    assert sp.flush() == "Then" and sp.flush() is None


def test_splitter_no_tag_and_quotes():
    sp = SentenceSplitter()
    assert sp.feed("Sure thing. ") == ["Sure thing."]
    assert sp.emotion is None and sp.tag_checked
    assert sp.feed('He said "no." Then 3.5 volts is fine') == ['He said "no."']
    assert sp.flush() == "Then 3.5 volts is fine"


def test_splitter_screen_detail():
    sp = SentenceSplitter()
    assert sp.feed("I'll put the numbers on screen.\n---\nfps 28.1\nvram 5.2 GB") == ["I'll put the numbers on screen."]
    assert sp.flush() is None
    assert sp.screen_text() == "fps 28.1\nvram 5.2 GB"
    assert sp.feed("\nturn 1.87 s") == [] and sp.screen_text().endswith("turn 1.87 s")


class FakeChat:
    """`reply` is the text streamed back, or a dict model -> text (D39: escalation switches models mid-turn)."""

    def __init__(self, reply, delay: float = 0.0, model: str = "haiku"):
        self.reply, self.delay, self.interrupted, self.model = reply, delay, 0, model
        self.models: list[str] = []                                  # every set_model, in order
        self.asked: list[tuple[str, str]] = []                       # (model, text) per ask

    async def ask(self, text):
        self.asked.append((self.model, text))
        reply = self.reply[self.model] if isinstance(self.reply, dict) else self.reply
        for i in range(0, len(reply), 7):
            if self.delay:
                await asyncio.sleep(self.delay)
            yield reply[i:i + 7]

    async def interrupt(self):
        self.interrupted += 1

    async def set_model(self, model):
        self.models.append(model)
        self.model = model


async def test_turn_event_order():
    events = []
    core = Core(events.append, FakeChat("[happy] Build passed. Flashing now.\n---\n23 tests, 6.2 s"))
    await core.handle({"type": "heard", "text": "Did the build pass?", "utt_id": "h1"})
    r = await core.task
    assert all(validate(e) is None for e in events)
    kinds = [(e["type"], e.get("state") or e.get("role") or e.get("utt_id")) for e in events]
    assert kinds == [("transcript", "user"), ("state", "thinking"), ("state", "speaking"), ("say", "h1-1"),
                     ("say", "h1-2"), ("transcript", "synth"), ("transcript", "screen")]
    says = [e for e in events if e["type"] == "say"]
    assert says[0]["text"] == "Build passed." and says[0]["emotion"] == "happy" and "emotion" not in says[1]
    assert events[-2]["text"] == "Build passed. Flashing now." and events[-1]["text"] == "23 tests, 6.2 s"
    assert r["n"] == 2 and r["emotion"] == "happy"
    # idle only once the last sentence has been spoken
    await core.handle({"type": "speech", "phase": "end", "utt_id": "h1-1"})
    assert events[-1]["type"] != "state"
    await core.handle({"type": "speech", "phase": "end", "utt_id": "h1-2"})
    assert events[-1] == {**events[-1], "type": "state", "state": "idle"}


async def test_turn_without_sentence_end_and_empty():
    events = []
    core = Core(events.append, FakeChat("Sure thing"))
    await core.handle({"type": "heard", "text": "ok?", "utt_id": "h2"})
    await core.task
    assert [e["type"] for e in events] == ["transcript", "state", "state", "say", "transcript"]
    events.clear()
    core = Core(events.append, FakeChat(""))
    await core.handle({"type": "heard", "text": "...", "utt_id": "h3"})
    await core.task
    assert [(e["type"], e.get("state")) for e in events][-1] == ("state", "idle")


async def test_interrupt_cancels_turn():
    events = []
    chat = FakeChat("One sentence. Two sentence. Three sentence. Four sentence.", delay=0.02)
    core = Core(events.append, chat)
    await core.handle({"type": "heard", "text": "go", "utt_id": "h4"})
    await asyncio.sleep(0.08)
    await core.handle({"type": "interrupt"})
    assert core.task.done() and chat.interrupted == 1
    says = [e for e in events if e["type"] == "say"]
    assert 1 <= len(says) < 4
    assert events[-1]["type"] == "transcript" and events[-1]["text"].endswith("…")


def test_transcript_lines():
    assert transcript_line({"type": "heard", "text": "hi", "ts": 0}).endswith("You:   hi")
    assert transcript_line({"type": "transcript", "role": "synth", "text": "Hello.", "ts": 0}).endswith("Synth: Hello.")
    s = transcript_line({"type": "transcript", "role": "screen", "text": "a\nb", "ts": 0})
    assert "[on screen]" in s and s.endswith("         a\n         b")
    assert transcript_line({"type": "mouth", "level": 0.5}) is None
    assert transcript_line({"type": "transcript", "role": "user", "text": "x", "ts": 0}) is None   # heard covers it


# -- model switching (D39) -----------------------------------------------------------------------------------------
async def test_spoken_model_command_switches_without_asking_the_model():
    events = []
    chat = FakeChat("never")
    core = Core(events.append, chat)
    await core.handle({"type": "heard", "text": "Synth, use Opus.", "utt_id": "h5"})
    r = await core.task
    assert chat.asked == [] and chat.models == ["opus"] and r["model"] == "opus"
    kinds = [(e["type"], e.get("name") or e.get("text") or e.get("state")) for e in events]
    assert kinds == [("transcript", "Synth, use Opus."), ("model", "opus"), ("state", "speaking"),
                     ("say", "Switching to Opus."), ("transcript", "Switching to Opus.")]
    assert events[1]["source"] == "core" and events[1]["reason"] == "asked" and validate(events[1]) is None
    await core.handle({"type": "heard", "text": "what model are you on?", "utt_id": "h6"})
    await core.task
    assert events[-1]["text"] == "I'm on Opus." and chat.asked == []
    await core.handle({"type": "heard", "text": "Use the oscilloscope.", "utt_id": "h7"})
    await core.task
    assert chat.asked == [("opus", "Use the oscilloscope.")]           # a real question: asked, on Opus (sticky)


async def test_escalate_tag_reasks_on_opus_then_drops_back():
    events = []
    chat = FakeChat({"haiku": "[escalate]", "opus": "[puzzled] Forty-two, after a long think. Really."})
    core = Core(events.append, chat)
    await core.handle({"type": "heard", "text": "Why does the DMA stall on the third transfer?", "utt_id": "h8"})
    r = await core.task
    assert chat.models == ["opus", "haiku"] and r["escalated"] is True and r["model"] == "haiku"
    assert [m for m, _ in chat.asked] == ["haiku", "opus"]
    says = [e["text"] for e in events if e["type"] == "say"]
    assert says == ["Let me think harder about that.", "Forty-two, after a long think.", "Really."]
    assert [e["text"] for e in events if e["type"] == "say"][1:] and events[-1]["type"] == "model"
    assert events[-1]["name"] == "haiku" and events[-1]["reason"] == "back"
    models = [(e["name"], e["reason"]) for e in events if e["type"] == "model"]
    assert models == [("opus", "escalated"), ("haiku", "back")]
    kinds = [(e["type"], e.get("text", e.get("name"))) for e in events if e["type"] in ("say", "model")]
    assert kinds[:2] == [("say", "Let me think harder about that."), ("model", "opus")]   # said before the switch
    # sticky: stays on Opus; escalate off: the tag is just an empty reply
    chat = FakeChat({"haiku": "[escalate]", "opus": "Yes."})
    core = Core(events.append, chat, cfg={"sticky": True})
    await core.handle({"type": "heard", "text": "why?", "utt_id": "h9"})
    await core.task
    assert chat.models == ["opus"] and chat.model == "opus"
    chat = FakeChat({"haiku": "[escalate]", "opus": "Yes."})
    core = Core(events.append, chat, cfg={"escalate": False})
    await core.handle({"type": "heard", "text": "why?", "utt_id": "h10"})
    r = await core.task
    assert chat.models == [] and r["n"] == 0 and events[-1]["state"] == "idle"


async def test_model_event_from_the_bus_switches_the_session():
    events = []
    chat = FakeChat("ok.")
    core = Core(events.append, chat)
    await core.handle({"type": "model", "name": "sonnet", "source": "cli"})
    assert chat.models == ["sonnet"] and events[-1]["type"] == "model" and events[-1]["source"] == "core"
    await core.handle({"type": "model", "name": "sonnet", "source": "core"})   # its own announcement: ignored
    assert chat.models == ["sonnet"]
    assert validate({"v": 0, "type": "model", "ts": 0, "source": "cli", "name": "gpt"}) is not None


async def test_transcript_log_file(tmp_path):
    events = []
    core = Core(events.append, FakeChat("Done.\n---\nfps 60"), log_dir=tmp_path)
    await core.handle({"type": "heard", "text": "status?", "utt_id": "h11"})
    await core.task
    files = list(tmp_path.glob("*.md"))
    assert len(files) == 1 and files[0].name == time.strftime("%Y-%m-%d.md")
    body = files[0].read_text(encoding="utf-8")
    assert body.startswith("# Synth call transcript") and "**You:** status?" in body and "**Synth:** Done." in body
    assert "```\nfps 60\n```" in body
    core = Core(events.append, FakeChat("x."), cfg={"log": False})
    assert core.log.folder is None                                    # log: false -> nothing written


def test_model_transcript_line():
    assert transcript_line({"type": "model", "name": "opus", "reason": "escalated", "source": "core", "ts": 0}).endswith(
        "(model: opus, escalated)")
    assert transcript_line({"type": "model", "name": "opus", "source": "cli", "ts": 0}) is None


async def test_camera_line_in_front_of_the_prompt():
    """D48: the model is told what the eyes know; the transcript and the spoken text are not."""
    chat = FakeChat("Yes, you are there.")
    events: list[dict] = []
    core = Core(events.append, chat, now=lambda: 1000.0, log_dir=None)
    await core.turn("Can you see me?", "h1")
    assert chat.asked[-1][1] == "Can you see me?"                 # no eyes: nothing added
    await core.handle({"type": "snapshot", "present": True, "present_since": 1000.0 - 310, "who": "brett", "watching": True})
    await core.turn("Can you see me?", "h2")
    assert chat.asked[-1][1] == "(camera: Brett at the desk for 5 min) Can you see me?"
    await core.handle({"type": "presence", "source": "eyes", "present": True, "since": 1000.0 - 310, "who": "unknown"})
    await core.turn("Who is here?", "h2b")
    assert chat.asked[-1][1].startswith("(camera: someone not recognised at the desk for 5 min) ")
    await core.handle({"type": "presence", "source": "eyes", "present": True, "since": 1000.0 - 310, "who": None})
    await core.turn("Who is here?", "h2c")
    assert chat.asked[-1][1].startswith("(camera: someone at the desk for 5 min) ")
    await core.handle({"type": "presence", "source": "eyes", "present": False, "since": 1000.0 - 65, "away_s": 65.0})
    await core.turn("Still there?", "h3")
    assert chat.asked[-1][1] == "(camera: nobody seen for 1 min) Still there?"
    await core.handle({"type": "watch", "source": "cli", "on": False})
    await core.turn("And now?", "h4")
    assert chat.asked[-1][1] == "(camera: off) And now?"
    heard = [e for e in events if e["type"] == "say"]
    assert heard and "camera" not in heard[-1]["text"]


async def test_speaker_line_and_transcript_label(tmp_path):
    """D49 B: the ears' voice match reaches the model as a bracket and the transcript as the name."""
    chat = FakeChat("Hello Sarah.")
    events: list[dict] = []
    core = Core(events.append, chat, now=lambda: 1000.0, log_dir=tmp_path)
    await core.turn("Hi Synth.", "h1", speaker="sarah")
    assert chat.asked[-1][1] == "(speaker: Sarah) Hi Synth."
    user = [e for e in events if e["type"] == "transcript" and e["role"] == "user"][-1]
    assert user["speaker"] == "sarah" and validate(user) is None
    await core.turn("Who am I?", "h2", speaker="unknown")
    assert chat.asked[-1][1] == "(speaker: someone not recognised) Who am I?"
    await core.turn("Plain.", "h3")
    assert chat.asked[-1][1] == "Plain."
    assert "speaker" not in [e for e in events if e["type"] == "transcript" and e["role"] == "user"][-1]
    text = next(tmp_path.glob("*.md")).read_text(encoding="utf-8")
    assert "**Sarah:** Hi Synth." in text and "**Someone:** Who am I?" in text and "**You:** Plain." in text


def test_spoken_dance_requests():
    from synth.call import DANCE, DANCE_STOP, DANCE_WORDS
    said = {"Do the twist.": "twist", "Synth, can you do the chicken dance?": "chicken", "dance the Charleston": "charleston",
            "Do some jumping jacks": "jacks", "Show me the robot dance please.": "dance", "do the Cabbage Patch": "groove",
            "do the Russian dance": "russian", "Can you do some air drums?": "drums", "do the side twists": "twists",
            "do the conductor": "conductor", "Do some squats": "squats", "do the running man": "jog"}
    for text, style in said.items():
        m = DANCE.match(text)
        assert m and DANCE_WORDS[m.group(1).lower()] == style, text
    assert DANCE_STOP.match("Stop dancing.") and not DANCE_STOP.match("Why did you stop dancing?")
    for text in ("Do the twist and shout lyrics have a meaning?", "What is the Charleston?", "Do the dishes."):
        assert not DANCE.match(text), text
