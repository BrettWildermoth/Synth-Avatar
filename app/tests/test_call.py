"""Phase 4: the call core — sentence splitter, mood tag, screen detail, turn event order, interrupt."""
import asyncio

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
    def __init__(self, reply: str, delay: float = 0.0):
        self.reply, self.delay, self.interrupted = reply, delay, 0

    async def ask(self, text):
        for i in range(0, len(self.reply), 7):
            if self.delay:
                await asyncio.sleep(self.delay)
            yield self.reply[i:i + 7]

    async def interrupt(self):
        self.interrupted += 1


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
