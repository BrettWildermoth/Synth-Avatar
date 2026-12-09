"""Phase 4: push-to-talk state machine (no Whisper, no mic) and the voice's interrupt."""
import numpy as np

from synth.ears import SR, PushToTalk
from synth.events import validate


def test_ptt_press_release_publishes_heard():
    events, heard = [], []
    ptt = PushToTalk(events.append, lambda a: heard.append(len(a)) or "flash the board", min_hold=0.3)
    ptt.press(10.0)
    ptt.press(10.1)                                                   # key repeat: ignored
    assert [(e["type"], e.get("state")) for e in events] == [("interrupt", None), ("state", "listening")]
    text = ptt.release(11.2, np.zeros(SR, np.float32))
    assert text == "flash the board" and heard == [SR]
    ev = events[-1]
    assert validate(ev) is None and ev["type"] == "heard" and ev["text"] == text and ev["utt_id"].startswith("h")
    assert ev["held_s"] == 1.2 and ev["ms"] >= 0
    assert ptt.release(11.3, np.zeros(SR, np.float32)) is None        # not pressed: nothing


def test_ptt_short_press_and_silence_go_idle():
    events = []
    ptt = PushToTalk(events.append, lambda a: "", min_hold=0.3)
    ptt.press(1.0)
    assert ptt.release(1.1, np.zeros(SR, np.float32)) is None         # too short
    assert events[-1]["state"] == "idle"
    ptt.press(2.0)
    assert ptt.release(3.0, np.zeros(SR, np.float32)) is None         # Whisper heard nothing
    assert events[-1]["state"] == "idle" and not any(e["type"] == "heard" for e in events)


def test_ptt_interrupts_on_every_press():
    """Always, not only while a `speech` is open: presses between sentences and during the thinking pause count too."""
    events = []
    ptt = PushToTalk(events.append, lambda a: "stop")
    ptt.press(0.0)
    assert [e["type"] for e in events] == ["interrupt", "state"]
    assert validate(events[0]) is None
    ptt.release(1.0, np.zeros(SR, np.float32))
    ptt.press(5.0)
    assert [e["type"] for e in events][-2:] == ["interrupt", "state"]
