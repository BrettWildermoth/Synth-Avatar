"""Phase 4 + D38: push-to-talk state machine, the always-listening segmenter with its barge-in gate (no Whisper, no
mic, a scripted VAD), and Whisper's hallucination gate."""
import numpy as np

from synth.ears import FRAME, SR, Listener, PushToTalk, keep_segment, wake_re, wake_text
from synth.events import validate

DT = FRAME / SR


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


def test_hear_labels_the_speaker_beside_whisper():
    """D49 B: a SpeakerId's fields ride on the heard event; Whisper and the embedding run side by side."""
    class Sid:
        enrol = False
        got = []
        def enrolling(self, now):
            return self.enrol
        def label(self, audio, spoken_s, now):
            self.got.append(round(spoken_s, 1))
            return {"speaker": "brett", "speaker_score": 0.71} if spoken_s >= 2.5 else {"speaker": None, "speaker_score": None}
    events = []
    ptt = PushToTalk(events.append, lambda a: "hello there", min_hold=0.3, speaker=Sid())
    ptt.press(0.0)
    ptt.release(4.0, np.zeros(4 * SR, np.float32))
    ev = events[-1]
    assert ev["type"] == "heard" and ev["speaker"] == "brett" and ev["speaker_score"] == 0.71 and validate(ev) is None
    ptt.press(10.0)
    ptt.release(11.0, np.zeros(SR, np.float32))
    assert events[-1]["type"] == "heard" and events[-1]["speaker"] is None
    ptt.speaker.enrol = True                                           # a voice enrolment: collected, not a prompt
    ptt.press(20.0)
    ptt.release(24.0, np.zeros(4 * SR, np.float32))
    assert events[-1]["type"] == "state" and Sid.got[-1] == 4.0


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


# -- always listening ----------------------------------------------------------------------------------------------
def frame(level: float) -> np.ndarray:
    """A 32 ms frame of noise at a linear rms level."""
    return (np.random.default_rng(0).standard_normal(FRAME) * level).astype(np.float32)


class ScriptedVad:
    """Speech probability from the frame's level: loud = speech, quiet = silence."""

    def __call__(self, f: np.ndarray) -> float:
        return 0.95 if float(np.sqrt(np.mean(f ** 2))) > 0.003 else 0.05


def run(lst: Listener, t0: float, levels: list[float]) -> tuple[float, list[str]]:
    """Feed one frame per level from t0; return (end time, texts heard)."""
    heard, t = [], t0
    for lv in levels:
        text = lst.feed(frame(lv), t)
        if text:
            heard.append(text)
        t += DT
    return t, heard


def test_listener_segments_speech_with_pre_roll_and_hangover():
    events, got = [], []
    lst = Listener(events.append, lambda a: got.append(len(a)) or "hello synth", ScriptedVad())
    t, heard = run(lst, 100.0, [0.0] * 20 + [0.05] * 30 + [0.0] * 30)   # 0.64 s silence, 0.96 s speech, 0.96 s silence
    assert heard == ["hello synth"]
    kinds = [(e["type"], e.get("state", e.get("text"))) for e in events]
    assert kinds[0] == ("state", "listening") and kinds[-1] == ("heard", "hello synth")
    assert "interrupt" not in [k for k, _ in kinds]                    # nobody was speaking: no barge-in
    # capture = pre-roll (9 frames, ending with the 3 onset frames) + 27 more speech + 22 silence (end_silence 0.7 s)
    assert got == [(9 + 27 + 22) * FRAME]
    assert events[-1]["held_s"] == round(30 * DT, 2)


def test_listener_drops_short_blips_and_quiet_captures():
    events = []
    lst = Listener(events.append, lambda a: "no", ScriptedVad())
    _, heard = run(lst, 0.0, [0.0] * 5 + [0.05] * 5 + [0.0] * 30)       # 0.16 s of speech: under min_speech
    assert heard == [] and [e["type"] for e in events] == ["state", "state"]
    assert events[-1]["state"] == "idle"
    events.clear()
    lst = Listener(events.append, lambda a: "no", ScriptedVad(), {"min_dbfs": -40.0})
    _, heard = run(lst, 0.0, [0.0] * 5 + [0.005] * 30 + [0.0] * 30)     # -46 dBFS: too quiet to be Brett
    assert heard == [] and events[-1]["state"] == "idle"


def test_listener_closed_or_paused_hears_nothing():
    events = []
    lst = Listener(events.append, lambda a: "x", ScriptedVad(), {"open": False})
    _, heard = run(lst, 0.0, [0.05] * 40 + [0.0] * 30)
    assert heard == [] and events == []
    assert lst.toggle() is True and events[-1]["type"] == "listen" and events[-1]["open"] is True
    assert validate(events[-1]) is None
    lst.paused = True                                                 # Right Ctrl held: push-to-talk owns the mic
    _, heard = run(lst, 10.0, [0.05] * 40 + [0.0] * 30)
    assert heard == []
    lst.paused = False
    _, heard = run(lst, 20.0, [0.05] * 40 + [0.0] * 30)
    assert heard == ["x"]
    lst.handle({"type": "listen", "open": False}, 30.0)
    assert lst.open is False


def synth_talks(lst: Listener, t0: float, n: int, echo: float, extra: float = 0.0) -> float:
    """Synth speaks for n frames from t0: her loudness goes out as `mouth` rms, the mic hears it 100 ms later at
    `echo` x that level (+ `extra` of someone else's voice, uncorrelated)."""
    rng = np.random.default_rng(1)
    loud = 0.1 + 0.1 * np.abs(np.sin(np.arange(n) * 0.6)) + 0.05 * rng.random(n)     # syllable-like
    lst.handle({"type": "speech", "phase": "start", "utt_id": "u1"}, t0)
    t = t0
    for i in range(n):
        lst.handle({"type": "mouth", "utt_id": "u1", "level": 0.5, "rms": float(loud[i])}, t)
        j = i - 3                                                     # the mic lags ~100 ms (3 frames)
        mic = echo * loud[j] if j >= 0 else 0.0
        lst.feed(frame(mic + extra), t)
        t += DT
    return t


def test_listener_ignores_its_own_echo_while_synth_speaks():
    events = []
    lst = Listener(events.append, lambda a: "x", ScriptedVad())
    t = synth_talks(lst, 50.0, 150, echo=0.1)                         # 4.8 s of Synth, -40..-30 dBFS of echo
    assert all(e["type"] != "interrupt" for e in events) and lst.buf is None
    assert lst.gain is not None and 0.05 < lst.gain < 0.2 and abs(lst.lag - 0.1) <= 0.03
    lst.handle({"type": "speech", "phase": "end", "utt_id": "u1"}, t)
    assert events == []


def test_listener_closes_the_capture_when_synth_starts_speaking():
    """2026-12-29: a capture that opened in a gap of Synth's speech ran on through his whole reply (the gate guards
    only the onset; his voice keeps the VAD voiced) and his words came back as Someone. `speech start` closes it."""
    events = []
    lst = Listener(events.append, lambda a: "I'm Sarah", ScriptedVad())
    t, heard = run(lst, 100.0, [0.0] * 20 + [0.05] * 40)                 # 1.28 s of speech, capture running
    assert lst.buf is not None and heard == []
    lst.handle({"type": "speech", "phase": "start", "utt_id": "u1"}, t)
    t, heard = run(lst, t, [0.05] * 3)                                     # the next frame closes it
    assert heard == ["I'm Sarah"] and lst.buf is None
    assert events[-1]["type"] == "heard" and events[-1]["text"] == "I'm Sarah"
    assert lst.last_gate.get("corr") is None                              # the frames after it: gated as echo
    events.clear()
    lst.handle({"type": "speech", "phase": "end", "utt_id": "u1"}, t)
    t, heard = run(lst, t + 1.0, [0.0] * 20 + [0.05] * 5)                 # 0.16 s of speech, then he speaks
    lst.handle({"type": "speech", "phase": "start", "utt_id": "u2"}, t)
    t, heard = run(lst, t, [0.05] * 2)
    assert heard == [] and lst.buf is None                                 # under min_speech: dropped
    assert events[-1]["type"] == "state" and events[-1]["state"] == "idle"


def test_listener_barges_in_on_a_real_voice():
    events = []
    lst = Listener(events.append, lambda a: "stop", ScriptedVad())
    t = synth_talks(lst, 50.0, 90, echo=0.1)                          # learn the echo path first
    assert events == []
    t = synth_talks(lst, t, 40, echo=0.1, extra=0.5)                   # Brett talks over her, 14 dB above the echo
    kinds = [e["type"] for e in events]
    assert kinds[:2] == ["interrupt", "state"] and events[1]["state"] == "listening"
    assert lst.buf is not None                                        # capturing what Brett is saying
    lst.handle({"type": "speech", "phase": "end", "utt_id": "u1"}, t)   # the voice stopped on the interrupt
    _, heard = run(lst, t, [0.5] * 10 + [0.0] * 30)
    assert heard == ["stop"] and events[-1]["type"] == "heard"


def test_whisper_hallucination_gate():
    assert keep_segment(0.05, -0.3, "flash the board")
    assert not keep_segment(0.8, -0.3, "Thank you.")                 # silence decoded as a phrase
    assert not keep_segment(0.4, -1.4, "Thank you.")
    assert keep_segment(0.4, -0.5, "thanks")
    assert not keep_segment(0.0, 0.0, "   ")


# -- idle attention: the wake phrase (D47) ------------------------------------------------------------------------
def test_wake_text():
    rx = wake_re(["synth", "cynth"])
    assert wake_text("Hey Synth, what's the time?", rx) == "what's the time?"
    assert wake_text("synth", rx) == "Hey Synth"
    assert wake_text("Okay, Cynth. Dance.", rx) == "Dance."
    assert wake_text("the synth is loud", rx) is None
    assert wake_text("la la la, hey Synth, stop", rx) == "stop"                 # the song's words first
    assert wake_text("I said okay synth come here", rx) == "come here"
    assert wake_text("synthesizer music", rx) is None


def test_listener_in_idle_mode_needs_the_wake_phrase():
    events, said = [], ["la la la", "hey synth, what's the time", "Synth"]
    lst = Listener(events.append, lambda a: said.pop(0), ScriptedVad())
    lst.handle({"type": "mode", "mode": "idle"}, 100.0)
    speech = [0.0] * 20 + [0.05] * 30 + [0.0] * 30
    t, heard = run(lst, 100.0, speech)                     # the song's words, or someone else: nothing on the bus
    assert heard == [] and events == []
    t, heard = run(lst, t, speech)                         # his name: as a press, then what followed it
    assert heard == ["what's the time"]
    assert [e["type"] for e in events] == ["interrupt", "state", "heard"]
    assert events[1]["state"] == "listening" and events[2]["text"] == "what's the time" and events[2]["wake"]
    assert validate(events[2]) is None
    events.clear()
    t, heard = run(lst, t, speech)                         # the name alone: Claude gets it and answers
    assert heard == ["Hey Synth"] and events[-1]["text"] == "Hey Synth"
    lst.handle({"type": "mode", "mode": "active"}, t)      # active again: every utterance is a prompt
    said.append("and now")
    t, heard = run(lst, t, speech)
    assert heard == ["and now"] and events[-2]["state"] == "listening" and "wake" not in events[-1]


def test_listener_in_idle_mode_still_feeds_a_voice_enrolment():
    """D49 B: `synth people enrol --voice` from the terminal finds him in idle mode; every utterance must count."""
    class Sid:
        def __init__(self):
            self.got = []
        def enrolling(self, now):
            return True
        def label(self, audio, spoken_s, now):
            self.got.append(round(spoken_s, 1))
            return {"speaker": "brett"}
    sid, events = Sid(), []
    lst = Listener(events.append, lambda a: "la la la", ScriptedVad(), speaker=sid)
    lst.handle({"type": "mode", "mode": "idle"}, 100.0)
    speech = [0.0] * 20 + [0.05] * 30 + [0.0] * 30
    t, heard = run(lst, 100.0, speech)
    assert heard == [] and events == []                    # still not for him
    assert sid.got == [1.0]                                # but the enrolment got the utterance (1 s voiced)


def test_listener_wakes_mid_capture_when_music_keeps_the_vad_busy():
    """v0.9.1: with music on the capture never ends at silence; the name is looked for every wake_poll_s."""
    events, said = [], ["la la la", "la la hey synth stop", "hey synth stop please"]
    lst = Listener(events.append, lambda a: said.pop(0) if said else "", ScriptedVad())
    lst.handle({"type": "mode", "mode": "idle"}, 100.0)
    t, heard = run(lst, 100.0, [0.0] * 20 + [0.05] * 150)              # 4.8 s of "song", never a pause
    assert heard == [] and len(said) == 1                               # two polls so far: the second heard his name
    assert [e["type"] for e in events] == ["interrupt", "state"]        # ... and woke him at once
    t, heard = run(lst, t, [0.05] * 170)                                # the song goes on: the prompt closes 5 s later
    assert heard == ["stop please"] and said == []
    assert [e["type"] for e in events] == ["interrupt", "state", "heard"]
    assert events[2]["text"] == "stop please" and events[2]["wake"]
