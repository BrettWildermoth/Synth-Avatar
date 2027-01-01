"""Phase 3 voice logic without a GPU or a sound device: chunking, envelope, player fill, event order."""
import numpy as np
import pytest

from synth.voice import HOP_S, SR, Player, Voice, chunks, envelope


def test_chunks():
    assert chunks("Build passed. Flashing now!") == ["Build passed.", "Flashing now!"]
    assert chunks('"Last gasp." Keeps it short.') == ['"Last gasp."', "Keeps it short."]
    long = "The build passed on the first try after the include fix, so I flashed the board and the LED blinks at one hertz now. Done."
    c = chunks(long)
    assert len(c) == 3 and c[0].endswith("fix,") and c[1].startswith("so I flashed") and c[2] == "Done."
    assert chunks("   ") == []
    assert chunks("No boundary here " * 8)[0].count(" ") > 20          # nothing to cut on: left whole


def tone(seconds, freq=220.0, amp=0.5):
    t = np.arange(int(SR * seconds)) / SR
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_envelope_follows_audio():
    a = np.concatenate([np.zeros(int(SR * 0.3), np.float32), tone(0.4), np.zeros(int(SR * 0.3), np.float32)])
    e, s, _ = envelope(a)
    assert len(e) == len(s) == int(len(a) / (SR * HOP_S))
    assert e[:10].max() == 0.0 and e[20:30].min() > 0.8 and e[-5:].max() < 0.3
    assert e[16] > e[15] > e[14] >= 0                                    # 40 ms attack ramps, not a step
    assert e.max() <= 1.0
    # shape: a 220 Hz tone is "oo" (negative), a 3 kHz tone is "ee" (positive); silence stays near 0
    assert s[25:30].mean() < -0.5 and abs(s[:10]).max() < 0.01
    _, s2, _ = envelope(np.concatenate([np.zeros(int(SR * 0.3), np.float32), tone(0.4, 3000.0)]))
    assert s2[25:30].mean() > 0.5


def test_player_fill_and_events():
    p = Player(stream=False)
    a1, a2 = tone(0.05), tone(0.03, 440)
    p.enqueue("u1", a1, envelope(a1), last=False)
    p.enqueue("u1", a2, envelope(a2), last=True)
    p.enqueue("u2", tone(0.02), (np.ones(1, np.float32), np.zeros(1, np.float32), np.ones(1, np.float32)), last=True)
    frames = int(SR * 0.02)
    out = np.zeros((frames, 1), np.float32)
    played = []
    for _ in range(8):
        p.callback(out, frames)
        played.append(out.copy())
    audio = np.concatenate(played)[:, 0]
    expected = np.concatenate([a1, a2, tone(0.02)])
    assert np.allclose(audio[: len(expected)], expected) and np.all(audio[len(expected):] == 0)
    assert [p.started.get(), p.started.get()] == ["u1", "u2"] and p.started.empty()
    assert [p.finished.get(), p.finished.get()] == ["u1", "u2"] and p.finished.empty()
    assert p.level() == (None, 0.0, 0.0, 0.0)
    p.enqueue("u3", tone(0.1), (np.linspace(0, 1, 5, dtype=np.float32), np.full(5, -0.5, np.float32), np.ones(5, np.float32)), last=True)
    assert p.level()[:3] == ("u3", 0.0, -0.5)
    p.callback(out, frames)                                              # one hop in -> second env entry
    assert p.level()[1] == pytest.approx(0.25)


class FakePlayer(Player):
    def __init__(self):
        super().__init__(stream=False)

    def play_all(self):
        frames = int(SR * HOP_S)
        out = np.zeros((frames, 1), np.float32)
        while self.items:
            self.callback(out, frames)


def wait_for(cond, timeout=3.0):
    import time
    t = time.time()
    while time.time() - t < timeout:
        if cond():
            return True
        time.sleep(0.01)
    return False


def test_voice_event_order():
    events = []
    player = FakePlayer()
    v = Voice(events.append, lambda text: tone(0.1 + 0.001 * len(text)), player)
    v.handle({"type": "snapshot", "muted": False})
    v.handle({"type": "say", "text": "Build passed. Flashing now.", "utt_id": "m1", "emotion": "happy"})
    assert wait_for(lambda: len(player.items) == 2)
    frames = int(SR * HOP_S)
    out = np.zeros((frames, 1), np.float32)
    player.callback(out, frames)                                        # first hop of chunk 1
    v.tick(0.0)
    assert [e["type"] for e in events] == ["emotion", "speech", "mouth"]       # emotion first: face reacts before voice
    assert events[0]["emotion"] == "happy" and events[0]["ttl_ms"] > 2000
    assert events[1]["phase"] == "start" and events[1]["utt_id"] == "m1" and events[1]["text"].startswith("Build")
    assert events[2]["utt_id"] == "m1" and 0.0 <= events[2]["level"] <= 1.0 and -1.0 <= events[2]["shape"] <= 1.0
    player.play_all()
    v.tick(1.0)
    assert events[-1] == {**events[-1], "type": "speech", "phase": "end", "utt_id": "m1"}
    assert sum(e["type"] == "speech" for e in events) == 2


def test_voice_reports_dropped_speech_on_the_window():
    events = []
    player = FakePlayer()
    v = Voice(events.append, lambda text: tone(0.1), player)
    player.dropped = 1
    v.tick(10.0)
    v.tick(11.0)
    errs = [e for e in events if e["type"] == "state" and e["state"] == "error"]
    assert len(errs) == 1 and "no audio output" in errs[0]["detail"] and errs[0]["ttl_ms"] == 4000
    player.dropped = 2
    v.tick(20.0)                                                      # within 30 s: no second caption
    v.tick(50.0)
    assert len([e for e in events if e["type"] == "state"]) == 2


def test_voice_mute_and_summary_rule():
    events = []
    player = FakePlayer()
    v = Voice(events.append, lambda text: tone(0.05), player, speak_summaries=True)
    v.handle({"type": "summary", "text": "Done."})                        # no say this turn -> spoken
    assert wait_for(lambda: len(player.items) == 1)
    player.play_all()
    v.handle({"type": "state", "state": "thinking", "source": "hook", "session_id": "s"})   # new prompt
    v.handle({"type": "say", "text": "Hi.", "utt_id": "m2"})
    v.handle({"type": "summary", "text": "Said hi."})                     # Claude spoke this turn -> skipped
    assert wait_for(lambda: len(player.items) == 1)
    import time
    time.sleep(0.1)
    assert len(player.items) == 1 and player.items[0][0] == "m2"
    player.play_all()
    v.handle({"type": "mute", "muted": True})
    v.handle({"type": "say", "text": "Silent.", "utt_id": "m3"})
    time.sleep(0.1)
    assert not player.items and v.requests.empty()
    v.handle({"type": "mute", "muted": False})
    v.handle({"type": "say", "text": "Back.", "utt_id": "m4"})
    assert wait_for(lambda: len(player.items) == 1)


def test_player_reads_level_at_dac_time():
    """The callback fills ~200 ms ahead of the loudspeaker; level() and started/finished follow the stream clock."""
    from types import SimpleNamespace
    p = Player(stream=False)
    clock = [0.0]
    p.clock = lambda: clock[0]
    n = SR                                                              # 1 s of audio, env ramps 0 -> 1 over the second
    env = np.linspace(0, 1, int(n / (SR * HOP_S)), dtype=np.float32)
    p.enqueue("u1", np.zeros(n, np.float32), (env, np.zeros_like(env), env), last=True)
    frames = int(SR * HOP_S)
    out = np.zeros((frames, 1), np.float32)
    lat = 0.2
    for k in range(int(n / frames)):                                    # fill the whole second, each block 0.2 s ahead
        t = k * HOP_S
        p.callback(out, frames, SimpleNamespace(currentTime=t, outputBufferDacTime=t + lat))
    p.sync()
    assert p.started.empty() and p.finished.empty()                     # nothing has reached the DAC yet
    assert p.level() == (None, 0.0, 0.0, 0.0)
    clock[0] = lat + 0.5                                                # the DAC is half way through the audio
    p.sync()
    assert p.started.get_nowait() == "u1" and p.finished.empty()
    utt, level, _, _ = p.level()
    assert utt == "u1" and level == pytest.approx(0.5, abs=0.03)
    p.callback(out, frames, SimpleNamespace(currentTime=1.0, outputBufferDacTime=1.0 + lat))   # the stream runs on: silence
    clock[0] = lat + 1.0 + 0.05
    p.sync()
    assert p.finished.get_nowait() == "u1"
    assert p.level()[0] is None                                         # silence block after the audio closes the mouth


def test_interrupt_stops_and_closes_utterances():
    events = []
    player = FakePlayer()
    v = Voice(events.append, lambda text: tone(0.3), player)
    v.handle({"type": "snapshot", "muted": False})
    v.handle({"type": "say", "text": "First sentence. Second sentence.", "utt_id": "m1"})
    assert wait_for(lambda: len(player.items) == 2)
    frames = int(SR * HOP_S)
    player.callback(np.zeros((frames, 1), np.float32), frames)
    v.tick(0.0)
    assert events[-2]["type"] == "speech" and events[-2]["phase"] == "start"
    calls = []
    player.stream = type("S", (), {"abort": lambda s: calls.append("abort"), "start": lambda s: calls.append("start")})()
    v.handle({"type": "interrupt"})
    assert calls == ["abort", "start"]                                # the buffered 200 ms is flushed, then it runs again
    assert player.items == [] and v.meta == {}
    assert events[-1] == {**events[-1], "type": "speech", "phase": "end", "utt_id": "m1"}
    v.handle({"type": "say", "text": "After.", "utt_id": "m2"})        # the voice still works afterwards
    assert wait_for(lambda: len(player.items) == 1) and player.items[0][0] == "m2"
