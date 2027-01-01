"""Following the default audio device without a sound card: the follower's timing, the player and the mic reopening."""
import queue
import sys

import numpy as np
import pytest

from synth.audiodev import Follower, default_endpoint
from synth.voice import SR, Player


class Default:
    """A settable stand-in for the Windows default endpoint."""

    def __init__(self, cur="speakers"):
        self.cur, self.asked = cur, 0

    def __call__(self):
        self.asked += 1
        return self.cur


def test_follower_polls_once_a_second_and_reports_a_change():
    d = Default()
    f = Follower("render", endpoint_of=d, every=1.0, busy_s=3.0)
    assert f.endpoint == "speakers" and d.asked == 1
    assert f.due(10.0) is None and d.asked == 2
    d.cur = "headphones"
    assert f.due(10.5) is None and d.asked == 2                         # inside the poll interval: Windows not asked
    assert f.due(11.0) == "headphones"
    assert f.due(12.0) == "headphones"                                  # offered again until the caller says done
    f.done("headphones")
    assert f.due(13.0) is None and f.endpoint == "headphones"


def test_follower_waits_while_busy_then_forces():
    d = Default()
    f = Follower("render", endpoint_of=d, every=1.0, busy_s=3.0)
    d.cur = "headphones"
    assert f.due(1.0, busy=True) is None                                # mid-sentence: wait
    assert f.due(2.0, busy=True) is None
    assert f.due(3.0, busy=False) == "headphones"                       # idle: now
    assert f.due(4.0, busy=True) == "headphones"                        # busy for 3 s since first seen: the device is gone
    d.cur = "speakers"                                                  # switched back before anything was reopened
    assert f.due(5.0, busy=True) is None
    d.cur = "headphones"
    assert f.due(6.0, busy=True) is None                                # the 3 s start again


def test_follower_no_device_pinned_device_and_lost_stream():
    d = Default()
    f = Follower("render", endpoint_of=d)
    d.cur = None                                                        # no output device at all: nothing to do
    assert f.due(1.0) is None
    d.cur = "speakers"
    assert f.due(2.0) is None                                           # same endpoint as before
    assert f.due(3.0, have_stream=False) == "speakers"                  # the last reopen failed: try again
    off = Follower("render", endpoint_of=d, enabled=False)              # `device` pinned in the config
    d.cur = "headphones"
    assert off.due(10.0) is None and off.endpoint is None


@pytest.mark.skipif(sys.platform != "win32", reason="MMDevice API")
def test_default_endpoint_reads_windows():
    for flow in ("render", "capture"):
        e = default_endpoint(flow)
        assert e is None or (e.startswith("{") and e == default_endpoint(flow))   # None on a box without that device


class SwitchingPlayer(Player):
    """Player with a fake stream: counts opens, has a clock, and can refuse to open."""

    def __init__(self, follower):
        super().__init__(stream=False, follower=follower)
        self.opens, self.fail, self.now = 0, False, 100.0
        self._open()

    def _open(self):
        if self.fail:
            raise OSError("no such device")
        self.opens += 1
        self.stream, self.clock = object(), lambda: self.now

    def _close(self):
        self.stream, self.clock = None, None

    def _name(self):
        return f"device {self.opens}"


def test_player_moves_to_the_new_default_and_keeps_the_queue():
    d = Default()
    p = SwitchingPlayer(Follower("render", endpoint_of=d, every=1.0, busy_s=3.0))
    assert p.follow(1.0) is None and p.opens == 1
    d.cur = "headphones"
    assert p.follow(2.0) == "device 2" and p.opens == 2                 # idle: switched at once
    assert p.follow(3.0) is None
    # mid-sentence: u1 is playing, its start is waiting for the old stream's clock
    a = np.zeros(int(SR * 0.2), np.float32)
    env = (np.ones(10, np.float32), np.zeros(10, np.float32), np.ones(10, np.float32))
    p.enqueue("u1", a, env, last=True)

    class T:
        outputBufferDacTime = 150.0                                     # far ahead of the fake clock: stays pending
    p.callback(np.zeros((320, 1), np.float32), 320, T)
    assert p.pending and p.started.empty()
    d.cur = "speakers"
    assert p.follow(4.0) is None and p.follow(5.0) is None and p.opens == 2   # busy: wait
    assert p.follow(7.0) == "device 3"                                  # 3 s on: the old device is not draining
    assert p.started.get_nowait() == "u1" and not p.pending and not p.blocks  # the event is not lost with the old clock
    assert p.items and p.items[0][0] == "u1"                            # the rest of the sentence plays on the new device


def test_player_keeps_retrying_when_the_new_device_does_not_open():
    d = Default()
    p = SwitchingPlayer(Follower("render", endpoint_of=d))
    d.cur, p.fail = "headphones", True
    assert p.follow(1.0) is None and p.stream is None
    p.stop()                                                            # an interrupt with no stream must not raise
    assert p.follow(2.0) is None
    p.fail = False
    assert p.follow(3.0) == "device 2" and p.stream is not None
    d.cur = "speakers"
    assert Player(stream=False).follow(9.0) is None                     # no stream (tests): never follows


def test_player_drops_speech_while_the_output_is_down():
    """2026-12-29: a reopen that kept failing left the voice silent with every sentence queued and the core waiting
    for speech ends that never came. The events flow at once now and the audio is dropped."""
    d = Default()
    p = SwitchingPlayer(Follower("render", endpoint_of=d))
    d.cur, p.fail = "headphones", True
    assert p.follow(1.0) is None and p.stream is None
    a = np.zeros(int(SR * 0.2), np.float32)
    env = (np.ones(10, np.float32), np.zeros(10, np.float32), np.ones(10, np.float32))
    p.enqueue("u1", a, env, last=False)
    p.enqueue("u1", a, env, last=True)
    assert p.started.get_nowait() == "u1" and p.started.empty()
    assert p.finished.get_nowait() == "u1" and not p.items and p.dropped == 1
    p.fail = False
    assert p.follow(2.0) == "device 2"
    p.enqueue("u2", a, env, last=True)
    assert p.items and p.started.empty() and p.dropped == 1            # the output is back: queued for the stream


def test_refresh_portaudio_survives_a_dead_portaudio(monkeypatch):
    """An _initialize() that failed once left PortAudio down; every later refresh then failed on _terminate() before
    it reached the open, and the voice never came back (2026-12-29, 13:17:52)."""
    sd = pytest.importorskip("sounddevice")
    calls = []

    def boom():
        calls.append("terminate")
        raise RuntimeError("PortAudio not initialized")
    monkeypatch.setattr(sd, "_terminate", boom)
    monkeypatch.setattr(sd, "_initialize", lambda: calls.append("initialize"))
    from synth.audiodev import refresh_portaudio
    refresh_portaudio()
    assert calls == ["terminate", "initialize"]


def test_mic_moves_to_the_new_default_when_not_capturing():
    from synth.ears import Mic

    class SwitchingMic(Mic):
        def __init__(self, follower):
            super().__init__(queue.Queue(), stream=False, follower=follower)
            self.opens = 0
            self._open()

        def _open(self):
            self.opens += 1
            self.stream = object()

        def _close(self):
            self.stream = None

        def _name(self):
            return f"mic {self.opens}"

    d = Default("laptop mic")
    m = SwitchingMic(Follower("capture", endpoint_of=d, every=1.0, busy_s=3.0))
    assert m.follow(1.0) is None
    d.cur = "headset mic"
    assert m.follow(2.0, busy=True) is None                             # an utterance is being captured: wait
    assert m.follow(3.0, busy=False) == "mic 2"
    assert m.follow(4.0) is None and m.opens == 2
    assert Mic(queue.Queue(), stream=False).follow(9.0) is None
