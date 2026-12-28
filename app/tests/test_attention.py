"""D47: active / idle attention and the music-dance gate (pure, fixed clock; the bus round trip is in test_bus)."""
from types import SimpleNamespace

from synth.attention import Attention
from synth.events import make, validate


def snap(state="idle", speaking=None, asleep=None):
    return SimpleNamespace(state=state, speaking=speaking, asleep=asleep)


def test_a_press_or_his_name_makes_him_active_and_a_quiet_half_minute_idles_him():
    a = Attention({}, now=1000.0)
    assert a.mode == "idle" and a.tick(1001.0, snap()) == []
    out = a.observe(make("interrupt", "core"), snap(), 1005.0)
    assert [e["mode"] for e in out] == ["active"] and validate(out[0]) is None
    assert a.observe(make("heard", "core", text="hi", utt_id="h1"), snap(), 1006.0) == []     # already active
    assert a.tick(1030.0, snap("thinking")) == []                                              # the answer runs
    assert a.tick(1040.0, snap("speaking", speaking="u1")) == []
    a.observe(make("speech", "core", phase="end", utt_id="u1"), snap(), 1041.0)
    assert a.tick(1070.0, snap()) == []                                                        # 29 s after the answer
    out = a.tick(1071.0, snap())
    assert [e["mode"] for e in out] == ["idle"] and a.mode == "idle"


def test_music_events_neither_wake_nor_reset_him():
    a = Attention({}, now=0.0)
    assert a.observe(make("beat", "beat", bpm=120, t0=0.0), snap(), 5.0) == []
    assert a.observe(make("dance", "beat", seconds=4, bpm=120), snap(), 6.0) == []
    assert a.mode == "idle" and a.quiet_since == 0.0


def test_the_dance_gate():
    a = Attention({"dance_idle_s": 30}, now=0.0)
    assert not a.allows_dance(10.0, snap()) and "of 30" in a.why(10.0, snap())                # idle 10 s only
    assert a.allows_dance(30.0, snap())
    assert not a.allows_dance(30.0, snap("working")) and a.why(30.0, snap("working")) == "state working"
    assert not a.allows_dance(30.0, snap(asleep="nap"))
    a.observe(make("say", "mcp", text="hi", utt_id="m1"), snap(), 40.0)                      # a status line: restart
    assert not a.allows_dance(60.0, snap()) and a.allows_dance(70.0, snap())
    a.observe(make("interrupt", "core"), snap(), 80.0)
    assert not a.allows_dance(200.0, snap()) and a.why(200.0, snap()) == "active"             # active: never
    a.tick(111.0, snap())
    assert a.mode == "idle" and not a.allows_dance(130.0, snap()) and a.allows_dance(141.0, snap())


def test_a_mode_event_from_the_cli_is_taken_as_is():
    a = Attention({}, now=0.0)
    assert a.observe(make("mode", "cli", mode="active"), snap(), 1.0) == [] and a.mode == "active"
    assert a.observe(make("mode", "cli", mode="idle"), snap(), 2.0) == [] and a.mode == "idle"
    assert a.observe(make("mode", "bus", mode="active"), snap(), 3.0) == [] and a.mode == "idle"   # our own echo


def test_leaving_the_desk_idles_him_at_once():
    a = Attention({}, now=0.0)
    a.observe(make("interrupt", "core"), snap(), 1.0)
    assert a.mode == "active"
    out = a.observe(make("presence", "core", present=False, since=5.0), snap(), 5.0)
    assert [e["mode"] for e in out] == ["idle"]
    assert a.observe(make("presence", "core", present=True, since=9.0, away_s=4), snap(), 9.0) == [] and a.mode == "idle"
