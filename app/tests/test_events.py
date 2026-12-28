from synth.events import Snapshot, make, validate


def test_make_fills_header():
    ev = make("state", "hook", state="thinking")
    assert ev["v"] == 0 and ev["type"] == "state" and ev["source"] == "hook" and ev["ts"] > 0


def test_validate():
    assert validate(make("state", "cli", state="idle")) is None
    assert validate(make("state", "cli", state="dancing"))
    assert validate(make("emotion", "cli")) == "emotion: missing emotion"
    assert validate(make("mouth", "core", utt_id="u1", level=1.5))
    assert validate(make("mute", "cli", muted="yes"))
    assert validate({"v": 1, "type": "state", "state": "idle"})
    assert validate(make("whatever", "cli")) is None                 # unknown types pass through
    assert validate(make("gesture", "cli", name="wave")) is None
    assert validate(make("gesture", "cli", name="moonwalk")) == "unknown gesture 'moonwalk'"
    assert validate(make("dance", "cli")) is None
    assert validate(make("dance", "cli", seconds=30, bpm=136)) is None
    assert validate(make("dance", "cli", bpm=400)) == "dance: bpm must be 40..240"
    assert validate(make("beat", "core", bpm=128, t0=1.0)) is None
    assert validate(make("beat", "core")) == "beat: missing bpm"
    assert validate(make("scene", "cli", name="disco")) is None
    assert validate(make("scene", "cli", name="mars")) == "unknown scene 'mars'"
    assert validate(make("mode", "bus", mode="active")) is None
    assert validate(make("mode", "cli", mode="asleep")) == "unknown mode 'asleep'"
    assert validate(make("presence", "core", present=True, since=1.0, away_s=30)) is None
    assert validate(make("presence", "core", present=None)) is None
    assert validate(make("presence", "core", present="yes")) == "presence: present must be a bool or null"
    assert validate(make("watch", "cli", on=False)) is None
    assert validate("nope")


def test_snapshot_state_and_ttls():
    s = Snapshot()
    s.apply(make("state", "hook", state="working", detail="Bash", session_id="abc"), now=100)
    assert s.state == "working" and s.state_detail == "Bash" and s.session_id == "abc" and s.state_since == 100
    s.apply(make("state", "hook", state="working"), now=105)
    assert s.state_since == 100                                       # same state: since unchanged
    s.apply(make("emotion", "mcp", emotion="happy", ttl_ms=2000), now=110)
    s.apply(make("caption", "mcp", text="hi", ttl_ms=1000), now=110)
    assert s.current(now=110.5)["emotion"] == "happy" and s.current(now=110.5)["caption"] == "hi"
    assert s.current(now=111)["caption"] is None and s.current(now=111)["emotion"] == "happy"
    assert s.current(now=113)["emotion"] == "neutral" and s.current(now=113)["caption"] is None
    s.apply(make("speech", "core", phase="start", utt_id="u7"))
    assert s.speaking == "u7"
    s.apply(make("speech", "core", phase="end", utt_id="u7"))
    assert s.speaking is None
    s.apply(make("mute", "mcp", muted=True))
    assert s.event()["muted"] is True and s.event()["type"] == "snapshot"


def test_snapshot_keeps_the_attention_mode():
    s = Snapshot()
    assert s.mode == "idle"
    s.apply(make("mode", "bus", mode="active"), now=10.0)
    assert s.mode == "active" and s.mode_since == 10.0
    s.apply(make("mode", "bus", mode="active"), now=20.0)
    assert s.mode_since == 10.0
    assert s.current()["mode"] == "active"


def test_snapshot_keeps_presence_and_the_camera_switch():
    s = Snapshot()
    assert s.present is None and s.watching
    s.apply(make("presence", "core", present=True, since=5.0), now=5.0)
    assert s.present is True and s.present_since == 5.0
    s.apply(make("presence", "core", present=True, since=5.0), now=15.0)       # heartbeat: unchanged
    assert s.present_since == 5.0
    s.apply(make("watch", "cli", on=False), now=20.0)
    assert s.watching is False
