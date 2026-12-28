"""D48: desk presence from faces + motion (the pure `Presence`; the camera and detector are live-only)."""
from synth.eyes import Presence
from synth.events import validate

CFG = {"arrive_s": 2.0, "face_hold_s": 20.0, "motion_hold_s": 60.0, "heartbeat_s": 10.0, "wave_after_min": 10.0}


def test_arrival_turning_away_leaving_and_coming_back():
    evs = []
    p = Presence(evs.append, CFG, now=0.0)
    for i in range(10):                                   # 1.8 s of faces: not yet
        p.frame(1, False, i * 0.2)
    assert p.present is None and evs == []
    p.frame(1, False, 2.0)                                # 2 s: at the desk
    assert p.present is True
    assert evs[-1]["type"] == "presence" and evs[-1]["present"] is True and "away_s" not in evs[-1]
    assert validate(evs[-1]) is None
    for t in range(3, 60):                                # turned away, moving: motion within 60 s of a face counts
        p.frame(0, True, float(t))
    assert p.present is True
    p.frame(0, True, 70.0)                                # motion 68 s after the last face no longer counts ...
    assert p.present is True                              # ... but the last counted motion (59 s) is only 11 s old
    p.tick(80.0)                                          # 21 s of nothing: away
    assert p.present is False and evs[-1]["present"] is False
    n = len(evs)
    p.tick(85.0)
    assert len(evs) == n                                  # no heartbeat yet
    p.tick(91.0)
    assert len(evs) == n + 1 and evs[-1]["present"] is False          # heartbeat
    for t in (700.0, 701.0, 702.0):                       # back after 10 min
        p.frame(1, False, t)
    assert p.present is True and evs[-1]["present"] is True and evs[-1]["away_s"] == 622.0
    assert not any(e["type"] == "say" for e in evs)       # greet is off by default


def test_a_glimpse_is_not_an_arrival():
    evs = []
    p = Presence(evs.append, CFG, now=0.0)
    p.frame(1, False, 0.0)
    p.frame(1, False, 1.0)
    p.frame(0, False, 2.0)                                # 1 s of faces, then nothing
    p.frame(1, False, 5.0)                                # a new run starts here, not at 0
    p.frame(1, False, 6.5)
    assert p.present is None
    p.frame(1, False, 7.0)
    assert p.present is True


def test_greet_after_a_long_absence_and_the_camera_switch():
    evs = []
    p = Presence(evs.append, {**CFG, "greet": True}, now=0.0)
    for t in (0.0, 1.0, 2.0):
        p.frame(1, False, t)
    p.tick(30.0)                                          # away
    assert p.present is False
    for t in (700.0, 701.0, 702.0):
        p.frame(1, False, t)
    assert [e["type"] for e in evs[-2:]] == ["presence", "say"] and evs[-1]["text"] == "Welcome back."
    p.handle({"type": "watch", "on": False}, 710.0)       # camera closed: presence unknown
    assert p.present is None and evs[-1]["present"] is None and not p.watching
    n = len(evs)
    p.tick(730.0)
    assert len(evs) == n                                  # no heartbeat while unknown
    p.handle({"type": "watch", "on": True}, 740.0)
    assert p.watching
