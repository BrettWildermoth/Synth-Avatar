"""D48: desk presence from faces + motion (the pure `Presence`; the camera and detector are live-only).
D49: `Identity` — who is at the desk from face embeddings against the people store."""
import numpy as np

from synth.events import Snapshot, make, validate
from synth.eyes import Identity, Presence
from synth.people import People, unit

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


def vec(seed: int) -> np.ndarray:
    return unit(np.random.default_rng(seed).standard_normal(128))


def near(v: np.ndarray, sim: float, seed: int = 0) -> np.ndarray:
    r = unit(np.random.default_rng(100 + seed).standard_normal(len(v)))
    r = unit(r - (r @ v) * v)
    return unit(sim * v + np.sqrt(1 - sim * sim) * r)


ID_CFG = {**CFG, "unknown_after_s": 5.0, "learn_gap_s": 10.0}


def test_identity_holds_brett_learns_and_calls_a_stranger_unknown(tmp_path):
    people = People(tmp_path)
    b = vec(1)
    people.add("face", "brett", b)
    evs = []
    p = Presence(evs.append, ID_CFG, now=0.0)
    ident = Identity(people, ID_CFG)
    for t in (0.0, 1.0, 2.0):
        p.frame(1, False, t)
    assert p.present is True and evs[-1]["who"] is None
    assert ident.embedding(near(b, 0.5, 1), 2.0) is True and ident.who == "brett"      # above match (0.40) ...
    assert people.count("brett", "face") == 1                                           # ... below learn (0.55): nothing added
    p.identify(ident.who, 2.0)
    assert evs[-1]["type"] == "presence" and evs[-1]["who"] == "brett" and validate(evs[-1]) is None
    assert ident.embedding(near(b, 0.7, 2), 3.0) is False                                # held, no change ...
    assert people.count("brett", "face") == 2                                            # ... 0.7 >= learn: a prototype added
    assert ident.embedding(near(b, 0.6, 3), 5.0) is False and people.count("brett", "face") == 2   # inside the 10 s learn gap
    assert ident.embedding(near(b, 0.6, 3), 13.5) is False and people.count("brett", "face") == 3  # a new pose, learned
    assert ident.embedding(vec(9), 14.0) is False and ident.who == "brett"               # a stranger's frame mid-episode: held
    p.tick(40.0)                                                                         # away: identity goes with it
    assert p.present is False and evs[-1]["who"] is None
    ident.reset()
    assert ident.who is None
    for t in (100.0, 101.0, 102.0):
        p.frame(1, False, t)
    s = vec(9)
    assert ident.embedding(s, 102.0) is False and ident.who is None                      # not yet: 5 s of no match first
    assert ident.embedding(s, 106.0) is False
    assert ident.embedding(s, 107.5) is True and ident.who == "unknown" and len(ident.recent) == 3
    p.identify(ident.who, 107.5)
    assert evs[-1]["who"] == "unknown"
    snap = Snapshot()
    snap.apply(evs[-1], 107.5)
    assert snap.present is True and snap.who == "unknown"
    snap.apply(make("presence", "core", present=False, since=200.0, who=None), 200.0)
    assert snap.who is None


def test_an_introduction_seeds_the_face_enrolment_with_the_frames_already_seen(tmp_path):
    """D49 C: `enrol` with seed starts the set from the unrecognised frames the eyes hold, then captures as usual."""
    people = People(tmp_path)
    people.add("face", "brett", vec(1))
    ident = Identity(people, ID_CFG)
    s = vec(4)
    for i in range(6):
        ident.embedding(near(s, 0.9, i), 100.0 + i)
    assert ident.who == "unknown" and len(ident.recent) == 6
    assert ident.start_enrol("Sarah", 20.0, 106.0, seed=True) == "sarah" and ident.enrol[2] >= 1
    assert len(ident.recent) == 0 and not (tmp_path / "sarah.npz").exists()
    name, count = ident.finish_enrol(127.0)
    assert name == "sarah" and count >= 1 and ident.who == "sarah" and (tmp_path / "sarah.npz").exists()
    assert validate(make("enrol", "core", name="sarah", kind="face", seed=True)) is None


def test_nobody_enrolled_means_no_identity_and_enrolment_captures(tmp_path):
    people = People(tmp_path)
    ident = Identity(people, ID_CFG)
    assert ident.embedding(vec(2), 0.0) is False and ident.who is None                  # nobody to compare with: never "unknown"
    assert ident.embedding(vec(2), 30.0) is False and ident.who is None
    assert ident.start_enrol("Sarah", 20.0, 100.0) == "sarah"
    s = vec(3)
    for i in range(10):
        assert ident.embedding(near(s, 0.9, i), 101.0 + i) is False
    assert ident.finish_enrol(110.0) is None                                             # still capturing
    assert not (tmp_path / "sarah.npz").exists()                                         # saved at the end, not per frame
    name, count = ident.finish_enrol(121.0)
    assert name == "sarah" and 1 <= count <= 10 and (tmp_path / "sarah.npz").exists()
    assert ident.who == "sarah" and ident.finish_enrol(122.0) is None
    assert validate(make("enrolled", "core", name=name, kind="face", count=count)) is None
    assert validate(make("enrol", "cli", name="sarah", seconds=20.0)) is None
    assert validate(make("presence", "core", present=True, since=0.0, who=5)) is not None
    assert ident.embedding(near(s, 0.8), 130.0) is False and ident.who == "sarah"
    People(tmp_path).forget("sarah")                                                               # `synth people forget` from another process
    ident.refresh()
    assert ident.who is None and ident.people.names() == []
