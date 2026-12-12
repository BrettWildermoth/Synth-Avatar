"""The face driver (phase 5): pure, no torch. Loop / blink schedule, mouth smoothing, mood source vs delta,
cross-fades, the cacheable flag."""
from synth.face.driver import (DEFAULT_MOODS, EYE_OPEN, FADE_S, FPS, MOOD_RAMP_S, Driver, blink_eye, blink_schedule,
                               loop_len, ping_pong)


def test_loop_is_a_seamless_ping_pong():
    assert ping_pong(5) == [0, 1, 2, 3, 4, 3, 2, 1] and loop_len(5) == 8
    assert loop_len(1000) == 2 * 200 - 2 and len(ping_pong(1000)) == loop_len(1000)
    seq = ping_pong(1000)
    assert max(abs(seq[i] - seq[(i + 1) % len(seq)]) for i in range(len(seq))) == 1   # no jump at the wrap


def test_blink_schedule_is_fixed_and_spaced():
    s = blink_schedule(398)
    assert s == blink_schedule(398) and len(s) >= 2
    assert all(3 * FPS <= b - a <= 5 * FPS for a, b in zip(s, s[1:])) and s[-1] < 398 - 4
    i = s[0]
    assert [blink_eye(i + k, s) for k in range(-1, 5)] == [1.0, 0.5, 0.0, 0.0, 0.5, 1.0]
    assert EYE_OPEN == 0.35


def frames(drv, snap, t0, n, level=None, shape=0.0):
    out = []
    for k in range(n):
        t = t0 + k / FPS
        if level is not None:
            drv.mouth(level, t, shape)
        out.append(drv.params(snap, t))
    return out


def test_idle_is_cacheable_and_indexed_by_time():
    drv = Driver(n_template=1000, t0=100.0)
    ps = frames(drv, {"state": "idle"}, 100.0, 5)
    assert [p.index for p in ps] == [0, 1, 2, 3, 4] and all(p.cacheable for p in ps)
    assert all(p.source == "base" and not p.moods and p.mouth == 0 for p in ps)
    assert drv.params({"state": "listening"}, 110.0).cacheable               # piping changes, the face does not
    assert not drv.params({"state": "sleeping"}, 111.0).cacheable
    assert drv.params({"state": "sleeping"}, 111.0).eye == 0.0
    assert drv.params({"state": "idle"}, 100.0 + 2 * drv.n / FPS + 0.5 / FPS).index == 0   # wraps


def test_mouth_follows_level_while_speaking_then_closes():
    drv = Driver(t0=0.0)
    snap = {"state": "speaking", "speaking": "u1"}
    ps = frames(drv, snap, 0.0, 10, level=0.8, shape=0.6)
    assert ps[0].mouth == 0.8 and ps[-1].mouth > 0.75 and ps[-1].shape > 0.5 and ps[-1].nod > 0.3
    assert not ps[-1].cacheable
    quiet = frames(drv, snap, 0.4, 15)                                       # no events: hold 0.3 s then decay
    assert quiet[0].mouth > 0.5 and quiet[-1].mouth == 0.0 and quiet[-1].shape == 0.0
    drv2 = Driver(t0=0.0)
    drv2.mouth(0.9, 0.0)
    assert drv2.params({"state": "idle"}, 0.0).mouth == 0.0                 # stale level: only while speaking


def test_happy_uses_its_source_idle_and_the_delta_while_speaking():
    drv = Driver(sources={"happy"}, t0=0.0)
    idle = {"state": "idle", "emotion": "happy"}
    ps = frames(drv, idle, 0.0, 8)
    assert ps[0].source == "happy" and ps[0].fade_from == "base" and ps[0].fade_mix == 0.0
    assert ps[1].fade_from == "base" and 0 < ps[1].fade_mix < 1 and ps[-1].fade_from is None
    assert not any(p.moods for p in ps) and not any(p.cacheable for p in ps)
    talk = frames(drv, {"state": "speaking", "speaking": "u", "emotion": "happy"}, 8 / FPS, 10)
    assert talk[0].source == "base" and talk[0].fade_from == "happy"
    assert talk[-1].moods == {"happy": DEFAULT_MOODS["happy"]["gain"]}        # ramped to the gain within 300 ms
    assert 0 < talk[0].moods["happy"] < 0.5 < talk[3].moods["happy"] < 2.0
    back = frames(drv, {"state": "idle"}, 18 / FPS, 10)                      # neutral: delta ramps out
    assert back[-1].moods == {} and back[-1].source == "base" and back[-1].cacheable


def test_moods_without_a_source_use_the_delta_only():
    drv = Driver(sources=set(), t0=0.0)
    ps = frames(drv, {"state": "idle", "emotion": "happy"}, 0.0, 10)
    assert all(p.source == "base" for p in ps) and ps[-1].moods == {"happy": 2.0}
    th = frames(Driver(t0=0.0), {"state": "thinking"}, 0.0, 10)
    assert th[-1].moods == {"thinking": 1.0} and th[-1].chase is not None
    err = Driver(t0=0.0).params({"state": "error"}, 0.0)
    assert "concerned" in err.moods and err.glow == (255, 60, 60)
    assert Driver.mood_of({"state": "idle", "emotion": "happy", "emotion_until": 5.0}, 6.0, DEFAULT_MOODS) == (None, False)


def test_fade_and_ramp_timing():
    assert FADE_S == 0.15 and MOOD_RAMP_S == 0.3
    drv = Driver(sources={"happy"}, t0=0.0)
    drv.params({"state": "idle"}, 0.0)
    drv.params({"state": "idle", "emotion": "happy"}, 1.0)
    p = drv.params({"state": "idle", "emotion": "happy"}, 1.0 + FADE_S)
    assert p.fade_from is None and p.source == "happy"
