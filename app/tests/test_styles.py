"""Dance styles: the chooser, the music features it reads, and the `style` field on the dance event (D44)."""
import numpy as np
import pytest

from synth import styles
from synth.beat import Listener, Tracker, config
from synth.events import GESTURES, make, validate
from synth.styles import Chooser, cost, mult

from test_beat import click_track

CLIPS = {"slow": {"bpm": 95.0, "energy": 0.2}, "mid": {"bpm": 120.0, "energy": 0.4}, "mid2": {"bpm": 125.0, "energy": 0.5},
         "fast": {"bpm": 165.0, "energy": 0.8}, "novelty": {"bpm": 120.0, "energy": 0.4, "auto": False}}


def test_the_built_clip_file_has_tagged_dances_and_idle_moves():
    d = styles.dances()
    assert "dance" in d and {"twist", "groove", "chicken"} <= set(d)
    assert all(40 <= c["bpm"] <= 240 and 0 <= c["energy"] <= 1 for c in d.values())
    assert d["chicken"]["auto"] is False and d["twist"]["auto"] is True
    assert len(styles.shots("idle")) >= 6 and "explain" in styles.shots("talk")
    assert "stretch" in GESTURES and "wave" in GESTURES and "twist" not in GESTURES


def test_mult_plays_a_clip_near_its_native_tempo():
    assert mult(120, 120) == 1.0 and mult(128, 162) == 1.0
    assert mult(88, 162) == 2.0                                   # 176 is closer to 162 than 88 is
    assert mult(176, 94) == 0.5
    assert cost(165, 0.8, CLIPS["fast"]) == pytest.approx(0.0, abs=1e-9)
    assert cost(120, 0.4, CLIPS["fast"]) > cost(120, 0.4, CLIPS["mid"])


def test_chooser_fits_tempo_and_energy_and_never_picks_a_request_only_dance():
    assert Chooser(CLIPS).pick(96, 0.2, 0.0) == "slow"
    assert Chooser(CLIPS).pick(168, 0.9, 0.0) == "fast"
    c = Chooser(CLIPS)
    seen = {c.pick(120, 0.4, t) for t in np.arange(0, 600, 1.0)}
    assert "novelty" not in seen and {"mid", "mid2"} <= seen


def test_chooser_holds_a_style_then_rotates_and_a_section_change_comes_sooner():
    c = Chooser(CLIPS)                                            # 120 BPM = 2 beats a second
    picks = [c.pick(120, 0.45, t) for t in np.arange(0, 40, 1.0)]
    first = picks[0]
    assert picks[:16] == [first] * 16                             # 32 beats held
    assert picks[17] != first and picks[17] in ("mid", "mid2")
    c = Chooser(CLIPS)
    c.pick(120, 0.45, 0.0)
    assert c.pick(120, 0.45, 4.0, section=True) == first          # 8 beats in: too soon
    assert c.pick(120, 0.45, 9.0, section=True) != first          # 18 beats in: the new section gets a new move
    c.reset()
    assert c.pick(120, 0.45, 100.0) == first                      # a new song starts from the best fit


def test_chooser_leaves_a_style_the_music_moved_away_from():
    c = Chooser(CLIPS)
    assert c.pick(96, 0.2, 0.0) == "slow"
    assert c.pick(168, 0.9, 5.0) == "slow"                        # 8 beats: held
    assert c.pick(168, 0.9, 12.0) == "fast"


def feats(x, sr):
    tr = Tracker(sr)
    chunk = sr // 100
    for i in range(0, len(x) - chunk, chunk):
        tr.feed(x[i: i + chunk], (i + chunk) / sr)
    return tr.features()


def test_features_busy_music_has_more_energy_whatever_the_volume():
    sr = 22050
    sparse, _ = click_track(120.0, 10.0, sr)
    busy, _ = click_track(480.0, 10.0, sr)                        # sixteenths
    a, b = feats(sparse, sr), feats(busy, sr)
    assert a["onsets"] == pytest.approx(2.0, abs=0.4) and b["onsets"] == pytest.approx(8.0, abs=1.0)
    assert a["energy"] < 0.1 and b["energy"] > 0.8
    assert feats(sparse * 0.1, sr)["energy"] == pytest.approx(a["energy"], abs=0.1)
    assert not a["section"]


def test_features_flag_a_jump_in_loudness_as_a_new_section():
    sr = 22050
    x, _ = click_track(120.0, 10.0, sr)
    x[: int(8.0 * sr)] *= 0.2                                     # the last 2 s are 14 dB louder
    assert feats(x, sr)["section"]


def test_dance_event_style_is_validated():
    assert validate(make("dance", "cli", seconds=10, style="twist")) is None
    assert validate(make("dance", "beat", seconds=4, bpm=128, style="dance")) is None
    assert "unknown dance style" in validate(make("dance", "cli", style="waltz"))
    assert validate(make("gesture", "cli", name="stretch")) is None


def test_listener_publishes_the_style_with_the_dance():
    out = []
    lis = Listener(out.append, dict(config(), styles=True))

    class T:
        def estimate(self, now):
            return {"bpm": 165.0, "t0": now, "confidence": 0.8, "locked": True}

        def features(self):
            return {"energy": 0.5, "bass": 0.3, "onsets": 5.0, "section": False}
    lis.tracker = T()
    lis.tick(10.0)
    d = [e for e in out if e["type"] == "dance"]
    assert d and d[0]["style"] in styles.dances() and styles.dances()[d[0]["style"]].get("auto", True)
    assert validate(d[0]) is None
    out.clear()
    lis2 = Listener(out.append, dict(config(), styles=False))
    lis2.tracker = T()
    lis2.tick(10.0)
    assert all("style" not in e for e in out if e["type"] == "dance")
