"""The beat tracker on synthetic click tracks (no audio device needed)."""
import numpy as np
import pytest

from synth.beat import FRAME_HZ, Tracker, band_edges


def click_track(bpm: float, seconds: float, sr: int = 22050, offset: float = 0.137, noise: float = 0.02, seed: int = 1):
    """Decaying noise bursts on every beat plus background noise; returns (samples, beat times)."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0, noise, int(seconds * sr)).astype(np.float32)
    period = 60.0 / bpm
    beats = np.arange(offset, seconds - 0.1, period)
    burst = (rng.normal(0, 1, int(0.03 * sr)) * np.exp(-np.linspace(0, 8, int(0.03 * sr)))).astype(np.float32)
    for b in beats:
        i = int(b * sr)
        x[i: i + len(burst)] += burst
    return x, beats


def track(x: np.ndarray, sr: int, chunk_s: float = 0.01) -> list[dict]:
    tr = Tracker(sr)
    chunk = int(sr * chunk_s)
    out = []
    for i in range(0, len(x) - chunk, chunk):
        t_end = (i + chunk) / sr
        tr.feed(x[i: i + chunk], t_end)
        if (i // chunk) % 50 == 0 and t_end > 3.0:
            e = tr.estimate(t_end)
            if e:
                out.append(dict(e, t=t_end))
    return out


@pytest.mark.parametrize("bpm", [96.0, 128.0, 150.0])
def test_tempo_and_phase_on_clicks(bpm):
    sr = 22050
    x, beats = click_track(bpm, 12.0, sr)
    est = track(x, sr)
    assert est, "no estimates"
    final = est[-1]
    assert abs(final["bpm"] - bpm) <= 1.0, final
    assert final["locked"], est[-4:]
    period = 60.0 / bpm
    err = (final["t0"] - beats[0]) % period
    err = min(err, period - err)
    assert err <= 0.03, (final["t0"], err)


def test_noise_never_locks():
    sr = 22050
    rng = np.random.default_rng(3)
    x = rng.normal(0, 0.05, 10 * sr).astype(np.float32)
    est = track(x, sr)
    assert all(not e["locked"] for e in est)
    assert all(e["confidence"] < 0.3 for e in est[-3:])


def test_feed_frames_and_bands():
    tr = Tracker(48000)
    assert tr.hop == 480
    n = tr.feed(np.zeros(48000, dtype=np.float32), 1.0)
    assert n == (48000 - 2048) // 480 + 1
    assert abs(tr.t[-1] - 1.0) < 0.05
    e = band_edges(48000, 2048)
    assert e[0] >= 1 and e[-1] <= 1024 and len(e) >= 12
    assert tr.estimate(1.0) is None               # under 3 s of frames: nothing yet
