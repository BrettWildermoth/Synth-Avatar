"""synth beat: hears what the PC is playing and publishes the beat, so Synth dances in time (O11 / D36).

Capture: WASAPI loopback of the default output device (pyaudiowpatch), mono-mixed, 100 frames/s of onset strength
(spectral flux over log-spaced bands). Tempo: autocorrelation of the last 8 s of onsets over 70-180 BPM with a bias
towards 90-150 (no half / double time). Phase: a comb of predicted beats slid over the onsets; the last beat time is
published as `t0` (wall clock), so the robot predicts ahead and the capture latency never shows. `beat` {bpm, t0} is
published once a second while locked (tempo steady within 2 BPM for 3 s and the periodicity strong); with `auto` a
`dance` is kept alive in 4 s refreshes while locked and Synth is not speaking (its own voice comes through the loopback
too). Silence, speech and noise never lock. `synth beat --file x.wav` runs the tracker on a file and prints what it
hears. Config: ~/.synth/beat.json {auto, device (substring of the loopback name), min_confidence, publish_s, styles}.

Dance styles (D44): `Tracker.features()` measures the music over the same window (onsets per second -> energy 0..1,
share of the spectrum below ~200 Hz, a jump in loudness or bass = a new section) and `styles.Chooser` turns tempo +
energy into the looping clip that suits it; the `dance` refreshes carry it as `style`. `styles: false` keeps the
hand-made dance.
"""
from __future__ import annotations

import json
import logging
import threading
import time
import wave
from collections import deque
from pathlib import Path

import numpy as np

from .bus import HOST, PORT
from .events import make
from .styles import Chooser

log = logging.getLogger("synth.beat")
CFG = Path.home() / ".synth" / "beat.json"
FRAME_HZ = 100                       # onset frames per second
WINDOW_S = 8.0                       # tempo / phase analysis window
BPM_MIN, BPM_MAX = 70.0, 180.0
BPM_CENTRE, BPM_SIGMA = 118.0, 0.45  # preference: gaussian in log2(bpm), sigma in octaves


def config() -> dict:
    d = {"auto": True, "device": None, "min_confidence": 0.3, "publish_s": 1.0, "dance_s": 4.0, "styles": True}
    if CFG.exists():
        d.update(json.loads(CFG.read_text(encoding="utf-8")))
    return d


def band_edges(sr: int, n_fft: int, n_bands: int = 24, lo: float = 60.0, hi: float = 10000.0) -> np.ndarray:
    """FFT bin edges of n_bands log-spaced bands between lo and hi Hz (hi capped at Nyquist)."""
    hi = min(hi, sr / 2.0 * 0.98)
    f = np.geomspace(lo, hi, n_bands + 1)
    edges = np.unique(np.clip(np.round(f * n_fft / sr).astype(int), 1, n_fft // 2))
    return edges


class Tracker:
    """Onset envelope + tempo + beat phase from a mono float stream. feed() in any chunk size; estimate() when wanted."""

    def __init__(self, sr: int, n_fft: int = 2048):
        self.sr = sr
        self.hop = sr // FRAME_HZ
        self.n_fft = n_fft
        self.win = np.hanning(n_fft).astype(np.float32)
        self.edges = band_edges(sr, n_fft)
        self.buf = np.zeros(0, dtype=np.float32)
        self.prev_bands: np.ndarray | None = None
        n = int(WINDOW_S * FRAME_HZ)
        self.env = deque(maxlen=n)                       # onset strength per frame
        self.t = deque(maxlen=n)                         # wall time of each frame's end
        self.loud = deque(maxlen=n)                      # log spectrum sum per frame (loudness, for section changes)
        self.bass = deque(maxlen=n)                      # share of the spectrum in the bands below ~200 Hz
        self.n_low = max(1, int(np.searchsorted(self.edges * sr / n_fft, 200.0)))
        self.frames = 0
        self.history: deque[tuple[float, float, float]] = deque(maxlen=8)   # (time, bpm, confidence) of estimates
        self.last: dict | None = None

    def feed(self, samples: np.ndarray, t_end: float) -> int:
        """Append mono samples that ended at wall time t_end; returns the number of new onset frames."""
        self.buf = np.concatenate([self.buf, np.asarray(samples, dtype=np.float32)])
        n_new = 0
        while len(self.buf) >= self.n_fft:
            frame = self.buf[: self.n_fft] * self.win
            spec = np.abs(np.fft.rfft(frame))
            bands = np.add.reduceat(spec, self.edges[:-1]) if len(self.edges) > 1 else spec[None]
            total = float(bands.sum())
            self.loud.append(float(np.log10(total + 1e-6)))
            self.bass.append(float(bands[: self.n_low].sum() / total) if total > 1e-6 else 0.0)
            bands = np.log1p(bands * 20.0)
            flux = float(np.maximum(bands - self.prev_bands, 0.0).sum()) if self.prev_bands is not None else 0.0
            self.prev_bands = bands
            self.buf = self.buf[self.hop:]
            self.frames += 1
            n_new += 1
            # the frame ends (len(buf) + n_fft - hop) samples before the end of what we have
            remaining = len(self.buf) + self.hop - self.n_fft
            self.env.append(flux)
            self.t.append(t_end - remaining / self.sr)
        return n_new

    def estimate(self, now: float) -> dict | None:
        """Tempo and phase from the window: {bpm, t0, confidence, locked} or None while there is too little data."""
        if len(self.env) < int(3.0 * FRAME_HZ):
            return None
        env = np.asarray(self.env, dtype=np.float64)
        recent = env[-int(1.5 * FRAME_HZ):].mean() >= 0.25 * env.mean()      # music still playing (last 1.5 s)
        env = env - env.mean()
        if env.std() < 1e-9:
            return None
        env = env / env.std()
        n = len(env)
        lag_lo, lag_hi = int(60.0 * FRAME_HZ / BPM_MAX), int(np.ceil(60.0 * FRAME_HZ / BPM_MIN))
        lags = np.arange(lag_lo, lag_hi + 1)
        ac = np.array([np.dot(env[:-L], env[L:]) / (n - L) for L in lags])
        bpms = 60.0 * FRAME_HZ / lags
        pref = np.exp(-0.5 * ((np.log2(bpms / BPM_CENTRE)) / BPM_SIGMA) ** 2)
        score = ac * pref
        i = int(np.argmax(score))
        if 0 < i < len(lags) - 1:                      # parabolic refinement of the lag
            y0, y1, y2 = score[i - 1], score[i], score[i + 1]
            d = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) if (y0 - 2 * y1 + y2) != 0 else 0.0
            lag = lags[i] + float(np.clip(d, -0.5, 0.5))
        else:
            lag = float(lags[i])
        conf = float(np.clip(ac[i], 0.0, 1.0))        # normalised autocorrelation at the beat period, 0..1
        bpm = 60.0 * FRAME_HZ / lag
        # phase: comb of beats at period `lag` over the window, best offset = where the onsets sit
        k = np.arange(0, int(n / lag) + 1)
        best, best_o = -1e9, 0.0
        for o in np.arange(0.0, lag, 0.5):
            idx = o + k * lag
            idx = idx[idx < n - 1]
            s = float(np.interp(idx, np.arange(n), env).sum() / max(1, len(idx)))
            if s > best:
                best, best_o = s, o
        last_beat_idx = best_o + np.floor((n - 1 - best_o) / lag) * lag
        t_arr = np.asarray(self.t, dtype=np.float64)
        t0 = float(np.interp(last_beat_idx, np.arange(n), t_arr))
        self.history.append((now, bpm, conf))
        hist = [h for h in self.history if now - h[0] <= 3.0]
        steady = len(hist) >= 4 and max(h[1] for h in hist) - min(h[1] for h in hist) <= 2.0
        self.last = {"bpm": round(bpm, 1), "t0": t0, "confidence": round(conf, 2),
                     "locked": bool(recent and steady and all(h[2] >= self.min_conf for h in hist))}
        return self.last

    min_conf = 0.3

    def features(self) -> dict | None:
        """What the music is like over the window, whatever the volume: {energy, bass, onsets, section}.

        onsets = onset peaks per second (peaks of the flux above mean + half a deviation, 50 ms apart at least);
        energy maps 2..8 per second onto 0..1 (a bare four-on-the-floor at 120 BPM is 2, sixteenths are 8).
        section = the last 2 s differ from the 4 s before by 6 dB of loudness or 0.12 of bass share."""
        if len(self.env) < int(6.0 * FRAME_HZ):
            return None
        env = np.asarray(self.env, dtype=np.float64)
        thr = env.mean() + 0.5 * env.std()
        peak = (env[1:-1] > thr) & (env[1:-1] > env[:-2]) & (env[1:-1] >= env[2:])
        idx = np.flatnonzero(peak)
        if len(idx):
            idx = idx[np.concatenate(([True], np.diff(idx) >= 5))]
        onsets = len(idx) / (len(env) / FRAME_HZ)
        loud, bass = np.asarray(self.loud), np.asarray(self.bass)
        a, b = -int(2.0 * FRAME_HZ), -int(6.0 * FRAME_HZ)
        section = bool(abs(loud[a:].mean() - loud[b:a].mean()) * 20.0 >= 6.0
                       or abs(bass[a:].mean() - bass[b:a].mean()) >= 0.12)
        return {"energy": round(float(np.clip((onsets - 2.0) / 6.0, 0.0, 1.0)), 2), "bass": round(float(bass.mean()), 2),
                "onsets": round(onsets, 1), "section": section}


# -- offline -----------------------------------------------------------------------------------------------------------
def run_file(path: str | Path, min_conf: float = 0.3) -> list[dict]:
    """Track a wav file (mono or stereo, 16-bit); print an estimate per second; return them."""
    with wave.open(str(path)) as wf:
        sr, ch, n = wf.getframerate(), wf.getnchannels(), wf.getnframes()
        x = np.frombuffer(wf.readframes(n), dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(1)
    tr = Tracker(sr)
    tr.min_conf = min_conf
    out = []
    chooser = Chooser()
    chunk = sr // FRAME_HZ
    next_est, next_print = 1.0, 1.0
    for i in range(0, len(x) - chunk, chunk):
        t_end = (i + chunk) / sr
        tr.feed(x[i: i + chunk], t_end)
        if t_end >= next_est:
            next_est += 0.5
            e = tr.estimate(t_end)
            if e and t_end >= next_print:
                next_print += 1.0
                f = tr.features() or {}
                style = chooser.pick(e["bpm"], f["energy"], t_end, f["section"]) if e["locked"] and f else ""
                out.append(dict(e, t=round(t_end, 1), style=style, **f))
                print("%5.1f s  %6.1f BPM  conf %.2f  %s  last beat %.3f  onsets %4.1f/s  energy %.2f  bass %.2f %s %s"
                      % (t_end, e["bpm"], e["confidence"], "LOCKED" if e["locked"] else "      ", e["t0"],
                         f.get("onsets", 0.0), f.get("energy", 0.0), f.get("bass", 0.0),
                         "SECTION" if f.get("section") else "       ", style))
    return out


# -- live --------------------------------------------------------------------------------------------------------------
class Capture:
    """WASAPI loopback of the default output (or a device whose name contains `device`), mono, 10 ms callbacks."""

    def __init__(self, on_audio, device: str | None = None):
        import pyaudiowpatch as pa
        self.pa = pa
        self.p = pa.PyAudio()
        self.on_audio = on_audio
        self.device = device
        self.stream = None
        self.info: dict = {}

    def pick(self) -> dict:
        if self.device:
            for d in self.p.get_loopback_device_info_generator():
                if self.device.lower() in d["name"].lower():
                    return d
        return self.p.get_default_wasapi_loopback()

    def start(self) -> None:
        self.info = self.pick()
        sr, ch = int(self.info["defaultSampleRate"]), int(self.info["maxInputChannels"])

        def cb(data, _n, _ti, _st):
            x = np.frombuffer(data, np.float32)
            if ch > 1:
                x = x.reshape(-1, ch).mean(1)
            self.on_audio(x, time.time())
            return (None, self.pa.paContinue)

        self.stream = self.p.open(format=self.pa.paFloat32, channels=ch, rate=sr, input=True,
                                  input_device_index=self.info["index"], frames_per_buffer=sr // FRAME_HZ,
                                  stream_callback=cb)
        log.info("listening to %s (%d Hz, %d ch)", self.info["name"], sr, ch)

    @property
    def sr(self) -> int:
        return int(self.info["defaultSampleRate"])

    def stop(self) -> None:
        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
            self.stream = None

    def default_changed(self) -> bool:
        try:
            return self.pick()["index"] != self.info.get("index")
        except Exception:                                            # noqa: BLE001
            return False


class Listener:
    """Glue: capture -> tracker -> bus. `speaking` and `stopping` come from the bus reader."""

    def __init__(self, publish, cfg: dict):
        self.publish = publish
        self.cfg = cfg
        self.lock = threading.Lock()
        self.tracker: Tracker | None = None
        self.speaking = False
        self.stopping = False
        self.next_est = 0.0
        self.next_pub = 0.0
        self.next_dance = 0.0
        self.locked = False
        self.chooser = Chooser() if cfg.get("styles", True) else None
        self.style = ""

    def handle(self, ev: dict) -> None:
        t = ev.get("type")
        if t == "snapshot":
            self.speaking = ev.get("state") == "speaking" or bool(ev.get("speaking"))
        elif t == "speech":
            self.speaking = ev.get("phase") == "start"
        elif t == "state":
            if ev.get("state") == "speaking":
                self.speaking = True
        elif t == "shutdown":
            self.stopping = True

    def on_audio(self, x: np.ndarray, t_end: float) -> None:
        with self.lock:
            if self.tracker:
                self.tracker.feed(x, t_end)

    def tick(self, now: float) -> None:
        if now < self.next_est or not self.tracker:
            return
        self.next_est = now + 0.5
        with self.lock:
            e = self.tracker.estimate(now)
            f = self.tracker.features() if self.chooser else None
        if not e:
            return
        if e["locked"] != self.locked:
            self.locked = e["locked"]
            log.info("%s at %.1f BPM (confidence %.2f)", "locked" if self.locked else "lost the beat", e["bpm"], e["confidence"])
        if not self.locked:
            if self.chooser:
                self.chooser.reset()                                 # the next song starts from its best fit
            return
        if now >= self.next_pub:
            self.next_pub = now + float(self.cfg["publish_s"])
            extra = {}
            if self.chooser and f:
                style = self.chooser.pick(e["bpm"], f["energy"], now, f["section"])
                if style != self.style:
                    self.style = style
                    log.info("style -> %s (%.1f BPM, energy %.2f, %.1f onsets/s%s)", style, e["bpm"], f["energy"],
                             f["onsets"], ", new section" if f["section"] else "")
                extra["style"] = style
            if self.cfg["auto"] and not self.speaking and now >= self.next_dance:
                self.next_dance = now + float(self.cfg["dance_s"]) / 2.0
                self.publish(make("dance", "beat", seconds=float(self.cfg["dance_s"]), bpm=e["bpm"], **extra))
            self.publish(make("beat", "beat", bpm=e["bpm"], t0=e["t0"]))


def run(file: str | None = None, device: str | None = None, auto: bool | None = None, seconds: float | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    cfg = config()
    if device:
        cfg["device"] = device
    if auto is not None:
        cfg["auto"] = auto
    if file:
        run_file(file, cfg["min_confidence"])
        return
    from websockets.sync.client import connect
    lis = Listener(lambda ev: None, cfg)
    cap = Capture(lis.on_audio, cfg["device"])
    cap.start()
    lis.tracker = Tracker(cap.sr)
    lis.tracker.min_conf = cfg["min_confidence"]
    last_dev_check = time.time()
    end = time.time() + seconds if seconds else None
    while not lis.stopping and (end is None or time.time() < end):
        try:
            with connect(f"ws://{HOST}:{PORT}") as ws:
                log.info("connected to the bus")
                lis.publish = lambda ev: ws.send(json.dumps(ev))

                def reader():
                    try:
                        for raw in ws:
                            lis.handle(json.loads(raw))
                    except Exception:                                # noqa: BLE001
                        pass
                th = threading.Thread(target=reader, daemon=True)
                th.start()
                while th.is_alive() and not lis.stopping and (end is None or time.time() < end):
                    now = time.time()
                    lis.tick(now)
                    if now - last_dev_check > 5.0:
                        last_dev_check = now
                        if cap.default_changed():                    # headset plugged / unplugged
                            cap.stop()
                            cap.start()
                            with lis.lock:
                                lis.tracker = Tracker(cap.sr)
                                lis.tracker.min_conf = cfg["min_confidence"]
                    time.sleep(0.05)
        except Exception as e:                                       # noqa: BLE001
            log.warning("bus connection lost (%s); retrying", e.__class__.__name__)
            time.sleep(2)
    log.info("shutdown")
    cap.stop()
