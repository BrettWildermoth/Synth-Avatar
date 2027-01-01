"""Voice out (phase 3): `say` requests -> Kokoro audio through the speakers + `speech` / `mouth` events.

  synth voice               long-running process: Kokoro on GPU (D16/D17), sounddevice playback, bus client
  synth say "Hello Brett"   publish a say request (the voice process speaks it)

Pipeline per `say`: text -> chunks (sentences; the first sentence cut at a clause boundary so first audio stays near
0.2 s) -> Kokoro per chunk -> playback queue. The sounddevice callback is the clock: the mouth level is the audio
envelope (D19 recipe on the 150-1200 Hz vowel band: 20 ms hops, 40 ms attack, 60 ms release, p95-normalised) at the sample the DAC is playing: the
callback records the DAC time of each block it fills and `level()` reads the stream clock, so the ~200 ms output
buffer (MME default) does not put the mouth ahead of the sound. `speech start/end` are delayed the same way.
Events: `speech start` when the first chunk starts, `mouth` at 30 Hz, `speech end` after the last chunk; a `say`
with an emotion publishes that emotion as soon as the request arrives (the face reacts, then the voice starts) for the
speech duration plus about 2 s, then re-publishes it at `speech end` with EMOTION_TAIL_MS so it ends 1.5 s after the
voice stops whatever the pace was. `muted` drops requests; `interrupt` aborts the output
stream (flushes the buffered 200 ms), drops the queue and ends every open utterance. Stop-hook `summary` events are
spoken when `speak_summaries` is on and Claude did not `speak` itself this turn (O5).
Config ~/.synth/voice.json: voice, speed, pitch (semitones), device (unset = the Windows default output, followed
when it changes), speak_summaries, model_dir. Synth the robot (D32):
`am_fenrir` pitched up 5 semitones (Kokoro runs at speed / 2^(5/12), the audio is resampled by the same factor: pitch
and formants rise, the duration stays, no vocoder; Brett picked it from spike/03_kokoro/samples_robot.py).
"""
from __future__ import annotations

import collections
import json
import logging
import os
import queue
import re
import threading
import time
from pathlib import Path

import numpy as np

from .bus import HOST, PORT
from .events import make

log = logging.getLogger("synth.voice")
SR = 24000
HOP_S = 0.02
MOUTH_HZ = 30
FIRST_CLAUSE = 100
EMOTION_TAIL_MS = 1500                           # the mood face (grin) stays this long after the last word                     # chars: cut the first sentence at a clause boundary beyond this
GAMMA = 0.8
CFG = Path.home() / ".synth" / "voice.json"
APP = Path(__file__).resolve().parents[1]
DEFAULTS = dict(voice="am_fenrir", speed=1.0, pitch=5.0, device=None, speak_summaries=True,
                model_dir=str(APP / "models" / "kokoro"))


def config() -> dict:
    d = dict(DEFAULTS)
    try:
        d.update(json.loads(CFG.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        pass
    return d


# -- text ----------------------------------------------------------------------------------------------------------
_SENT = re.compile(r"(?<=[.!?])\s+|(?<=[.!?][\"')\]])\s+")
_CLAUSE = re.compile(r"[,;:]\s+|\s+[—–-]\s+")


def chunks(text: str) -> list[str]:
    """Sentences; the first one split at a clause boundary if it is longer than FIRST_CLAUSE characters."""
    sents = [s for s in _SENT.split(text.strip()) if s]
    if not sents:
        return []
    first = sents[0]
    if len(first) > FIRST_CLAUSE:
        cuts = [m.end() for m in _CLAUSE.finditer(first) if 25 <= m.end() <= FIRST_CLAUSE + 20]
        if cuts:
            c = cuts[-1]
            sents = [first[:c].strip(), first[c:].strip()] + sents[1:]
    return [s for s in sents if s]


# -- envelope ------------------------------------------------------------------------------------------------------
VOWEL_BAND = (150.0, 1200.0)                     # Hz: the mouth opens on vowels; fricatives and nasals sit outside it


def envelope(audio: np.ndarray, sr: int = SR, attack_ms: float = 40.0, release_ms: float = 60.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per 20 ms hop: (level 0..1, shape -1..1, full-band rms).

    level: D19 recipe on the vowel band — 150-1200 Hz RMS, attack/release one-pole, p95-normalised, gamma 0.8. The
           band (not the full-band RMS) gives the dips between syllables that a loudness envelope misses: 1.5 vs 1.0
           closes/s on Brett's recorded line.
    shape: spectral centroid, 500 Hz ("oo", rounded) -> -1 … 2.5 kHz ("ee", wide) -> +1, level-gated, 80 ms smoothed.
    rms:   plain loudness of the hop, published in `mouth` as the echo reference for the ears' barge-in gate (D38).
    """
    hop = int(sr * HOP_S)
    n = max(1, len(audio) // hop)
    a = audio[: n * hop].reshape(n, hop).astype(np.float32)
    spec = np.abs(np.fft.rfft(a * np.hanning(hop), axis=1))
    freqs = np.fft.rfftfreq(hop, 1 / sr)
    band = (freqs >= VOWEL_BAND[0]) & (freqs <= VOWEL_BAND[1])
    rms = np.sqrt((spec[:, band] ** 2).sum(1))
    cent = (spec * freqs).sum(1) / (spec.sum(1) + 1e-9)
    bright = np.clip((np.log(cent + 1) - np.log(500)) / (np.log(2500) - np.log(500)) * 2 - 1, -1, 1)
    ka = 1 - np.exp(-HOP_S * 1000 / attack_ms)
    kr = 1 - np.exp(-HOP_S * 1000 / release_ms)
    ks = 1 - np.exp(-HOP_S * 1000 / 80.0)
    gate_ref = np.percentile(rms, 95) * 0.15 + 1e-9
    env, shape = np.zeros(n, np.float32), np.zeros(n, np.float32)
    for i in range(1, n):
        k = ka if rms[i] > env[i - 1] else kr
        env[i] = env[i - 1] + k * (rms[i] - env[i - 1])
        shape[i] = shape[i - 1] + ks * (bright[i] * min(1.0, rms[i] / gate_ref) - shape[i - 1])
    env = np.clip(env / (np.percentile(env, 95) + 1e-6), 0, 1)
    return env ** GAMMA, shape, np.sqrt((a ** 2).mean(1)).astype(np.float32)


# -- synthesis -----------------------------------------------------------------------------------------------------
class KokoroSynth:
    """Kokoro-82M via kokoro-onnx on the CUDA execution provider, TF32 off (D17); CPU if CUDA is unavailable."""

    def __init__(self, model_dir: Path, voice: str = "am_fenrir", speed: float = 1.0, pitch: float = 5.0):
        import onnxruntime as ort
        from kokoro_onnx import Kokoro
        ort.set_default_logger_severity(3)
        providers = ["CPUExecutionProvider"]
        if "CUDAExecutionProvider" in ort.get_available_providers():
            ort.preload_dlls()
            providers = [("CUDAExecutionProvider", {"cudnn_conv_algo_search": "DEFAULT", "use_tf32": "0"}),
                         "CPUExecutionProvider"]
        sess = ort.InferenceSession(str(model_dir / "kokoro-v1.0.onnx"), providers=providers)
        self.provider = sess.get_providers()[0]
        self.k = Kokoro.from_session(sess, str(model_dir / "voices-v1.0.bin"))
        self.voice, self.speed, self.pitch = voice, speed, pitch
        self.synth("Hi.")                                            # warm-up

    def synth(self, text: str) -> np.ndarray:
        f = 2 ** (self.pitch / 12)                                   # pitch shift by resampling (D32): synthesise slower
        audio, sr = self.k.create(text, voice=self.voice, speed=self.speed / f, lang="en-us")
        assert sr == SR, sr
        a = np.asarray(audio, dtype=np.float32)
        if f != 1.0:
            n = int(round(len(a) / f))
            a = np.interp(np.arange(n) * f, np.arange(len(a)), a).astype(np.float32)
        return a


# -- playback ------------------------------------------------------------------------------------------------------
class Player:
    """Queue of (utt_id, audio, (env, shape, rms), last) chunks played by a sounddevice callback. The callback is the clock.

    The callback fills the output buffer one latency ahead of the loudspeaker (~200 ms on MME), so each filled block is
    logged with the DAC time PortAudio gives for it, and `level()` / `sync()` look up what the DAC is playing *now*
    (`clock`, the stream time). Without a stream (tests) everything is immediate, as before.

    With no `device` pinned the stream follows the Windows default output (`follow()`, audiodev.Follower): PortAudio
    binds a stream to one device at open, so headphones plugged in mid-session were ignored."""

    def __init__(self, device=None, stream=True, follower=None):
        self.lock = threading.Lock()
        self.io = threading.RLock()                    # the stream object: stop() (bus reader) vs follow() (tick loop)
        self.device = device
        self._failed: str | None = None                # endpoint whose reopen failed (warn, keep retrying)
        self._failed_at = -1e9                         # the warning repeats every 30 s while it keeps failing
        self.dropped = 0                               # utterances dropped because no output stream was open
        self._dropping = False                         # logged once per outage
        self.items: list[tuple[str, np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray], bool]] = []
        self.pos = 0
        self.started: queue.Queue = queue.Queue()      # utt_ids whose first chunk began playing (at the DAC)
        self.finished: queue.Queue = queue.Queue()     # utt_ids whose last chunk finished (at the DAC)
        self._begun: set[str] = set()
        self.blocks: collections.deque = collections.deque(maxlen=100)   # (dac_time, utt, envs, hop) per block
        self.pending: collections.deque = collections.deque()            # (dac_time, queue, utt) not yet released
        self.clock = None                              # () -> stream time, same base as the callback's DAC times
        self.stream = None
        self.follower = follower
        if stream:
            self._open()
            if follower is None:
                from .audiodev import Follower
                self.follower = Follower("render", enabled=device is None)

    def _open(self) -> None:
        import sounddevice as sd
        self.stream = sd.OutputStream(samplerate=SR, channels=1, dtype="float32", device=self.device,
                                      blocksize=int(SR * 0.02), callback=self.callback)
        self.stream.start()
        self.clock = lambda: self.stream.time

    def _close(self) -> None:
        """Close the stream and let PortAudio re-read the devices (its list and default are a start-up snapshot)."""
        from .audiodev import refresh_portaudio
        st, self.stream, self.clock = self.stream, None, None
        try:
            if st is not None:
                st.close()
        except Exception as e:                                       # noqa: BLE001  (the device may be gone)
            log.debug("closing the old output failed: %s", e)
        refresh_portaudio()

    def _name(self) -> str:
        from .audiodev import device_name
        return device_name("output")

    def follow(self, now: float) -> str | None:
        """Move to the new Windows default output when it changed: at once when nothing is playing, after the
        follower's `busy_s` otherwise (an unplugged device never drains). Returns the new device name on a switch.
        What is queued keeps playing on the new device; events waiting on the old stream's clock are released."""
        if self.follower is None:
            return None
        with self.lock:
            busy = bool(self.items or self.pending)
        new = self.follower.due(now, busy, self.stream is not None)
        if new is None:
            return None
        with self.io:
            try:
                self._close()
                with self.lock:
                    for _, q, utt in self.pending:
                        q.put(utt)
                    self.pending.clear()
                    self.blocks.clear()
                self._open()
            except Exception as e:                                   # noqa: BLE001
                if self._failed != new or now - self._failed_at >= 30.0:
                    self._failed, self._failed_at = new, now
                    log.warning("could not open the new default output (%s); retrying every second, speech is "
                                "dropped until it opens", e)
                self._release_all()                                  # nothing may wait on a stream that is gone
                return None
        self._failed, self._dropping = None, False
        self.follower.done(new)
        name = self._name()
        log.info("output -> %s", name)
        return name

    def enqueue(self, utt_id: str, audio: np.ndarray, env: tuple[np.ndarray, np.ndarray, np.ndarray], last: bool) -> None:
        with self.lock:
            self.items.append((utt_id, audio, env, last))
        if self.follower is not None and self.stream is None:      # the output is down (a reopen failed): nothing
            self._release_all()                                      # would play, so let the events flow now

    def _release_all(self) -> None:
        """No stream: release what is queued as if it had played (started / finished flow, the core goes idle) and
        drop the audio. 2026-12-29: a reopen that kept failing left the voice silent with every sentence queued."""
        with self.lock:
            for _, q, utt in self.pending:
                q.put(utt)
            self.pending.clear()
            self.blocks.clear()
            for utt, _, _, last in self.items:
                if utt not in self._begun:
                    self._begun.add(utt)
                    self.started.put(utt)
                if last:
                    self._begun.discard(utt)
                    self.finished.put(utt)
                    self.dropped += 1
            n = len(self.items)
            self.items.clear()
            self.pos = 0
        if n and not self._dropping:
            self._dropping = True
            log.warning("no output stream: speech is dropped until the default output opens")

    def stop(self) -> None:
        """Drop the queue *and* the ~200 ms PortAudio has already buffered (abort, 5 ms), then run again.
        abort() waits for the callback, which takes the lock, so it must come before the lock."""
        with self.io:
            if self.stream is not None:
                self.stream.abort()
            with self.lock:
                self.items.clear()
                self.pos = 0
                self.blocks.clear()
                self.pending.clear()
            if self.stream is not None:
                self.stream.start()

    def callback(self, outdata, frames, time_info=None, status=None) -> None:
        out = np.zeros(frames, np.float32)
        dac = time_info.outputBufferDacTime if time_info is not None else None
        i = 0
        with self.lock:
            while i < frames and self.items:
                utt, audio, envs, last = self.items[0]
                t = None if dac is None else dac + i / SR
                if utt not in self._begun:
                    self._begun.add(utt)
                    self._emit(self.started, utt, t)
                if i == 0 or t is not None:
                    self.blocks.append((t, utt, envs, self.pos / (SR * HOP_S)))
                n = min(frames - i, len(audio) - self.pos)
                out[i:i + n] = audio[self.pos:self.pos + n]
                i += n
                self.pos += n
                if self.pos >= len(audio):
                    self.items.pop(0)
                    self.pos = 0
                    if last:
                        self._begun.discard(utt)
                        self._emit(self.finished, utt, None if t is None else t + n / SR)
            if i < frames and dac is not None:                          # silence from here: the mouth closes at the DAC
                self.blocks.append((dac + i / SR, None, None, 0.0))
        outdata[:, 0] = out

    def _emit(self, q: queue.Queue, utt: str, dac_time: float | None) -> None:
        if dac_time is None or self.clock is None:
            q.put(utt)
        else:
            self.pending.append((dac_time, q, utt))

    def sync(self) -> None:
        """Release started / finished events whose DAC time has passed. Call before draining the queues."""
        if self.clock is None:
            return
        now = self.clock()
        with self.lock:
            while self.pending and self.pending[0][0] <= now:
                _, q, utt = self.pending.popleft()
                q.put(utt)

    def level(self) -> tuple[str | None, float, float, float]:
        """(utt_id, mouth level, shape, rms) for the sample the DAC is playing now (the fill position without a clock)."""
        with self.lock:
            if self.clock is None or not self.blocks or self.blocks[0][0] is None:
                if not self.items:
                    return None, 0.0, 0.0, 0.0
                utt, _, (env, shape, rms), _ = self.items[0]
                i = min(int(self.pos / (SR * HOP_S)), len(env) - 1)
                return utt, float(env[i]), float(shape[i]), float(rms[i])
            now = self.clock()
            cur = None
            for b in reversed(self.blocks):
                if b[0] <= now:
                    cur = b
                    break
            if cur is None or cur[1] is None:
                return None, 0.0, 0.0, 0.0
            t, utt, (env, shape, rms), hop = cur
            i = min(int(hop + (now - t) / HOP_S), len(env) - 1)
            return utt, float(env[i]), float(shape[i]), float(rms[i])


# -- the voice -----------------------------------------------------------------------------------------------------
class Voice:
    """Bus-facing logic, synth and player injected so it runs in tests without a GPU or a sound device."""

    def __init__(self, publish, synth, player: Player, speak_summaries: bool = True):
        self.publish, self.synth, self.player = publish, synth, player
        self.speak_summaries = speak_summaries
        self.muted = False
        self.stopping = False                                        # `shutdown` from the bus: run() returns
        self.said_this_turn = False
        self.requests: queue.Queue = queue.Queue()
        self.gen = 0                                                 # bumped by `interrupt`: stale synthesis is dropped
        self.meta: dict[str, dict] = {}                              # utt_id -> text/emotion while in flight
        self._dropped_seen, self._warned_at = 0, -1e9                # dropped speech -> an error caption, 30 s apart
        threading.Thread(target=self._synth_loop, daemon=True, name="synth-voice-tts").start()

    def handle(self, ev: dict) -> None:
        t = ev.get("type")
        if t == "snapshot":
            self.muted = bool(ev.get("muted"))
        elif t == "mute":
            self.muted = bool(ev["muted"])
            if self.muted:
                self.player.stop()
        elif t == "say":
            self.said_this_turn = True
            self.request(ev["text"], ev["utt_id"], ev.get("emotion"))
        elif t == "interrupt":
            self.interrupt()
        elif t == "shutdown":
            self.interrupt()
            self.stopping = True
        elif t == "summary":
            if self.speak_summaries and not self.said_this_turn:
                self.request(ev["text"], f"s{int(time.time() * 1000) % 100000000:08d}", None)
        elif t == "state" and ev.get("source") == "hook" and ev["state"] == "thinking" and not ev.get("detail"):
            self.said_this_turn = False                              # a new user prompt

    def request(self, text: str, utt_id: str, emotion: str | None) -> None:
        if self.muted or not text.strip():
            return
        self.meta[utt_id] = {"text": text, "emotion": emotion}
        if emotion:                                                  # before the voice starts: the face reacts first
            self.publish(make("emotion", "core", emotion=emotion, ttl_ms=int(2000 + len(text) * 70)))
        self.requests.put((utt_id, text, self.gen))

    def interrupt(self) -> None:
        """Brett pressed to talk: stop now, drop what is queued, close every open utterance."""
        self.gen += 1
        while not self.requests.empty():
            try:
                self.requests.get_nowait()
            except queue.Empty:
                break
        self.player.stop()
        for utt in list(self.meta):
            self.publish(make("speech", "core", phase="end", utt_id=utt))
        self.meta.clear()

    def _synth_loop(self) -> None:
        while True:
            utt_id, text, gen = self.requests.get()
            parts = chunks(text)
            for i, p in enumerate(parts):
                if self.muted or gen != self.gen:
                    break
                try:
                    audio = self.synth(p)
                except Exception as e:                               # noqa: BLE001
                    log.error("synthesis failed for %r: %s", p, e)
                    continue
                if gen == self.gen:
                    self.player.enqueue(utt_id, audio, envelope(audio), last=(i == len(parts) - 1))

    def tick(self, now: float) -> None:
        """Publish started / mouth / finished; call at MOUTH_HZ."""
        self.player.sync()
        if self.player.dropped != self._dropped_seen and now - self._warned_at >= 30.0:
            self._dropped_seen, self._warned_at = self.player.dropped, now   # the window says why he is silent
            self.publish(make("state", "core", state="error", detail="no audio output: speech dropped", ttl_ms=4000))
        while not self.player.started.empty():
            utt = self.player.started.get()
            m = self.meta.get(utt, {})
            self.publish(make("speech", "core", phase="start", utt_id=utt, text=m.get("text", "")))
        utt, level, shape, rms = self.player.level()
        if utt is not None:
            self.publish(make("mouth", "core", utt_id=utt, level=round(level, 3), shape=round(shape, 2), rms=round(rms, 5)))
        while not self.player.finished.empty():
            utt = self.player.finished.get()
            m = self.meta.pop(utt, {})
            if m.get("emotion"):                                     # grin after the line: a fixed tail, not a guess
                self.publish(make("emotion", "core", emotion=m["emotion"], ttl_ms=EMOTION_TAIL_MS))
            self.publish(make("speech", "core", phase="end", utt_id=utt))


def run(test_line: str | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    cfg = config()
    t0 = time.time()
    synth = KokoroSynth(Path(cfg["model_dir"]), cfg["voice"], cfg["speed"], cfg.get("pitch", 0.0))
    log.info("Kokoro ready on %s in %.1f s (voice %s)", synth.provider, time.time() - t0, cfg["voice"])
    player = Player(cfg["device"])
    if test_line:
        v = Voice(lambda ev: print(ev["type"], {k: ev[k] for k in ev if k in ("phase", "level", "shape", "text")}), synth.synth, player)
        v.request(test_line, "test", None)
        end = time.time() + 60
        while time.time() < end and "test" in v.meta:                 # meta entry goes when speech end is published
            v.tick(time.time())
            time.sleep(1 / MOUTH_HZ)
        return
    from websockets.sync.client import connect
    while True:
        try:
            with connect(f"ws://{HOST}:{PORT}") as ws:
                log.info("connected to the bus")
                v = Voice(lambda ev: ws.send(json.dumps(ev)), synth.synth, player, cfg["speak_summaries"])

                def reader():
                    try:
                        for raw in ws:
                            v.handle(json.loads(raw))
                    except Exception:                                # noqa: BLE001
                        pass
                th = threading.Thread(target=reader, daemon=True)
                th.start()
                while th.is_alive() and not v.stopping:
                    v.tick(time.time())
                    player.follow(time.time())                       # headphones plugged in / default changed
                    time.sleep(1 / MOUTH_HZ)
                if v.stopping:
                    log.info("shutdown")
                    if player.stream is not None:
                        player.stream.close()
                    return
        except Exception as e:                                       # noqa: BLE001
            log.warning("bus connection lost (%s); retrying", e.__class__.__name__)
        player.stop()
        time.sleep(2)
