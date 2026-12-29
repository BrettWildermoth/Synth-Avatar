"""Ears (phase 4 + D38): always-listening with barge-in, push-to-talk kept; faster-whisper, its own process in its own venv
(app/ears/, CUDA 12 wheels — they cannot share a venv with the voice's CUDA 13 onnxruntime: both ship `nvidia/cudnn`).

  app\\ears\\.venv\\Scripts\\synth ears            always listening (Silero VAD) -> Whisper -> `heard` on the bus;
                                               hold Right Ctrl to talk instead, tap it to close / open the ears
  ... ears --mode ptt                           push-to-talk only (phase 4 behaviour)
  ... ears --wav spike\\02_whisper\\recordings\\u01.wav   transcribe a file and publish it as `heard` (no mic)
  ... ears --test                               print transcripts locally, no bus

Always listening (D38): Silero VAD v6 (the ONNX file faster-whisper ships, onnxruntime on the CPU, ~1 ms per 32 ms
frame) on the open 16 kHz mic. Speech begins after `start_frames` voiced frames (300 ms of pre-roll kept), ends after
`end_silence` s of silence, `max_speech` caps it; shorter than `min_speech` or quieter than `min_dbfs` is dropped.
Barge-in: while Synth speaks (`speech` start/end on the bus) an onset must survive the echo gate for `barge_frames`
frames: the mic envelope must not track the voice's own loudness (`rms` in its `mouth` events, lag and gain learned
on the fly; correlation over 0.5 s < `echo_corr`) and must exceed `echo_k` x the predicted echo. Measured with the
laptop speakers: the raw VAD fired 26 times in 30 s of Synth talking, the gate 0 (echo p95 -46 dBFS, Brett -34..-38).
A gated onset publishes `interrupt` (voice flushes in ~25 ms, the call core cancels) and `state listening`.
Whisper's `no_speech_prob` / log-probability drop the hallucinated "Thank you." an empty capture used to produce.

Push-to-talk still works in auto mode: hold = capture while held (the VAD is paused), release >= min_hold -> Whisper;
a tap (< min_hold) toggles the ears closed / open (`listen {open}` on the bus; the robot dims its ear rings).
Idle attention (D47): the bus publishes `mode` active | idle (snapshot too). In idle mode an onset publishes nothing;
the capture is transcribed and only an utterance that opens with his name (`wake` spellings, an optional hey / ok /
okay in front) gets through, as a press would: `interrupt`, `state listening`, `heard` with the words after the name
("Hey Synth" alone when nothing followed). Anything else is dropped and logged. A press works in either mode.
Music keeps the VAD voiced, so while a capture runs the last `wake_window_s` is Whispered every `wake_poll_s` and
his name anywhere in it (after hey / okay / ...) wakes him at once; the prompt then ends at silence or `wake_tail_s`.
The mic is the Windows default input and follows it when it changes (a headset plugged in), unless `device` is set.
Config ~/.synth/ears.json: key (ctrl_r), device (mic index/name), model (small.en), glossary, min_hold, mode
(auto | ptt), open, wake, vad_on/vad_off, start_frames, end_silence, pre_roll, min_speech, max_speech, min_dbfs,
barge_frames, echo_k, echo_corr.
"""
from __future__ import annotations

import collections
import json
import logging
import math
import os
import queue
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Callable

import numpy as np

from .events import make

log = logging.getLogger("synth.ears")
SR = 16000
FRAME = 512                                                       # 32 ms: what Silero VAD v6 takes at 16 kHz
CFG = Path.home() / ".synth" / "ears.json"
GLOSSARY = ("Synth, the assistant. HAL and LL drivers, STM32 F469 discovery board, TensorRT, VRAM, USB CDC baud rate, "
            "COBS and SLIP framing, JST connectors, Kokoro, Whisper, LivePortrait, Zephyr, Claude.")
DEFAULTS = {"key": "ctrl_r", "device": None, "model": "small.en", "glossary": GLOSSARY, "min_hold": 0.3,
            "mode": "auto", "open": True,
            "vad_on": 0.5, "vad_off": 0.35, "start_frames": 3, "end_silence": 0.7, "pre_roll": 0.3,
            "min_speech": 0.4, "max_speech": 30.0, "min_dbfs": -55.0,
            "barge_frames": 8, "echo_k": 2.5, "echo_corr": 0.5,
            "wake": ["synth", "cynth", "sinth", "cinth", "synths"],      # how Whisper spells his name (D47)
            "wake_poll_s": 2.0, "wake_window_s": 4.0, "wake_tail_s": 5.0,   # idle: listen for the name mid-capture
            "speaker": True, "speaker_min_s": 2.5, "speaker_carry_s": 60.0, "speaker_learn_s": 3.0,   # who is speaking (D49 B)
            "speaker_learn_gap_s": 60.0, "enrol_voice_s": 30.0, "speaker_threads": 2, "voice_match": 0.45, "voice_learn": 0.60,
            "voice_same": 0.60, "voice_id_s": 600.0}                      # unrecognised voices get a voice_id (D49 C)
ECHO_LAG_MAX = 0.4                                                # s: acoustic + buffer delay searched for the gate
ECHO_HANG = 0.5                                                   # s: the gate stays strict this long after speech end
CORR_FRAMES = 16                                                  # 0.5 s window for the envelope correlation
WAKE_LEAD = r"hey|hi|hello|ok|okay|yo|oi"
WAKE = r"(?:^\W*(?:%s)?|\b(?:%s))\W*(?:%%s)\b\W*" % (WAKE_LEAD, WAKE_LEAD)   # "Synth, ..." at the start; "hey Synth" anywhere
WAKE_ALONE = "Hey Synth"                                          # what Claude hears when only the name was said


def wake_re(words) -> re.Pattern:
    return re.compile(WAKE % "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True)), re.I)


def wake_text(text: str, rx: re.Pattern) -> str | None:
    """The prompt after the wake phrase ("Hey Synth" when nothing followed), or None when it was not for him.
    His name opens the text, or follows a lead word (hey / okay / ...) anywhere: with music on, Whisper puts the
    song's words before it."""
    m = rx.search(text)
    if not m:
        return None
    rest = text[m.end():].strip()
    return rest or WAKE_ALONE


def dbfs(x: float) -> float:
    return 20 * math.log10(max(float(x), 1e-9))


class PushToTalk:
    """Press/release state machine. `transcribe(audio16k) -> text`."""

    def __init__(self, publish: Callable[[dict], None], transcribe: Callable[[np.ndarray], str],
                 min_hold: float = 0.3, speaker=None):
        self.publish, self.transcribe, self.min_hold, self.speaker = publish, transcribe, min_hold, speaker
        self.down: float | None = None

    def press(self, now: float) -> None:
        if self.down is not None:
            return
        self.down = now
        self.publish(make("interrupt", "core"))                       # first: cut her off before anything else
        self.publish(make("state", "core", state="listening"))

    def release(self, now: float, audio: np.ndarray) -> str | None:
        if self.down is None:
            return None
        held, self.down = now - self.down, None
        if held < self.min_hold or len(audio) < SR * self.min_hold:
            self.publish(make("state", "core", state="idle"))
            return None
        return hear(self.publish, self.transcribe, audio, speaker=self.speaker, spoken_s=held, held_s=round(held, 2))


def _label(speaker, audio: np.ndarray, spoken_s: float, now: float, into: dict) -> None:
    try:
        into.update(speaker.label(audio, spoken_s, now))
    except Exception:                                                # noqa: BLE001
        log.exception("speaker identification failed")


def hear(publish: Callable[[dict], None], transcribe: Callable[[np.ndarray], str], audio: np.ndarray,
         speaker=None, spoken_s: float | None = None, **extra) -> str | None:
    """Whisper -> `heard` (or `state idle` when nothing came out). `speaker` (D49 B): a SpeakerId that labels the
    utterance (speaker, speaker_score) in a thread beside Whisper."""
    t = time.time()
    if speaker is not None and speaker.enrolling(t):                  # a voice enrolment: collect, no prompt (D49 B)
        spoken = len(audio) / SR if spoken_s is None else spoken_s
        _label(speaker, audio, spoken, t, {})
        log.info("enrol: %.1f s of speech collected", spoken)
        publish(make("state", "core", state="idle"))
        return None
    fields: dict = {}
    th = None
    if speaker is not None:
        th = threading.Thread(target=_label, args=(speaker, audio, len(audio) / SR if spoken_s is None else spoken_s, t, fields),
                              daemon=True, name="synth-ears-speaker")
        th.start()
    text = transcribe(audio).strip()
    if th is not None:
        th.join()
    ms = (time.time() - t) * 1000
    if not text:
        publish(make("state", "core", state="idle"))
        return None
    publish(make("heard", "core", text=text, utt_id=f"h{uuid.uuid4().hex[:8]}", ms=round(ms), **fields, **extra))
    return text


class Listener:
    """Always-listening segmenter with barge-in while Synth speaks (D38). Feed 32 ms frames; bus events via handle().

    `vad(frame) -> speech probability`; `transcribe(audio) -> text`. Time comes in with every frame and event, so
    tests can run it synthetically."""

    def __init__(self, publish: Callable[[dict], None], transcribe: Callable[[np.ndarray], str],
                 vad: Callable[[np.ndarray], float], cfg: dict | None = None, speaker=None):
        self.publish, self.transcribe, self.vad, self.speaker = publish, transcribe, vad, speaker
        c = dict(DEFAULTS)
        c.update(cfg or {})
        self.cfg = c
        self.open: bool = bool(c["open"])
        self.paused = False                                           # push-to-talk holds the key: the VAD waits
        self.mode = "active"                                          # bus attention (D47); idle = wake phrase first
        self.wake = wake_re(c["wake"])
        self.quiet = False                                            # this capture tells the bus nothing until heard
        self.woke_at = -1.0                                           # a mid-capture poll heard his name at this time
        self.next_poll = 0.0
        self.synth_speaking = False
        self.speech_end_at = -1e9
        self.ref: collections.deque = collections.deque(maxlen=120)   # (t, rms) from the voice's mouth events, 4 s
        self.mic: collections.deque = collections.deque(maxlen=64)    # (t, rms) of the last 2 s of mic frames
        self.lag, self.gain = 0.15, None                              # echo path: delay s, mic rms per played rms
        self._ratios: collections.deque = collections.deque(maxlen=90)
        self._lag_at = -1e9
        self.pre: collections.deque = collections.deque(maxlen=max(1, int(c["pre_roll"] * SR / FRAME)))
        self.buf: list[np.ndarray] | None = None                      # frames of the utterance being captured
        self.run = 0                                                  # consecutive frames that passed the gate
        self.armed = True                                             # a new onset needs the VAD to drop first
        self.silence = 0
        self.voiced_from = 0
        self.cut = False                                              # `speech start` arrived: close the capture
        self.last_gate: dict = {}                                     # what the last gated frame saw (log / tests)

    # -- bus --------------------------------------------------------------------------------------------------------
    def handle(self, ev: dict, now: float | None = None) -> None:
        now = float(ev.get("ts", time.time())) if now is None else now
        t = ev.get("type")
        if t == "speech":
            if ev.get("phase") == "start":
                self.synth_speaking = True
                if self.buf is not None:                              # a capture that opened in a gap of his speech
                    self.cut = True                                   # would swallow the whole reply (2026-12-29)
            else:
                self.synth_speaking = False
                self.speech_end_at = now
        elif t == "mouth" and "rms" in ev:
            self.ref.append((now, float(ev["rms"])))
        elif t == "snapshot":
            self.synth_speaking = bool(ev.get("speaking"))
            if "ears_open" in ev:
                self.open = bool(ev["ears_open"])
            self.mode = str(ev.get("mode", self.mode))
        elif t == "mode":
            self.mode = str(ev.get("mode", self.mode))
        elif t == "listen":
            self.open = bool(ev["open"])
            if not self.open:
                self.drop()

    def toggle(self) -> bool:
        self.open = not self.open
        if not self.open:
            self.drop()
        self.publish(make("listen", "core", open=self.open))
        return self.open

    # -- echo reference -------------------------------------------------------------------------------------------
    def _ref_at(self, t: float) -> float:
        """The voice's loudness at wall time t (0 outside what it reported)."""
        if not self.ref:
            return 0.0
        ts = [r[0] for r in self.ref]
        if t < ts[0] - 0.1 or t > ts[-1] + 0.1:
            return 0.0
        return float(np.interp(t, ts, [r[1] for r in self.ref]))

    def _learn(self, now: float) -> None:
        """Once a second while Synth talks and nobody else does: the lag that lines the mic up with the played
        loudness, and the gain of that path."""
        first = self.gain is None
        if now - self._lag_at < (0.1 if first else 1.0) or len(self.mic) < (16 if first else 30) or len(self.ref) < 12:
            return
        self._lag_at = now
        mt = np.array([m[0] for m in self.mic])
        mr = np.array([m[1] for m in self.mic])
        best = (self.lag, -1.0)
        for lag in np.arange(0.0, ECHO_LAG_MAX + 1e-6, 0.02):
            pe = np.array([self._ref_at(t - lag) for t in mt])
            if pe.std() < 1e-6 or mr.std() < 1e-9:
                continue
            r = float(np.corrcoef(mr, pe)[0, 1])
            if r > best[1]:
                best = (float(lag), r)
        if best[1] > 0.3:
            self.lag = best[0]
        pe = np.array([self._ref_at(t - self.lag) for t in mt])
        for m, p in zip(mr, pe):
            if p > 0.005:
                self._ratios.append(m / p)
        if self._ratios:
            self.gain = float(np.median(self._ratios))

    def _gate(self, now: float, rms: float) -> tuple[bool, dict]:
        """Echo gate while Synth speaks: True when this frame may count as Brett."""
        if self.gain is None:                                         # the echo path is not known yet: assume echo
            return False, {"corr": None, "lag": round(self.lag, 2)}
        pe = self._ref_at(now - self.lag)
        pred = self.gain * pe
        corr = 0.0
        if len(self.mic) >= CORR_FRAMES:
            recent = list(self.mic)[-CORR_FRAMES:]
            a = np.array([m[1] for m in recent])
            b = np.array([self._ref_at(m[0] - self.lag) for m in recent])
            if a.std() > 1e-9 and b.std() > 1e-9:
                corr = float(np.corrcoef(a, b)[0, 1])
        ok = corr < self.cfg["echo_corr"] and rms > self.cfg["echo_k"] * pred
        return ok, {"corr": round(corr, 2), "pred_db": round(dbfs(pred), 1), "mic_db": round(dbfs(rms), 1),
                    "lag": round(self.lag, 2)}

    # -- frames -----------------------------------------------------------------------------------------------------
    def feed(self, frame: np.ndarray, now: float) -> str | None:
        """One 32 ms mic frame at wall time `now`. Returns the text when an utterance was heard."""
        c = self.cfg
        p = float(self.vad(frame))
        rms = float(np.sqrt(np.mean(frame.astype(np.float32) ** 2)))
        self.mic.append((now, rms))
        if self.paused or not self.open:
            self.pre.append(frame)
            self.run, self.armed = 0, True
            return None
        strict = self.synth_speaking or now - self.speech_end_at < ECHO_HANG
        if self.buf is None:
            self.pre.append(frame)
            if self.synth_speaking:
                self._learn(now)
            voiced = p > c["vad_on"]
            if voiced and strict:
                voiced, self.last_gate = self._gate(now, rms)
            self.run = self.run + 1 if voiced else 0
            if p < c["vad_off"]:
                self.armed = True
            need = c["barge_frames"] if strict else c["start_frames"]
            if self.run >= need and self.armed:
                self.armed = False
                self.quiet = self.mode == "idle" and not strict      # idle (D47): nothing until the words are known
                self.woke_at, self.next_poll = -1.0, now + c["wake_poll_s"]
                if strict:
                    log.info("barge-in %s", self.last_gate)
                    self.publish(make("interrupt", "core"))
                if not self.quiet:
                    self.publish(make("state", "core", state="listening"))
                self.buf = list(self.pre)
                self.voiced_from = len(self.buf) - self.run             # the pre-roll ends with the onset frames
                self.silence, self.cut = 0, False
            return None
        if self.cut:                                                  # Synth started speaking: the echo gate only
            self.cut = False                                          # guards the onset and his voice keeps the VAD
            log.info("capture closed: Synth started speaking")        # voiced, so close now with what was said
            return self._finish(len(self.buf) * FRAME / SR)
        self.buf.append(frame)
        self.silence = self.silence + 1 if p < c["vad_off"] else 0
        secs = len(self.buf) * FRAME / SR
        if self.quiet and now >= self.next_poll:                     # idle: listen for his name as the capture grows
            self.next_poll = now + c["wake_poll_s"]
            self._poll(now)
        done = self.silence * FRAME / SR >= c["end_silence"] or secs >= c["max_speech"] \
            or (self.woke_at >= 0.0 and now - self.woke_at >= c["wake_tail_s"])
        if done:
            return self._finish(secs)
        return None

    def _poll(self, now: float) -> None:
        """Idle mode, mid-capture: Whisper the last `wake_window_s` and wake on his name anywhere in it. Music keeps
        the VAD voiced for the whole song, so waiting for the capture to end meant waiting for `max_speech` (Brett
        needed several "Hey Synth"s, 2026-12-19). After the wake the prompt ends at silence or `wake_tail_s`."""
        n = max(1, int(self.cfg["wake_window_s"] * SR / FRAME))
        tail = self.buf[-n:]
        text = self.transcribe(np.concatenate(tail)).strip()
        if not text or not self.wake.search(text):
            return
        log.info("woke on %r", text)
        self.quiet, self.woke_at = False, now
        self.buf = list(tail)                                         # keep from the window that held his name
        self.voiced_from = 0
        self.publish(make("interrupt", "core"))
        self.publish(make("state", "core", state="listening"))

    def _finish(self, secs: float) -> str | None:
        audio = np.concatenate(self.buf)
        self.buf, self.run = None, 0
        spoken = (len(audio) // FRAME - self.voiced_from - self.silence) * FRAME / SR
        peak = dbfs(np.sqrt(np.mean(audio[: len(audio) // FRAME * FRAME].reshape(-1, FRAME) ** 2, axis=1)).max())
        if spoken < self.cfg["min_speech"] or peak < self.cfg["min_dbfs"]:
            log.info("dropped: %.2f s of speech at %.0f dBFS", spoken, peak)
            if not self.quiet:
                self.publish(make("state", "core", state="idle"))
            return None
        if self.quiet or self.woke_at >= 0.0:
            if self.speaker is not None and self.speaker.enrolling(time.time()):   # a voice enrolment collects every
                _label(self.speaker, audio, spoken, time.time(), {})               # utterance, wake word or not (D49 B)
            return self._wake(audio, spoken, woke=self.woke_at >= 0.0)
        return hear(self.publish, self.transcribe, audio, speaker=self.speaker, spoken_s=spoken, held_s=round(spoken, 2))

    def _wake(self, audio: np.ndarray, spoken: float, woke: bool = False) -> str | None:
        """Idle mode (D47): only an utterance with his name gets through, as a press would: interrupt, listening,
        then `heard` with what followed the name ("Hey Synth" alone when nothing did). `woke`: a poll already heard
        the name and published the first two; whatever Whisper makes of the whole capture is the prompt."""
        t = time.time()
        text = self.transcribe(audio).strip()
        ms = (time.time() - t) * 1000
        rest = wake_text(text, self.wake) if text else None
        if rest is None:
            if not woke:
                if text:
                    log.info("not for me: %r", text)
                return None
            rest = text or WAKE_ALONE
        if not woke:
            self.publish(make("interrupt", "core"))
            self.publish(make("state", "core", state="listening"))
        fields: dict = {}
        if self.speaker is not None:
            _label(self.speaker, audio, spoken, t, fields)
        self.publish(make("heard", "core", text=rest, utt_id=f"h{uuid.uuid4().hex[:8]}", ms=round(ms),
                          held_s=round(spoken, 2), wake=True, **fields))
        return rest

    def drop(self) -> None:
        self.woke_at, self.cut = -1.0, False
        if self.buf is not None:
            self.buf = None
            if not self.quiet:
                self.publish(make("state", "core", state="idle"))
        self.run = 0


class Vad:
    """Streaming Silero VAD v6 (the file faster-whisper ships), one 512-sample frame at a time."""

    def __init__(self, path: str | None = None):
        import onnxruntime as ort
        if path is None:
            from faster_whisper.utils import get_assets_path
            path = os.path.join(get_assets_path(), "silero_vad_v6.onnx")
        o = ort.SessionOptions()
        o.inter_op_num_threads = o.intra_op_num_threads = 1
        o.log_severity_level = 4
        self.s = ort.InferenceSession(path, providers=["CPUExecutionProvider"], sess_options=o)
        self.h = np.zeros((1, 1, 128), np.float32)
        self.c = np.zeros((1, 1, 128), np.float32)
        self.ctx = np.zeros(64, np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        x = np.concatenate([self.ctx, frame]).astype(np.float32)[None]
        p, self.h, self.c = self.s.run(None, {"input": x, "h": self.h, "c": self.c})
        self.ctx = frame[-64:].astype(np.float32)
        return float(p.reshape(-1)[0])


class Whisper:
    """faster-whisper on CUDA (int8_float16), glossary prompt, beam 1 (D18). Loads the CUDA 12 DLLs from this venv."""

    def __init__(self, model: str = "small.en", glossary: str = GLOSSARY):
        _add_cuda_dlls()
        from faster_whisper import WhisperModel
        self.glossary = glossary
        self.model, self.device = None, "cuda"
        # Cached model first: the hub check took 40 s (AVG TLS). `local_files_only` per call, not HF_HUB_OFFLINE:
        # huggingface_hub reads that variable once at import, so setting it back to 0 never re-enabled the download.
        for local in (True, False):
            try:
                self.model = WhisperModel(model, device="cuda", compute_type="int8_float16", local_files_only=local)
                break
            except Exception as e:                                   # noqa: BLE001
                if local:
                    log.info("model %s not in the local cache (%s); downloading", model, e.__class__.__name__)
                    continue
                log.warning("CUDA Whisper failed (%s); using CPU int8", e)
                self.model = WhisperModel(model, device="cpu", compute_type="int8")
                self.device = "cpu"
        self.transcribe(np.zeros(SR, np.float32))                   # warm-up

    def transcribe(self, audio: np.ndarray) -> str:
        segs, _ = self.model.transcribe(audio.astype(np.float32), language="en", beam_size=1, vad_filter=False,
                                        condition_on_previous_text=False, initial_prompt=self.glossary)
        return " ".join(s.text.strip() for s in segs if keep_segment(s.no_speech_prob, s.avg_logprob, s.text))


def keep_segment(no_speech_prob: float, avg_logprob: float, text: str) -> bool:
    """Whisper's hallucination gate: silence decoded as "Thank you." has a high no-speech probability and a poor
    log-probability; real speech has neither."""
    if not text.strip():
        return False
    if no_speech_prob > 0.6:
        return False
    return not (no_speech_prob > 0.3 and avg_logprob < -1.0)


def _add_cuda_dlls() -> None:
    import importlib.util
    spec = importlib.util.find_spec("nvidia")
    for root in (spec.submodule_search_locations or []) if spec else []:
        for d in sorted(Path(root).glob("*/bin")):
            os.add_dll_directory(str(d))
            os.environ["PATH"] = str(d) + os.pathsep + os.environ["PATH"]


class Mic:
    """16 kHz mono input stream kept open; every 32 ms frame goes to `out` as ("frame", wall time, samples).

    With no `device` pinned it follows the Windows default microphone (`follow()`, audiodev.Follower): a headset
    plugged in mid-session used to be ignored, PortAudio binds a stream to one device at open."""

    def __init__(self, out: queue.Queue, device=None, stream: bool = True, follower=None):
        self.out, self.device = out, device
        self.stream = None
        self.follower = follower
        self._failed: str | None = None
        if stream:
            self._open()
            if follower is None:
                from .audiodev import Follower
                self.follower = Follower("capture", enabled=device is None)

    def _open(self) -> None:
        import sounddevice as sd
        self.stream = sd.InputStream(samplerate=SR, channels=1, dtype="float32", device=self.device, blocksize=FRAME,
                                     callback=self._cb)
        self.stream.start()

    def _close(self) -> None:
        from .audiodev import refresh_portaudio
        st, self.stream = self.stream, None
        try:
            if st is not None:
                st.close()
        except Exception as e:                                       # noqa: BLE001  (the device may be gone)
            log.debug("closing the old mic failed: %s", e)
        refresh_portaudio()

    def _name(self) -> str:
        from .audiodev import device_name
        return device_name("input")

    def follow(self, now: float, busy: bool = False) -> str | None:
        """Move to the new Windows default mic when it changed: at once when no utterance is being captured, after
        the follower's `busy_s` otherwise (an unplugged mic sends no more frames). Returns the new name on a switch."""
        if self.follower is None:
            return None
        new = self.follower.due(now, busy, self.stream is not None)
        if new is None:
            return None
        try:
            self._close()
            self._open()
        except Exception as e:                                       # noqa: BLE001
            if self._failed != new:
                self._failed = new
                log.warning("could not open the new default mic (%s); retrying", e)
            return None
        self._failed = None
        self.follower.done(new)
        name = self._name()
        log.info("mic -> %s", name)
        return name

    def _cb(self, indata, frames, time_info, status) -> None:
        self.out.put(("frame", time.time(), indata[:, 0].copy()))


def config() -> dict:
    cfg = dict(DEFAULTS)
    try:
        cfg.update(json.loads(CFG.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        pass
    return cfg


def _load_wav(path: str) -> np.ndarray:
    """16-bit PCM wav -> 16 kHz mono float32 (channels averaged, other rates resampled linearly)."""
    import wave
    with wave.open(path) as wf:
        assert wf.getsampwidth() == 2, "need 16-bit PCM"
        a = np.frombuffer(wf.readframes(wf.getnframes()), np.int16).astype(np.float32) / 32767
        if wf.getnchannels() > 1:
            a = a.reshape(-1, wf.getnchannels()).mean(axis=1)
        if wf.getframerate() != SR:
            n = int(len(a) * SR / wf.getframerate())
            a = np.interp(np.linspace(0, len(a) - 1, n), np.arange(len(a)), a).astype(np.float32)
    return a


def run(wav: str | None = None, test: bool = False, mode: str | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    cfg = config()
    if mode:
        cfg["mode"] = mode
    t0 = time.time()
    w = Whisper(cfg["model"], cfg["glossary"])
    log.info("Whisper %s ready on %s in %.1f s", cfg["model"], w.device, time.time() - t0)
    speaker = None
    if cfg.get("speaker", True):                                     # who is speaking (D49 B)
        from .people import People, slug
        from .speaker import make_speaker_id
        speaker = make_speaker_id(People(thresholds={"voice": {"match": float(cfg["voice_match"]),
                                                              "learn": float(cfg["voice_learn"])}}), cfg)
        if speaker is not None:
            voices = [n for n in speaker.people.names() if speaker.people.count(n, "voice")]
            log.info("speaker identification on; voices known: %s", ", ".join(voices) or "none (synth people enrol NAME --voice)")
    if test:
        publish = lambda ev: print(ev["type"], ev.get("text") or ev.get("state") or ev.get("open", ""))   # noqa: E731
    else:
        from .bus import ensure_running, post
        if not ensure_running():
            raise SystemExit("bus not running and could not be started")
        publish = lambda ev: post("/event", ev)                       # noqa: E731
    if wav:
        a = _load_wav(wav)
        ptt = PushToTalk(publish, w.transcribe, min_hold=0.0, speaker=speaker)
        ptt.press(0.0)
        text = ptt.release(len(a) / SR, a)
        print(text)
        return
    # live: global key, mic frames, the VAD listener, a bus reader for speech / mouth / listen / mode / shutdown
    todo: queue.Queue = queue.Queue()
    mic = Mic(todo, cfg["device"])
    ptt = PushToTalk(publish, w.transcribe, cfg["min_hold"], speaker=speaker)
    auto = cfg["mode"] == "auto"
    listener = Listener(publish, w.transcribe, Vad(), cfg, speaker=speaker) if auto else None
    held: list[np.ndarray] = []
    from pynput import keyboard
    key = getattr(keyboard.Key, cfg["key"], None) or keyboard.KeyCode.from_char(cfg["key"])

    def on_press(k):
        if k == key and ptt.down is None:
            todo.put(("press", time.time(), None))

    def on_release(k):
        if k == key:
            todo.put(("release", time.time(), None))

    if not test:
        def reader():
            from websockets.sync.client import connect
            from .bus import HOST, PORT
            while True:
                try:
                    with connect(f"ws://{HOST}:{PORT}") as ws:
                        for raw in ws:
                            ev = json.loads(raw)
                            if ev.get("type") == "shutdown":
                                todo.put(("quit", time.time(), None))
                                return
                            if ev.get("type") in ("speech", "mouth", "snapshot", "listen", "mode", "enrol"):
                                todo.put(("bus", time.time(), ev))
                except Exception:                                    # noqa: BLE001
                    pass
                time.sleep(2)
        threading.Thread(target=reader, daemon=True, name="synth-ears-bus").start()
    keys = keyboard.Listener(on_press=on_press, on_release=on_release)
    keys.start()
    if auto:
        publish(make("listen", "core", open=listener.open))
        log.info("always listening (ears %s); hold %s to talk, tap it to close / open (mic device %s)",
                 "open" if listener.open else "closed", cfg["key"], cfg["device"] or "default")
    else:
        log.info("push-to-talk: hold %s to talk (mic device %s)", cfg["key"], cfg["device"] or "default")
    last_refresh = 0.0
    while True:
        try:
            what, t, data = todo.get(timeout=1.0)
        except queue.Empty:                                           # no frames: the mic may have been unplugged
            what, t, data = "tick", time.time(), None
        capturing = ptt.down is not None or (listener is not None and listener.buf is not None)
        mic.follow(time.time(), capturing)                            # headset plugged in / default mic changed
        if speaker is not None:                                       # voice enrolment + the store on disk (D49 B)
            if what == "bus" and data.get("type") == "enrol" and data.get("kind") == "voice":
                try:
                    if data.get("voice_id"):                              # the introduction (D49 C): from the held embeddings
                        n = speaker.enrol_voice_id(data["name"], data["voice_id"], t)
                        log.info("enrolled %s from voice %s: %d prototypes", data["name"], data["voice_id"], n)
                        publish(make("enrolled", "core", name=slug(data["name"]), kind="voice", count=n))
                    else:
                        secs = float(data.get("seconds") or cfg["enrol_voice_s"])
                        log.info("enrolling the voice of %s for %.0f s", speaker.start_enrol(data["name"], secs, t), secs)
                except ValueError as e:
                    log.warning("enrol: %s", e)
            capturing = ptt.down is not None or (listener is not None and listener.buf is not None)
            done = None if capturing else speaker.finish_enrol(time.time())   # let a running utterance land first
            if done is not None:
                log.info("enrolled %s: %d voice prototypes", *done)
                publish(make("enrolled", "core", name=done[0], kind="voice", count=done[1]))
            if time.time() - last_refresh >= 1.0:
                speaker.refresh()
                last_refresh = time.time()
        if what == "quit":
            log.info("shutdown")
            keys.stop()
            if mic.stream is not None:
                mic.stream.close()
            return
        if what == "frame":
            if ptt.down is not None:
                held.append(data)
            elif listener is not None:
                listener.feed(data, t)
        elif what == "bus" and listener is not None:
            listener.handle(data, t)
        elif what == "press":
            held.clear()
            if listener is not None:
                listener.drop()
                listener.paused = True
            ptt.press(t)
        elif what == "release":
            down = ptt.down
            audio = np.concatenate(held) if held else np.zeros(0, np.float32)
            held.clear()
            if listener is not None:
                listener.paused = False
            if listener is not None and down is not None and t - down < cfg["min_hold"]:
                ptt.down = None                                       # a tap: not a short press, a toggle
                log.info("ears %s", "open" if listener.toggle() else "closed")
                publish(make("state", "core", state="idle"))
            else:
                ptt.release(t, audio)
