"""Ears (phase 4): push-to-talk + faster-whisper, its own process in its own venv (app/ears/, CUDA 12 wheels — they
cannot share a venv with the voice's CUDA 13 onnxruntime: both ship a `nvidia/cudnn` package).

  app\\ears\\.venv\\Scripts\\synth ears            hold Right Ctrl to talk; release -> Whisper -> `heard` on the bus
  ... ears --wav spike\\02_whisper\\recordings\\u01.wav   transcribe a file and publish it as `heard` (no mic)
  ... ears --test                               print transcripts locally, no bus

Press: `interrupt` (always: the voice and the call core ignore it when nothing is running; a flag tracked from `speech`
events missed presses between sentences and while she was thinking) then `state listening`. Release after >= 0.3 s: Whisper small.en int8 on CUDA
with the glossary prompt (D18) -> `heard {text, utt_id, ms}`. Short presses and empty transcripts -> `state idle`.
Config ~/.synth/ears.json: key (ctrl_r), device (mic index/name), model (small.en), glossary, min_hold.
"""
from __future__ import annotations

import json
import logging
import os
import queue
import threading
import time
import uuid
from pathlib import Path
from typing import Callable

import numpy as np

from .events import make

log = logging.getLogger("synth.ears")
SR = 16000
CFG = Path.home() / ".synth" / "ears.json"
GLOSSARY = ("Synth, the assistant. HAL and LL drivers, STM32 F469 discovery board, TensorRT, VRAM, USB CDC baud rate, "
            "COBS and SLIP framing, JST connectors, Kokoro, Whisper, LivePortrait, Zephyr, Claude.")
DEFAULTS = {"key": "ctrl_r", "device": None, "model": "small.en", "glossary": GLOSSARY, "min_hold": 0.3}


class PushToTalk:
    """Press/release state machine. `transcribe(audio16k) -> text`."""

    def __init__(self, publish: Callable[[dict], None], transcribe: Callable[[np.ndarray], str],
                 min_hold: float = 0.3):
        self.publish, self.transcribe, self.min_hold = publish, transcribe, min_hold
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
        t = time.time()
        text = self.transcribe(audio).strip()
        ms = (time.time() - t) * 1000
        if not text:
            self.publish(make("state", "core", state="idle"))
            return None
        self.publish(make("heard", "core", text=text, utt_id=f"h{uuid.uuid4().hex[:8]}", ms=round(ms), held_s=round(held, 2)))
        return text


class Whisper:
    """faster-whisper on CUDA (int8_float16), glossary prompt, beam 1 (D18). Loads the CUDA 12 DLLs from this venv."""

    def __init__(self, model: str = "small.en", glossary: str = GLOSSARY):
        _add_cuda_dlls()
        from faster_whisper import WhisperModel
        self.glossary = glossary
        self.model, self.device = None, "cuda"
        for offline in ("1", "0"):                                   # cached model first: the hub check took 40 s (AVG TLS)
            os.environ["HF_HUB_OFFLINE"] = offline
            try:
                self.model = WhisperModel(model, device="cuda", compute_type="int8_float16")
                break
            except Exception as e:                                   # noqa: BLE001
                if offline == "1":
                    log.info("model %s not in the local cache (%s); downloading", model, e.__class__.__name__)
                    continue
                log.warning("CUDA Whisper failed (%s); using CPU int8", e)
                self.model = WhisperModel(model, device="cpu", compute_type="int8")
                self.device = "cpu"
        self.transcribe(np.zeros(SR, np.float32))                   # warm-up

    def transcribe(self, audio: np.ndarray) -> str:
        segs, _ = self.model.transcribe(audio.astype(np.float32), language="en", beam_size=1, vad_filter=False,
                                        condition_on_previous_text=False, initial_prompt=self.glossary)
        return " ".join(s.text.strip() for s in segs)


def _add_cuda_dlls() -> None:
    import importlib.util
    spec = importlib.util.find_spec("nvidia")
    for root in (spec.submodule_search_locations or []) if spec else []:
        for d in sorted(Path(root).glob("*/bin")):
            os.add_dll_directory(str(d))
            os.environ["PATH"] = str(d) + os.pathsep + os.environ["PATH"]


class Mic:
    """16 kHz mono input stream kept open; frames are collected only while armed."""

    def __init__(self, device=None):
        import sounddevice as sd
        self.q: queue.Queue = queue.Queue()
        self.armed = False
        self.stream = sd.InputStream(samplerate=SR, channels=1, dtype="float32", device=device, blocksize=SR // 50,
                                     callback=self._cb)
        self.stream.start()

    def _cb(self, indata, frames, time_info, status) -> None:
        if self.armed:
            self.q.put(indata[:, 0].copy())

    def arm(self) -> None:
        while not self.q.empty():
            self.q.get_nowait()
        self.armed = True

    def take(self) -> np.ndarray:
        self.armed = False
        chunks = []
        while not self.q.empty():
            chunks.append(self.q.get_nowait())
        return np.concatenate(chunks) if chunks else np.zeros(0, np.float32)


def config() -> dict:
    cfg = dict(DEFAULTS)
    try:
        cfg.update(json.loads(CFG.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        pass
    return cfg


def _load_wav(path: str) -> np.ndarray:
    import wave
    with wave.open(path) as wf:
        assert wf.getframerate() == SR and wf.getnchannels() == 1, "need 16 kHz mono"
        a = np.frombuffer(wf.readframes(wf.getnframes()), np.int16).astype(np.float32) / 32767
    return a


def run(wav: str | None = None, test: bool = False) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    cfg = config()
    t0 = time.time()
    w = Whisper(cfg["model"], cfg["glossary"])
    log.info("Whisper %s ready on %s in %.1f s", cfg["model"], w.device, time.time() - t0)
    events: list[dict] = []
    if test:
        publish = lambda ev: print(ev["type"], ev.get("text") or ev.get("state") or "")   # noqa: E731
    else:
        from .bus import ensure_running, post
        if not ensure_running():
            raise SystemExit("bus not running and could not be started")
        publish = lambda ev: post("/event", ev)                       # noqa: E731
    if wav:
        a = _load_wav(wav)
        ptt = PushToTalk(publish, w.transcribe, min_hold=0.0)
        ptt.press(0.0)
        text = ptt.release(len(a) / SR, a)
        print(text)
        return
    # live: global key, mic, a bus reader for `shutdown`
    mic = Mic(cfg["device"])
    ptt = PushToTalk(publish, w.transcribe, cfg["min_hold"])
    from pynput import keyboard
    key = getattr(keyboard.Key, cfg["key"], None) or keyboard.KeyCode.from_char(cfg["key"])
    todo: queue.Queue = queue.Queue()

    def on_press(k):
        if k == key and ptt.down is None:
            todo.put(("press", time.time()))

    def on_release(k):
        if k == key:
            todo.put(("release", time.time()))

    if not test:
        def reader():
            from websockets.sync.client import connect
            from .bus import HOST, PORT
            while True:
                try:
                    with connect(f"ws://{HOST}:{PORT}") as ws:
                        for raw in ws:
                            if json.loads(raw).get("type") == "shutdown":
                                todo.put(("quit", time.time()))
                                return
                except Exception:                                    # noqa: BLE001
                    pass
                time.sleep(2)
        threading.Thread(target=reader, daemon=True, name="synth-ears-bus").start()
    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.start()
    log.info("hold %s to talk (mic device %s)", cfg["key"], cfg["device"] or "default")
    while True:
        what, t = todo.get()
        if what == "quit":
            log.info("shutdown")
            listener.stop()
            mic.stream.close()
            return
        if what == "press":
            mic.arm()
            ptt.press(t)
        else:
            audio = mic.take()
            text = ptt.release(t, audio)
            if text:
                log.info("heard (%.1f s): %s", len(audio) / SR, text)
