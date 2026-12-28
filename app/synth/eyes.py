"""`synth eyes`: desk presence from the webcam (phase 8, D48).

  app\\.venv\\Scripts\\synth eyes                 camera -> YuNet face detector + motion -> `presence` events on the bus
  ... eyes --list                                which camera indices open (DirectShow), their size, a test read
  ... eyes --test --seconds 30                    print what it sees, no bus
  synth send watch off                           close the camera (the eyes publish `presence` present=null); `on` reopens

What it does: 640x480 frames from the webcam, five a second (the frames in between are grabbed and dropped so the
driver's buffer stays fresh), YuNet (OpenCV's face detector, a 230 KB ONNX file on the CPU, 13 ms a frame on one thread) and a
frame-difference motion score on an 80x45 thumbnail. `Presence` (pure, tested) turns that into present / away:
present after `arrive_s` of faces; stays present while a face was seen in the last `face_hold_s`, or motion in the
last `face_hold_s` within `motion_hold_s` of a face (Brett turned away, still moving); away after that. A `presence`
event goes out on every change and every `heartbeat_s` {present, since, away_s (how long he was away, on arrival)}.
Frames never leave this process and nothing is written to disk. The model is fetched once from the OpenCV zoo into
app/models/yunet/ (gitignored) through the Windows certificate store (AVG re-signs TLS).

Spike (spike/08_presence, 2026-12-28): at the desk, backlit, head turned: a face in 50 % of frames (100 % facing the
screen), 6 ms a detection; the empty desk for 57 s: no face, no motion; a 20 s hold makes that a steady signal.
The service costs about 10 % of one core (OpenCV pinned to one thread: its DNN pool spins between frames and
took 35-47 %; DirectShow's grab() never waits, so the camera thread sleeps to its slot instead of grabbing
every frame, which spun a whole core) and no GPU memory.

Config ~/.synth/eyes.json: camera (0), backend (dshow), rate (5), score (0.6), arrive_s (2), face_hold_s (20),
motion_hold_s (60), motion_thr (6), heartbeat_s (10), greet (false: say "Welcome back." after wave_after_min away),
wave_after_min (10: the window waves when he comes back after this long).
"""
from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from pathlib import Path
from typing import Callable

from .events import make

log = logging.getLogger("synth.eyes")
CFG = Path.home() / ".synth" / "eyes.json"
DEFAULTS = {"camera": 0, "backend": "dshow", "rate": 5.0, "width": 640, "height": 480, "score": 0.6,
            "arrive_s": 2.0, "face_hold_s": 20.0, "motion_hold_s": 60.0, "motion_thr": 6.0, "heartbeat_s": 10.0,
            "greet": False, "wave_after_min": 10.0}
MODEL_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet_2023mar.onnx"
MODEL = Path(__file__).resolve().parents[1] / "models" / "yunet" / "face_detection_yunet_2023mar.onnx"
FACE_GAP_S = 3.0                                 # faces this far apart still count as one arrival (in profile he is seen in every other frame)


def config() -> dict:
    cfg = dict(DEFAULTS)
    try:
        cfg.update(json.loads(CFG.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        pass
    return cfg


class Presence:
    """Faces + motion per processed frame -> present / away, with the holds. Time comes in, so tests run synthetically."""

    def __init__(self, publish: Callable[[dict], None], cfg: dict | None = None, now: float | None = None):
        self.publish = publish
        self.cfg = {**DEFAULTS, **(cfg or {})}
        now = time.time() if now is None else now
        self.present: bool | None = None         # None: not known yet / camera closed
        self.since = now                         # when `present` last changed
        self.face_at = -1e9                      # last frame with a face
        self.motion_at = -1e9                    # last frame with motion (only counted near a face)
        self.first_face_at: float | None = None  # start of the current run of faces (arrival timer)
        self.away_at: float | None = None        # when he left (for away_s on arrival)
        self.last_pub = -1e9
        self.watching = True

    def frame(self, faces: int, motion: bool, now: float) -> None:
        c = self.cfg
        if faces:
            if self.first_face_at is None or now - self.face_at > FACE_GAP_S:
                self.first_face_at = now
            self.face_at = now
        if motion and now - self.face_at < c["motion_hold_s"]:
            self.motion_at = now
        if self.present:
            still = now - self.face_at < c["face_hold_s"] or now - self.motion_at < c["face_hold_s"]
            if not still:
                self._set(False, now)
        else:
            if faces and self.first_face_at is not None and now - self.first_face_at >= c["arrive_s"]:
                self._set(True, now)

    def _set(self, present: bool | None, now: float) -> None:
        if present == self.present:
            return
        away_s = None
        if present and self.away_at is not None:
            away_s = round(now - self.away_at, 1)
        if present is False:
            self.away_at = now
        self.present, self.since = present, now
        ev = {"present": present, "since": now}
        if away_s is not None:
            ev["away_s"] = away_s
        self.publish(make("presence", "core", **ev))
        self.last_pub = now
        log.info("%s%s", {True: "at the desk", False: "away", None: "unknown"}[present],
                 f" (after {away_s:.0f} s away)" if away_s else "")
        if present and away_s is not None and away_s >= float(self.cfg["wave_after_min"]) * 60 and self.cfg["greet"]:
            self.publish(make("say", "core", text="Welcome back.", utt_id=f"e{uuid.uuid4().hex[:8]}"))

    def tick(self, now: float) -> None:
        """Heartbeat, and the holds running out between frames (the camera may have stalled)."""
        if self.present and self.watching:
            self.frame(0, False, now)
        if now - self.last_pub >= self.cfg["heartbeat_s"] and self.present is not None:
            self.publish(make("presence", "core", present=self.present, since=self.since))
            self.last_pub = now

    def handle(self, ev: dict, now: float | None = None) -> None:
        now = time.time() if now is None else now
        if ev.get("type") == "watch":
            self.watching = bool(ev.get("on", True))
            if not self.watching:
                self._set(None, now)
                self.first_face_at = None
        elif ev.get("type") == "snapshot" and "watching" in ev:
            self.watching = bool(ev["watching"])


# -- camera ---------------------------------------------------------------------------------------------------------
def fetch_model(path: Path = MODEL) -> Path:
    if path.exists():
        return path
    import urllib.request
    try:
        import truststore
        truststore.inject_into_ssl()
    except ImportError:
        pass
    path.parent.mkdir(parents=True, exist_ok=True)
    log.info("fetching the face detector (%s)", MODEL_URL)
    urllib.request.urlretrieve(MODEL_URL, path)
    return path


def backend_id(name: str) -> int:
    import cv2
    return {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "any": cv2.CAP_ANY}.get(name, cv2.CAP_DSHOW)


def list_cameras(backend: str = "dshow") -> None:
    import cv2
    for i in range(4):
        cap = cv2.VideoCapture(i, backend_id(backend))
        if not cap.isOpened():
            print(f"camera {i}: not opened")
            continue
        ok, f = cap.read()
        print(f"camera {i}: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}, "
              f"read {'ok' if ok else 'FAILED'}")
        cap.release()


class Camera:
    """Grabs frames on its own thread; `latest()` hands over the newest decoded frame at most `rate` times a second."""

    def __init__(self, cfg: dict):
        import cv2
        self.cv2, self.cfg = cv2, cfg
        self.cap = None
        self.lock = threading.Lock()
        self.frame = None
        self.stop = threading.Event()
        self.thread: threading.Thread | None = None

    def open(self) -> bool:
        cv2 = self.cv2
        self.cap = cv2.VideoCapture(int(self.cfg["camera"]), backend_id(self.cfg["backend"]))
        if not self.cap.isOpened():
            self.cap = None
            return False
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(self.cfg["width"]))
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(self.cfg["height"]))
        self.stop.clear()
        self.thread = threading.Thread(target=self._pump, daemon=True, name="synth-eyes-cam")
        self.thread.start()
        return True

    def _pump(self) -> None:
        # DirectShow hands over its newest frame on every grab() without waiting, so a grab-every-frame loop spins a
        # whole core; sleeping to the next slot and grabbing once gives 5 fresh frames a second for a few percent.
        period = 1.0 / float(self.cfg["rate"])
        next_t = time.monotonic()
        while not self.stop.is_set() and self.cap is not None:
            now = time.monotonic()
            if now < next_t:
                time.sleep(min(next_t - now, 0.05))
                continue
            next_t = max(next_t + period, now)
            if not self.cap.grab():
                time.sleep(0.05)
                continue
            ok, f = self.cap.retrieve()
            if ok:
                with self.lock:
                    self.frame = f

    def latest(self):
        with self.lock:
            f, self.frame = self.frame, None
        return f

    def close(self) -> None:
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=1.0)
        if self.cap is not None:
            self.cap.release()
            self.cap = None


class Detector:
    def __init__(self, cfg: dict, size: tuple[int, int]):
        import cv2
        import numpy as np
        self.cv2, self.np, self.cfg = cv2, np, cfg
        cv2.setNumThreads(1)          # the DNN thread pool spins between frames: 35 % of a core at 5 fps; one thread is 10 %
        try:
            cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)   # "Targets are not supported by the new graph engine"
        except AttributeError:
            pass
        self.det = cv2.FaceDetectorYN.create(str(fetch_model()), "", size, score_threshold=float(cfg["score"]),
                                             nms_threshold=0.3, top_k=50)
        self.size = size
        self.prev = None

    def look(self, frame) -> tuple[int, bool]:
        """(faces in the frame, motion since the last frame)."""
        cv2, np = self.cv2, self.np
        h, w = frame.shape[:2]
        if (w, h) != self.size:
            self.size = (w, h)
            self.det.setInputSize(self.size)
        _, faces = self.det.detect(frame)
        n = 0 if faces is None else len(faces)
        grey = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (80, 45), interpolation=cv2.INTER_AREA).astype(np.float32)
        motion = self.prev is not None and float(np.abs(grey - self.prev).mean()) > float(self.cfg["motion_thr"])
        self.prev = grey
        return n, motion


def run(camera: int | None = None, seconds: float | None = None, test: bool = False) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    cfg = config()
    if camera is not None:
        cfg["camera"] = camera
    published: list[dict] = []
    publish: Callable[[dict], None] = published.append if test else (lambda ev: None)
    pres = Presence(publish, cfg)
    cam = Camera(cfg)
    det: Detector | None = None
    stopping = threading.Event()
    end = time.time() + seconds if seconds else None

    def ensure_camera() -> None:
        nonlocal det
        if pres.watching and cam.cap is None:
            if cam.open():
                log.info("camera %s open", cfg["camera"])
            else:
                log.warning("camera %s did not open; retrying in 10 s", cfg["camera"])
                time.sleep(10)
        elif not pres.watching and cam.cap is not None:
            cam.close()
            det = None
            log.info("camera closed (watch off)")

    def loop() -> None:
        nonlocal det
        while not stopping.is_set() and (end is None or time.time() < end):
            ensure_camera()
            f = cam.latest()
            now = time.time()
            if f is not None:
                if det is None:
                    det = Detector(cfg, (f.shape[1], f.shape[0]))
                n, motion = det.look(f)
                pres.frame(n, motion, now)
                if test and (n or motion):
                    print(f"{time.strftime('%H:%M:%S')} faces={n} motion={int(motion)} present={pres.present}")
            pres.tick(now)
            time.sleep(0.02)
        cam.close()

    if test:
        loop()
        for ev in published:
            print(ev)
        return
    from websockets.sync.client import connect
    from .bus import HOST, PORT
    while not stopping.is_set() and (end is None or time.time() < end):
        try:
            with connect(f"ws://{HOST}:{PORT}") as ws:
                log.info("connected to the bus")
                pres.publish = lambda ev: ws.send(json.dumps(ev))
                publish = pres.publish
                worker = threading.Thread(target=loop, daemon=True, name="synth-eyes")
                worker.start()
                for raw in ws:
                    ev = json.loads(raw)
                    if ev.get("type") == "shutdown":
                        stopping.set()
                        break
                    pres.handle(ev)
                    if not worker.is_alive():
                        break
                stopping.set()
                worker.join(timeout=3.0)
        except Exception as e:                                       # noqa: BLE001
            if stopping.is_set():
                break
            log.warning("bus connection lost (%s); retrying", e.__class__.__name__)
            pres.publish = lambda ev: None
            time.sleep(2)
    cam.close()
    log.info("shutdown")
