"""`synth eyes`: desk presence and who is there, from the webcam (phase 8, D48; identification D49).

  app\\.venv\\Scripts\\synth eyes                 camera -> YuNet faces + motion -> `presence` events on the bus
  ... eyes --list                                which camera indices open (DirectShow), their size, a test read
  ... eyes --test --seconds 30                    print what it sees, no bus
  synth send watch off                           close the camera (the eyes publish `presence` present=null); `on` reopens
  synth people enrol brett                       20 s guided capture of face prototypes (look, turn left, turn right)

What it does: 640x480 frames from the webcam, five a second (the frames in between are grabbed and dropped so the
driver's buffer stays fresh), YuNet (OpenCV's face detector, a 230 KB ONNX file on the CPU, 13 ms a frame on one thread) and a
frame-difference motion score on an 80x45 thumbnail. `Presence` (pure, tested) turns that into present / away:
present after `arrive_s` of faces; stays present while a face was seen in the last `face_hold_s`, or motion in the
last `face_hold_s` within `motion_hold_s` of a face (Brett turned away, still moving); away after that. A `presence`
event goes out on every change and every `heartbeat_s` {present, since, who, away_s (how long he was away, on arrival)}.

Who (D49): once a second the best face is embedded with SFace (OpenCV zoo, 128-d, 17 ms) and matched against the
people store (`people.py`, prototypes per person, cosine >= 0.40). `Identity` (pure, tested) holds the name for the
whole presence episode (his profile view scores low, the best frame of a second does not), says "unknown" after
`unknown_after_s` of no match when someone is enrolled, adds a prototype when a frame matches at >= 0.55 (at most one
per `learn_gap_s`), and runs an `enrol` event's capture: every frame for `seconds` goes into NAME's prototypes, then
`enrolled` {name, kind, count} is published; `seed: true` (the introduction, D49 C) starts the set from the
unrecognised frames already held. Frames never leave this process and nothing but embeddings is written.
Both models are fetched once from the OpenCV zoo into app/models/ (gitignored) through the Windows certificate store
(AVG re-signs TLS).

Spike (spike/08_presence + 09_people, 2026-12-28): at the desk, backlit, head turned: a face in 50-80 % of frames,
6 ms a detection, 17 ms detect + embed; the empty desk for 57 s: no face, no motion. Brett vs other faces: his
weakest 1 s best-of >= +0.41 against 8 prototypes, others <= +0.23. The service costs about 10 % of one core (OpenCV
pinned to one thread: its DNN pool spins between frames and took 35-47 %; DirectShow's grab() never waits, so the
camera thread sleeps to its slot instead of grabbing every frame, which spun a whole core) and no GPU memory.

Config ~/.synth/eyes.json: camera (0), backend (dshow), rate (5), score (0.6), arrive_s (2), face_hold_s (20),
motion_hold_s (60), motion_thr (6), heartbeat_s (10), greet (false: say "Welcome back." after wave_after_min away),
wave_after_min (10: the window waves when he comes back after this long), identify (true), id_period_s (1),
unknown_after_s (5), learn_gap_s (10), enrol_s (20), face_match (0.40), face_learn (0.55).
"""
from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Callable

from .events import make

log = logging.getLogger("synth.eyes")
CFG = Path.home() / ".synth" / "eyes.json"
DEFAULTS = {"camera": 0, "backend": "dshow", "rate": 5.0, "width": 640, "height": 480, "score": 0.6,
            "arrive_s": 2.0, "face_hold_s": 20.0, "motion_hold_s": 60.0, "motion_thr": 6.0, "heartbeat_s": 10.0,
            "greet": False, "wave_after_min": 10.0,
            "identify": True, "id_period_s": 1.0, "unknown_after_s": 5.0, "learn_gap_s": 10.0, "enrol_s": 20.0,
            "face_match": 0.40, "face_learn": 0.55}
MODELS = Path(__file__).resolve().parents[1] / "models"
MODEL_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet_2023mar.onnx"
MODEL = MODELS / "yunet" / "face_detection_yunet_2023mar.onnx"
SFACE_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"
SFACE = MODELS / "sface" / "face_recognition_sface_2021dec.onnx"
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
        self.who: str | None = None              # D49: a name, "unknown", or None (not identified / nobody enrolled)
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

    def _event(self, **extra) -> dict:
        return make("presence", "core", present=self.present, since=self.since, who=self.who if self.present else None, **extra)

    def _set(self, present: bool | None, now: float) -> None:
        if present == self.present:
            return
        away_s = None
        if present and self.away_at is not None:
            away_s = round(now - self.away_at, 1)
        if present is False:
            self.away_at = now
        if not present:
            self.who = None
        self.present, self.since = present, now
        self.publish(self._event(**({"away_s": away_s} if away_s is not None else {})))
        self.last_pub = now
        log.info("%s%s", {True: "at the desk", False: "away", None: "unknown"}[present],
                 f" (after {away_s:.0f} s away)" if away_s else "")
        if present and away_s is not None and away_s >= float(self.cfg["wave_after_min"]) * 60 and self.cfg["greet"]:
            self.publish(make("say", "core", text="Welcome back.", utt_id=f"e{uuid.uuid4().hex[:8]}"))

    def identify(self, who: str | None, now: float) -> None:
        """D49: the identity of the person at the desk changed (a name, "unknown", None)."""
        if who == self.who:
            return
        self.who = who
        if self.present:
            self.publish(self._event())
            self.last_pub = now
            log.info("who: %s", who)

    def tick(self, now: float) -> None:
        """Heartbeat, and the holds running out between frames (the camera may have stalled)."""
        if self.present and self.watching:
            self.frame(0, False, now)
        if now - self.last_pub >= self.cfg["heartbeat_s"] and self.present is not None:
            self.publish(self._event())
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


class Identity:
    """Face embeddings of the person at the desk -> who, for one presence episode (D49). Pure; the store is `People`."""

    def __init__(self, people, cfg: dict | None = None):
        from .people import UNKNOWN
        self.people, self.cfg, self.unknown = people, {**DEFAULTS, **(cfg or {})}, UNKNOWN
        self.who: str | None = None
        self.first_at: float | None = None       # first unmatched embedding of this episode (the "unknown" timer)
        self.last_learn = -1e9
        self.enrol: tuple[str, float, int] | None = None   # (name, until, prototypes so far)
        self.recent: deque = deque(maxlen=20)    # embeddings of an unrecognised face (phase C: the introduction)

    def embedding(self, emb, now: float) -> bool:
        """One embedding of the best face. Returns True when `who` changed."""
        if self.enrol is not None and now <= self.enrol[1]:
            name, until, _ = self.enrol
            self.enrol = (name, until, self.people.add("face", name, emb, save=False))
            return False
        if not self.people.has("face"):
            return False
        name, score = self.people.match("face", emb)
        changed = False
        if name:
            if self.who != name:
                self.who, changed = name, True
            self.first_at = None
            if score >= self.people.thr["face"]["learn"] and now - self.last_learn >= float(self.cfg["learn_gap_s"]):
                self.people.add("face", name, emb)
                self.last_learn = now
        else:
            self.recent.append(emb)
            if self.who is None:
                if self.first_at is None:
                    self.first_at = now
                elif now - self.first_at >= float(self.cfg["unknown_after_s"]):
                    self.who, changed = self.unknown, True
        return changed

    def start_enrol(self, name: str, seconds: float, now: float, seed: bool = False) -> str:
        """Capture for `seconds`; `seed` (D49 C): the unrecognised frames already seen start the set."""
        from .people import slug
        name, n = slug(name), 0
        if seed:
            for emb in self.recent:
                n = self.people.add("face", name, emb, save=False)
            self.recent.clear()
        self.enrol = (name, now + seconds, n)
        return name

    def finish_enrol(self, now: float) -> tuple[str, int] | None:
        """(name, prototypes) once the capture window has passed; None otherwise."""
        if self.enrol is None or now <= self.enrol[1]:
            return None
        name, _, n = self.enrol
        self.enrol = None
        if n:
            self.people.save(name)
            self.who, self.first_at = name, None
        return name, n

    def reset(self) -> None:
        self.who, self.first_at = None, None
        self.recent.clear()

    def refresh(self) -> None:
        """The store changed on disk (`synth people forget`, an enrolment elsewhere)."""
        if self.people.reload_if_changed() and self.who not in (None, self.unknown) and self.who not in self.people.names():
            self.reset()


# -- camera ---------------------------------------------------------------------------------------------------------
def fetch_model(path: Path = MODEL, url: str = MODEL_URL) -> Path:
    if path.exists():
        return path
    import urllib.request
    try:
        import truststore
        truststore.inject_into_ssl()
    except ImportError:
        pass
    path.parent.mkdir(parents=True, exist_ok=True)
    log.info("fetching %s (%s)", path.name, url)
    urllib.request.urlretrieve(url, path)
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

    def look(self, frame) -> tuple[int, bool, object]:
        """(faces in the frame, motion since the last frame, the detector's rows for the faces or None)."""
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
        return n, motion, faces


class Recognizer:
    """SFace: the aligned 112x112 crop of a detected face -> a 128-d unit vector (17 ms with the detection, one thread)."""

    def __init__(self):
        import cv2
        import numpy as np
        self.np = np
        self.rec = cv2.FaceRecognizerSF.create(str(fetch_model(SFACE, SFACE_URL)), "")

    def embed(self, frame, face_row):
        crop = self.rec.alignCrop(frame, face_row)
        f = self.rec.feature(crop).flatten().astype(self.np.float32)
        return f / (self.np.linalg.norm(f) + 1e-9)


def run(camera: int | None = None, seconds: float | None = None, test: bool = False) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    cfg = config()
    if camera is not None:
        cfg["camera"] = camera
    published: list[dict] = []
    sink: dict = {"publish": published.append if test else (lambda ev: None)}
    pres = Presence(lambda ev: sink["publish"](ev), cfg)
    ident: Identity | None = None
    if cfg["identify"]:
        from .people import People
        ident = Identity(People(thresholds={"face": {"match": float(cfg["face_match"]), "learn": float(cfg["face_learn"])}}), cfg)
        log.info("people known: %s", ", ".join(ident.people.names()) or "nobody (synth people enrol NAME)")
    cam = Camera(cfg)
    det: Detector | None = None
    rec: Recognizer | None = None
    stopping = threading.Event()
    end = time.time() + seconds if seconds else None
    clock = {"id": -1e9, "refresh": 0.0}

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

    def identify(frame, faces, now: float) -> None:
        nonlocal rec
        if ident is None or faces is None or not len(faces):
            return
        if ident.enrol is None and now - clock["id"] < float(cfg["id_period_s"]):
            return
        if rec is None:
            rec = Recognizer()
        best = faces[int(faces[:, -1].argmax())]
        clock["id"] = now
        if ident.embedding(rec.embed(frame, best), now):
            pres.identify(ident.who, now)

    def loop() -> None:
        nonlocal det
        while not stopping.is_set() and (end is None or time.time() < end):
            ensure_camera()
            f = cam.latest()
            now = time.time()
            if f is not None:
                if det is None:
                    det = Detector(cfg, (f.shape[1], f.shape[0]))
                n, motion, faces = det.look(f)
                pres.frame(n, motion, now)
                if pres.present:
                    identify(f, faces, now)
                if test and (n or motion):
                    print(f"{time.strftime('%H:%M:%S')} faces={n} motion={int(motion)} present={pres.present} who={pres.who}")
            if ident is not None:
                if not pres.present and (ident.who is not None or ident.first_at is not None):
                    ident.reset()
                done = ident.finish_enrol(now)
                if done is not None:
                    name, count = done
                    log.info("enrolled %s: %d face prototypes", name, count)
                    sink["publish"](make("enrolled", "core", name=name, kind="face", count=count))
                    pres.identify(ident.who, now)
                if now - clock["refresh"] >= 1.0:
                    ident.refresh()
                    clock["refresh"] = now
            pres.tick(now)
            time.sleep(0.02)
        cam.close()

    def handle(ev: dict) -> None:
        pres.handle(ev)
        if ident is not None and ev.get("type") == "enrol" and ev.get("kind", "face") == "face":
            secs = float(ev.get("seconds") or cfg["enrol_s"])
            try:
                name = ident.start_enrol(ev["name"], secs, time.time(), seed=bool(ev.get("seed")))
            except ValueError as e:
                log.warning("enrol: %s", e)
                return
            log.info("enrolling %s for %.0f s", name, secs)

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
                sink["publish"] = lambda ev: ws.send(json.dumps(ev))
                worker = threading.Thread(target=loop, daemon=True, name="synth-eyes")
                worker.start()
                for raw in ws:
                    ev = json.loads(raw)
                    if ev.get("type") == "shutdown":
                        stopping.set()
                        break
                    handle(ev)
                    if not worker.is_alive():
                        break
                stopping.set()
                worker.join(timeout=3.0)
        except Exception as e:                                       # noqa: BLE001
            if stopping.is_set():
                break
            log.warning("bus connection lost (%s); retrying", e.__class__.__name__)
            sink["publish"] = lambda ev: None
            time.sleep(2)
    cam.close()
    log.info("shutdown")
