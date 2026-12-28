"""Presence spike (towards D48): does OpenCV open the laptop webcam on Windows, and does YuNet see Brett at his desk?

  .venv\\Scripts\\python presence_spike.py --list                      which camera indices open, size and a test read
  .venv\\Scripts\\python presence_spike.py --camera 0 --seconds 60      run: faces / motion / detect ms / CPU every 5 s
  ... --snap out.jpg                                                    save the last frame with the face boxes drawn

Measures what the service would do: 640x360 frames processed at 5 Hz, YuNet (OpenCV's face detector, 230 KB ONNX,
CPU) per frame, a frame-difference motion score, the process CPU. Frames never leave the process; the snap is opt-in.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import psutil

MODEL = Path(__file__).parent / "models" / "face_detection_yunet_2023mar.onnx"
BACKENDS = {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "any": cv2.CAP_ANY}
W, H = 640, 360
RATE = 5.0                                     # processed frames per second
MOTION_THR = 6.0                               # mean abs grey difference (0-255) on an 80x45 thumbnail


def list_cams(backend: int) -> None:
    for i in range(4):
        cap = cv2.VideoCapture(i, backend)
        if not cap.isOpened():
            print(f"camera {i}: not opened")
            continue
        w, h, fps = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT), cap.get(cv2.CAP_PROP_FPS)
        t = time.perf_counter()
        ok, f = cap.read()
        dt = (time.perf_counter() - t) * 1000
        shape = f.shape if ok else None
        print(f"camera {i}: {int(w)}x{int(h)} @ {fps:.0f} fps, first read {'ok' if ok else 'FAILED'} in {dt:.0f} ms, frame {shape}")
        cap.release()


def run(camera: int, backend: int, seconds: float, snap: str | None) -> None:
    cap = cv2.VideoCapture(camera, backend)
    if not cap.isOpened():
        raise SystemExit(f"camera {camera} did not open")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("no frame")
    h, w = frame.shape[:2]
    print(f"camera {camera}: {w}x{h} (asked {W}x{H}), reported {cap.get(cv2.CAP_PROP_FPS):.0f} fps")
    det = cv2.FaceDetectorYN.create(str(MODEL), "", (w, h), score_threshold=0.6, nms_threshold=0.3, top_k=50)
    proc = psutil.Process()
    proc.cpu_percent(None)
    prev = None
    last_faces = None
    t_end = time.perf_counter() + seconds
    next_t = time.perf_counter()
    next_report = time.perf_counter() + 5.0
    n = faces_n = motion_n = 0
    det_ms: list[float] = []
    best_score = 0.0
    face_w: list[float] = []
    tot_n = tot_faces = tot_motion = 0
    tot_det: list[float] = []
    print("  t   frames  with face  motion   detect ms (mean / max)   face px   cpu %")
    while time.perf_counter() < t_end:
        ok, frame = cap.read()                 # at the camera's rate: keeps the driver's buffer fresh
        if not ok:
            print("read failed")
            time.sleep(0.2)
            continue
        now = time.perf_counter()
        if now < next_t:
            continue
        next_t = now + 1.0 / RATE
        n += 1
        t0 = time.perf_counter()
        _, faces = det.detect(frame)
        ms = (time.perf_counter() - t0) * 1000
        det_ms.append(ms)
        if faces is not None and len(faces):
            faces_n += 1
            last_faces = faces
            best_score = max(best_score, float(faces[:, 14].max()))
            face_w.append(float(faces[:, 2].max()))
        grey = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (80, 45), interpolation=cv2.INTER_AREA).astype(np.float32)
        if prev is not None and float(np.abs(grey - prev).mean()) > MOTION_THR:
            motion_n += 1
        prev = grey
        if now >= next_report:
            next_report = now + 5.0
            fw = f"{np.median(face_w):.0f}" if face_w else "-"
            print(f"{seconds - (t_end - now):4.0f}   {n:5d}   {faces_n:5d}    {motion_n:5d}     {np.mean(det_ms):5.1f} / {np.max(det_ms):5.1f}"
                  f"          {fw:>5}    {proc.cpu_percent(None):5.1f}")
            tot_n += n; tot_faces += faces_n; tot_motion += motion_n; tot_det += det_ms
            n = faces_n = motion_n = 0
            det_ms, face_w = [], []
    cap.release()
    tot_n += n; tot_faces += faces_n; tot_motion += motion_n; tot_det += det_ms
    print(f"\n{seconds:.0f} s: {tot_n} frames processed ({tot_n / seconds:.1f}/s), a face in {tot_faces} ({100 * tot_faces / max(1, tot_n):.0f} %), "
          f"motion in {tot_motion}; detect {np.mean(tot_det):.1f} ms mean / {np.percentile(tot_det, 95):.1f} ms p95; best face score {best_score:.2f}")
    if snap and last_faces is not None:
        for f in last_faces:
            x, y, fw, fh = (int(v) for v in f[:4])
            cv2.rectangle(frame, (x, y), (x + fw, y + fh), (0, 255, 0), 2)
            cv2.putText(frame, f"{f[14]:.2f}", (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
        cv2.imwrite(snap, frame)
        print("snap:", snap)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--backend", choices=BACKENDS, default="dshow")
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--snap")
    a = ap.parse_args()
    if a.list:
        list_cams(BACKENDS[a.backend])
    else:
        run(a.camera, BACKENDS[a.backend], a.seconds, a.snap)
