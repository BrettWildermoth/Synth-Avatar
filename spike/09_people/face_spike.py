"""Spike 9a: can SFace tell Brett from other faces at his desk?  (D49 planning, 2026-12-28)

  python face_spike.py capture OUT_DIR [--seconds 60] [--camera 0]   webcam -> YuNet -> SFace embeddings (+ aligned crops)
  python face_spike.py images IMG_DIR OUT_NPZ                        embed every face in a folder of pictures (negatives)
  python face_spike.py compare BRETT_NPZ OTHER_NPZ...                 same-person vs different-person cosine similarity

Embeddings are 128-d (SFace, OpenCV zoo); OpenCV's suggested cosine-similarity threshold is 0.363. The crops saved by
`capture` are pictures of Brett: they stay in the scratchpad, nothing here is committed.
"""
import argparse
import glob
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
YUNET = str(HERE / "models" / "face_detection_yunet_2023mar.onnx")
SFACE = str(HERE / "models" / "face_recognition_sface_2021dec.onnx")


def models(w: int, h: int):
    cv2.setNumThreads(1)
    det = cv2.FaceDetectorYN.create(YUNET, "", (w, h), score_threshold=0.6, nms_threshold=0.3, top_k=50)
    rec = cv2.FaceRecognizerSF.create(SFACE, "")
    return det, rec


def embed(det, rec, img):
    """Every face in `img` -> list of (score, 128-d unit vector, aligned 112x112 crop, embed_ms)."""
    det.setInputSize((img.shape[1], img.shape[0]))
    _, faces = det.detect(img)
    out = []
    if faces is None:
        return out
    for f in faces:
        t = time.perf_counter()
        crop = rec.alignCrop(img, f)
        feat = rec.feature(crop).flatten().astype(np.float32)
        feat /= np.linalg.norm(feat) + 1e-9
        out.append((float(f[-1]), feat, crop, (time.perf_counter() - t) * 1000))
    return out


def capture(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        sys.exit("camera did not open (is the eyes service holding it? `synth send watch off`)")
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    det, rec = models(w, h)
    print(f"camera {args.camera} {w}x{h}, {args.seconds} s at 5 fps")
    feats, scores, ms, frames, t_end, period, nxt = [], [], [], 0, time.monotonic() + args.seconds, 0.2, time.monotonic()
    while time.monotonic() < t_end:
        now = time.monotonic()
        if now < nxt:
            time.sleep(min(nxt - now, 0.05))
            continue
        nxt = max(nxt + period, now)
        if not cap.grab():
            continue
        ok, img = cap.retrieve()
        if not ok:
            continue
        frames += 1
        faces = embed(det, rec, img)
        if faces:
            s, feat, crop, dt = max(faces, key=lambda x: x[0])        # the biggest-score face = the person at the desk
            feats.append(feat)
            scores.append(s)
            ms.append(dt)
            if len(feats) % 5 == 1:
                cv2.imwrite(str(out / f"crop_{len(feats):03d}.jpg"), crop)
        if frames % 25 == 0:
            print(f"  {frames} frames, {len(feats)} faces")
    cap.release()
    np.savez(out / "embeddings.npz", feats=np.array(feats), scores=np.array(scores))
    print(f"frames {frames}, faces {len(feats)} ({100 * len(feats) / max(frames, 1):.0f} %), "
          f"face score mean {np.mean(scores):.2f}, align+embed {np.mean(ms):.1f} ms mean / {np.percentile(ms, 95):.1f} ms p95")
    print(f"saved {out / 'embeddings.npz'} and {len(list(out.glob('crop_*.jpg')))} crops")


def images(args):
    det, rec = models(640, 480)
    feats, names = [], []
    for f in sorted(glob.glob(os.path.join(args.img_dir, "*.*"))):
        img = cv2.imread(f)
        if img is None:
            continue
        scale = 640 / max(img.shape[:2])
        if scale < 1:
            img = cv2.resize(img, None, fx=scale, fy=scale)
        faces = embed(det, rec, img)
        for s, feat, _, _ in faces:
            feats.append(feat)
            names.append(Path(f).name)
        print(f"{Path(f).name}: {len(faces)} face(s)")
    np.savez(args.out, feats=np.array(feats), names=np.array(names))
    print(f"saved {args.out}: {len(feats)} embeddings")


def stats(name, v):
    v = np.asarray(v)
    if len(v) == 0:
        print(f"{name:28s} (none)")
        return
    print(f"{name:28s} n={len(v):4d}  min {v.min():+.3f}  p5 {np.percentile(v, 5):+.3f}  mean {v.mean():+.3f}  "
          f"p95 {np.percentile(v, 95):+.3f}  max {v.max():+.3f}")


def compare(args):
    b = np.load(args.brett)["feats"]
    centroid = b.mean(axis=0)
    centroid /= np.linalg.norm(centroid)
    print(f"Brett: {len(b)} embeddings")
    sims = b @ b.T
    iu = np.triu_indices(len(b), 1)
    stats("same: pairwise", sims[iu])
    loo = []
    for i in range(len(b)):
        c = np.delete(b, i, axis=0).mean(axis=0)
        loo.append(float(b[i] @ (c / np.linalg.norm(c))))
    stats("same: leave-one-out vs centroid", loo)
    # 15-crop enrolment vs the rest: what the real enrol command would do
    if len(b) > 30:
        enrol = b[:15].mean(axis=0)
        enrol /= np.linalg.norm(enrol)
        stats("same: first 15 enrol vs rest", b[15:] @ enrol)
    worst_other = -1.0
    for o in args.others:
        z = np.load(o)
        of = z["feats"]
        names = z["names"] if "names" in z else np.array([Path(o).stem] * len(of))
        s = of @ centroid
        stats(f"other: {Path(o).stem} vs centroid", s)
        for n, v in sorted(zip(names, s), key=lambda x: -x[1])[:3]:
            print(f"    highest: {n} {v:+.3f}")
        worst_other = max(worst_other, float(s.max()) if len(s) else -1)
    print(f"\nOpenCV's suggested cut 0.363. Brett's weakest same-person (LOO) {min(loo):+.3f}; "
          f"strongest different-person {worst_other:+.3f}; gap {min(loo) - worst_other:+.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    c.add_argument("out")
    c.add_argument("--seconds", type=float, default=60)
    c.add_argument("--camera", type=int, default=0)
    i = sub.add_parser("images")
    i.add_argument("img_dir")
    i.add_argument("out")
    m = sub.add_parser("compare")
    m.add_argument("brett")
    m.add_argument("others", nargs="+")
    a = ap.parse_args()
    {"capture": capture, "images": images, "compare": compare}[a.cmd](a)
