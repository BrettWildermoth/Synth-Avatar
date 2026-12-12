"""Spike 7 (phase 5 option A): moods as LivePortrait expression deltas measured from the Gemini variants.

The Gemini variants are pixel-aligned with base.jpg, so the base rig's crop transform is applied to each variant
unchanged and the motion extractor is run on that crop. delta = exp(variant) - exp(base) in canonical keypoint
space (the same quantity LivePortrait uses for driving-video expressions). The base rig is then rendered with
alpha * delta added, with the lower-face keypoints (jaw/lips, owned by the mouth engine) kept or zeroed.

Outputs (results/):
  strip_<mood>.png   variant | base | full delta 0.5 | exp x2 | exp x2 upper-only | exp x3 | exp x3 upper-only, zoom below
  ramp_<mood>.mp4    idle head pose + blink, exp delta x2 ramped in over 300 ms, held, ramped out (full face)

Finding (2026-12-12): the motion extractor files most of a variant's difference under scale/pose/identity kp, so the
exp term alone is weak (happy: exp rms 0.004 vs full 0.027); the "full" delta over-closes the eyes (squint at 1.0).
exp delta x2 matches the Gemini happy variant best: grin with teeth, eyes crinkled but open.
  deltas.npz         <mood>_exp / <mood>_full deltas [21,3] in x_s units;  expr.json  magnitudes, pose diffs, timings

Run from this folder with the 01b venv:
  ../01b_fasterlp/.venv/Scripts/python expr_check.py [--moods happy thinking] [--no-video]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in ("01b_fasterlp", "01_liveportrait", "common", "05_mouthsync"):
    sys.path.insert(0, str(HERE.parent / p))

import cv2  # noqa: E402
import imageio  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

import bench_lp as B  # noqa: E402
from bench_trt import GpuPaste, TrtWarpSpade  # noqa: E402
from render_mouthsync import EYE_OPEN, LOWER, V9, head_pose_frames  # noqa: E402
from src.utils.crop import _transform_img  # noqa: E402
from variants import CK, FH, FPS, PAD, X0, X1, Y0, BodyLayer, make_sources  # noqa: E402

GEM = HERE.parents[1] / "assets" / "source" / "gemini"
MOODS = ("happy", "thinking", "puzzled", "concerned")
RES = HERE / "results"


def variant_padded(base_pad: np.ndarray, mood: str) -> np.ndarray:
    """The mood variant in the padded framing-B source frame (top 12 blended rows kept from the base)."""
    v = np.asarray(Image.open(GEM / f"{mood}.jpg").convert("RGB"))
    out = base_pad.copy()
    out[PAD + 12:] = v[12:Y0 + FH, X0:X1]
    return out


def measure(rig: B.Rig, img_pad: np.ndarray) -> dict:
    """Motion-extractor output for an image under the base rig's crop."""
    crop = _transform_img(img_pad, rig.crop_info["M_o2c"], dsize=512)
    crop256 = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_AREA)
    return rig.w.get_kp_info(rig.w.prepare_source(crop256))


def deltas_x(rig: B.Rig, kv: dict) -> dict:
    """Mood deltas in driving-keypoint units (x_s space), pose and translation excluded.
    exp:  scale_s * (exp_v - exp_s)                      the LivePortrait driving-expression term only
    full: scale_v*(kp_v@R_s + exp_v) - scale_s*(kp_s@R_s + exp_s)   scale + identity kp + exp together"""
    xs = rig.x_s_info
    base = xs["scale"] * (xs["kp"] @ rig.R_s + xs["exp"])
    var = kv["scale"] * (kv["kp"] @ rig.R_s + kv["exp"])
    return {"exp": xs["scale"] * (kv["exp"] - xs["exp"]), "full": var - base}


def frame(rig, trt_ws, paste, y0, delta, alpha, upper_only, pose=None, blink=1.0):
    """delta: [1,21,3] in x_s units (see deltas_x), added after pose/scale."""
    xs, w = rig.x_s_info, rig.w
    with torch.no_grad():
        d = delta.clone()
        if upper_only:
            d[0, LOWER] = 0
        R_rel, s_rel, t_rel = pose if pose is not None else (None, 1.0, 0.0)
        R_new = rig.R_s if R_rel is None else R_rel @ rig.R_s
        t_new = xs["t"] + t_rel
        t_new[..., 2].fill_(0)
        x_d = xs["scale"] * s_rel * (xs["kp"] @ R_new + xs["exp"]) + t_new + alpha * d
        x_d = w.stitching(rig.x_s, x_d)
        x_d = x_d + w.retarget_eye(rig.x_s, w.calc_combined_eye_ratio([[EYE_OPEN * blink]], rig.src_lmk))
        crop = trt_ws(rig.f_s, rig.x_s, x_d)
        return paste(crop)[y0:y0 + FH]


FACE_BOX = (120, 70, 360, 340)      # the face in the 480x800 frame, for the 2x zoom row


def labelled(img: np.ndarray, text: str) -> Image.Image:
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width, 22], fill=(0, 0, 0))
    d.text((6, 4), text, fill=(255, 255, 255))
    return im


def strip(cols: list[tuple[str, np.ndarray]], box) -> Image.Image:
    x0, y0, x1, y1 = box
    zoom = 2
    zw, zh = (x1 - x0) * zoom, (y1 - y0) * zoom
    W = 480 * len(cols)
    out = Image.new("RGB", (W, FH + zh + 4), (40, 40, 40))
    for i, (name, img) in enumerate(cols):
        out.paste(labelled(img, name), (i * 480, 0))
        z = Image.fromarray(img[y0:y1, x0:x1]).resize((zw, zh), Image.LANCZOS)
        out.paste(z, (i * 480 + (480 - zw) // 2, FH + 4))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--moods", nargs="*", default=list(MOODS))
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--alphas", nargs="*", type=float, default=[2.0, 3.0], help="exp-delta gains to render")
    ap.add_argument("--ramp", type=float, default=2.0, help="exp-delta gain in the ramp video (full face)")
    ap.add_argument("--sweep", action="store_true", help="strip_<mood>_sweep.png: exp x1/2/3, full x0.25/0.5/0.75")
    args = ap.parse_args()
    RES.mkdir(exist_ok=True)

    src_path, y0 = make_sources(HERE.parent / "01b_fasterlp" / "clips")["pad"]
    base_pad = np.asarray(Image.open(src_path).convert("RGB"))
    t0 = time.perf_counter()
    trt_ws = TrtWarpSpade(CK / "warping_spade_fp16.trt")
    rig = B.Rig(src_path, fp16=True, crop_scale=2.7)
    paste = GpuPaste(rig)
    load_s = time.perf_counter() - t0
    xs = rig.x_s_info
    box = FACE_BOX
    print(f"rig + engine {load_s:.1f} s", flush=True)

    info, deltas = {"load_s": load_s, "face_box": box, "moods": {}}, {}
    for mood in args.moods:
        vp = variant_padded(base_pad, mood)
        t1 = time.perf_counter()
        kv = measure(rig, vp)
        ms = (time.perf_counter() - t1) * 1000
        dx = deltas_x(rig, kv)
        d_exp, d_full = dx["exp"], dx["full"]
        d = d_full[0].cpu().numpy()
        upper = np.array([i for i in range(21) if i not in LOWER])
        deltas[f"{mood}_exp"], deltas[f"{mood}_full"] = d_exp[0].cpu().numpy(), d
        info["moods"][mood] = dict(
            measure_ms=round(ms, 1),
            exp_rms=float(torch.sqrt((d_exp[0] ** 2).sum(1).mean()).item()),
            full_rms=float(np.sqrt((d ** 2).sum(1).mean())),
            full_rms_upper=float(np.sqrt((d[upper] ** 2).sum(1).mean())),
            full_rms_lower=float(np.sqrt((d[LOWER] ** 2).sum(1).mean())),
            kp_rms=float(torch.sqrt(((kv["kp"] - xs["kp"]) ** 2).sum(-1).mean()).item()),
            pose_deg=dict(pitch=float((kv["pitch"] - xs["pitch"]).item()), yaw=float((kv["yaw"] - xs["yaw"]).item()),
                          roll=float((kv["roll"] - xs["roll"]).item())),
            scale_ratio=float((kv["scale"] / xs["scale"]).item()),
            t_px=[float(v) * 256 for v in (kv["t"] - xs["t"])[0, :2].tolist()],
            per_kp=[float(np.linalg.norm(r)) for r in d],
        )
        print(f"{mood:10s} exp rms {info['moods'][mood]['exp_rms']:.4f} full {info['moods'][mood]['full_rms']:.4f}"
              f" (upper {info['moods'][mood]['full_rms_upper']:.4f}"
              f" lower {info['moods'][mood]['full_rms_lower']:.4f}) pose {info['moods'][mood]['pose_deg']} "
              f"scale {info['moods'][mood]['scale_ratio']:.4f} t {info['moods'][mood]['t_px']}", flush=True)

        cols = [("gemini variant", vp[y0:y0 + FH]),
                ("base, alpha 0", frame(rig, trt_ws, paste, y0, d_exp, 0.0, False).cpu().numpy()),
                ("full delta 0.5", frame(rig, trt_ws, paste, y0, d_full, 0.5, False).cpu().numpy())]
        for a in args.alphas:
            cols.append((f"exp {a:.1f}", frame(rig, trt_ws, paste, y0, d_exp, a, False).cpu().numpy()))
            cols.append((f"exp {a:.1f} upper-only", frame(rig, trt_ws, paste, y0, d_exp, a, True).cpu().numpy()))
        strip(cols, box).save(RES / f"strip_{mood}.png")
        if args.sweep:
            cols = [("gemini variant", vp[y0:y0 + FH])]
            for a in (1.0, 2.0, 3.0):
                cols.append((f"exp {a:.1f}", frame(rig, trt_ws, paste, y0, d_exp, a, False).cpu().numpy()))
            for a in (0.25, 0.5, 0.75):
                cols.append((f"full {a:.2f}", frame(rig, trt_ws, paste, y0, d_full, a, False).cpu().numpy()))
            strip(cols, box).save(RES / f"strip_{mood}_sweep.png")

        if not args.no_video:
            body = BodyLayer(**V9)
            poses = head_pose_frames(rig, 400, 0.6)
            n = int(4.0 * FPS)
            frames, ms = [], []
            for i in range(n):
                t = i / FPS
                a = args.ramp * min(1.0, max(0.0, (t - 0.5) / 0.3)) * min(1.0, max(0.0, (3.2 - t) / 0.3))
                blink = 0.0 if (t % 3.7) < 0.12 else 1.0
                tf = time.perf_counter()
                f = frame(rig, trt_ws, paste, y0, d_exp, a, False, poses[i], blink)
                f = body(f, t).cpu().numpy()
                ms.append((time.perf_counter() - tf) * 1000)
                frames.append(f)
            imageio.mimwrite(RES / f"ramp_{mood}.mp4", frames, fps=FPS, quality=8, macro_block_size=8)
            info["moods"][mood]["frame_ms_median"] = float(np.median(ms))

    np.savez(RES / "deltas.npz", **deltas)
    (RES / "expr.json").write_text(json.dumps(info, indent=1))
    print("done", flush=True)


if __name__ == "__main__":
    main()
