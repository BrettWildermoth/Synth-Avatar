"""LivePortrait per-frame benchmark on framing B (480x800), paste-back on.

Modes
  template:<name>  relative motion from a motion template (.pkl) — 'all' region, stitching on
  retarget         no driver: eye-open + lip-open scalars only (the audio-driven mouth path)

Per frame, timed with cuda.synchronize() between stages:
  motion   keypoint maths + retargeting/stitching MLPs (GPU, tiny)
  warp     warping module (GPU)
  decode   SPADE generator (GPU)
  d2h      output to CPU + uint8 (parse_output)
  paste    paste-back of the 512 crop into the 480x800 frame (CPU, cv2)

Run from this folder:  .venv/Scripts/python bench_lp.py [--fp32] [--frames 250] [--modes ...]
"""
from __future__ import annotations

import argparse
import math
import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LP = HERE / "LivePortrait"
sys.path.insert(0, str(LP))
sys.path.insert(0, str(HERE.parent / "common"))

import cv2  # noqa: E402
import imageio  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from bench import GpuLogger, now, save_results, stats  # noqa: E402
from src.config.crop_config import CropConfig  # noqa: E402
from src.config.inference_config import InferenceConfig  # noqa: E402
from src.live_portrait_pipeline import LivePortraitPipeline  # noqa: E402
from src.utils.camera import get_rotation_matrix  # noqa: E402
from src.utils.crop import paste_back, prepare_paste_back  # noqa: E402
from src.utils.helper import dct2device  # noqa: E402

DRIVERS = LP / "assets" / "examples" / "driving"


def sync():
    torch.cuda.synchronize()


class Rig:
    def __init__(self, source: Path, fp16: bool, crop_scale: float = 2.3):
        import os
        os.chdir(LP)  # configs resolve weights relative to the repo
        self.inf = InferenceConfig(flag_use_half_precision=fp16)
        self.pipe = LivePortraitPipeline(self.inf, CropConfig(scale=crop_scale))
        self.w = self.pipe.live_portrait_wrapper
        self.dev = self.w.device

        t = now()
        rgb = cv2.cvtColor(cv2.imread(str(source)), cv2.COLOR_BGR2RGB)
        self.src_rgb = rgb
        ci = self.pipe.cropper.crop_source_image(rgb, self.pipe.cropper.crop_cfg)
        assert ci is not None, "no face found in source"
        self.crop_info, self.src_lmk = ci, ci["lmk_crop"]
        I_s = self.w.prepare_source(ci["img_crop_256x256"])
        self.x_s_info = self.w.get_kp_info(I_s)
        self.R_s = get_rotation_matrix(self.x_s_info["pitch"], self.x_s_info["yaw"], self.x_s_info["roll"])
        self.f_s = self.w.extract_feature_3d(I_s)
        self.x_s = self.w.transform_keypoint(self.x_s_info)
        self.mask = prepare_paste_back(self.inf.mask_crop, ci["M_c2o"], dsize=(rgb.shape[1], rgb.shape[0]))
        sync()
        self.source_prep_ms = (now() - t) * 1000

    # ---- per-frame keypoint targets -------------------------------------------------
    def kp_template(self, m, m0):
        xs = self.x_s_info
        R_new = (m["R"] @ m0["R"].permute(0, 2, 1)) @ self.R_s
        delta = xs["exp"] + (m["exp"] - m0["exp"])
        scale = xs["scale"] * (m["scale"] / m0["scale"])
        t_new = xs["t"] + (m["t"] - m0["t"])
        t_new[..., 2].fill_(0)
        x_d = scale * (xs["kp"] @ R_new + delta) + t_new
        return self.w.stitching(self.x_s, x_d)

    def kp_retarget(self, eye_open: float, lip_open: float):
        eye = self.w.retarget_eye(self.x_s, self.w.calc_combined_eye_ratio([[eye_open]], self.src_lmk))
        lip = self.w.retarget_lip(self.x_s, self.w.calc_combined_lip_ratio([lip_open], self.src_lmk))
        return self.w.stitching(self.x_s, self.x_s + eye + lip)

    # ---- one frame, staged ----------------------------------------------------------
    def frame(self, kp_fn):
        T = {}
        t0 = now()
        with torch.no_grad():
            x_d = kp_fn(); sync(); t1 = now()
            with self.w.inference_ctx():
                d = self.w.warping_module(self.f_s, kp_source=self.x_s, kp_driving=x_d); sync(); t2 = now()
                out = self.w.spade_generator(feature=d["out"]); sync(); t3 = now()
            img = self.w.parse_output(out.float())[0]; t4 = now()
        full = paste_back(img, self.crop_info["M_c2o"], self.src_rgb, self.mask); t5 = now()
        T.update(motion=(t1 - t0) * 1e3, warp=(t2 - t1) * 1e3, decode=(t3 - t2) * 1e3,
                 d2h=(t4 - t3) * 1e3, paste=(t5 - t4) * 1e3, total=(t5 - t0) * 1e3)
        return full, T


def template_frames(name: str, rig: Rig, n: int):
    d = pickle.load(open(DRIVERS / f"{name}.pkl", "rb"))
    motion = [dct2device(m, rig.dev) for m in d["motion"]]
    for m in motion:
        m["R"] = m.get("R", m.get("R_d"))
    seq = motion + motion[-2:0:-1]  # ping-pong so long clips loop smoothly
    m0 = motion[0]
    for i in range(n):
        m = seq[i % len(seq)]
        yield lambda m=m: rig.kp_template({k: v.clone() for k, v in m.items()}, m0)


def retarget_frames(rig: Rig, n: int, fps: int = 25):
    for i in range(n):
        t = i / fps
        lip = 0.5 * max(0.0, math.sin(2 * math.pi * 3.0 * t)) * (0.6 + 0.4 * math.sin(2 * math.pi * 0.4 * t))
        blink = 1.0 if (t % 3.2) > 0.15 else 0.0
        yield lambda lip=lip, blink=blink: rig.kp_retarget(0.35 * blink, lip)


def run_mode(rig: Rig, mode: str, n: int, warmup: int, clip_dir: Path | None):
    gen = (lambda k: template_frames(mode.split(":", 1)[1], rig, k)) if mode.startswith("template:") \
        else (lambda k: retarget_frames(rig, k))
    for f in gen(warmup):
        rig.frame(f)
    rows, frames = [], []
    for f in gen(n):
        img, T = rig.frame(f)
        rows.append(T)
        frames.append(img)
    res = {k: stats([r[k] for r in rows]) for k in rows[0]}
    gpu_ms = [r["motion"] + r["warp"] + r["decode"] for r in rows]
    res["gpu_only"] = stats(gpu_ms)
    res["fps_sequential"] = 1000.0 / res["total"]["median"]
    res["fps_gpu_bound"] = 1000.0 / res["gpu_only"]["median"]  # if d2h+paste overlap the next frame
    if clip_dir:
        clip_dir.mkdir(parents=True, exist_ok=True)
        p = clip_dir / f"{mode.replace(':', '_')}.mp4"
        imageio.mimwrite(p, frames, fps=25, quality=8, macro_block_size=8)
        res["clip"] = str(p.relative_to(HERE))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=str(HERE / "source_b_480x800.png"))
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--frames", type=int, default=250)
    ap.add_argument("--warmup", type=int, default=25)
    ap.add_argument("--modes", nargs="+", default=["template:d0", "template:talking", "template:shake_face", "retarget"])
    ap.add_argument("--no-clips", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    prec = "fp32" if a.fp32 else "fp16"
    tag = f"{prec}{('_' + a.tag) if a.tag else ''}"
    torch.backends.cudnn.benchmark = True
    with GpuLogger(HERE / "results" / f"gpu_{tag}.csv") as g:
        t = now()
        rig = Rig(Path(a.source), fp16=not a.fp32)
        load_ms = (now() - t) * 1000
        vram_after_load = torch.cuda.memory_allocated() / 2**20
        out = {"precision": prec, "load_ms": load_ms, "source_prep_ms": rig.source_prep_ms,
               "torch_alloc_mib_after_load": vram_after_load, "modes": {}}
        for m in a.modes:
            torch.cuda.reset_peak_memory_stats()
            r = run_mode(rig, m, a.frames, a.warmup, None if a.no_clips else HERE / "clips")
            r["torch_peak_alloc_mib"] = torch.cuda.max_memory_allocated() / 2**20
            r["torch_reserved_mib"] = torch.cuda.memory_reserved() / 2**20
            out["modes"][m] = r
            print(f"{m:22s} total {r['total']['median']:6.1f} ms  ({r['fps_sequential']:5.1f} fps seq, "
                  f"{r['fps_gpu_bound']:5.1f} fps gpu-bound) | motion {r['motion']['median']:.1f} "
                  f"warp {r['warp']['median']:.1f} decode {r['decode']['median']:.1f} "
                  f"d2h {r['d2h']['median']:.1f} paste {r['paste']['median']:.1f} | p90 {r['total']['p90']:.1f}",
                  flush=True)
    out["nvidia_smi_peak_used_mib"] = g.peak_mib
    p = save_results(HERE / "results" / f"bench_{tag}.json", out)
    print(f"load {load_ms:.0f} ms, source prep {rig.source_prep_ms:.0f} ms, "
          f"nvidia-smi peak {g.peak_mib:.0f} MiB (incl. ~1.5 GB desktop) -> {p.name}")


if __name__ == "__main__":
    main()
