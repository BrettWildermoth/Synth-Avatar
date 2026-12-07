"""LivePortrait with warp+decode on TensorRT 11 and paste-back on the GPU.

Reuses the PyTorch rig from ../01_liveportrait/bench_lp.py (source prep, motion maths,
stitching MLPs) so only the swapped stages differ.

Per frame:  motion (torch) -> trt (warping+SPADE engine) -> paste (torch grid_sample + blend)
            -> d2h (480x800 uint8 to CPU)

  python bench_trt.py --engine fp16 [--frames 250] [--modes ...] [--no-clips]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "01_liveportrait"))

import bench_lp as B  # noqa: E402  (also puts LivePortrait + common on sys.path)
import imageio  # noqa: E402
import numpy as np  # noqa: E402
import tensorrt as trt  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from bench import GpuLogger, now, save_results, stats  # noqa: E402

CK = HERE / "checkpoints" / "liveportrait_onnx"


class TrtWarpSpade:
    def __init__(self, path: Path):
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.engine = trt.Runtime(self.logger).deserialize_cuda_engine(path.read_bytes())
        self.ctx = self.engine.create_execution_context()
        self.out = torch.empty((1, 3, 512, 512), device="cuda", dtype=torch.float32)
        self.ctx.set_tensor_address("out", self.out.data_ptr())

    def __call__(self, f_s, x_s, x_d):
        ins = {"feature_3d": f_s.float().contiguous(), "kp_source": x_s.float().contiguous(),
               "kp_driving": x_d.float().contiguous()}
        for k, v in ins.items():
            self.ctx.set_tensor_address(k, v.data_ptr())
        self.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        return self.out


class GpuPaste:
    """Static paste-back: crop->frame sampling grid and mask computed once for the fixed source."""

    def __init__(self, rig: B.Rig):
        H, W = rig.src_rgb.shape[:2]
        M = np.asarray(rig.crop_info["M_c2o"], dtype=np.float64)
        M = np.vstack([M[:2], [0, 0, 1]])
        Minv = np.linalg.inv(M)  # frame -> crop
        ys, xs = np.mgrid[0:H, 0:W].astype(np.float64)
        pts = np.stack([xs, ys, np.ones_like(xs)], -1) @ Minv.T
        g = np.stack([(pts[..., 0] + 0.5) / 512 * 2 - 1, (pts[..., 1] + 0.5) / 512 * 2 - 1], -1)
        self.grid = torch.from_numpy(g).float().cuda()[None]  # 1xHxWx2
        self.mask = torch.from_numpy(rig.mask).float().cuda().permute(2, 0, 1)[None]  # 1x3xHxW
        self.src = torch.from_numpy(rig.src_rgb).float().cuda().permute(2, 0, 1)[None] / 255.0

    def __call__(self, crop01):
        back = F.grid_sample(crop01.clamp(0, 1), self.grid, mode="bilinear", align_corners=False)
        out = self.mask * back + (1 - self.mask) * self.src
        return (out[0].permute(1, 2, 0) * 255).round().clamp(0, 255).to(torch.uint8)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def run_mode(rig, trt_ws, paste, mode, n, warmup, clip_dir):
    gen = (lambda k: B.template_frames(mode.split(":", 1)[1], rig, k)) if mode.startswith("template:") \
        else (lambda k: B.retarget_frames(rig, k))

    def frame(kp_fn):
        t0 = now()
        with torch.no_grad():
            x_d = kp_fn(); B.sync(); t1 = now()
            crop = trt_ws(rig.f_s, rig.x_s, x_d); B.sync(); t2 = now()
            full = paste(crop); B.sync(); t3 = now()
            img = full.cpu().numpy(); t4 = now()
        return img, crop, x_d, dict(motion=(t1 - t0) * 1e3, trt=(t2 - t1) * 1e3, paste=(t3 - t2) * 1e3,
                                    d2h=(t4 - t3) * 1e3, total=(t4 - t0) * 1e3)

    for f in gen(warmup):
        frame(f)
    rows, frames, fid = [], [], []
    for i, f in enumerate(gen(n)):
        img, crop, x_d, T = frame(f)
        rows.append(T); frames.append(img)
        if i % 25 == 0:  # fidelity vs the PyTorch reference on the same keypoints (crop space)
            with torch.no_grad(), rig.w.inference_ctx():
                ref = rig.w.spade_generator(feature=rig.w.warping_module(rig.f_s, kp_source=rig.x_s, kp_driving=x_d)["out"])
            a = (crop.clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            b = (ref.float().clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            fid.append(psnr(a, b))
    res = {k: stats([r[k] for r in rows]) for k in rows[0]}
    res["fps_sequential"] = 1000.0 / res["total"]["median"]
    res["psnr_vs_pytorch_fp16_db"] = stats(fid)
    if clip_dir:
        clip_dir.mkdir(parents=True, exist_ok=True)
        p = clip_dir / f"trt_{mode.replace(':', '_')}.mp4"
        imageio.mimwrite(p, frames, fps=25, quality=8, macro_block_size=8)
        res["clip"] = str(p.relative_to(HERE))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="fp16")
    ap.add_argument("--source", default=str(HERE.parent / "01_liveportrait" / "source_b_480x800.png"))
    ap.add_argument("--frames", type=int, default=250)
    ap.add_argument("--warmup", type=int, default=25)
    ap.add_argument("--modes", nargs="+", default=["template:d0", "template:talking", "template:shake_face", "retarget"])
    ap.add_argument("--no-clips", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    tag = f"trt_{a.engine}{('_' + a.tag) if a.tag else ''}"

    with GpuLogger(HERE / "results" / f"gpu_{tag}.csv") as g:
        t = now()
        rig = B.Rig(Path(a.source), fp16=True)
        trt_ws = TrtWarpSpade(CK / f"warping_spade_{a.engine}.trt")
        paste = GpuPaste(rig)
        load_ms = (now() - t) * 1000
        out = {"engine": a.engine, "trt": trt.__version__, "load_ms": load_ms, "modes": {}}
        for m in a.modes:
            torch.cuda.reset_peak_memory_stats()
            r = run_mode(rig, trt_ws, paste, m, a.frames, a.warmup, None if a.no_clips else HERE / "clips")
            r["torch_peak_alloc_mib"] = torch.cuda.max_memory_allocated() / 2**20
            out["modes"][m] = r
            print(f"{m:22s} total {r['total']['median']:6.1f} ms ({r['fps_sequential']:5.1f} fps) | motion "
                  f"{r['motion']['median']:.1f} trt {r['trt']['median']:.1f} paste {r['paste']['median']:.1f} "
                  f"d2h {r['d2h']['median']:.1f} | p90 {r['total']['p90']:.1f} | PSNR vs torch "
                  f"{r['psnr_vs_pytorch_fp16_db']['median']:.1f} dB", flush=True)
    out["nvidia_smi_peak_used_mib"] = g.peak_mib
    p = save_results(HERE / "results" / f"bench_{tag}.json", out)
    print(f"load {load_ms:.0f} ms, nvidia-smi peak {g.peak_mib:.0f} MiB -> {p.name}")


if __name__ == "__main__":
    main()
