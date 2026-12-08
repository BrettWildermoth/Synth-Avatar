"""Hair-crown stretch fixes + procedural body layer, rendered as comparison clips.

Variants (all TensorRT fp16 warp+SPADE, GPU paste-back, driven by the `talking` template):
  V0 base       framing B as before (no headroom), crop scale 2.3, full head pose
  V1 pad        + background extended above the head (PAD px), so the crop sees real image there
  V2 pad+wide   + wider face crop (scale 2.7) so the crown sits further from the crop edge
  V3 +pose0.4   + head pose scaled to 40 % (expression, lips, eyes untouched)
  V4 +body      + procedural body layer: breathing, slow sway, occasional shoulder lift
  V5 V2+body+   V2 (full head pose) + stronger body layer (Brett, 2026-12-08)

Outputs: clips/var_*.mp4, clips/variants_grid.mp4 (side by side), results/variants.json
(crown-band change vs source, per-stage ms), results/variants_worst_crown.png.

  .venv/Scripts/python variants.py [--frames 250] [--only V2_pad_wide V5_V2_bodyplus] [--grid-name NAME]
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "01_liveportrait"))

import bench_lp as B  # noqa: E402
import imageio  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from bench import now, save_results, stats  # noqa: E402
from bench_trt import CK, GpuPaste, TrtWarpSpade  # noqa: E402

BASE = HERE.parents[1] / "assets" / "source" / "gemini" / "base.jpg"
X0, X1, Y0 = 184, 664, 10          # framing B in base.jpg
FW, FH = 480, 800
PAD = 160                          # extra rows of background above the original image top
FPS = 25


# ---------------------------------------------------------------------------- sources
def make_sources(out_dir: Path) -> dict:
    base = np.asarray(Image.open(BASE).convert("RGB"))
    plain = base[Y0:Y0 + FH, X0:X1]
    p0 = out_dir / "src_framingB.png"; Image.fromarray(plain).save(p0)
    # Rows 0..15 of base.jpg are clean background (hair starts at row 20). Extend them upward:
    # per-column mean of that band, heavily blurred, with a gentle darkening toward the top and
    # a little noise so it doesn't look flat next to the JPEG-grained original.
    band = base[0:16, X0:X1].astype(np.float32).mean(0)                       # W x 3
    k = np.ones(41) / 41
    band = np.stack([np.convolve(np.pad(band[:, c], 20, mode="edge"), k, "valid") for c in range(3)], 1)
    ramp = np.linspace(0.92, 1.0, PAD)[:, None, None]
    rng = np.random.default_rng(0)
    pad = np.clip(band[None] * ramp + rng.normal(0, 1.2, (PAD, FW, 3)), 0, 255)
    # feather the seam into the original 10 rows above framing B
    top = base[0:Y0 + FH, X0:X1].astype(np.float32)
    padded = np.concatenate([pad, top], 0)
    for i in range(12):                                   # blend 12 rows across the join
        a = (i + 1) / 13
        padded[PAD + i] = a * padded[PAD + i] + (1 - a) * padded[PAD - 1]
    p1 = out_dir / "src_framingB_pad.png"; Image.fromarray(padded.astype(np.uint8)).save(p1)
    return {"plain": (p0, 0), "pad": (p1, PAD + Y0)}      # path, row where the 480x800 frame starts


# ---------------------------------------------------------------------------- head pose scaling
def template_scaled(rig: B.Rig, name: str, n: int, pose: float):
    import pickle
    d = pickle.load(open(B.DRIVERS / f"{name}.pkl", "rb"))
    motion = [B.dct2device(m, rig.dev) for m in d["motion"]]
    seq = motion + motion[-2:0:-1]
    m0 = motion[0]
    R0 = m0["R"][0].cpu().numpy()
    xs = rig.x_s_info
    for i in range(n):
        m = seq[i % len(seq)]
        rel = m["R"][0].cpu().numpy() @ R0.T
        rel = Rotation.from_matrix(rel).as_rotvec() * pose
        R_rel = torch.from_numpy(Rotation.from_rotvec(rel).as_matrix()).float().to(rig.dev)[None]

        def kp(m=m, R_rel=R_rel):
            R_new = R_rel @ rig.R_s
            delta = xs["exp"] + (m["exp"] - m0["exp"])
            scale = xs["scale"] * (m["scale"] / m0["scale"]) ** pose
            t_new = xs["t"] + (m["t"] - m0["t"]) * pose
            t_new[..., 2].fill_(0)
            x_d = scale * (xs["kp"] @ R_new + delta) + t_new
            return rig.w.stitching(rig.x_s, x_d)
        yield kp


# ---------------------------------------------------------------------------- body layer
class BodyLayer:
    """Smooth whole-frame displacement on the GPU: breathing, sway, shoulder lifts.

    Output pixel p samples the composited frame at p - d(p, t). Amplitudes in pixels / degrees.
    """

    def __init__(self, breath_px=2.0, breath_period=4.6, sway_deg=0.6, shrug_px=5.0,
                 shrug_times=(1.4, 4.9, 8.1), shoulders=((70, 455), (415, 445)),
                 calm=False, head_frac=0.25, expand=0.004,
                 chest=None, chest_sigma=(110, 90), chest_expand=0.0, chest_box=None, bust=None):
        """calm: chest/shoulder-weighted breath (head moves head_frac of it), quicker inhale than
        exhale (40/60) and a slowly wandering period, instead of a symmetric whole-upper-body sine."""
        ys, xs = torch.meshgrid(torch.arange(FH, device="cuda", dtype=torch.float32),
                                torch.arange(FW, device="cuda", dtype=torch.float32), indexing="ij")
        self.x, self.y = xs, ys
        # upper-body weight: 0 at the bottom of the frame, 1 from the shoulders up
        t = ((FH - ys) / (FH - 420)).clamp(0, 1)
        self.upper = t * t * (3 - 2 * t)
        self.shoulder = sum(torch.exp(-(((xs - sx) / 115) ** 2 + ((ys - sy) / 95) ** 2)) for sx, sy in shoulders)
        self.shoulder = self.shoulder.clamp(max=1)
        self.chest_w = None
        self.bust_w = None
        if chest_box:  # breath on a full-width chest band (Brett's red box), 40 px soft edges
            if len(chest_box) == 2:   # (y0, y1): full-width band, 40 px soft edges
                (y0, y1), (x0, x1), e = chest_box, (-1e4, 1e4), 40.0
            else:                     # (x0, y0, x1, y1): rectangle, 30 px soft edges
                (x0, y0, x1, y1), e = chest_box, 30.0
            ss = lambda v: (lambda c: c * c * (3 - 2 * c))(v.clamp(0, 1))
            self.chest_w = ss((ys - y0) / e) * ss((y1 - ys) / e) * ss((xs - x0) / e) * ss((x1 - xs) / e)
            self.cx, self.cy = (FW / 2, (y0 + y1) / 2) if len(chest_box) == 2 else ((x0 + x1) / 2, (y0 + y1) / 2)
            self.breath_w = self.chest_w
            self.bust_w, self.bust_px = None, 0.0
            if bust:   # extra lift on the bust (cx, cy, sx, sy, px), kept inside the band
                bx, by, bsx, bsy, self.bust_px = bust
                self.bust_w = torch.exp(-(((xs - bx) / bsx) ** 2 + ((ys - by) / bsy) ** 2)) * self.chest_w
        elif chest:  # breath on the chest only: Gaussian on the sternum, shoulders and head held still
            cx, cy = chest
            g = torch.exp(-(((xs - cx) / chest_sigma[0]) ** 2 + ((ys - cy) / chest_sigma[1]) ** 2))
            self.chest_w = g * (1 - self.shoulder)
            self.cx, self.cy = cx, cy
            self.breath_w = self.chest_w
        elif calm:   # full breath below the neck (y > 400), head_frac of it above y = 320
            n = ((ys - 320) / 80).clamp(0, 1)
            n = n * n * (3 - 2 * n)
            self.breath_w = self.upper * (head_frac + (1 - head_frac) * n)
        else:
            self.breath_w = self.upper
        self.p = dict(breath_px=breath_px, breath_period=breath_period, sway_deg=sway_deg,
                      shrug_px=shrug_px, shrug_times=shrug_times, calm=calm, expand=expand,
                      chest_expand=chest_expand)

    def breath(self, t: float) -> float:
        p = self.p
        if not p["calm"]:
            return 0.5 - 0.5 * math.cos(2 * math.pi * t / p["breath_period"])
        ph = t / p["breath_period"] + 0.12 * math.sin(2 * math.pi * t / 17.0) + 0.06 * math.sin(2 * math.pi * t / 6.1)
        f = ph % 1.0
        if f < 0.4:                                           # inhale
            return 0.5 - 0.5 * math.cos(math.pi * f / 0.4)
        return 0.5 + 0.5 * math.cos(math.pi * (f - 0.4) / 0.6)  # slower exhale

    def envelope(self, t: float) -> float:
        s = 0.0
        for t0 in self.p["shrug_times"]:        # raised-cosine lift: 0.35 s up, 0.25 s hold, 0.5 s down
            u = t - t0
            if 0 <= u < 0.35:
                s = max(s, 0.5 - 0.5 * math.cos(math.pi * u / 0.35))
            elif 0.35 <= u < 0.6:
                s = max(s, 1.0)
            elif 0.6 <= u < 1.1:
                s = max(s, 0.5 + 0.5 * math.cos(math.pi * (u - 0.6) / 0.5))
        return s

    def grid(self, t: float):
        p = self.p
        b = self.breath(t)
        dy = -p["breath_px"] * b * self.breath_w - p["shrug_px"] * self.envelope(t) * self.shoulder
        dx = p["expand"] * b * (self.x - FW / 2) * self.upper * (1 - self.upper)   # slight chest expansion
        if getattr(self, "bust_w", None) is not None:
            dy = dy - self.bust_px * b * self.bust_w
        if self.chest_w is not None and p["chest_expand"]:                        # chest swells about its centre
            e = p["chest_expand"] * b * self.chest_w
            dx = dx + e * (self.x - self.cx)
            dy = dy + e * (self.y - self.cy)
        th = math.radians(p["sway_deg"]) * (0.6 * math.sin(2 * math.pi * t / 7.3) + 0.4 * math.sin(2 * math.pi * t / 3.1 + 1))
        px, py = FW / 2, FH + 250                                            # pivot below the frame (hips)
        c, s = math.cos(th), math.sin(th)
        rx = c * (self.x - px) - s * (self.y - py) + px - self.x
        ry = s * (self.x - px) + c * (self.y - py) + py - self.y
        sx, sy = self.x - (dx + rx), self.y - (dy + ry)
        g = torch.stack([(sx + 0.5) / FW * 2 - 1, (sy + 0.5) / FH * 2 - 1], -1)[None]
        return g

    def __call__(self, frame_u8: torch.Tensor, t: float) -> torch.Tensor:
        img = frame_u8.permute(2, 0, 1)[None].float()
        out = F.grid_sample(img, self.grid(t), mode="bilinear", padding_mode="border", align_corners=False)
        return out[0].permute(1, 2, 0).round().clamp(0, 255).to(torch.uint8)


# ---------------------------------------------------------------------------- run
def render(name, src_path, frame_y0, scale, pose, body, n, trt_ws):
    """body: None/False for no layer, True for defaults, or a dict of BodyLayer kwargs."""
    rig = B.Rig(src_path, fp16=True, crop_scale=scale)
    paste = GpuPaste(rig)
    layer = (BodyLayer(**body) if isinstance(body, dict) else BodyLayer()) if body else None
    ref = torch.from_numpy(rig.src_rgb[frame_y0:frame_y0 + FH]).cuda().float()
    frames, crown, T = [], [], {"motion": [], "trt": [], "paste": [], "body": [], "total": []}
    gen = list(template_scaled(rig, "talking", n + 25, pose))
    for i, kp in enumerate(gen):
        t0 = now()
        with torch.no_grad():
            x_d = kp(); B.sync(); t1 = now()
            crop = trt_ws(rig.f_s, rig.x_s, x_d); B.sync(); t2 = now()
            full = paste(crop)[frame_y0:frame_y0 + FH]; B.sync(); t3 = now()
            if layer is not None:
                full = layer(full, (i - 25) / FPS); B.sync()
            t4 = now()
        if i < 25:
            continue                                         # warm-up
        for k, v in zip(T, [t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4 - t0]):
            T[k].append(v * 1000)
        crown.append(float((full[0:140, 110:370].float() - ref[0:140, 110:370]).abs().mean()))
        frames.append(full.cpu().numpy())
    M = np.vstack([np.asarray(rig.crop_info["M_c2o"])[:2], [0, 0, 1]])
    corners = (np.array([[0, 0, 1], [512, 0, 1]]) @ M.T)[:, 1] - frame_y0
    del rig
    torch.cuda.empty_cache()
    return frames, dict(crop_scale=scale, pose=pose, body=body, headroom_rows=frame_y0,
                        crop_top_y_in_frame=[round(float(v)) for v in corners],
                        crown=stats(crown), worst_frame=int(np.argmax(crown)),
                        ms={k: stats(v) for k, v in T.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=250)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--grid-name", default="variants_grid")
    a = ap.parse_args()
    src = make_sources(HERE / "clips")
    trt_ws = TrtWarpSpade(CK / "warping_spade_fp16.trt")
    V = [("V0_base", "plain", 2.3, 1.0, False), ("V1_pad", "pad", 2.3, 1.0, False),
         ("V2_pad_wide", "pad", 2.7, 1.0, False), ("V3_pose0.4", "pad", 2.7, 0.4, False),
         ("V4_body", "pad", 2.7, 0.4, True),
         ("V5_V2_bodyplus", "pad", 2.7, 1.0, dict(breath_px=3.0, sway_deg=1.0, shrug_px=8.0,
                                                   shrug_times=(0.8, 2.9, 4.9, 7.0, 8.9))),
         # V6: V5 with calm breathing (Brett: V5 breathing looks like huffing)
         ("V6a_calm", "pad", 2.7, 1.0, dict(breath_px=1.5, breath_period=5.2, sway_deg=1.0, shrug_px=8.0,
                                             shrug_times=(0.8, 2.9, 4.9, 7.0, 8.9), calm=True,
                                             head_frac=0.25, expand=0.002)),
         ("V6b_calmer", "pad", 2.7, 1.0, dict(breath_px=1.0, breath_period=5.8, sway_deg=1.0, shrug_px=8.0,
                                               shrug_times=(0.8, 2.9, 4.9, 7.0, 8.9), calm=True,
                                               head_frac=0.1, expand=0.0)),
         # Brett: "a little bit calmer" -> smaller, slower breath, head almost still, gentler sway
         ("V6c_calmest", "pad", 2.7, 1.0, dict(breath_px=0.7, breath_period=6.3, sway_deg=0.8, shrug_px=8.0,
                                                shrug_times=(0.8, 2.9, 4.9, 7.0, 8.9), calm=True,
                                                head_frac=0.05, expand=0.0)),
         # Brett: "slower sine wave" -> V6c with an 8 s breath (7.5 breaths/min)
         ("V6d_slow", "pad", 2.7, 1.0, dict(breath_px=0.7, breath_period=8.0, sway_deg=0.8, shrug_px=8.0,
                                             shrug_times=(0.8, 2.9, 4.9, 7.0, 8.9), calm=True,
                                             head_frac=0.05, expand=0.0)),
         # Brett: "should be the chest moving for breathing, not the shoulders" -> V7: chest-only
         # breath (rise + slight swell), 8 s, shoulders and head still apart from lifts and sway
         ("V7a_chest", "pad", 2.7, 1.0, dict(breath_px=1.5, breath_period=8.0, sway_deg=0.8, shrug_px=8.0,
                                              shrug_times=(0.8, 2.9, 4.9, 7.0, 8.9), calm=True, expand=0.0,
                                              chest=(250, 590), chest_expand=0.012)),
         ("V7b_chest_sine", "pad", 2.7, 1.0, dict(breath_px=1.5, breath_period=8.0, sway_deg=0.8, shrug_px=8.0,
                                                   shrug_times=(0.8, 2.9, 4.9, 7.0, 8.9), calm=False, expand=0.0,
                                                   chest=(250, 590), chest_expand=0.012)),
         # Brett: "V6d but on the chest" -> V6d timing/shape/amplitude, chest region
         ("V7c_V6d_chest", "pad", 2.7, 1.0, dict(breath_px=0.7, breath_period=8.0, sway_deg=0.8, shrug_px=8.0,
                                                  shrug_times=(0.8, 2.9, 4.9, 7.0, 8.9), calm=True, expand=0.0,
                                                  chest=(250, 590), chest_expand=0.006)),
         # Brett: chest = red box (frame y ~490-680, full width) -> V6d breath applied to that band
         ("V7d_box", "pad", 2.7, 1.0, dict(breath_px=0.7, breath_period=8.0, sway_deg=0.8, shrug_px=8.0,
                                            shrug_times=(0.8, 2.9, 4.9, 7.0, 8.9), calm=True, expand=0.0,
                                            chest_box=(490, 680))),
         # Brett: "the region in the box needs to rise and fall, the breasts move up and down slightly"
         # Brett: bust box (screen 98-417 x 544-682 -> frame x 97-411, y 536-672) rises and falls
         ("V8a_bust", "pad", 2.7, 1.0, dict(breath_px=1.5, breath_period=8.0, sway_deg=0.8, shrug_px=8.0,
                                             shrug_times=(0.8, 2.9, 4.9, 7.0, 8.9), calm=True, expand=0.0,
                                             chest_box=(97, 536, 411, 672), bust=(254, 604, 90, 45, 0.8))),
         ("V8b_bust_more", "pad", 2.7, 1.0, dict(breath_px=2.2, breath_period=8.0, sway_deg=0.8, shrug_px=8.0,
                                                  shrug_times=(0.8, 2.9, 4.9, 7.0, 8.9), calm=True, expand=0.0,
                                                  chest_box=(97, 536, 411, 672), bust=(254, 604, 90, 45, 1.2))),
         # Brett: "V8b from 0:11 on" -> the only change at ~10 s is the last shoulder lift ending, so
         # V9 = V8b breathing + sway, no shoulder lifts in the idle loop (lifts to be driven by speech later)
         ("V9_adopted", "pad", 2.7, 1.0, dict(breath_px=2.2, breath_period=8.0, sway_deg=0.8, shrug_px=8.0,
                                               shrug_times=(), calm=True, expand=0.0,
                                               chest_box=(97, 536, 411, 672), bust=(254, 604, 90, 45, 1.2)))]
    if a.only:
        V = [v for v in V if v[0] in a.only]
    out, clips = {}, {}
    for name, s, scale, pose, body in V:
        path, y0 = src[s]
        frames, r = render(name, path, y0, scale, pose, body, a.frames, trt_ws)
        imageio.mimwrite(HERE / "clips" / f"var_{name}.mp4", frames, fps=FPS, quality=8, macro_block_size=8)
        clips[name], out[name] = frames, r
        print(f"{name:12s} crop top y {r['crop_top_y_in_frame']} | crown |d| mean {r['crown']['median']:5.2f} "
              f"max {r['crown']['max']:5.2f} @f{r['worst_frame']} | total {r['ms']['total']['median']:.1f} ms "
              f"(body {r['ms']['body']['median']:.2f} ms)", flush=True)

    # side-by-side grid with labels
    import cv2
    names = list(clips)
    grid = []
    for i in range(len(clips[names[0]])):
        tiles = []
        for nme in names:
            f = np.ascontiguousarray(clips[nme][i])
            cv2.putText(f, nme, (10, FH - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(f, nme, (10, FH - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            tiles.append(f)
        grid.append(np.concatenate(tiles, 1))
    imageio.mimwrite(HERE / "clips" / f"{a.grid_name}.mp4", grid, fps=FPS, quality=8, macro_block_size=8)
    if "V0_base" in out:
        wf = out["V0_base"]["worst_frame"]
        strip = np.concatenate([clips[nme][wf][0:220] for nme in names], 1)
        Image.fromarray(strip).save(HERE / "results" / "variants_worst_crown.png")
    save_results(HERE / "results" / f"{a.grid_name}.json", out)


if __name__ == "__main__":
    main()
