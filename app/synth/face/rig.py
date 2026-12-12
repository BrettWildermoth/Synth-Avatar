"""LivePortrait + TensorRT rig for the face (phase 5): the spike's render loop (06_together/worker_avatar.py) as a
library. Runs only in the face venv (app/face/, torch 2.3 cu121 + TensorRT 11.5); nothing here is imported by tests.

Start-up (about 5 s): LivePortrait modules from the repo checkout, one face crop of the padded framing-B source
(piping_off: the neon is added per state), every mood source under the *same* crop (the Gemini variants are
pixel-aligned), the mood exp deltas (D27), the D2 template mouth shapes and the 'talking' head-pose loop from the
driving template, the TRT warp+SPADE engine, GPU paste-back grids, the V9 body layer and the piping glow.

Per frame (`Rig.frame(params)`): driving keypoints from the pose loop + mood deltas + mouth + nod, stitching, eye
retarget (blinks) -> TRT -> paste into the 480x800 frame -> optional cross-fade with the previous source. Then
`Rig.composite(face, params)`: tinted glow added, body layer (breath + sway), uint8 numpy for the window.
Neutral idle frames are cached per loop index in CPU RAM (the loop is ~16 s, ~460 MB) and replayed, so the GPU is
mostly free while listening and thinking (spike test 6: STT/TTS ran 2-3x slower beside the live loop).
"""
from __future__ import annotations

import logging
import math
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

from ..assets import CROP, SRC
from .driver import EYE_OPEN, FPS, LOOP_HALF, NOD_DEG, Params, ping_pong

log = logging.getLogger("synth.face")
REPO = Path(__file__).resolve().parents[3]
DEFAULT_PATHS = {
    "lp_repo": str(REPO / "spike" / "01_liveportrait" / "LivePortrait"),
    "engine": str(REPO / "spike" / "01b_fasterlp" / "checkpoints" / "liveportrait_onnx" / "warping_spade_fp16.trt"),
    "template": "talking",                      # driving template name under <lp_repo>/assets/examples/driving
}
FW, FH = 480, 800
PAD = 160                                       # background rows added above the source (crown headroom, spike V5)
CROP_SCALE = 2.7
POSE = 0.6                                      # template pose scale
LOWER = (3, 5, 7, 17, 18, 19, 20)               # canonical keypoints of the lower face (jaw, chin, lips)
D2 = dict(open_gain=1.0, width_gain=0.6, lip_cover=0.02)
V9 = dict(breath_px=2.2, breath_period=8.0, sway_deg=0.8, chest_box=(97, 536, 411, 672), bust=(254, 604, 90, 45, 1.2))


# ---------------------------------------------------------------------------------------------------- source images
def framing_b(name: str, src: Path = SRC) -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.open(src / f"{name}.jpg").convert("RGB").crop(CROP), dtype=np.float32)


def padded(img_b: np.ndarray) -> np.ndarray:
    """480x800 framing B -> (PAD + 800) x 480 uint8 with the background extended upward (the spike's V5 source):
    per-column mean of the top 16 rows, blurred, darkened slightly toward the top, a little noise, a 12-row blend."""
    band = img_b[0:16].mean(0)
    k = np.ones(41) / 41
    band = np.stack([np.convolve(np.pad(band[:, c], 20, mode="edge"), k, "valid") for c in range(3)], 1)
    ramp = np.linspace(0.92, 1.0, PAD)[:, None, None]
    rng = np.random.default_rng(0)
    pad = np.clip(band[None] * ramp + rng.normal(0, 1.2, (PAD, FW, 3)), 0, 255)
    out = np.concatenate([pad, img_b], 0)
    for i in range(12):
        a = (i + 1) / 13
        out[PAD + i] = a * out[PAD + i] + (1 - a) * out[PAD - 1]
    return np.clip(out, 0, 255).astype(np.uint8)


def source_images(moods: list[str], src: Path = SRC) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """{'base': piping_off, mood: variant - glow} padded, and the glow luminance (480x800, 0..1)."""
    base, off = framing_b("base", src), framing_b("piping_off", src)
    glow = np.clip(base - off, 0, 255)
    imgs = {"base": padded(off)}
    for m in moods:
        try:
            v = framing_b(m, src)
        except FileNotFoundError:
            continue
        p = imgs["base"].copy()
        p[PAD + 12:] = np.clip(v - glow, 0, 255).astype(np.uint8)[12:]
        imgs[m] = p
    return imgs, glow.max(2) / 255.0


# ---------------------------------------------------------------------------------------------------- GPU helpers
class TrtWarpSpade:
    def __init__(self, path: Path):
        import tensorrt as trt
        import torch
        self.logger = trt.Logger(trt.Logger.ERROR)                   # the default-stream warning is known (spike)
        self.engine = trt.Runtime(self.logger).deserialize_cuda_engine(Path(path).read_bytes())
        self.ctx = self.engine.create_execution_context()
        self.out = torch.empty((1, 3, 512, 512), device="cuda", dtype=torch.float32)
        self.ctx.set_tensor_address("out", self.out.data_ptr())
        self.torch = torch

    def __call__(self, f_s, x_s, x_d):
        ins = {"feature_3d": f_s.float().contiguous(), "kp_source": x_s.float().contiguous(),
               "kp_driving": x_d.float().contiguous()}
        for k, v in ins.items():
            self.ctx.set_tensor_address(k, v.data_ptr())
        self.ctx.execute_async_v3(self.torch.cuda.current_stream().cuda_stream)
        return self.out


class Paste:
    """Static paste-back of the 512 crop into the padded source frame (grid + mask from the one shared crop)."""

    def __init__(self, M_c2o, mask: np.ndarray, H: int, W: int):
        import torch
        M = np.vstack([np.asarray(M_c2o, dtype=np.float64)[:2], [0, 0, 1]])
        Minv = np.linalg.inv(M)
        ys, xs = np.mgrid[0:H, 0:W].astype(np.float64)
        pts = np.stack([xs, ys, np.ones_like(xs)], -1) @ Minv.T
        g = np.stack([(pts[..., 0] + 0.5) / 512 * 2 - 1, (pts[..., 1] + 0.5) / 512 * 2 - 1], -1)
        self.grid = torch.from_numpy(g).float().cuda()[None]
        self.mask = torch.from_numpy(mask).float().cuda().permute(2, 0, 1)[None]

    def __call__(self, crop01, src01):
        import torch.nn.functional as F
        back = F.grid_sample(crop01.clamp(0, 1), self.grid, mode="bilinear", align_corners=False)
        return self.mask * back + (1 - self.mask) * src01       # 1x3xHxW float 0..1


class Body:
    """V9 body layer: chest/bust breathing (quick inhale, slow exhale, wandering period) and a slow sway about the
    hips, as a whole-frame displacement sampled on the GPU."""

    def __init__(self, breath_px, breath_period, sway_deg, chest_box, bust):
        import torch
        ys, xs = torch.meshgrid(torch.arange(FH, device="cuda", dtype=torch.float32),
                                torch.arange(FW, device="cuda", dtype=torch.float32), indexing="ij")
        self.x, self.y = xs, ys
        (x0, y0, x1, y1), e = chest_box, 30.0
        ss = lambda v: (lambda c: c * c * (3 - 2 * c))(v.clamp(0, 1))     # noqa: E731
        self.chest_w = ss((ys - y0) / e) * ss((y1 - ys) / e) * ss((xs - x0) / e) * ss((x1 - xs) / e)
        bx, by, bsx, bsy, self.bust_px = bust
        self.bust_w = torch.exp(-(((xs - bx) / bsx) ** 2 + ((ys - by) / bsy) ** 2)) * self.chest_w
        self.breath_px, self.period, self.sway = breath_px, breath_period, math.radians(sway_deg)
        self.torch = torch

    def breath(self, t: float) -> float:
        ph = t / self.period + 0.12 * math.sin(2 * math.pi * t / 17.0) + 0.06 * math.sin(2 * math.pi * t / 6.1)
        f = ph % 1.0
        if f < 0.4:
            return 0.5 - 0.5 * math.cos(math.pi * f / 0.4)
        return 0.5 + 0.5 * math.cos(math.pi * (f - 0.4) / 0.6)

    def grid(self, t: float):
        b = self.breath(t)
        dy = -self.breath_px * b * self.chest_w - self.bust_px * b * self.bust_w
        th = self.sway * (0.6 * math.sin(2 * math.pi * t / 7.3) + 0.4 * math.sin(2 * math.pi * t / 3.1 + 1))
        px, py = FW / 2, FH + 250
        c, s = math.cos(th), math.sin(th)
        rx = c * (self.x - px) - s * (self.y - py) + px - self.x
        ry = s * (self.x - px) + c * (self.y - py) + py - self.y
        sx, sy = self.x - rx, self.y - (dy + ry)
        return self.torch.stack([(sx + 0.5) / FW * 2 - 1, (sy + 0.5) / FH * 2 - 1], -1)[None]

    def __call__(self, img, t: float):
        """img: 1x3xHxW float 0..255 -> same, displaced."""
        import torch.nn.functional as F
        return F.grid_sample(img, self.grid(t), mode="bilinear", padding_mode="border", align_corners=False)


# ---------------------------------------------------------------------------------------------------- the rig
class Source:
    def __init__(self, name, f_s, x_s, info, R, src01):
        self.name, self.f_s, self.x_s, self.info, self.R, self.src01 = name, f_s, x_s, info, R, src01


class Rig:
    def __init__(self, moods: dict, paths: dict | None = None, fp16: bool = True):
        import torch
        self.torch = torch
        self.paths = {**DEFAULT_PATHS, **(paths or {})}
        lp = Path(self.paths["lp_repo"])
        if not lp.is_dir():
            raise FileNotFoundError(f"LivePortrait repo not found: {lp} (face.json lp_repo)")
        sys.path.insert(0, str(lp))
        os.chdir(lp)                                                # LivePortrait configs resolve weights relatively
        from src.config.crop_config import CropConfig
        from src.config.inference_config import InferenceConfig
        from src.live_portrait_wrapper import LivePortraitWrapper
        from src.utils.cropper import Cropper
        from src.utils.camera import get_rotation_matrix
        from src.utils.crop import _transform_img, prepare_paste_back
        from src.utils.helper import dct2device
        import cv2
        t0 = time.perf_counter()
        self.inf = InferenceConfig(flag_use_half_precision=fp16)
        self.w = LivePortraitWrapper(inference_cfg=self.inf)       # torch models on CUDA
        self.cropper = Cropper(crop_cfg=CropConfig(scale=CROP_SCALE), flag_force_cpu=True)   # one crop at load: CPU,
        #                                                             no onnxruntime CUDA provider (red errors in the log)
        self.dev = self.w.device
        t1 = time.perf_counter()
        # sources under one crop
        imgs, lum = source_images([m for m in moods], SRC)
        base = imgs["base"]
        ci = self.cropper.crop_source_image(base, self.cropper.crop_cfg)
        assert ci is not None, "no face found in the source"
        self.lmk = ci["lmk_crop"]
        H, W = base.shape[:2]
        self.y0 = H - FH                                            # the 480x800 frame starts here (PAD + crop y)
        mask = prepare_paste_back(self.inf.mask_crop, ci["M_c2o"], dsize=(W, H))
        self.paste = Paste(ci["M_c2o"], mask, H, W)
        self.sources: dict[str, Source] = {}
        for name, img in imgs.items():
            crop = cv2.resize(_transform_img(img, ci["M_o2c"], dsize=512), (256, 256), interpolation=cv2.INTER_AREA)
            I_s = self.w.prepare_source(crop)
            info = self.w.get_kp_info(I_s)
            R = get_rotation_matrix(info["pitch"], info["yaw"], info["roll"])
            src01 = torch.from_numpy(img).float().cuda().permute(2, 0, 1)[None] / 255.0
            self.sources[name] = Source(name, self.w.extract_feature_3d(I_s), self.w.transform_keypoint(info), info, R, src01)
        b = self.sources["base"]
        self.deltas = {}                                            # mood -> [1,21,3] upper-face exp delta in x_s units
        for name, s in self.sources.items():
            if name == "base":
                continue
            d = b.info["scale"] * (s.info["exp"] - b.info["exp"])
            d[0, list(LOWER)] = 0
            self.deltas[name] = d
        t2 = time.perf_counter()
        # template mouth shapes and the head-pose loop
        tpl = pickle.load(open(lp / "assets" / "examples" / "driving" / f"{self.paths['template']}.pkl", "rb"))
        motion = [dct2device(m, self.dev) for m in tpl["motion"]]
        self.shapes = self._template_shapes(motion, b)
        self.poses = self._pose_loop(motion, b)
        self.n_template = len(motion)
        t3 = time.perf_counter()
        self.trt = TrtWarpSpade(Path(self.paths["engine"]))
        self.body = Body(**V9)
        self.lum = torch.from_numpy(lum).float().cuda()            # HxW glow luminance 0..1
        self.rows = torch.arange(FH, device="cuda", dtype=torch.float32) / FH
        self.cache: dict[int, np.ndarray] = {}
        t4 = time.perf_counter()
        self.load_s = dict(models=t1 - t0, sources=t2 - t1, template=t3 - t2, engine=t4 - t3, total=t4 - t0)

    # -- start-up pieces ----------------------------------------------------------------------------------------------
    def _template_shapes(self, motion, b: Source) -> dict:
        """D2 mouth shapes: 'talking' expression deltas on the lower-face keypoints at the most open, narrowest and
        widest frames (spike 05_mouthsync)."""
        torch, w = self.torch, self.w
        E = np.stack([m["exp"].reshape(21, 3).cpu().numpy() for m in motion])
        E = E - E[0]
        d_lip = w.retarget_lip(b.x_s, w.calc_combined_lip_ratio([0.4], self.lmk))[0].cpu().numpy()
        proj = (E * d_lip[None]).sum((1, 2))
        kp = b.info["kp"][0].cpu().numpy()
        spread = (kp[None, list(LOWER), 0] + E[:, list(LOWER), 0]).std(1)
        out = {}
        for name, i in (("open", int(np.argmax(proj))), ("narrow", int(np.argmin(spread))), ("wide", int(np.argmax(spread)))):
            dl = torch.zeros(21, 3)
            dl[list(LOWER)] = torch.from_numpy(E[i][list(LOWER)]).float()
            out[name] = (b.info["scale"] * dl.to(self.dev))[None]
        return out

    def _pose_loop(self, motion, b: Source) -> list:
        """(R_rel, s_rel, t_rel) per loop index: the template's pose relative to its first frame, scaled by POSE,
        ping-pong over the first LOOP_HALF frames."""
        from scipy.spatial.transform import Rotation
        torch = self.torch
        m0 = motion[0]
        R0 = m0["R"][0].cpu().numpy()
        out = []
        for j in ping_pong(len(motion), LOOP_HALF):
            m = motion[j]
            rel = Rotation.from_matrix(m["R"][0].cpu().numpy() @ R0.T).as_rotvec() * POSE
            R_rel = torch.from_numpy(Rotation.from_rotvec(rel).as_matrix()).float().to(self.dev)[None]
            out.append((R_rel, (m["scale"] / m0["scale"]) ** POSE, (m["t"] - m0["t"]) * POSE))
        return out

    # -- per frame ----------------------------------------------------------------------------------------------------
    def _render(self, src: Source, p: Params):
        torch, w = self.torch, self.w
        xs = src.info
        R_rel, s_rel, t_rel = self.poses[p.index % len(self.poses)]
        if p.nod:
            from scipy.spatial.transform import Rotation
            R_nod = torch.from_numpy(Rotation.from_euler("x", NOD_DEG * p.nod, degrees=True).as_matrix()).float().to(self.dev)[None]
            R_rel = R_nod @ R_rel
        t_new = xs["t"] + t_rel
        t_new[..., 2].fill_(0)
        x_d = xs["scale"] * s_rel * (xs["kp"] @ (R_rel @ src.R) + xs["exp"]) + t_new
        if src.name == "base":
            for m, a in p.moods.items():
                if m in self.deltas:
                    x_d = x_d + a * self.deltas[m]
        if p.mouth or p.shape:
            e, sh = p.mouth, p.shape
            x_d = x_d + D2["open_gain"] * e * self.shapes["open"] \
                + D2["width_gain"] * (sh * self.shapes["wide"] if sh > 0 else -sh * self.shapes["narrow"])
            x_d = x_d.clone()
            x_d[0, 19, 1] -= float(xs["scale"]) * D2["lip_cover"] * e
        x_d = w.stitching(src.x_s, x_d)
        x_d = x_d + w.retarget_eye(src.x_s, w.calc_combined_eye_ratio([[EYE_OPEN * p.eye]], self.lmk))
        crop = self.trt(src.f_s, src.x_s, x_d)
        return self.paste(crop, src.src01)[:, :, self.y0:self.y0 + FH]      # 1x3xFHxFW float 0..1

    def frame(self, p: Params):
        """The face frame (1x3xFHxFW float 0..1, GPU) for Params: live render, cross-fade, or the idle cache."""
        torch = self.torch
        with torch.no_grad():
            if p.cacheable and p.index in self.cache:
                return torch.from_numpy(self.cache[p.index]).cuda().permute(2, 0, 1)[None].float() / 255.0
            out = self._render(self.sources[p.source], p)
            if p.fade_from is not None and p.fade_from in self.sources and p.fade_mix < 1.0:
                prev = self._render(self.sources[p.fade_from], p)
                out = p.fade_mix * out + (1 - p.fade_mix) * prev
            if p.cacheable:
                self.cache[p.index] = (out[0].permute(1, 2, 0) * 255).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
            return out

    def composite(self, face, p: Params) -> np.ndarray:
        """face + tinted piping glow (additive, with the state's chase profile) + body layer -> HxWx3 uint8 numpy."""
        torch = self.torch
        with torch.no_grad():
            prof = torch.full((FH,), float(p.gain), device="cuda")
            if p.chase is not None:
                d = self.rows - p.chase
                prof = prof * (0.35 + 0.65 * torch.exp(-(d * d) / (2 * 0.08 ** 2)))
            col = torch.tensor(p.glow, device="cuda", dtype=torch.float32) / 255.0
            glow = self.lum[None, None] * prof[None, None, :, None] * col[None, :, None, None]
            img = ((face + glow).clamp(0, 1) * 255.0)
            img = self.body(img, p.t)
            return img[0].permute(1, 2, 0).round().clamp(0, 255).to(torch.uint8).cpu().numpy()

    def sync(self) -> None:
        self.torch.cuda.synchronize()
