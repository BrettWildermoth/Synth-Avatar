"""Spike test 5: Kokoro audio -> lip-open envelope -> LivePortrait (TensorRT) + body layer, offline render with audio.

Per frame (25 fps):
  head pose   'talking' motion template, rotation/scale/translation only, scaled by --pose (no driver expression)
  eyes        source expression + scheduled blinks (retarget_eye)
  lips        retarget_lip driven by the audio RMS envelope: 20 ms hops, attack 1 hop, release EMA, normalised
              to the 95th percentile, lip_open = LIP_MAX * env ** GAMMA, sampled at t + --lookahead ms
  body        V9 body layer (chest breathing + sway)
Outputs clips/<name>.mp4 with the audio muxed (ffmpeg from imageio-ffmpeg) and results/mouthsync.json (timings).

Run from this folder with the 01b venv:
  ../01b_fasterlp/.venv/Scripts/python render_mouthsync.py [--only s1] [--lookahead 0] [--pose 0.6]
"""
from __future__ import annotations

import argparse
import json
import pickle
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "01b_fasterlp"))
sys.path.insert(0, str(HERE.parent / "01_liveportrait"))
sys.path.insert(0, str(HERE.parent / "common"))

import imageio  # noqa: E402
import imageio_ffmpeg  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

import bench_lp as B  # noqa: E402
from bench import now, save_results, stats  # noqa: E402
from bench_trt import GpuPaste, TrtWarpSpade  # noqa: E402
from variants import CK, FH, FPS, BodyLayer, make_sources  # noqa: E402

V9 = dict(breath_px=2.2, breath_period=8.0, sway_deg=0.8, shrug_px=8.0, shrug_times=(), calm=True, expand=0.0,
          chest_box=(97, 536, 411, 672), bust=(254, 604, 90, 45, 1.2))
HOP_S, LIP_MAX, GAMMA, EYE_OPEN = 0.020, 0.45, 0.8, 0.35


def envelope(wav: Path, lookahead_ms: float, attack_ms: float = 0.0, release_ms: float = 60.0,
             lip_max: float = LIP_MAX, nod_ms: float = 300.0):
    """RMS per 20 ms hop -> attack/release one-pole smoothing -> normalised 0..1 -> lip_open = lip_max * env^GAMMA.
    Returns (lip(t), nod(t), duration, info); nod(t) is a heavily low-passed envelope (0..1) for a head nod."""
    a, sr = sf.read(wav, dtype="float32")
    hop = int(sr * HOP_S)
    n = len(a) // hop
    rms = np.sqrt((a[: n * hop].reshape(n, hop) ** 2).mean(1))
    ka = 1.0 if attack_ms <= 0 else 1 - np.exp(-HOP_S * 1000 / attack_ms)
    kr = 1 - np.exp(-HOP_S * 1000 / release_ms)
    kn = 1 - np.exp(-HOP_S * 1000 / nod_ms)
    # spectral centroid per hop: low (~500 Hz, "oo") -> narrow lips, high (~2.5 kHz, "ee") -> wide; gated by level
    spec = np.abs(np.fft.rfft(a[: n * hop].reshape(n, hop) * np.hanning(hop), axis=1))
    freqs = np.fft.rfftfreq(hop, 1 / sr)
    cent = (spec * freqs).sum(1) / (spec.sum(1) + 1e-9)
    bright = np.clip((np.log(cent + 1) - np.log(500)) / (np.log(2500) - np.log(500)) * 2 - 1, -1, 1)
    env, slow, shape = np.zeros(n, np.float32), np.zeros(n, np.float32), np.zeros(n, np.float32)
    ks = 1 - np.exp(-HOP_S * 1000 / 80.0)
    for i in range(1, n):
        k = ka if rms[i] > env[i - 1] else kr
        env[i] = env[i - 1] + k * (rms[i] - env[i - 1])
        slow[i] = slow[i - 1] + kn * (rms[i] - slow[i - 1])
        gate = min(1.0, rms[i] / (np.percentile(rms, 95) * 0.15 + 1e-9))
        shape[i] = shape[i - 1] + ks * (bright[i] * gate - shape[i - 1])
    env = np.clip(env / (np.percentile(env, 95) + 1e-6), 0, 1)
    slow = np.clip(slow / (np.percentile(slow, 95) + 1e-6), 0, 1)
    lip = lip_max * env ** GAMMA
    dur = len(a) / sr

    def at(arr):
        def f(t):
            i = int((t + lookahead_ms / 1000) / HOP_S)
            return float(arr[i]) if 0 <= i < n else 0.0
        return f
    return at(lip), at(slow), at(shape), dur, dict(hops=n, peak_rms=float(rms.max()), mean_env=float(env.mean()),
                                                   voiced_frac=float((env > 0.1).mean()), attack_ms=attack_ms,
                                                   release_ms=release_ms, lip_max=lip_max,
                                                   shape_mean=float(shape.mean()), shape_std=float(shape.std()))


LOWER = [3, 5, 7, 17, 18, 19, 20]      # canonical keypoints on the lower face (y > 0.2): jaw, chin, lips


def template_shapes(rig: B.Rig):
    """Mouth shapes from the 'talking' driver: expression deltas (vs its first frame) on the lower-face keypoints
    for the most open mouth (projection onto retarget_lip's direction), the narrowest and the widest."""
    d = pickle.load(open(B.DRIVERS / "talking.pkl", "rb"))
    E = np.stack([np.asarray(m["exp"]).reshape(21, 3) for m in d["motion"]])
    E = E - E[0]
    d_lip = rig.w.retarget_lip(rig.x_s, rig.w.calc_combined_lip_ratio([0.4], rig.src_lmk))[0].cpu().numpy()
    proj = (E * d_lip[None]).sum((1, 2))
    kp = rig.x_s_info["kp"][0].cpu().numpy()
    spread = (kp[None, LOWER, 0] + E[:, LOWER, 0]).std(1)
    out = {}
    for name, i in (("open", int(np.argmax(proj))), ("narrow", int(np.argmin(spread))), ("wide", int(np.argmax(spread)))):
        dl = torch.zeros(21, 3)
        dl[LOWER] = torch.from_numpy(E[i][LOWER]).float()
        out[name] = (rig.x_s_info["scale"] * dl.to(rig.dev))[None]       # [1,21,3], already in x_s units
    return out


def head_pose_frames(rig: B.Rig, n: int, pose: float):
    d = pickle.load(open(B.DRIVERS / "talking.pkl", "rb"))
    motion = [B.dct2device(m, rig.dev) for m in d["motion"]]
    seq = motion + motion[-2:0:-1]
    m0 = motion[0]
    R0 = m0["R"][0].cpu().numpy()
    out = []
    for i in range(n):
        m = seq[i % len(seq)]
        rel = Rotation.from_matrix(m["R"][0].cpu().numpy() @ R0.T).as_rotvec() * pose
        R_rel = torch.from_numpy(Rotation.from_rotvec(rel).as_matrix()).float().to(rig.dev)[None]
        out.append((R_rel, (m["scale"] / m0["scale"]) ** pose, (m["t"] - m0["t"]) * pose))
    return out


def render(name: str, wav: Path, rig: B.Rig, trt_ws, paste, body, y0: int, pose: float, lookahead: float,
           attack: float = 0.0, release: float = 60.0, lip_max: float = LIP_MAX, nod_deg: float = 0.0,
           mouth: str = "retarget", open_gain: float = 1.0, width_gain: float = 0.6, lip_cover: float = 0.0,
           write: bool = True):
    lip_at, nod_at, shape_at, dur, env_info = envelope(wav, lookahead, attack, release, lip_max)
    n = int(round(dur * FPS))
    poses = head_pose_frames(rig, n, pose)
    xs, w = rig.x_s_info, rig.w
    shapes = template_shapes(rig) if mouth == "template" else None
    frames, T = [], {k: [] for k in ("motion", "trt", "paste", "body", "total")}
    for i in range(n):
        t = i / FPS
        blink = 0.0 if (t % 3.7) < 0.12 else 1.0
        lip = lip_at(t)
        t0 = now()
        with torch.no_grad():
            R_rel, s_rel, t_rel = poses[i]
            if nod_deg:                                   # small pitch nod following the slow envelope
                R_nod = torch.from_numpy(Rotation.from_euler("x", nod_deg * nod_at(t), degrees=True).as_matrix()) \
                    .float().to(rig.dev)[None]
                R_rel = R_nod @ R_rel
            R_new = R_rel @ rig.R_s
            t_new = xs["t"] + t_rel
            t_new[..., 2].fill_(0)
            x_d = xs["scale"] * s_rel * (xs["kp"] @ R_new + xs["exp"]) + t_new
            if shapes is not None:                        # template mouth: jaw drop + lip width, before stitching
                e = lip / lip_max                          # 0..1 smoothed envelope
                sh = shape_at(t)                           # -1 narrow .. +1 wide
                x_d = x_d + open_gain * e * shapes["open"] \
                    + width_gain * (sh * shapes["wide"] if sh > 0 else -sh * shapes["narrow"])
                if lip_cover:                              # raise the lower lip (kp 19) over the lower teeth, with opening
                    x_d = x_d.clone()
                    x_d[0, 19, 1] -= float(xs["scale"]) * lip_cover * e
            x_d = w.stitching(rig.x_s, x_d)
            x_d = x_d + w.retarget_eye(rig.x_s, w.calc_combined_eye_ratio([[EYE_OPEN * blink]], rig.src_lmk))
            if shapes is None:
                x_d = x_d + w.retarget_lip(rig.x_s, w.calc_combined_lip_ratio([lip], rig.src_lmk))
            B.sync(); t1 = now()
            crop = trt_ws(rig.f_s, rig.x_s, x_d); B.sync(); t2 = now()
            full = paste(crop)[y0:y0 + FH]; B.sync(); t3 = now()
            full = body(full, t); B.sync(); t4 = now()
        for k, v in zip(T, [t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4 - t0]):
            T[k].append(v * 1000)
        frames.append(full.cpu().numpy())
    res = dict(frames=n, audio_s=dur, envelope=env_info, nod_deg=nod_deg, ms={k: stats(v) for k, v in T.items()})
    if write:
        res["clip"] = write_clip(name, frames, wav).name
    return res, frames


def write_clip(name: str, frames, wav: Path) -> Path:
    clips = HERE / "clips"
    clips.mkdir(exist_ok=True)
    silent = clips / f"{name}_silent.mp4"
    imageio.mimwrite(silent, frames, fps=FPS, quality=8, macro_block_size=8)
    final = clips / f"{name}.mp4"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(silent), "-i", str(wav),
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-shortest", str(final)], check=True)
    silent.unlink()
    return final


# envelope / nod variants for Brett's review (2026-12-09: "lips twitching rather than talking")
VARIANTS = {
    "A_orig":     dict(attack=0.0, release=60.0, lip_max=0.45, nod_deg=0.0),
    "B_smooth":   dict(attack=40.0, release=120.0, lip_max=0.40, nod_deg=0.0),
    "C_smooth_nod": dict(attack=40.0, release=120.0, lip_max=0.40, nod_deg=1.5),
    # Brett 2026-12-09: C "looks like talking through her teeth" (no jaw drop) and needs sideways lip motion
    "D_template": dict(attack=40.0, release=120.0, lip_max=0.40, nod_deg=1.5, mouth="template", open_gain=1.0, width_gain=0.6),
    "E_template_more": dict(attack=40.0, release=120.0, lip_max=0.40, nod_deg=1.5, mouth="template", open_gain=1.25, width_gain=0.9),
    # Brett: D is best; raise the lower lip slightly to cover the lower teeth
    "D2_cover02": dict(attack=40.0, release=120.0, lip_max=0.40, nod_deg=1.5, mouth="template", open_gain=1.0, width_gain=0.6, lip_cover=0.02),
    "D3_cover03": dict(attack=40.0, release=120.0, lip_max=0.40, nod_deg=1.5, mouth="template", open_gain=1.0, width_gain=0.6, lip_cover=0.03),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--lookahead", type=float, default=0.0, help="ms the mouth leads the audio")
    ap.add_argument("--pose", type=float, default=0.6)
    ap.add_argument("--tag", default="")
    ap.add_argument("--variant", default="D2_cover02", choices=list(VARIANTS), help="D2 chosen by Brett (D19)")
    ap.add_argument("--grid", nargs="*", default=None, help="render these variants side by side (one sentence)")
    a = ap.parse_args()
    sentences = json.loads((HERE / "audio" / "sentences.json").read_text())
    src_path, y0 = make_sources(HERE.parent / "01b_fasterlp" / "clips")["pad"]
    trt_ws = TrtWarpSpade(CK / "warping_spade_fp16.trt")
    rig = B.Rig(src_path, fp16=True, crop_scale=2.7)
    paste, body = GpuPaste(rig), BodyLayer(**V9)
    out = dict(pose=a.pose, lookahead_ms=a.lookahead, gamma=GAMMA, sentences={})
    if a.grid:
        import cv2
        name = (a.only or ["s2"])[0]
        wav, tiles = HERE / "audio" / f"{name}.wav", []
        for v in a.grid:
            r, frames = render(v, wav, rig, trt_ws, paste, body, y0, a.pose, a.lookahead, write=False, **VARIANTS[v])
            frames = [np.ascontiguousarray(f) for f in frames]
            for f in frames:
                cv2.putText(f, v, (10, FH - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(f, v, (10, FH - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            tiles.append(frames)
            out["sentences"][f"{name}/{v}"] = r
            print(f"{name}/{v}: total {r['ms']['total']['median']:.1f} ms", flush=True)
        grid = [np.concatenate([t[i] for t in tiles], 1) for i in range(len(tiles[0]))]
        p = write_clip(f"{name}_grid_{'_'.join(a.grid)}", grid, wav)
        print("->", p.name)
    else:
        for name, text in sentences.items():
            if a.only and name not in a.only:
                continue
            tag = f"{name}{('_' + a.tag) if a.tag else ''}"
            r, _ = render(tag, HERE / "audio" / f"{name}.wav", rig, trt_ws, paste, body, y0, a.pose, a.lookahead,
                          **VARIANTS[a.variant])
            r["text"] = text
            out["sentences"][name] = r
            print(f"{tag}: {r['frames']} frames, {r['audio_s']:.1f} s | motion+retarget {r['ms']['motion']['median']:.1f} ms "
                  f"total {r['ms']['total']['median']:.1f} ms | voiced {r['envelope']['voiced_frac']:.2f} -> {r['clip']}", flush=True)
    save_results(HERE / "results" / f"mouthsync{('_' + a.tag) if a.tag else ''}.json", out)


if __name__ == "__main__":
    main()
