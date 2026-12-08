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


def envelope(wav: Path, lookahead_ms: float):
    """RMS per 20 ms hop -> attack/release smoothing -> normalised 0..1; returns f(t_seconds) -> lip_open."""
    a, sr = sf.read(wav, dtype="float32")
    hop = int(sr * HOP_S)
    n = len(a) // hop
    rms = np.sqrt((a[: n * hop].reshape(n, hop) ** 2).mean(1))
    env = np.zeros(n, np.float32)
    for i in range(1, n):                       # instant attack, ~60 ms release
        env[i] = rms[i] if rms[i] > env[i - 1] else env[i - 1] * 0.55 + rms[i] * 0.45
    env = np.clip(env / (np.percentile(env, 95) + 1e-6), 0, 1)
    lip = LIP_MAX * env ** GAMMA
    dur = len(a) / sr

    def f(t):
        i = int((t + lookahead_ms / 1000) / HOP_S)
        return float(lip[i]) if 0 <= i < n else 0.0
    return f, dur, dict(hops=n, peak_rms=float(rms.max()), mean_env=float(env.mean()), voiced_frac=float((env > 0.1).mean()))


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


def render(name: str, wav: Path, rig: B.Rig, trt_ws, paste, body, y0: int, pose: float, lookahead: float):
    lip_at, dur, env_info = envelope(wav, lookahead)
    n = int(round(dur * FPS))
    poses = head_pose_frames(rig, n, pose)
    xs, w = rig.x_s_info, rig.w
    frames, T = [], {k: [] for k in ("motion", "trt", "paste", "body", "total")}
    for i in range(n):
        t = i / FPS
        blink = 0.0 if (t % 3.7) < 0.12 else 1.0
        lip = lip_at(t)
        t0 = now()
        with torch.no_grad():
            R_rel, s_rel, t_rel = poses[i]
            R_new = R_rel @ rig.R_s
            t_new = xs["t"] + t_rel
            t_new[..., 2].fill_(0)
            x_d = xs["scale"] * s_rel * (xs["kp"] @ R_new + xs["exp"]) + t_new
            x_d = w.stitching(rig.x_s, x_d)
            x_d = x_d + w.retarget_eye(rig.x_s, w.calc_combined_eye_ratio([[EYE_OPEN * blink]], rig.src_lmk)) \
                      + w.retarget_lip(rig.x_s, w.calc_combined_lip_ratio([lip], rig.src_lmk))
            B.sync(); t1 = now()
            crop = trt_ws(rig.f_s, rig.x_s, x_d); B.sync(); t2 = now()
            full = paste(crop)[y0:y0 + FH]; B.sync(); t3 = now()
            full = body(full, t); B.sync(); t4 = now()
        for k, v in zip(T, [t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4 - t0]):
            T[k].append(v * 1000)
        frames.append(full.cpu().numpy())
    clips = HERE / "clips"
    clips.mkdir(exist_ok=True)
    silent = clips / f"{name}_silent.mp4"
    imageio.mimwrite(silent, frames, fps=FPS, quality=8, macro_block_size=8)
    final = clips / f"{name}.mp4"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(silent), "-i", str(wav),
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-shortest", str(final)], check=True)
    silent.unlink()
    return dict(frames=n, audio_s=dur, envelope=env_info, ms={k: stats(v) for k, v in T.items()}, clip=final.name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--lookahead", type=float, default=0.0, help="ms the mouth leads the audio")
    ap.add_argument("--pose", type=float, default=0.6)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    sentences = json.loads((HERE / "audio" / "sentences.json").read_text())
    src_path, y0 = make_sources(HERE.parent / "01b_fasterlp" / "clips")["pad"]
    trt_ws = TrtWarpSpade(CK / "warping_spade_fp16.trt")
    rig = B.Rig(src_path, fp16=True, crop_scale=2.7)
    paste, body = GpuPaste(rig), BodyLayer(**V9)
    out = dict(pose=a.pose, lookahead_ms=a.lookahead, lip_max=LIP_MAX, gamma=GAMMA, sentences={})
    for name, text in sentences.items():
        if a.only and name not in a.only:
            continue
        tag = f"{name}{('_' + a.tag) if a.tag else ''}"
        r = render(tag, HERE / "audio" / f"{name}.wav", rig, trt_ws, paste, body, y0, a.pose, a.lookahead)
        r["text"] = text
        out["sentences"][name] = r
        print(f"{tag}: {r['frames']} frames, {r['audio_s']:.1f} s | motion+retarget {r['ms']['motion']['median']:.1f} ms "
              f"total {r['ms']['total']['median']:.1f} ms | voiced {r['envelope']['voiced_frac']:.2f} -> {r['clip']}", flush=True)
    save_results(HERE / "results" / f"mouthsync{('_' + a.tag) if a.tag else ''}.json", out)


if __name__ == "__main__":
    main()
