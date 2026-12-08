"""Test 6 worker: the avatar render loop (LivePortrait TRT + body layer + D2 mouth), free-running, with a command socket.

Renders continuously (idle: template head pose at 0.6x, blinks, V9 body). On {"speak": wav} it plays that file's lip
envelope from the moment the command is handled (queued behind any sentence still playing) and pushes an event line
{"event": "first_frame", "wav": ..., "t": wall} when the first speaking frame has been rendered and copied to the CPU.
{"stats": [t0, t1]} -> frame-time stats for frames whose wall time fell in [t0, t1].  Prints READY once warm.
Run with spike/01b_fasterlp/.venv.
"""
from __future__ import annotations

import json
import queue
import socket
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in ("01b_fasterlp", "01_liveportrait", "common", "05_mouthsync"):
    sys.path.insert(0, str(HERE.parent / p))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

import bench_lp as B  # noqa: E402
from bench import stats  # noqa: E402
from bench_trt import GpuPaste, TrtWarpSpade  # noqa: E402
from render_mouthsync import EYE_OPEN, V9, VARIANTS, envelope, head_pose_frames, template_shapes  # noqa: E402
from variants import CK, FH, FPS, BodyLayer, make_sources  # noqa: E402

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 5603
CFG = VARIANTS["D2_cover02"]


def main():
    src_path, y0 = make_sources(HERE.parent / "01b_fasterlp" / "clips")["pad"]
    trt_ws = TrtWarpSpade(CK / "warping_spade_fp16.trt")
    rig = B.Rig(src_path, fp16=True, crop_scale=2.7)
    paste, body, shapes = GpuPaste(rig), BodyLayer(**V9), template_shapes(rig)
    poses = head_pose_frames(rig, 400, 0.6)                     # ping-pong loop of the template pose
    xs, w = rig.x_s_info, rig.w
    cmds: queue.Queue = queue.Queue()
    out_lines: queue.Queue = queue.Queue()
    frames_log = []                                             # (wall_time, render_ms)
    speak_q, speaking = [], None                                # speaking = (lip_at, nod_at, shape_at, dur, t_start, wav, first_sent)

    def net():
        srv = socket.create_server(("127.0.0.1", PORT))
        out_lines.put("READY")
        conn, _ = srv.accept()
        f = conn.makefile("rwb", buffering=0)

        def writer():
            while True:
                f.write((out_lines.get() + "\n").encode())
        threading.Thread(target=writer, daemon=True).start()
        for line in f:
            cmds.put(json.loads(line))

    threading.Thread(target=net, daemon=True).start()
    ready = out_lines.get()                                     # READY from the net thread, after warm-up below
    for _ in range(30):                                         # warm-up
        render(rig, trt_ws, paste, body, shapes, poses, 0, 0.0, 0.0, 0.0, y0)
    print(ready, flush=True)
    out_lines.put(json.dumps({"event": "ready", "t": time.time()}))
    i = 0
    while True:
        while not cmds.empty():
            c = cmds.get()
            if "speak" in c:
                speak_q.append(c["speak"])
            elif "stats" in c:
                t0, t1 = c["stats"]
                ms = [m for t, m in frames_log if t0 <= t <= t1]
                out_lines.put(json.dumps({"stats": c["stats"], "n": len(ms), "fps": len(ms) / max(t1 - t0, 1e-6),
                                          "ms": stats(ms) if ms else None}))
            elif "quit" in c:
                return
        now_w = time.time()
        if speaking is None and speak_q:
            wav = speak_q.pop(0)
            lip_at, nod_at, shape_at, dur, _ = envelope(Path(wav), 0.0, CFG["attack"], CFG["release"], CFG["lip_max"])
            speaking = [lip_at, nod_at, shape_at, dur, now_w, wav, False]
        lip = nod = sh = 0.0
        if speaking is not None:
            ta = now_w - speaking[4]
            if ta > speaking[3]:
                speaking = None
            else:
                lip, nod, sh = speaking[0](ta), speaking[1](ta), speaking[2](ta)
        t_r0 = time.perf_counter()
        render(rig, trt_ws, paste, body, shapes, poses, i, lip, nod, sh, y0)
        t_r1 = time.perf_counter()
        wall = time.time()
        frames_log.append((wall, (t_r1 - t_r0) * 1000))
        if speaking is not None and not speaking[6]:
            speaking[6] = True
            out_lines.put(json.dumps({"event": "first_frame", "wav": speaking[5], "t": wall}))
        i += 1


def render(rig, trt_ws, paste, body, shapes, poses, i, lip, nod, sh, y0):
    xs, w = rig.x_s_info, rig.w
    t = i / FPS
    blink = 0.0 if (t % 3.7) < 0.12 else 1.0
    with torch.no_grad():
        R_rel, s_rel, t_rel = poses[i % len(poses)]
        if nod:
            R_nod = torch.from_numpy(Rotation.from_euler("x", CFG["nod_deg"] * nod, degrees=True).as_matrix()).float().to(rig.dev)[None]
            R_rel = R_nod @ R_rel
        R_new = R_rel @ rig.R_s
        t_new = xs["t"] + t_rel
        t_new[..., 2].fill_(0)
        x_d = xs["scale"] * s_rel * (xs["kp"] @ R_new + xs["exp"]) + t_new
        e = lip / CFG["lip_max"]
        x_d = x_d + CFG["open_gain"] * e * shapes["open"] \
            + CFG["width_gain"] * (sh * shapes["wide"] if sh > 0 else -sh * shapes["narrow"])
        x_d = x_d.clone()
        x_d[0, 19, 1] -= float(xs["scale"]) * CFG["lip_cover"] * e
        x_d = w.stitching(rig.x_s, x_d)
        x_d = x_d + w.retarget_eye(rig.x_s, w.calc_combined_eye_ratio([[EYE_OPEN * blink]], rig.src_lmk))
        crop = trt_ws(rig.f_s, rig.x_s, x_d)
        full = body(paste(crop)[y0:y0 + FH], t)
        return full.cpu().numpy()                                # d2h: the frame a window would show


if __name__ == "__main__":
    main()
