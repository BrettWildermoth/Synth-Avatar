"""Mocap -> Synth clips, offline (spike, 2026-12-15): retarget a BVH motion onto the robot's 15 rigid joints, make it
robotic (pose-to-pose: snap, hold), keep the arms out of the helmet, keep the feet on the floor, and write clip
tables in the format of app/robot/gestures.gd (offsets from the rest pose, Godot Euler YXZ degrees, mm).

  python retarget.py fetch                 download the CMU BVH files named in CLIPS into mocap/ (gitignored)
  python retarget.py info 18_15            skeleton, duration, tempo candidates of one file
  python retarget.py scan 15_04            where the rhythmic, in-place parts of a long take are
  python retarget.py build                 every clip in CLIPS -> app/robot/mocap_clips.json (+ a report per clip)
  python retarget.py build chicken --hold 0.3

Source: the CMU Graphics Lab Motion Capture Database (mocap.cs.cmu.edu, "free for use in research and commercial
projects"; created with funding from NSF EIA-0196217), in Bruce Hahne's BVH conversion (cgspeed.com), fetched from
the github mirror una-dinosauria/cmu-mocap. No account needed. A Mixamo FBX exported to BVH would go through the same
code with another bone map.

How: the mocap rest pose is a T-pose facing +Z, Y up, left = +X, like Synth (whose "_R" is +X, the viewer's right, so
mocap Left* drives Synth *_R). For a Synth joint j driven by mocap bone m:  W_j(t) = G_m(t) . REF_j, where G_m is the
bone's world rotation (identity at rest) and REF_j is the Synth joint's world rotation in the pose that matches the
mocap rest (arms horizontal, legs along the mocap legs). Local rotation = inverse(parent world . fixed mesh tilt) . W_j
-> Euler YXZ -> minus the joint's rest Euler = the keyed offset. Numpy only (the tools/robot venv, or app/.venv).
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MOCAP = HERE / "mocap"
OUT = HERE.parents[1] / "app" / "robot" / "mocap_clips.json"
MIRROR = "https://raw.githubusercontent.com/una-dinosauria/cmu-mocap/master/data/{sub:03d}/{name}.bvh"
D = np.deg2rad

# name -> source file, window (s), kind, and per-kind options. dance: `period` = seconds per beat in the source (from
# `info FILE T0 T1`), `beats` = loop length, t0 is searched within one beat for the cleanest loop; the clip is written
# at 120 BPM (0.5 s a beat), main scales it to the live BPM. shot: a one-shot gesture that starts and ends at rest.
CLIPS = {
    # dances. auto=False: only on request (a dance that belongs to one song)
    "chicken": dict(file="18_15", t0=7.5, kind="dance", beats=16, period=0.325, auto=False, about="the chicken dance: beak, flap, wiggle, clap"),
    "macarena": dict(file="143_35", t0=0.53, kind="dance", beats=12, period=0.72, auto=False, about="the Macarena"),
    "twist": dict(file="15_04", t0=108.5, kind="dance", beats=16, period=0.37, about="the Twist"),
    "groove": dict(file="15_04", t0=120.5, kind="dance", beats=8, period=0.515, about="the Cabbage Patch (arms circling)"),
    "jacks": dict(file="13_29", t0=0.7, kind="dance", beats=4, period=0.435, about="jumping jacks"),
    "sidestep": dict(file="55_02", t0=6.0, kind="dance", beats=16, period=0.445, about="lambada side step"),
    "sway": dict(file="111_05", t0=1.2, kind="dance", beats=8, period=0.64, about="easy swaying dance"),
    "charleston": dict(file="93_03", t0=0.3, kind="dance", beats=8, period=0.34, about="Charleston basic"),
    # six more (2026-12-19, D45): picked from a scan of 33 CMU takes; dropped: a forearm roll (too small to read), a second
    # side-twist take, the robot walk (dull, turns away), tai chi (too continuous to snap), salsa and jump twists (travel)
    "russian": dict(file="90_31", t0=3.0, kind="dance", beats=8, period=0.5, about="Russian squat-kick dance"),
    "conductor": dict(file="120_04", t0=15.0, kind="dance", beats=8, period=0.57, about="conducting the orchestra"),
    "drums": dict(file="80_13", t0=1.0, kind="dance", beats=8, period=0.67, about="air drums"),
    "twists": dict(file="13_31", t0=12.0, kind="dance", beats=8, period=0.87, about="side twists, arms out"),
    "jog": dict(file="13_30", t0=12.0, kind="dance", beats=8, period=0.6, energy=0.6, about="jogging on the spot"),  # measured 0: legs only
    "squats": dict(file="14_14", t0=12.0, kind="dance", beats=8, period=1.03, about="squat bounce"),
    # one-shots. use="idle": played at random while Synth has nothing to do; t0 / t1 None = the active part (max 8 s)
    "explain": dict(file="18_08", t0=9.8, t1=14.2, kind="shot", use="talk", about="explaining with hand gestures"),
    "stretch": dict(file="56_07", t0=2.0, t1=6.6, kind="shot", use="idle", about="yawn and stretch"),
    "wait": dict(file="40_10", t0=0.0, t1=6.5, kind="shot", use="idle", about="waiting for a bus, fidgeting"),
    "fidget": dict(file="137_28", t0=0.0, t1=5.0, kind="shot", use="idle", about="waiting, shifting about"),
    "laugh": dict(file="13_14", t0=0.0, t1=6.5, kind="shot", use="idle", about="laughing"),
    "bow": dict(file="111_02", t0=None, t1=None, kind="shot", use="idle", about="a bow"),
    "peekaboo": dict(file="141_18", t0=None, t1=None, kind="shot", use="idle", about="peek-a-boo"),
    "teapot": dict(file="29_03", t0=None, t1=None, kind="shot", use="idle", about="I'm a little teapot"),
    "happy": dict(file="79_69", t0=None, t1=None, kind="shot", use="idle", about="very happy"),
}
# Tried and dropped: 60_01 salsa (travels 290 mm, spins), 15_12 @42 s (not a dance), 77_01 looking around (crouches,
# falls over), 74_12 thinker (sits on nothing), 111_25 shrug (too small to read).


# -- small rotation helpers (arrays of shape (..., 3, 3)) --------------------------------------------------------------
def rot(axis: str, a) -> np.ndarray:
    a = np.asarray(a, float)
    c, s, o, z = np.cos(a), np.sin(a), np.ones_like(a), np.zeros_like(a)
    m = {"x": [[o, z, z], [z, c, -s], [z, s, c]], "y": [[c, z, s], [z, o, z], [-s, z, c]],
         "z": [[c, -s, z], [s, c, z], [z, z, o]]}[axis]
    return np.stack([np.stack(r, -1) for r in m], -2)


def euler_yxz(e) -> np.ndarray:
    """Godot's Node3D.rotation: M = Ry . Rx . Rz, degrees in (x, y, z) order."""
    e = D(np.asarray(e, float))
    return rot("y", e[..., 1]) @ rot("x", e[..., 0]) @ rot("z", e[..., 2])


def to_euler_yxz(m: np.ndarray) -> np.ndarray:
    x = np.arcsin(np.clip(-m[..., 1, 2], -1, 1))
    y = np.arctan2(m[..., 0, 2], m[..., 2, 2])
    z = np.arctan2(m[..., 1, 0], m[..., 1, 1])
    return np.degrees(np.stack([x, y, z], -1))


def between(a, b) -> np.ndarray:
    """Smallest rotation taking unit vector a onto b."""
    a, b = np.asarray(a, float) / np.linalg.norm(a), np.asarray(b, float) / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


def scale_rot(m: np.ndarray, f: float) -> np.ndarray:
    """The rotation m with its angle multiplied by f (axis kept)."""
    ang = np.arccos(np.clip((np.trace(m) - 1) / 2, -1, 1))
    if ang < 1e-6:
        return np.eye(3)
    ax = np.array([m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]]) / (2 * np.sin(ang))
    k = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    a = ang * f
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


# -- BVH -----------------------------------------------------------------------------------------------------------
class Bvh:
    def __init__(self, path: Path):
        tok = path.read_text().split()
        self.names, self.parent, self.offset, self.chan = [], [], [], []
        stack, i = [], 0
        while tok[i] != "MOTION":
            t = tok[i]
            if t in ("ROOT", "JOINT", "End"):
                name = tok[i + 1] if t != "End" else self.names[stack[-1]] + "_end"
                self.names.append(name)
                self.parent.append(stack[-1] if stack else -1)
                self.offset.append(np.zeros(3))
                self.chan.append([])
                i += 2
            elif t == "{":
                stack.append(len(self.names) - 1)
                i += 1
            elif t == "}":
                stack.pop()
                i += 1
            elif t == "OFFSET":
                self.offset[stack[-1]] = np.array([float(v) for v in tok[i + 1:i + 4]])
                i += 4
            elif t == "CHANNELS":
                n = int(tok[i + 1])
                self.chan[stack[-1]] = tok[i + 2:i + 2 + n]
                i += 2 + n
            else:
                i += 1
        n = int(tok[i + 2])
        self.dt = float(tok[i + 5])
        self.data = np.array(tok[i + 6:], float).reshape(n, -1)
        self.index = {n: k for k, n in enumerate(self.names)}

    def fk(self, step: int = 4, t0: float = 0.0, t1: float = 1e9):
        """World rotations G[j] (F,3,3) and positions P[j] (F,3) at every `step`-th frame of [t0, t1] s."""
        data = self.data[int(t0 / self.dt):int(t1 / self.dt) + 1:step]
        f = len(data)
        g, p, col = {}, {}, 0
        for j, name in enumerate(self.names):
            r, pos = np.broadcast_to(np.eye(3), (f, 3, 3)), None
            for c in self.chan[j]:
                v = data[:, col]
                col += 1
                if c.endswith("rotation"):
                    r = r @ rot(c[0].lower(), D(v))
                else:
                    pos = np.zeros((f, 3)) if pos is None else pos
                    pos[:, "XYZ".index(c[0])] = v
            par = self.parent[j]
            if par < 0:
                g[name], p[name] = r, pos + self.offset[j]
            else:
                pn = self.names[par]
                g[name] = g[pn] @ r
                p[name] = p[pn] + g[pn] @ self.offset[j]
        return self.dt * step, g, p

    def bone_dir(self, name: str, child: str) -> np.ndarray:
        v = self.offset[self.index[child]]
        return v / np.linalg.norm(v)


# -- Synth's rig (from assets/robot/synth.glb; mm, degrees) -----------------------------------------------------------
# joint: (parent, Z tilt of the mesh node between the parent joint and this one, position in that tilted frame,
#         rest Euler of the joint node)
RIG = {
    "pelvis": (None, 0, (0, 304, 0), (0, 0, 0)),
    "torso": ("pelvis", 0, (0, 45, 0), (0, 0, 0)),
    "neck_ball": ("torso", 0, (0, 249, 0), (0, 0, 0)),
    "shoulder_R": ("torso", 0, (140, 186, 0), (0, 0, 0)),
    "elbow_ball_R": ("shoulder_R", 20, (0, -112, 0), (0, 0, -20)),
    "wrist_ball_R": ("elbow_ball_R", 12, (0, -109, 0), (0, 0, -12)),
    "shoulder_L": ("torso", 0, (-140, 186, 0), (0, 0, 0)),
    "elbow_ball_L": ("shoulder_L", -20, (0, -112, 0), (0, 0, 20)),
    "wrist_ball_L": ("elbow_ball_L", -12, (0, -109, 0), (0, 0, 12)),
    "hip_ball_R": ("pelvis", 0, (78.5, 0, 0), (0, 0, 0)),
    "knee_R": ("hip_ball_R", 0, (0, -114, 0), (0, 0, 0)),
    "ankle_ball_R": ("knee_R", 0, (0, -115, 0), (0, 0, 0)),
    "hip_ball_L": ("pelvis", 0, (-78.5, 0, 0), (0, 0, 0)),
    "knee_L": ("hip_ball_L", 0, (0, -114, 0), (0, 0, 0)),
    "ankle_ball_L": ("knee_L", 0, (0, -115, 0), (0, 0, 0)),
}
ORDER = list(RIG)
# Synth joint <- (mocap bone, its child that gives the bone direction or None, Synth segment direction in the joint's
# own frame at rest or None). With None the reference is rest <-> rest.
MAP = {
    "pelvis": ("Hips", None, None), "torso": ("Spine1", None, None), "neck_ball": ("Head", None, None),
    "shoulder_R": ("LeftArm", "LeftForeArm", "upper"), "elbow_ball_R": ("LeftForeArm", "LeftHand", "fore"),
    "wrist_ball_R": ("LeftHand", "LeftHandIndex1", "down"),
    "shoulder_L": ("RightArm", "RightForeArm", "upper"), "elbow_ball_L": ("RightForeArm", "RightHand", "fore"),
    "wrist_ball_L": ("RightHand", "RightHandIndex1", "down"),
    "hip_ball_R": ("LeftUpLeg", "LeftLeg", "down"), "knee_R": ("LeftLeg", "LeftFoot", "down"),
    "ankle_ball_R": ("LeftFoot", None, None),
    "hip_ball_L": ("RightUpLeg", "RightLeg", "down"), "knee_L": ("RightLeg", "RightFoot", "down"),
    "ankle_ball_L": ("RightFoot", None, None),
}
SOLE = [(x, -75.0, z) for x in (-62, 62) for z in (-62, 142)]      # sole corners in the ankle frame
HANG = {"shoulder": 20.0, "elbow_ball": 12.0}                       # Synth's rest tilt of the upper arm / forearm
TURN_MAX = 40.0                                                     # degrees the body may turn away from the camera
LEAN = 0.7                                                          # share of the hips' lean that is kept
HEAD_FOLLOW = 0.5                                                   # the face stays on the camera: half the head turn
LEG_MM = 229.0                                                      # hip to ankle


def seg_dir(j: str, kind: str) -> np.ndarray:
    """Direction of the rigid segment that hangs off joint j, in j's frame at rest."""
    if kind == "down":
        return np.array([0.0, -1.0, 0.0])
    side = 1 if j.endswith("_R") else -1
    tilt = 20 if kind == "upper" else 12                            # the upper arm / forearm mesh tilt
    return rot("z", D(side * tilt)) @ np.array([0.0, -1.0, 0.0])


def fk(pose: dict) -> dict:
    """World frames {joint: (M 3x3, p mm)} for keyed offsets pose = {joint: (rot xyz deg, pos xyz mm)}."""
    w = {}
    for j in ORDER:
        par, tilt, pos, base = RIG[j]
        r, t = pose.get(j, ((0, 0, 0), (0, 0, 0)))
        pm, pp = (np.eye(3), np.zeros(3)) if par is None else w[par]
        pm = pm @ rot("z", D(tilt))
        w[j] = (pm @ euler_yxz(np.asarray(base, float) + np.asarray(r, float)),
                pp + pm @ (np.asarray(pos, float) + np.asarray(t, float)))
    return w


# -- collision proxies (the right-arm model of pose_check.py, both sides) ------------------------------------------------
HELMET_C, HELMET_HALF, HELMET_R = np.array([0, 204.0, 0]), np.array([198.5, 197.5, 200.5]), 95.0   # neck_ball frame
EAR_LO, EAR_HI = np.array([148.0, 98, -88]), np.array([237.0, 272, 88])                            # right ear pod, neck frame
TORSO_LO, TORSO_HI = -49.0, 241.0                                                                   # torso frame y


def sdf_box(q: np.ndarray, r: float = 0.0) -> float:
    return float(np.linalg.norm(np.maximum(q, 0)) + min(q.max(), 0) - r)


def arm_points(w: dict, side: str) -> list:
    """(point, radius, tests) for one arm: tests is a string of h (helmet + ears) and t (torso)."""
    sh, el, wr = w["shoulder_" + side][1], w["elbow_ball_" + side][1], w["wrist_ball_" + side]
    pts = [(el, 46, "ht"), (wr[1], 34, "ht")]
    pts += [(sh + k * (el - sh), 50, "h") for k in (0.5, 0.75)]
    pts += [(el + k * (wr[1] - el), 52, "ht") for k in (0.25, 0.5, 0.75)]
    pts += [(wr[1] + wr[0] @ np.array([x, y, z]), 0, "ht") for x in (-22, 22) for y in (-73, -7) for z in (-36, 36)]
    pts += [(wr[1] + wr[0] @ np.array([0, -111.5, z]), 10.5, "ht") for z in (-23, 0, 23)]          # finger caps
    return pts


def clearance(w: dict, side: str) -> float:
    """Smallest gap (mm) between one arm and the helmet, the ear pods and the torso; negative = inside."""
    hm, hp = w["neck_ball"]
    tm, tp = w["torso"]
    worst = 1e9
    for p, r, tests in arm_points(w, side):
        if "h" in tests:
            q = hm.T @ (p - hp)
            worst = min(worst, sdf_box(np.abs(q - HELMET_C) - (HELMET_HALF - HELMET_R), HELMET_R) - r)
            qa = np.array([abs(q[0]), q[1], q[2]])
            worst = min(worst, sdf_box(np.maximum(EAR_LO - qa, qa - EAR_HI)) - r)
        if "t" in tests:
            q = tm.T @ (p - tp)
            d_xz = sdf_box(np.abs(q[[0, 2]]) - np.array([118 - 70, 115 - 70]), 70)
            worst = min(worst, max(d_xz, TORSO_LO - q[1], q[1] - TORSO_HI) - r)
    return worst


def free_arm(pose: dict, side: str, margin: float = 6.0) -> tuple[dict, float, float]:
    """Nearest arm pose (shoulder + elbow angles) with at least `margin` mm clearance. Returns (pose, before, after)."""
    before = clearance(fk(pose), side)
    if before >= margin:
        return pose, before, before
    js = ["shoulder_" + side, "elbow_ball_" + side]
    q0 = np.concatenate([np.asarray(pose[j][0], float) for j in js])

    def put(q):
        p = dict(pose)
        for k, j in enumerate(js):
            p[j] = (tuple(q[3 * k:3 * k + 3]), pose[j][1])
        return p

    def cost(q):
        c = clearance(fk(put(q)), side)
        return float(np.sum((q - q0) ** 2) * 0.02 + 40 * max(0.0, margin - c) ** 2)

    q, c, step = q0.copy(), cost(q0), 16.0
    while step > 0.4:
        better = False
        for i in range(len(q)):
            for d in (-step, step):
                q2 = q.copy()
                q2[i] += d
                c2 = cost(q2)
                if c2 < c - 1e-9:
                    q, c, better = q2, c2, True
        if not better:
            step /= 2
    if clearance(fk(put(q)), side) < margin - 0.5:                   # stuck (a hand on the face): back off towards
        for s in np.linspace(0.9, 0.0, 10):                          # the rest pose, which is clear, then settle again
            if clearance(fk(put(q0 * s)), side) >= margin:
                q, step = q0 * s, 4.0
                c = cost(q)
                while step > 0.4:
                    better = False
                    for i in range(len(q)):
                        for d in (-step, step):
                            q2 = q.copy()
                            q2[i] += d
                            c2 = cost(q2)
                            if c2 < c - 1e-9 and clearance(fk(put(q2)), side) >= margin - 0.5:
                                q, c, better = q2, c2, True
                    if not better:
                        step /= 2
                break
    out = put(q)
    return out, before, clearance(fk(out), side)


# -- retarget ----------------------------------------------------------------------------------------------------------
class Motion:
    """A window of a BVH file on Synth's joints: world rotations per joint and frame (30 fps), facing +Z on
    average. Times given to the methods are source seconds; `self.t0` is where the window starts."""

    def __init__(self, bvh: Bvh, t0: float = 0.0, t1: float = 1e9, face: float | None = None):
        self.t0 = int(max(t0, 0.0) / bvh.dt) * bvh.dt
        self.dt, g, p = bvh.fk(4, self.t0, t1)
        self.n = len(g["Hips"])
        # Facing: Synth dances for the camera. The body's heading is measured against the heading at source time
        # `face` (the median heading without it), turns are squeezed into +-TURN_MAX, and the lean of the hips is
        # scaled by LEAN: the whole body is rotated rigidly per frame, so the pose itself is untouched.
        fwd = g["Hips"] @ np.array([0.0, 0, 1])
        head = np.unwrap(np.arctan2(fwd[:, 0], fwd[:, 2]))
        ref_f = None if face is None else int(np.clip(round((face - self.t0) / self.dt), 0, self.n - 1))
        dev = head - (np.median(head) if ref_f is None else head[ref_f])
        want = D(TURN_MAX) * np.tanh(dev / D(TURN_MAX))
        fix = np.empty((self.n, 3, 3))
        for f in range(self.n):
            tilt = rot("y", -head[f]) @ g["Hips"][f]                # the hips with their heading taken out
            fix[f] = rot("y", want[f]) @ scale_rot(tilt, LEAN) @ g["Hips"][f].T
        self.world = {}
        for j, (bone, child, kind) in MAP.items():
            ref = np.eye(3) if child is None else between(seg_dir(j, kind), bvh.bone_dir(bone, child))
            self.world[j] = fix @ g[bone] @ ref
        yaw = rot("y", -(np.median(head) if ref_f is None else head[ref_f]))   # for the hip travel below
        # root: height and drift in Synth mm, feet: the lower sole of the source above its floor
        leg = np.linalg.norm(bvh.offset[bvh.index["LeftLeg"]]) + np.linalg.norm(bvh.offset[bvh.index["LeftFoot"]])
        self.scale = LEG_MM / leg
        hips = (p["Hips"] @ yaw.T) * self.scale
        self.sway = hips[:, [0, 2]] - np.median(hips[:, [0, 2]], 0)
        low = np.minimum.reduce([p[b][:, 1] for b in ("LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase")])
        self.lift = (low - np.percentile(low, 5)).clip(0) * self.scale
        # how fast the pose changes (deg/s summed over the joints): minima are the poses a dancer hits
        sp = np.zeros(self.n)
        for j in ORDER:
            rel = np.einsum("fji,fjk->fik", self.world[j][:-1], self.world[j][1:])
            ang = np.degrees(np.arccos(np.clip((np.trace(rel, axis1=1, axis2=2) - 1) / 2, -1, 1)))
            sp[1:] += ang / self.dt
        self.speed = np.convolve(sp, np.ones(5) / 5, "same")

    def frame(self, t: float) -> int:
        return int(np.clip(round((t - self.t0) / self.dt), 0, self.n - 1))

    def pose(self, t: float) -> dict:
        """Keyed offsets {joint: (rot deg, pos mm)} at source time t (nearest frame), feet on the floor."""
        f = self.frame(t)
        w, out = {}, {}
        for j in ORDER:
            par, tilt, _, base = RIG[j]
            m = self.world[j][f]
            if j == "neck_ball":                                    # head relative to the torso, damped
                m = w["torso"] @ scale_rot(w["torso"].T @ m, HEAD_FOLLOW)
            elif j[:-2] in HANG:                                     # a hanging human arm = Synth's rest arm, which
                side = 1 if j.endswith("_R") else -1                 # stands 20 deg off the body, not straight down
                up = self.world["shoulder" + j[-2:]][f] @ seg_dir("shoulder" + j[-2:], "upper")
                down = w["torso"] @ np.array([0.0, -1.0, 0.0])
                hang = np.clip(1 - np.degrees(np.arccos(np.clip(up @ down, -1, 1))) / 60, 0, 1)
                m = w["torso"] @ rot("z", D(side * HANG[j[:-2]] * hang)) @ w["torso"].T @ m
            w[j] = m
            pm = np.eye(3) if par is None else w[par] @ rot("z", D(tilt))
            out[j] = (tuple(to_euler_yxz(pm.T @ m) - np.asarray(base, float)), (0.0, 0.0, 0.0))
        sway = np.clip(self.sway[f] * 0.5, -60, 60)
        out["pelvis"] = (out["pelvis"][0], (float(sway[0]), 0.0, float(sway[1])))
        return ground(out, float(self.lift[f]))


def ground(pose: dict, lift: float = 0.0) -> dict:
    """Move the pelvis up or down so the lowest sole corner is `lift` mm above the floor."""
    w = fk(pose)
    low = min((w[a][1] + w[a][0] @ np.array(c))[1] for a in ("ankle_ball_L", "ankle_ball_R") for c in SOLE)
    r, p = pose["pelvis"]
    out = dict(pose)
    out["pelvis"] = (r, (p[0], p[1] + lift - low, p[2]))
    return out


def tempo(m: Motion, lo: float = 0.3, hi: float = 0.9) -> list:
    """Beat-period candidates (s) from the autocorrelation of the pose speed, strongest first."""
    s = m.speed - m.speed.mean()
    ac = np.correlate(s, s, "full")[len(s) - 1:]
    ac /= ac[0]
    lags = np.arange(len(ac)) * m.dt
    peaks = [(ac[i], lags[i]) for i in range(1, len(ac) - 1)
             if lo <= lags[i] <= hi and ac[i] > ac[i - 1] and ac[i] >= ac[i + 1]]
    return [(round(float(l), 3), round(float(a), 2)) for a, l in sorted(peaks, reverse=True)[:4]]


def scan(m: Motion, win: float = 6.0, step: float = 3.0) -> list:
    """Where the dances are in a long take: per window the pose speed, how far the hips turn and travel, the highest
    foot lift, and the strongest beat period with its strength (0..1). Good loops: strength > 0.5, sway < 80 mm."""
    yaw = np.degrees(np.unwrap(np.arctan2(m.world["pelvis"][:, 0, 2], m.world["pelvis"][:, 2, 2])))
    w, rows = int(win / m.dt), []
    for f in range(0, max(1, m.n - w), int(step / m.dt)):
        s = m.speed[f:f + w] - m.speed[f:f + w].mean()
        ac = np.correlate(s, s, "full")[len(s) - 1:]
        ac = ac / max(ac[0], 1e-9)
        lags = np.arange(len(ac)) * m.dt
        pk = sorted(((ac[i], lags[i]) for i in range(1, len(ac) - 1)
                     if 0.25 <= lags[i] <= 1.2 and ac[i] > ac[i - 1] and ac[i] >= ac[i + 1]), reverse=True)[:2]
        rows.append(dict(t=round(m.t0 + f * m.dt, 1), speed=int(m.speed[f:f + w].mean()),
                         yaw=int(yaw[f:f + w].max() - yaw[f:f + w].min()),
                         sway=int(np.ptp(m.sway[f:f + w], 0).max()), lift=int(m.lift[f:f + w].max()),
                         periods=[(round(float(l), 2), round(float(a), 2)) for a, l in pk]))
    return rows


def near(prev: np.ndarray, e: np.ndarray) -> np.ndarray:
    """The Euler triple equivalent to e that is closest to prev (360 wraps and the YXZ flip)."""
    best = None
    for cand in (e, np.array([180 - e[0], e[1] + 180, e[2] + 180])):
        c = cand + 360 * np.round((prev - cand) / 360)
        d = float(np.abs(c - prev).sum())
        if best is None or d < best[0]:
            best = (d, c)
    return best[1]


def build(name: str, spec: dict, hold: float = 0.5, dead: float = 3.0, margin: float = 6.0) -> tuple[dict, dict]:
    """One clip. hold = share of every key interval spent standing still (0 = smooth, 1 = jump); dead = degrees a
    joint must change to move at all (robots do not drift)."""
    bvh = Bvh(MOCAP / (spec["file"] + ".bvh"))
    if spec["kind"] == "dance":
        period, beats = spec["period"], spec["beats"]
        half, span = period / 2, spec["beats"] * spec["period"]
        m = Motion(bvh, spec["t0"] - period - 0.5, spec["t0"] + span + period + 0.5, face=spec["t0"])
    elif spec["t0"] is None:                                         # the active part of the take, at most 8 s
        m = Motion(bvh)
        busy = np.flatnonzero(m.speed > 0.25 * np.percentile(m.speed, 90))
        a0 = max(0.0, busy[0] * m.dt - 0.3) if len(busy) else 0.0
        a1 = min(m.n * m.dt - 0.1, busy[-1] * m.dt + 0.3) if len(busy) else m.n * m.dt
        spec = dict(spec, t0=a0, t1=min(a1, a0 + 8.0))
    else:
        m = Motion(bvh, spec["t0"] - 0.5, spec["t1"] + 0.5)
    rep = {"source": spec["file"], "about": spec["about"], "scale": round(m.scale, 2)}
    if spec["kind"] == "dance":
        # the window: start on a hit (slow pose), and where the pose `beats` later is closest (a clean loop)
        best = None
        for t0 in np.arange(spec["t0"] - period, spec["t0"] + period, m.dt):
            f = m.frame(t0)
            grid = np.array([m.frame(t0 + k * half) for k in range(beats * 2)])
            f1 = m.frame(t0 + span)
            gap = sum(np.degrees(np.arccos(np.clip((np.trace(m.world[j][f].T @ m.world[j][f1]) - 1) / 2, -1, 1)))
                      for j in ORDER)
            score = m.speed[grid].mean() / m.speed.mean() + gap / 200
            if best is None or score < best[0]:
                best = (score, t0, gap)
        _, t0, gap = best
        src = [t0 + k * half for k in range(beats * 2)]
        out_t = [k * 0.25 for k in range(beats * 2)]
        length = beats * 0.5
        rep.update(period=round(period, 3), bpm=round(60 / period, 1), t0=round(t0, 2), loop_gap_deg=round(gap))
    else:
        t0, t1 = spec["t0"], spec["t1"]
        f0, f1 = m.frame(t0), m.frame(t1)
        mins = [f for f in range(f0 + 1, f1) if m.speed[f] <= m.speed[f - 1] and m.speed[f] < m.speed[f + 1]]
        keys, last = [], f0 - 99
        for f in sorted(mins, key=lambda f: m.speed[f]):            # the stillest poses first, at least 0.3 s apart
            if all(abs(f - k) * m.dt >= 0.3 for k in keys):
                keys.append(f)
        keys = sorted(keys)
        filled = []
        for a, b in zip([f0] + keys, keys + [f1]):                   # no gap longer than 0.7 s
            n = int(np.ceil((b - a) * m.dt / 0.7))
            filled += [a + (b - a) * i // n for i in range(1, n + 1)]
        src = [m.t0 + f * m.dt for f in filled[:-1]]
        out_t = [0.4 + t - t0 for t in src]
        length = out_t[-1] + 0.5
        rep.update(t0=round(t0, 2), t1=round(t1, 2))
    poses = [m.pose(t) for t in src]
    fixed, worst_before, worst_after = 0, 1e9, 1e9
    for i, p in enumerate(poses):
        for side in "LR":
            p, b, a = free_arm(p, side, margin)
            fixed += b < margin
            worst_before, worst_after = min(worst_before, b), min(worst_after, a)
        poses[i] = ground(p, 0.0) if spec["kind"] == "shot" else p
    rep.update(keys=len(poses), length=round(length, 2), arm_fixes=fixed, clearance_before=round(worst_before),
               clearance_after=round(worst_after))
    # tracks: Euler made continuous, dead band, then (t, pose) -> hold + snap keys
    tracks = {}
    for j in ORDER:
        prev, held = np.zeros(3), None
        rows = []
        for p in poses:
            e = near(prev, np.asarray(p[j][0], float))
            prev = e
            if held is None or np.abs(e - held).max() >= dead:
                held = e
            rows.append(held.copy())
        rows = np.array(rows)
        if np.abs(rows).max() < dead:
            continue
        tracks[j + "/rot"] = rows
    tracks["pelvis/pos"] = np.array([p["pelvis"][1] for p in poses])
    clip = {"len": round(length, 3), "tracks": {}, "about": spec["about"], "source": "CMU mocap " + spec["file"]}
    busy = m.speed[m.frame(src[0]):m.frame(src[-1]) + 1].mean()     # how lively the source is, 0..1
    clip["energy"] = spec.get("energy", round(float(np.clip((busy - 800) / 2500, 0, 1)), 2))  # spec may override
    if spec["kind"] == "dance":
        clip.update(loop=True, kind="dance", bpm=round(60 / spec["period"], 1), auto=spec.get("auto", True))
    else:
        clip["kind"] = spec.get("use", "idle")
    for tr, rows in tracks.items():
        ks = []
        if spec["kind"] == "shot":
            ks.append([0.0, 0.0, 0.0, 0.0])
        for i, (t, v) in enumerate(zip(out_t, rows)):
            if i > 0 or spec["kind"] == "shot":
                t_prev = out_t[i - 1] if i > 0 else 0.0
                v_prev = rows[i - 1] if i > 0 else np.zeros(3)
                stay = t_prev + (t - t_prev) * hold
                if stay > t_prev + 1e-3 and stay < t - 1e-3:
                    ks.append([round(stay, 3)] + [round(float(x), 1) for x in v_prev])
            ks.append([round(t, 3)] + [round(float(x), 1) for x in v])
        if spec["kind"] == "dance":                                 # back to the first pose at the loop point
            stay = out_t[-1] + (length - out_t[-1]) * hold
            ks.append([round(stay, 3)] + [round(float(x), 1) for x in rows[-1]])
            first = near(rows[-1], rows[0]) if tr.endswith("/rot") else rows[0]
            ks.append([round(length, 3)] + [round(float(x), 1) for x in first])
            rep.setdefault("loop_turn", {})
            if tr.endswith("/rot") and np.abs(first - rows[0]).max() > 1:
                rep["loop_turn"][tr] = [round(float(x)) for x in first - rows[0]]
        else:
            ks.append([round(out_t[-1] + 0.15, 3)] + [round(float(x), 1) for x in rows[-1]])
            ks.append([round(length, 3), 0.0, 0.0, 0.0])
        clip["tracks"][tr] = ks
    return clip, rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["fetch", "info", "scan", "build"])
    ap.add_argument("names", nargs="*")
    ap.add_argument("--hold", type=float, default=0.5)
    ap.add_argument("--dead", type=float, default=3.0)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    if a.cmd == "fetch":
        MOCAP.mkdir(exist_ok=True)
        for f in sorted({c["file"] for c in CLIPS.values()} | set(a.names)):
            dst = MOCAP / (f + ".bvh")
            if not dst.exists():
                url = MIRROR.format(sub=int(f.split("_")[0]), name=f)
                print("fetching", url)
                dst.write_bytes(urllib.request.urlopen(url, timeout=120).read())
        return
    if a.cmd == "scan":                                              # scan FILE...: find the dance segments
        for f in a.names:
            print(f)
            for r in scan(Motion(Bvh(MOCAP / (f + ".bvh")))):
                print("  t %6.1f  speed %5d  turn %4d  sway %4d  lift %3d  periods %s" % (
                    r["t"], r["speed"], r["yaw"], r["sway"], r["lift"], r["periods"]))
        return
    if a.cmd == "info":
        for f in a.names:
            b = Bvh(MOCAP / (f + ".bvh"))
            m = Motion(b)                                            # whole file: slow for the long takes
            print(f"{f}: {len(b.data)} frames, {len(b.data) * b.dt:.1f} s, {len(b.names)} bones, scale {m.scale:.2f} mm/unit")
            print("  beat period candidates (s, strength):", tempo(m))
        return
    out = Path(a.out)
    clips = json.loads(out.read_text()) if out.exists() and a.names else {}
    for name in a.names or CLIPS:
        clip, rep = build(name, CLIPS[name], a.hold, a.dead)
        clips[name] = clip
        print(name, json.dumps(rep, default=float))
    out.write_text(json.dumps(clips, separators=(",", ":")) + "\n")
    print("wrote", out, f"({out.stat().st_size // 1024} kB, {len(clips)} clips)")


if __name__ == "__main__":
    sys.exit(main())
