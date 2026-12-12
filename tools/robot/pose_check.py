"""Pose tools for the robot's right arm: a numpy forward-kinematics model (solve a hand target), and a Godot
box check of any pose (`--aabb`). Hand-derived Euler poses kept failing (R3, 2026-12-12); this is what fixed the
thinking pose. Run from tools/robot with its venv (numpy):

  python pose_check.py solve 178 578 150          # arm angles that put the middle fingertip there (mm, fingers up)
  python pose_check.py check '[["a", {"shoulder_R": [13, -23, 9], "elbow_ball_R": [-96, 45, 0]}]]'   # Godot boxes

Chain (mm, rest): torso (0,349,0) -> shoulder_R (140,186,0) -> upper_arm_R rot Z +20 -> elbow_ball_R (0,-112,0) rot Z -20
-> forearm_R rot Z +12 -> wrist_ball_R (0,-109,0) rot Z -12 -> hand_R (box x +-22, y -73..-7, z +-36) -> fingers at
(0,-68, +-23/0) length 54, thumb (6,-44,38) pitched 35. Godot Euler YXZ: parent = T * Ry * Rx * Rz. Keyed clip values
are added to the rest rotations. Body faces +Z; the camera sits at +Z, so the _R arm is on the viewer's right.
"""
import json, re, subprocess, sys
from pathlib import Path
import numpy as np

D = np.deg2rad

def Rx(a): c, s = np.cos(a), np.sin(a); return np.array([[1,0,0],[0,c,-s],[0,s,c]])
def Ry(a): c, s = np.cos(a), np.sin(a); return np.array([[c,0,s],[0,1,0],[-s,0,c]])
def Rz(a): c, s = np.cos(a), np.sin(a); return np.array([[c,-s,0],[s,c,0],[0,0,1]])
def R(e): x, y, z = D(np.asarray(e, float)); return Ry(y) @ Rx(x) @ Rz(z)

class F:
    def __init__(self, M=np.eye(3), p=np.zeros(3)): self.M, self.p = M, np.asarray(p, float)
    def child(self, pos, rot): return F(self.M @ R(rot), self.p + self.M @ np.asarray(pos, float))
    def pt(self, v): return self.p + self.M @ np.asarray(v, float)
    def box(self, lo, hi):
        cs = np.array([self.pt((x, y, z)) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        return cs.min(0), cs.max(0)

def arm(shoulder=(0,0,0), elbow=(0,0,0), wrist=(0,0,0), torso=(0,-6,0), neck=None):
    """Returns frames and boxes for the right arm; rotations are the keyed offsets (degrees)."""
    pelvis = F().child((0, 304, 0), (0, 0, 0))
    tor = pelvis.child((0, 45, 0), torso)
    sh = tor.child((140, 186, 0), shoulder)
    ua = sh.child((0, 0, 0), (0, 0, 20))
    el = ua.child((0, -112, 0), (0, 0, -20) + np.asarray(elbow, float))
    fa = el.child((0, 0, 0), (0, 0, 12))
    wr = fa.child((0, -109, 0), (0, 0, -12) + np.asarray(wrist, float))
    hand = wr.child((0, 0, 0), (0, 0, 0))
    fingers = [hand.child((0, -68, z), (0, 0, 0)) for z in (23, 0, -23)]
    thumb = hand.child((6, -44, 38), (35, 0, 0))
    out = dict(shoulder=sh.p, elbow=el.p, wrist=wr.p, hand=hand, fa=fa, ua=ua,
               tip=fingers[1].pt((0, -54, 0)), tips=[f.pt((0, -54, 0)) for f in fingers],
               caps=[f.pt((0, -43.5, 0)) for f in fingers] + [thumb.pt((0, -32.5, 0))],   # capsule end-sphere centres
               hand_corners=[hand.pt((x, y, z)) for x in (-22, 22) for y in (-73, -7) for z in (-36, 36)],
               hand_box=hand.box((-22, -73, -36), (22, -7, 36)),
               fa_box=fa.box((-52.5, -121, -52.5), (52.5, 12, 52.5)),
               finger_boxes=[f.box((-10.5, -54, -10.5), (10.5, 0, 10.5)) for f in fingers],
               thumb_box=thumb.box((-9.5, -42, -9.5), (9.5, 0, 9.5)),
               up=hand.M @ np.array([0, -1, 0]))       # direction the fingers point
    return out


G = "C:/Source/Home/Avatar/tools/godot/Godot_v4.8-stable_win64_console.exe"
GLB = "C:/Source/Home/Avatar/assets/robot/synth.glb"
OUT = Path(__file__).parent / "poses"; OUT.mkdir(exist_ok=True)
V = re.compile(r"\(([-\d.e]+), ([-\d.e]+), ([-\d.e]+)\)")

def run(pose: dict, name: str, extra=()):
    ps = ";".join(f"{j}:{v[0]},{v[1]},{v[2]}" for j, v in pose.items())
    cmd = [G, "--path", "C:/Source/Home/Avatar/app/robot", "--", f"--glb={GLB}", f"--screenshot={OUT/name}.png",
           "--state=idle", "--aabb", "--windowed", "--no-top", f"--pose={ps}", *extra]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
    boxes, joints = {}, {}
    for line in r.stdout.splitlines():
        if line.startswith("robot: aabb"):
            n = line.split()[2]; a, b = V.findall(line)
            boxes[n] = (tuple(map(float, a)), tuple(map(float, b)))
        elif line.startswith("robot: joint") and "world" in line:
            n = line.split()[2]; joints[n] = tuple(map(float, V.findall(line)[0]))
    return boxes, joints

def overlap(a, b):
    """positive = penetration depth (min over axes) of the two boxes; negative = gap."""
    d = [min(a[1][i], b[1][i]) - max(a[0][i], b[0][i]) for i in range(3)]
    return min(d)

HAND = ["hand_R", "finger_R0", "finger_R1", "finger_R2", "thumb_R", "wrist_ball_R"]
ARM = HAND + ["forearm_R", "elbow_ball_R"]
STATIC = ["head", "ear_R", "screen_bezel", "screen", "torso", "neck", "neck_ball", "lamp_bezel", "belt", "pelvis", "shoulder_ball_L", "upper_arm_L"]

def score(boxes):
    hits = []
    for p in ARM:
        for s in STATIC:
            o = overlap(boxes[p], boxes[s])
            if o > 0:
                hits.append(f"{p}~{s}:{o:.0f}")
    f = [boxes[k] for k in ("finger_R0", "finger_R1", "finger_R2")]
    ftop = max(b[1][1] for b in f); fx = (min(b[0][0] for b in f), max(b[1][0] for b in f)); fz = (min(b[0][2] for b in f), max(b[1][2] for b in f))
    head_y = boxes["head"][0][1]
    return dict(hits=hits, ftop=round(ftop), gap=round(head_y - ftop), fx=tuple(map(round, fx)), fz=tuple(map(round, fz)), head_y=round(head_y),
                hand=tuple(map(round, boxes["hand_R"][0])) + tuple(map(round, boxes["hand_R"][1])))


HELMET_C, HELMET_HALF, HELMET_R = np.array([0, 204, 0]), np.array([198.5, 197.5, 200.5]), 95.0   # neck_ball frame, mm

def helmet(torso=(0, -6, 0), neck=(0, 0, -6)):
    """Frame of the helmet (neck_ball with the clip's torso yaw and head roll)."""
    return F().child((0, 304, 0), (0, 0, 0)).child((0, 45, 0), torso).child((0, 249, 0), neck)

def helmet_sdf(p, hf):
    """Signed distance (mm) from world point p to the helmet surface, negative inside."""
    q = np.abs(hf.M.T @ (np.asarray(p, float) - hf.p) - HELMET_C) - (HELMET_HALF - HELMET_R)
    return np.linalg.norm(np.maximum(q, 0)) + min(q.max(), 0) - HELMET_R

def corner_target(n, hf, r=10.5):
    """World point for a finger cap centre pressed on the bottom-front-right corner sphere along unit normal n."""
    c = HELMET_C + (HELMET_HALF - HELMET_R) * np.array([1, -1, 1])
    return hf.pt(c + (HELMET_R + r) * np.asarray(n, float)), hf.M @ -np.asarray(n, float)

def contact_report(q, hf):
    a = arm(shoulder=q[:3], elbow=(q[3], q[4], 0), wrist=(q[5], 0, q[6]))
    print("finger / thumb cap sdf (10.5 = touching):", [round(helmet_sdf(c, hf) , 1) for c in a["caps"]])
    print("hand box corners min sdf:", round(min(helmet_sdf(c, hf) for c in a["hand_corners"]), 1))


def torso_sdf(p):
    """Signed distance (mm) to the torso: rounded rectangle 236 x 230, corner r 70, y 299..593 (world, upright)."""
    q = np.abs(np.asarray(p, float)[[0, 2]]) - np.array([118 - 70, 115 - 70])
    d_xz = np.linalg.norm(np.maximum(q, 0)) + min(q.max(), 0) - 70
    d_y = max(299 - p[1], p[1] - 593)
    return max(d_xz, d_y)

def arm_clearance(a):
    """Smallest torso clearance (mm) of the moving arm: elbow ball r 46, forearm r 52.5 (sampled), wrist r 34, hand."""
    pts = [(a["elbow"], 46), (a["wrist"], 34)]
    for k in (0.25, 0.5, 0.75):
        pts.append((a["elbow"] + k * (a["wrist"] - a["elbow"]), 52.5))
    pts += [(c, 0) for c in a["hand_corners"]] + [(c, 10.5) for c in a["caps"]]
    return min(torso_sdf(p) - r for p, r in pts)


EAR_LO, EAR_HI = np.array([157, 692, -94]), np.array([253, 870, 85])          # right ear pod, world mm (upright)

def ear_sdf(p):
    q = np.maximum(EAR_LO - p, p - EAR_HI)
    return np.linalg.norm(np.maximum(q, 0)) + min(q.max(), 0)

def clearance(q, hf=None, torso=(0, 0, 0)):
    """Smallest clearance (mm) of the right arm against the helmet, the ear pod and the torso for keyed angles
    q = (shoulder xyz, elbow xy, wrist xz). Negative = inside something."""
    hf = hf or helmet(torso=torso, neck=(0, 0, 0))
    a = arm(shoulder=q[:3], elbow=(q[3], q[4], 0), wrist=(q[5], 0, q[6]), torso=torso)
    pts = [(a["elbow"], 46), (a["wrist"], 34)]
    for k in (0.25, 0.5, 0.75):
        pts.append((a["elbow"] + k * (a["wrist"] - a["elbow"]), 52.5))
    pts += [(c, 0) for c in a["hand_corners"]] + [(c, 10.5) for c in a["caps"]]
    worst = {"helmet": min(helmet_sdf(p, hf) - r for p, r in pts), "ear": min(ear_sdf(p) - r for p, r in pts),
             "torso": min(torso_sdf(p) - r for p, r in pts)}
    return worst, a


def solve_line(tip, direction, palm, hf, w_dir=40000, elbow_max_y=560, wrist_max=50, w_contact=6):
    """Fingertips at `tip`, fingers along `direction`, hand local +X along `palm`, palm resting on the helmet,
    arm clear of the torso."""
    TIP = np.asarray(tip, float); D1 = np.asarray(direction, float) / np.linalg.norm(direction)
    P1 = np.asarray(palm, float) / np.linalg.norm(palm)
    rng = np.random.default_rng(2)
    def cost(q):
        a = arm(shoulder=q[:3], elbow=(q[3], q[4], 0), wrist=(q[5], 0, q[6]))
        c = np.sum((a["tip"] - TIP) ** 2)
        c += w_dir * (1 - a["up"] @ D1) + 0.25 * w_dir * (1 - (a["hand"].M @ np.array([1.0, 0, 0])) @ P1)
        m = min([helmet_sdf(k, hf) for k in a["hand_corners"]] + [helmet_sdf(k, hf) - 10.5 for k in a["caps"]])
        c += 60 * max(0, -m) ** 2 + w_contact * (m - 1) ** 2           # touching, never inside the helmet
        c += 60 * max(0, 3 - arm_clearance(a)) ** 2                   # arm clear of the torso by 3 mm
        c += 2.0 * max(0, a["elbow"][1] - elbow_max_y) ** 2
        c += 0.02 * (q[4] ** 2 + q[5] ** 2 + q[6] ** 2)
        c += 20 * (max(0, abs(q[5]) - wrist_max) ** 2 + max(0, abs(q[6]) - wrist_max) ** 2)   # wrist range
        c += 20 * (max(0, q[3]) ** 2 + max(0, -150 - q[3]) ** 2)                             # elbow bends one way
        c += 20 * (max(0, abs(q[1]) - 60) ** 2 + max(0, -20 - q[2]) ** 2 + max(0, q[2] - 70) ** 2)   # shoulder range
        return c
    best = None
    for i in range(3000):
        q = np.array([rng.uniform(-120, 20), rng.uniform(-70, 70), rng.uniform(-30, 80), rng.uniform(-150, -20), rng.uniform(-80, 80), rng.uniform(-60, 60), rng.uniform(-60, 60)])
        c = cost(q)
        if best is None or c < best[0]:
            best = (c, q)
    c, q = best; step = 8.0
    while step > 0.05:
        improved = False
        for i in range(7):
            for d in (-step, step):
                q2 = q.copy(); q2[i] += d; c2 = cost(q2)
                if c2 < c:
                    c, q, improved = c2, q2, True
        if not improved:
            step /= 2
    a = arm(shoulder=q[:3], elbow=(q[3], q[4], 0), wrist=(q[5], 0, q[6]))
    np.set_printoptions(precision=2, suppress=True)
    print("cost %.1f" % c, "q", np.round(q, 1))
    print("elbow", np.round(a["elbow"]), "wrist", np.round(a["wrist"]), "tip", np.round(a["tip"]), "dir", a["up"], "palm", a["hand"].M @ np.array([1.0, 0, 0]))
    print("torso clearance %.1f" % arm_clearance(a))
    print('pose: "shoulder_R:%.0f,%.0f,%.0f;elbow_ball_R:%.0f,%.0f,0;wrist_ball_R:%.0f,0,%.0f"' % tuple(q))
    contact_report(q, hf)
    return q


def solve(target, up=(-0.15, 0.97, 0.1), point="tip", hf=None, palm=None):
    """Angles (shoulder xyz, elbow xy, wrist xz) that put the middle fingertip at target with the fingers along `up`."""
    TARGET = np.asarray(target, float); UP = np.asarray(up, float); UP /= np.linalg.norm(UP)
    rng = np.random.default_rng(1)
    def cost(q):
        sx, sy, sz, ex, ey, wx, wz = q
        a = arm(shoulder=(sx, sy, sz), elbow=(ex, ey, 0), wrist=(wx, 0, wz))
        if point == "hand":                                  # palm resting on the helmet: contact, never inside
            c = 0.3 * np.sum((a["hand"].pt((0, -40, 0)) - TARGET) ** 2)
            m = min(helmet_sdf(k, hf) for k in a["hand_corners"] + a["caps"])
            c += 60 * max(0, -m) ** 2 + 6 * (m - 1) ** 2
        else:
            c = np.sum(((a["tip"] if point == "tip" else a["caps"][1]) - TARGET) ** 2)
        c += 40000 * (1 - a["up"] @ UP)                      # fingers pointing up
        if palm is not None:                                 # keep the palm facing this way (hand local +X)
            c += 40000 * (1 - (a["hand"].M @ np.array([1.0, 0, 0])) @ palm)
        c += 2.0 * max(0, a["elbow"][1] - 480) ** 2          # elbow stays low
        c += 2.0 * max(0, 127 - a["elbow"][0]) ** 2          # elbow outside the torso side
        lo, hi = a["hand_box"]; 
        c += 2.0 * max(0, min(127 - lo[0], 115 - lo[2])) ** 2  # hand clear of the torso box
        lo, hi = a["fa_box"]
        c += 0.5 * max(0, min(127 - lo[0], 115 - lo[2], hi[1] - 299)) ** 2 if hi[1] > 350 else 0   # forearm box clear of torso (soft)
        c += 0.02 * (ex ** 2 * 0 + ey ** 2 + wx ** 2 + wz ** 2 + sy ** 2 * 0.5)   # prefer simple angles
        return c

    best = None
    for i in range(4000):
        q = np.array([rng.uniform(-90, 10), rng.uniform(-60, 30), rng.uniform(-10, 60), rng.uniform(-150, -40), rng.uniform(-60, 60), rng.uniform(-40, 40), rng.uniform(-40, 60)])
        c = cost(q)
        if best is None or c < best[0]:
            best = (c, q)
    c, q = best
    step = 8.0
    while step > 0.05:
        improved = False
        for i in range(7):
            for d in (-step, step):
                q2 = q.copy(); q2[i] += d; c2 = cost(q2)
                if c2 < c:
                    c, q, improved = c2, q2, True
        if not improved:
            step /= 2
    a = arm(shoulder=q[:3], elbow=(q[3], q[4], 0), wrist=(q[5], 0, q[6]))
    print("cost %.1f" % c, "q", np.round(q, 1))
    print("elbow", a["elbow"], "wrist", a["wrist"], "tip", a["tip"], "up", np.round(a["up"], 2))
    print("hand box", a["hand_box"]); print("forearm box", a["fa_box"])
    print('pose: "shoulder_R:%.0f,%.0f,%.0f;elbow_ball_R:%.0f,%.0f,0;wrist_ball_R:%.0f,0,%.0f"' % tuple(q))
    return q


if __name__ == "__main__":
    if sys.argv[1] == "corner":                      # fingers pressed on the helmet corner along this normal
        n = np.array([float(v) for v in sys.argv[2:5]]); n /= np.linalg.norm(n)
        hf = helmet()
        tgt, d = corner_target(n, hf)
        print("cap target", np.round(tgt), "fingers along", np.round(d, 2))
        q = solve(tgt, d, point="cap")
        contact_report(q, hf)
    elif sys.argv[1] == "side":                      # hand centre near X Y Z, fingers up, palm against the helmet
        hf = helmet()
        q = solve([float(v) for v in sys.argv[2:5]], (0, 1, 0), point="hand", hf=hf)
        contact_report(q, hf)
    elif sys.argv[1] == "line":                      # tip X Y Z, fingers along DX DY DZ, hand +X along PX PY PZ
        v = [float(x) for x in sys.argv[2:11]]
        solve_line(v[0:3], v[3:6], v[6:9], helmet())
    elif sys.argv[1] == "solve":
        solve([float(v) for v in sys.argv[2:5]])
    elif sys.argv[1] == "check":
        base = {"neck_ball": (0, 0, -6), "torso": (0, -6, 0), "shoulder_L": (6, 0, -4)}
        for name, pose in json.loads(sys.argv[2]):
            p = dict(base); p.update(pose)
            boxes, joints = run(p, name)
            print(name, json.dumps(pose), "->", score(boxes), flush=True)
