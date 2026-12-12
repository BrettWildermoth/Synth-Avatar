"""Swimlane diagram of the current Project Synth implementation (spikes 1–7 + app phases 1–5, as of D27).

Run: python tools/diagrams/swim_current.py  -> docs/diagrams/avatar-architecture-current.{png,svg}
Needs matplotlib, numpy, Pillow. Update the text when the implementation changes.
"""
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = "DejaVu Sans"  # ships with matplotlib: same look on every machine
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle

W, H = 100, 83.8
fig = plt.figure(figsize=(20, 16.72), dpi=110)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
HEADSHOT = REPO / "assets" / "source" / "robot" / "front.jpg"   # Synth the robot (D28), not the retired Gemini character
OUT = REPO / "docs" / "diagrams" if (REPO / "docs").exists() else Path(".")
OUT.mkdir(parents=True, exist_ok=True)
INK = "#1d2230"; MUTED = "#5b6475"; YEL = "#f2b705"
lanes = [  # name, sub, fill, box colour
    ("Files on disk", "repo + checkpoints", "#f4f6f9", "#dfe5ee"),
    ("Offline build", "build_engine.py", "#f6f3fa", "#e3d9f2"),
    ("CPU · Python 3.11", "uv venv per test", "#f2f7fc", "#d6e6f7"),
    ("GPU · PyTorch 2.3", "cu121 · fp16", "#fdf6ef", "#f8dcc0"),
    ("GPU · TensorRT 11.5", "fp16 engine", "#f1f8f3", "#cde9d5"),
    ("Measurement", "spike/common/bench.py", "#f3f7f7", "#d3e6e6"),
    ("App · phases 1–3", "app/synth · Python 3.11", "#fbf4f4", "#f3d4d4"),
    ("App · phase 4 · call", "synth call · ears venv", "#fdf7ee", "#f6e3c2"),
    ("App · phase 5 · face", "synth face · face venv", "#f0f6f0", "#cfe6cf"),
]
LH = 6.6; TOP = 72.3; LX0, LX1 = 1, 99; LABW = 12.5
lane_y = {}
for i, (n, s, fill, _) in enumerate(lanes):
    y0 = TOP - (i + 1) * LH
    lane_y[i] = y0 + LH / 2
    ax.add_patch(Rectangle((LX0, y0), LX1 - LX0, LH, fc=fill, ec="#d0d5dd", lw=0.8))
    ax.add_patch(Rectangle((LX0, y0), LABW, LH, fc="white", ec="#d0d5dd", lw=0.8))
    ax.text(LX0 + 0.8, y0 + LH / 2 + 0.9, n, fontsize=12.5, weight="bold", color=INK, va="center")
    ax.text(LX0 + 0.8, y0 + LH / 2 - 1.2, s, fontsize=10, color=MUTED, va="center")

cols = {"A": 21.5, "B": 35.5, "C": 49.5, "D": 63.5, "E": 77.5, "F": 91.0}
heads = {"A": "Build once (offline)", "B": "Source prep (once, 1.1 s)", "C": "Drive (per frame)",
         "D": "Render (per frame)", "E": "Compose (per frame)", "F": "Output"}
for k, x in cols.items():
    ax.text(x, TOP + 1.1, heads[k], ha="center", fontsize=11.5, weight="bold", color=INK)
BW, BH = 12.4, 5.2

def box(col, lane, title, body="", dot=None, dashed=False, fc=None):
    x, y = cols[col], lane_y[lane]
    c = fc or lanes[lane][3]
    p = FancyBboxPatch((x - BW / 2, y - BH / 2), BW, BH, boxstyle="round,pad=0,rounding_size=0.6",
                       fc=c, ec="#8a93a3" if not dashed else MUTED, lw=1.1, ls="--" if dashed else "-")
    ax.add_patch(p)
    ax.text(x, y + (1.0 if body else 0), title, ha="center", va="center", fontsize=10.5, weight="bold", color=INK)
    if body:
        ax.text(x, y - 1.1, body, ha="center", va="center", fontsize=9, color="#333a48", linespacing=1.25)
    if dot:
        ax.add_patch(Circle((x + BW / 2 - 0.7, y + BH / 2 - 0.7), 0.45, fc=YEL, ec="#9a7500", lw=0.8, zorder=5))
    return x, y

def arrow(p0, p1, label=None, lx=0, ly=0, style="-", rad=0.0, color="#3b4252"):
    a = FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=16, lw=1.6, color=color, ls=style,
                        connectionstyle=f"arc3,rad={rad}", zorder=4)
    ax.add_patch(a)
    if label:
        ax.text((p0[0] + p1[0]) / 2 + lx, (p0[1] + p1[1]) / 2 + ly, label, fontsize=9, color=MUTED,
                ha="center", va="center", style="italic", zorder=6,
                bbox=dict(fc="white", ec="none", alpha=0.9, pad=0.6))

def path(pts, label=None, lpos=None):
    xs, ys = zip(*pts)
    ax.plot(xs[:-1] + (xs[-1],), ys, color="#3b4252", lw=1.6, zorder=4)
    arrow(pts[-2], pts[-1])
    if label:
        ax.text(*lpos, label, fontsize=9, color=MUTED, ha="center", va="center", style="italic", zorder=6,
                bbox=dict(fc="white", ec="none", alpha=0.9, pad=0.6))

# Files lane (0)
box("A", 0, "warping_spade.onnx", "stock LivePortrait ONNX")
box("B", 0, "src_framingB_pad.png", "framing B + 170 px headroom\n(background extended)")
box("C", 0, "motion templates (.pkl)", "d0 · talking · shake_face")
box("D", 0, "speech audio (.wav)", "Kokoro output · test lines s1–s3")
box("F", 0, "clips/*.mp4 (with audio)", "results/*.json · gpu_*.csv")
# Build lane (1)
box("A", 1, "ONNX → fp16 → engine", "GridSample kept fp32 · 28 s\nwarping_spade_fp16.trt")
# CPU lane (2)
box("B", 2, "Face detect + crop", "InsightFace (CPU)\nwide crop: scale 2.7")
box("C", 2, "Driver generator", "blinks · nod · envelope + spectral\ncentroid → mouth shapes (D19)")
box("F", 2, "d2h → uint8 frame", "0.4 ms · imageio MP4 writer\nspeech audio added to clips")
# PyTorch lane (3)
box("B", 3, "Source features", "appearance f_s · keypoints x_s\npaste-back mask")
box("C", 3, "Motion + stitching MLP", "template jaw/lip shapes, lower lip\nlifted → x_d · 0.7 ms (+1 mouth)")
box("E", 3, "GPU paste-back", "grid_sample + mask blend\n0.4 ms · cut to 480×800")
box("F", 3, "Body layer", "chest breath (8 s) · sway\n0.55 ms", dot=True)
# TRT lane (4)
box("D", 4, "Warping + SPADE engine", "fp16 · 32–35 ms → 512² crop\n5 min sustained: 28.6 fps")
# Measurement lane (5)
box("A", 5, "Shared harness", "stdlib · used by every test")
box("C", 5, "Per-stage timers", "perf_counter + cuda sync")
box("D", 5, "Fidelity check", "PSNR vs PyTorch: 54–56 dB")
box("E", 5, "GpuLogger", "nvidia-smi → CSV (clock, W, °C)")
box("F", 5, "Stats → JSON", "median / p90 → RESULTS.md")

h = BH / 2
# flows
arrow((cols["A"], lane_y[0] - h), (cols["A"], lane_y[1] + h))
path([(cols["A"], lane_y[1] - h), (cols["A"], lane_y[4]), (cols["D"] - BW / 2, lane_y[4])],
     ".trt engine (GPU-specific)", (cols["B"] + 1, lane_y[4] + 1.1))
arrow((cols["B"], lane_y[0] - h), (cols["B"], lane_y[2] + h), "image", ly=0)
arrow((cols["B"], lane_y[2] - h), (cols["B"], lane_y[3] + h), "256² crop", lx=3.2)
arrow((cols["C"], lane_y[0] - h), (cols["C"], lane_y[2] + h), "motion")
arrow((cols["D"] - 2.0, lane_y[0] - h), (cols["C"] + BW / 2 - 1.5, lane_y[2] + h), "audio", lx=1.6, ly=0.4)
arrow((cols["C"], lane_y[2] - h), (cols["C"], lane_y[3] + h), "targets", lx=2.8)
arrow((cols["B"] + BW / 2, lane_y[3]), (cols["C"] - BW / 2, lane_y[3]))
arrow((cols["C"] + BW / 2, lane_y[3] - 1.2), (cols["D"] - BW / 2 + 1.5, lane_y[4] + h), "f_s, x_s, x_d", lx=1.8, ly=0.9)
arrow((cols["D"] + BW / 2 - 1.5, lane_y[4] + h), (cols["E"] - BW / 2, lane_y[3] - 1.2), "512² crop", lx=-1.8, ly=0.9)
arrow((cols["E"] + BW / 2, lane_y[3]), (cols["F"] - BW / 2, lane_y[3]))
arrow((cols["F"], lane_y[3] + h), (cols["F"], lane_y[2] - h), "480×800 frame", lx=4.2)
arrow((cols["F"], lane_y[2] + h), (cols["F"], lane_y[0] - h), "25 fps MP4")
# App lane (6): phase 1
box("A", 6, "Claude Code hooks", "http hooks → POST /hook\nno process per hook (D22)", dot=True)
box("B", 6, "MCP server", "speak · set_state · caption\nmute · status · stdio, .mcp.json", dot=True)
box("C", 6, "Event bus", "own process (D21) · ws 8765\nhttp 8766 · snapshot · TTL revert")
box("D", 6, "Console display", "one line per event\n+ piping colour hint")
box("E", 6, "Sprite window", "pygame-ce · 480×800 · 30 fps · Look\nfallback: synth up --sprite")
box("F", 6, "Voice (Kokoro)", "say → chunks → audio · 30 Hz mouth\nspeech start/end · summaries", dot=True)
ya = lane_y[6] + h + 0.45                                   # hooks → bus, routed over the MCP box
path([(cols["A"] + 3.0, lane_y[6] + h), (cols["A"] + 3.0, ya), (cols["C"] - 3.0, ya), (cols["C"] - 3.0, lane_y[6] + h)])
arrow((cols["B"] + BW / 2, lane_y[6]), (cols["C"] - BW / 2, lane_y[6]), "say, state …", ly=1.0)
arrow((cols["C"] + BW / 2, lane_y[6]), (cols["D"] - BW / 2, lane_y[6]), "events", ly=1.0)
path([(cols["C"] + 3.0, lane_y[6] - h), (cols["C"] + 3.0, lane_y[6] - h - 0.45), (cols["E"] - 3.0, lane_y[6] - h - 0.45), (cols["E"] - 3.0, lane_y[6] - h)])
arrow((cols["F"] - BW / 2, lane_y[6]), (cols["E"] + BW / 2, lane_y[6]), "mouth", ly=1.0)
# Call lane (7): phase 4
box("A", 7, "Ears (PTT + Whisper)", "hold Right Ctrl · 16 kHz mic\nsmall.en int8 · 0.12–0.16 s · own venv", dot=True)
box("B", 7, "Call core (Agent SDK)", "Haiku · low · warm-up 3.8 s · tools off\nsentence → say · [mood] tag · --- screen")
box("C", 7, "Transcript", "console --transcript\nYou · Synth · on screen")
box("D", 7, "Interrupt · synth up", "every press → stream abort ≈ 25 ms\none terminal · Esc → clean shutdown")
arrow((cols["A"] + BW / 2, lane_y[7]), (cols["B"] - BW / 2, lane_y[7]), "heard", ly=1.0)
arrow((cols["B"] + BW / 2, lane_y[7]), (cols["C"] - BW / 2, lane_y[7]), "transcript", ly=1.0)
arrow((cols["B"] + 4.5, lane_y[7] + h), (cols["C"] - BW / 2 + 0.8, lane_y[6] - h), "say · state", lx=2.8, ly=0.1)
arrow((cols["D"] - 4.0, lane_y[7] + h), (cols["C"] + BW / 2 - 0.8, lane_y[6] - h), "interrupt", lx=2.6, ly=-0.3)
# Face lane (8): phase 5
box("A", 8, "Face venv", "torch 2.3 cu121 · TensorRT 11.5\nLivePortrait repo + weights (spike)")
box("B", 8, "Sources, one crop", "piping_off base + Gemini moods\nexp deltas ×2 upper face (D27)")
box("C", 8, "Driver (pure)", "pose loop · blink schedule · D2 mouth\nmoods: happy source idle · delta talking", dot=True)
box("D", 8, "Rig: TRT render", "35 ms live · 28 fps · fade 150 ms\nidle loop cached: 2 ms · 230 MB")
box("E", 8, "Compose + window", "tinted glow → V9 body → pygame\n480×800 · 24–25 fps · Esc stops all")
arrow((cols["A"] + BW / 2, lane_y[8]), (cols["B"] - BW / 2, lane_y[8]))
arrow((cols["B"] + BW / 2, lane_y[8]), (cols["C"] - BW / 2, lane_y[8]))
arrow((cols["C"] + BW / 2, lane_y[8]), (cols["D"] - BW / 2, lane_y[8]), "Params", ly=1.0)
arrow((cols["D"] + BW / 2, lane_y[8]), (cols["E"] - BW / 2, lane_y[8]), "face", ly=1.0)
xg = cols["C"] + BW / 2 + 0.85                                 # the gap between the Transcript and Interrupt boxes
path([(cols["C"] + 5.5, lane_y[6] - h), (cols["C"] + 5.5, lane_y[6] - h - 0.95), (xg, lane_y[6] - h - 0.95),
      (xg, lane_y[8] + h + 0.7), (cols["C"] + 5.0, lane_y[8] + h + 0.7), (cols["C"] + 5.0, lane_y[8] + h)],
     "snapshot · mouth", (xg + 3.6, lane_y[8] + h + 0.7))
# measurement wraps everything
ax.text(cols["B"], lane_y[5], "wraps every stage  ⟶", ha="center", va="center", fontsize=10, color=MUTED, style="italic")

# Header banner
import numpy as np
from PIL import Image
BY0 = 74.7
grad = np.linspace(0, 1, 256)[None, :, None]
c0 = np.array([0.055, 0.075, 0.14]); c1 = np.array([0.16, 0.10, 0.27])
ax.imshow(c0 * (1 - grad) + c1 * grad, extent=(0, W, BY0, H), aspect="auto", zorder=0)
for lw, a in [(7, 0.08), (4, 0.18), (1.6, 0.9)]:  # neon underline
    ax.plot([0, W], [BY0, BY0], color="#37d5ff", lw=lw, alpha=a, solid_capstyle="butt", zorder=1)
# headshot (smiling variant), circular with neon ring
# Synth's screen face is drawn in code, as it will be in the app (brief 05)
def synth_face(img):
    """Draw Synth's neutral-happy screen face (glowing eyes + equaliser smile) onto the front view (832×1248)."""
    from PIL import ImageDraw, ImageFilter
    S = 4                                                   # supersample for smooth edges
    x0, y0, x1, y1 = 246, 216, 586, 497                     # screen bbox in front.jpg
    W, H = (x1 - x0) * S, (y1 - y0) * S
    lay = Image.new("L", (W, H), 0); d = ImageDraw.Draw(lay)
    cx, ey = (x1 - x0) / 2, 118                             # face centre x, eye centre y (screen coords)
    for sx in (-1, 1):                                      # eyes: tall rounded pills
        ex = cx + sx * 72
        d.rounded_rectangle([(ex - 24) * S, (ey - 36) * S, (ex + 24) * S, (ey + 36) * S], radius=24 * S, fill=255)
    # mouth: equaliser bars along a gentle smile
    n, span, my = 9, 150, 186
    for i in range(n):
        t = i / (n - 1) - 0.5
        bx = cx + t * span; by = my + 12 * (1 - 4 * t * t)       # smile curve: centre lowest, ends lifted
        h = 10 + 16 * (1 - abs(t) * 1.6)
        d.rounded_rectangle([(bx - 6) * S, (by - h / 2) * S, (bx + 6) * S, (by + h / 2) * S], radius=6 * S, fill=230)
    lay = lay.resize((x1 - x0, y1 - y0), Image.LANCZOS)
    glow = lay.filter(ImageFilter.GaussianBlur(9))
    col = np.array([90, 225, 255], float) / 255
    base = np.asarray(img.convert("RGB")).astype(float) / 255
    reg = base[y0:y1, x0:x1]
    a = np.asarray(lay, float)[..., None] / 255; g = np.asarray(glow, float)[..., None] / 255
    reg = reg + g * col * 0.9                               # soft glow on the glass
    reg = reg * (1 - a) + a * (col * 0.55 + 0.45)           # bright core, slightly white-hot
    base[y0:y1, x0:x1] = np.clip(reg, 0, 1)
    return Image.fromarray((base * 255).astype(np.uint8))

hs = synth_face(Image.open(HEADSHOT)).crop((136, 60, 696, 620)).resize((400, 400), Image.LANCZOS)
hs = np.asarray(hs).astype(float) / 255
yy, xx = np.mgrid[0:400, 0:400]; m = ((xx - 199.5) ** 2 + (yy - 199.5) ** 2) <= 199.5 ** 2
rgba = np.dstack([hs, m.astype(float)])
cx, cy, r = 6.2, BY0 + (H - BY0) / 2, 3.9
ax.imshow(rgba, extent=(cx - r, cx + r, cy - r, cy + r), zorder=3, interpolation="lanczos")
for lw, a in [(9, 0.10), (5, 0.25), (2, 1.0)]:
    ax.add_patch(Circle((cx, cy), r, fc="none", ec="#37d5ff", lw=lw, alpha=a, zorder=4))
tx = 11.6
t_title = ax.text(tx, 81.2, "Project Synth", fontsize=26, weight="bold", color="white", va="center")
bb = t_title.get_window_extent(renderer=fig.canvas.get_renderer()).transformed(ax.transData.inverted())
ax.text(bb.x1 + 1.6, 81.05, "spike complete  ·  app phases 1–5 built (LivePortrait face new)", fontsize=15, color="#b9c6e4", va="center")
ax.text(tx, 78.2, "LivePortrait (wide crop + headroom) + body layer + audio-driven mouth at 480×800, live in the app", fontsize=11.5, color="#dfe6f5", va="center")
ax.text(tx, 76.4, "RTX 4070 Laptop GPU (8 GB) · Windows · as of D27 (phase 5) · 2026-12-12", fontsize=10.5, color="#9aa8c7", va="center")
# frame budget bar
bx, by, bw, bh = 61, 77.4, 37, 1.9
ax.text(bx, by + bh + 1.2, "Per-frame budget at 25 fps = 40 ms", fontsize=10.5, color="#dfe6f5", va="center")
ax.text(bx + bw, by + bh + 1.2, "33–35 ms  ·  28 fps live · 2 ms cached  ✓", fontsize=11.5, color="#7ef0a6", va="center", ha="right", weight="bold")
segs = [(0.7, "#f8dcc0"), (31.5, "#9fd3ae"), (0.4, "#f8dcc0"), (0.55, "#f8dcc0"), (0.4, "#d6e6f7")]  # + ~1 ms mouth shown in the caption
s_ = bw / 40.0; x = bx
for ms, c in segs:
    ax.add_patch(Rectangle((x, by), ms * s_, bh, fc=c, ec="#2a3350", lw=0.6, zorder=3)); x += ms * s_
ax.add_patch(Rectangle((x, by), bx + bw - x, bh, fc="none", ec="#9aa8c7", lw=0.8, hatch="//", zorder=3))
ax.text(bx + 0.7 * s_ + 31.5 * s_ / 2, by + bh / 2, "TensorRT warp + SPADE  31–32 ms", ha="center", va="center", fontsize=9.5, color=INK, zorder=4)
ax.text(bx + 0.1, by - 0.95, "motion 0.7 (+1 mouth) · paste 0.4 · body 0.55 · d2h 0.4 ms", fontsize=9, color="#9aa8c7", va="center")
ax.text(bx + bw, by - 0.95, "headroom ~6 ms", fontsize=9, color="#9aa8c7", va="center", ha="right")

# Not built yet strip
ax.text(1, 10.9, "Designed, not built yet", fontsize=12.5, weight="bold", color=INK, va="center")
ax.text(17.5, 10.9, "(next: the robot redesign, docs/05-synth-robot-brief.md — plan first; then phase 7 polish)",
        fontsize=10, color=MUTED, va="center")
todo = [("Robot Synth (3D)", "brief 05 · replaces the face"), ("Always-listening + VAD", "phase 7 · barge-in by voice"), ("Model switching", "phase 7 · Opus on request"),
        ("Transcript window", "phase 7 · if the terminal is not enough")]
n = len(todo); gx0, gx1 = 1.5, 98.5; gw = (gx1 - gx0) / n
for i, (t, b) in enumerate(todo):
    cx = gx0 + gw * (i + 0.5)
    ax.add_patch(FancyBboxPatch((cx - gw / 2 + 0.5, 3.6), gw - 1.0, 5.2, boxstyle="round,pad=0,rounding_size=0.6",
                                fc="white", ec=MUTED, lw=1.1, ls="--"))
    ax.text(cx, 7.0, t, ha="center", va="center", fontsize=10.5, weight="bold", color=MUTED)
    ax.text(cx, 5.1, b, ha="center", va="center", fontsize=9, color=MUTED)

# Legend + footer
ax.add_patch(Circle((2.0, 1.6), 0.45, fc=YEL, ec="#9a7500", lw=0.8))
ax.text(3.0, 1.6, "pending: robot redesign plan (brief 05) — the LivePortrait face is to be retired · Whisper 'Thank you.' (energy gate) · SessionStart hook · summary default", fontsize=9.2, color=INK, va="center")
ax.add_patch(FancyBboxPatch((70, 1.0), 2.6, 1.2, boxstyle="round,pad=0,rounding_size=0.3", fc="#e9edf2", ec="#8a93a3"))
ax.text(73.2, 1.6, "built and measured (colour = lane)", fontsize=9.8, color=INK, va="center")
ax.add_patch(FancyBboxPatch((88, 1.0), 2.6, 1.2, boxstyle="round,pad=0,rounding_size=0.3", fc="white", ec=MUTED, ls="--"))
ax.text(91.2, 1.6, "designed only", fontsize=9.8, color=INK, va="center")
ax.text(98.5, 10.9, "test 6: 1.9 s turn, max 2.2 · 5.2 GB of 8  |  call mode: heard → speech start 1.9–2.0 s  |  face: load 4 s · 35 ms live · 2 ms cached",
        fontsize=9.5, color=MUTED, va="center", ha="right")

fig.savefig(OUT / "avatar-architecture-current.png", dpi=110, facecolor="white")
fig.savefig(OUT / "avatar-architecture-current.svg", facecolor="white")
