"""Swimlane diagram of the current Project Synth implementation (app phases 1–4 + the kept spikes, as of D31).

Run: python tools/diagrams/swim_current.py  -> docs/diagrams/avatar-architecture-current.{png,svg}
Needs matplotlib, numpy, Pillow. Update the text when the implementation changes.
"""
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = "DejaVu Sans"  # ships with matplotlib: same look on every machine
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle

from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
HEADSHOT = REPO / "assets" / "source" / "robot" / "front.jpg"   # Synth the robot (D28)
OUT = REPO / "docs" / "diagrams" if (REPO / "docs").exists() else Path(".")
OUT.mkdir(parents=True, exist_ok=True)
INK = "#1d2230"; MUTED = "#5b6475"; YEL = "#f2b705"
lanes = [  # name, sub, fill, box colour
    ("App · phases 1–3", "app/synth · Python 3.11", "#fbf4f4", "#f3d4d4"),
    ("App · phase 4 · call", "synth call · ears venv", "#fdf7ee", "#f6e3c2"),
    ("Spike · kept", "spike/ · RESULTS.md", "#f3f7f7", "#d3e6e6"),
    ("Robot · R1 R2 R3", "tools/robot · app/robot", "#f0f6f0", "#cfe6cf"),
]
LH = 6.6
H = 14.2 + len(lanes) * LH + 11.5           # strip + lanes + banner
W = 100
fig = plt.figure(figsize=(20, 20 * H / 100), dpi=110)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
BY0 = H - 9.1                                # banner bottom
TOP = BY0 - 2.4                              # lanes top (column headings sit between)
LX0, LX1 = 1, 99; LABW = 12.5
lane_y = {}
for i, (n, s, fill, _) in enumerate(lanes):
    y0 = TOP - (i + 1) * LH
    lane_y[i] = y0 + LH / 2
    ax.add_patch(Rectangle((LX0, y0), LX1 - LX0, LH, fc=fill, ec="#d0d5dd", lw=0.8))
    ax.add_patch(Rectangle((LX0, y0), LABW, LH, fc="white", ec="#d0d5dd", lw=0.8))
    ax.text(LX0 + 0.8, y0 + LH / 2 + 0.9, n, fontsize=12.5, weight="bold", color=INK, va="center")
    ax.text(LX0 + 0.8, y0 + LH / 2 - 1.2, s, fontsize=10, color=MUTED, va="center")

cols = {"A": 21.5, "B": 35.5, "C": 49.5, "D": 63.5, "E": 77.5, "F": 91.0}
heads = {"A": "Sources (hooks, mic)", "B": "Core", "C": "Event bus", "D": "Displays", "E": "Avatar window", "F": "Voice"}
for k, x in cols.items():
    ax.text(x, TOP + 1.1, heads[k], ha="center", fontsize=11.5, weight="bold", color=INK)
BW, BH = 12.4, 5.2

def box(col, lane, title, body="", dot=None, dashed=False, fc=None):
    x, y = cols[col], lane_y[lane]
    c = fc or lanes[lane][3]
    p = FancyBboxPatch((x - BW / 2, y - BH / 2), BW, BH, boxstyle="round,pad=0,rounding_size=0.6",
                       fc=c, ec="#8a93a3" if not dashed else MUTED, lw=1.1, ls="--" if dashed else "-")
    ax.add_patch(p)
    tc = MUTED if dashed else INK
    ax.text(x, y + (1.0 if body else 0), title, ha="center", va="center", fontsize=10.5, weight="bold", color=tc)
    if body:
        ax.text(x, y - 1.1, body, ha="center", va="center", fontsize=9, color=MUTED if dashed else "#333a48", linespacing=1.25)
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

h = BH / 2
# App lane (0): phases 1–3
box("A", 0, "Claude Code hooks", "http hooks → POST /hook\nno process per hook (D22)", dot=True)
box("B", 0, "MCP server", "speak · set_state · caption · mute\ndance · set_scene · set_model · status", dot=True)
box("C", 0, "Event bus", "own process (D21) · ws 8765\nhttp 8766 · snapshot · TTL revert")
box("D", 0, "Console display", "one line per event\n+ status-light colour hint")
box("E", 0, "Robot window", "synth robot · Godot 4.8 · 60 fps\n0.1 ms script · Esc stops all", dot=True)
box("F", 0, "Voice (Kokoro)", "am_fenrir +5 · say → chunks → audio\n30 Hz mouth · speech start/end", dot=True)
ya = lane_y[0] + h + 0.45                                   # hooks → bus, routed over the MCP box
path([(cols["A"] + 3.0, lane_y[0] + h), (cols["A"] + 3.0, ya), (cols["C"] - 3.0, ya), (cols["C"] - 3.0, lane_y[0] + h)])
arrow((cols["B"] + BW / 2, lane_y[0]), (cols["C"] - BW / 2, lane_y[0]), "say, state …", ly=1.0)
arrow((cols["C"] + BW / 2, lane_y[0]), (cols["D"] - BW / 2, lane_y[0]), "events", ly=1.0)
path([(cols["C"] + 3.0, lane_y[0] - h), (cols["C"] + 3.0, lane_y[0] - h - 0.45), (cols["E"] - 3.0, lane_y[0] - h - 0.45), (cols["E"] - 3.0, lane_y[0] - h)])
arrow((cols["F"] - BW / 2, lane_y[0]), (cols["E"] + BW / 2, lane_y[0]), "mouth", ly=1.0)
# Call lane (1): phase 4
box("A", 1, "Ears (VAD + Whisper)", "always listening · Silero VAD · echo gate\nbarge-in · hold = PTT · tap = off · small.en", dot=True)
box("B", 1, "Call core (Agent SDK)", "Haiku · low · tools off · sentence → say\n[mood] · screen · set_model · [escalate]")
box("C", 1, "Transcript", "window from the robot (Tab) · console\nYou · Synth · screen · model · daily .md")
box("E", 1, "Music listener (beat)", "WASAPI loopback → onsets → tempo\nlock ≈ 5 s · beat + dance events")
box("D", 1, "Interrupt · synth up", "voice or press → stream abort ≈ 25 ms\none terminal · Esc → clean shutdown")
arrow((cols["A"] + BW / 2, lane_y[1]), (cols["B"] - BW / 2, lane_y[1]), "heard", ly=1.0)
arrow((cols["B"] + BW / 2, lane_y[1]), (cols["C"] - BW / 2, lane_y[1]), "transcript", ly=1.0)
arrow((cols["B"] + 4.5, lane_y[1] + h), (cols["C"] - BW / 2 + 0.8, lane_y[0] - h), "say · state", lx=2.8, ly=0.1)
arrow((cols["D"] - 4.0, lane_y[1] + h), (cols["C"] + BW / 2 - 0.8, lane_y[0] - h), "interrupt", lx=2.6, ly=-0.3)
# Spike lane (2): what remains of the spike after D31
box("A", 2, "02 Whisper", "small.en int8 + glossary · 0.15 s\nWER 2 % · D18")
box("B", 2, "04 Agent SDK", "Haiku 0.95 s to first sentence\nwarm-up turn · D20")
box("D", 2, "RESULTS.md", "all 11 targets met · test 6: 1.87 s turn\n(LivePortrait tests removed, D31)")
box("F", 2, "03 Kokoro", "GPU · TF32 off · 0.20 s first audio\nam_fenrir +5 semitones picked (D32)")
# Robot lane (3): R1 in progress (D32)
box("A", 3, "Parts sheet", "robot-reference-sheet.png\n1000 mm · pivots · materials")
box("B", 3, "build_synth.py (bpy)", "primitives + bevels + booleans\n54 parts · 50k faces · 10 s · antenna")
box("C", 3, "synth.glb", "node hierarchy, origin = pivot\nno armature · 2.4 MB · Cycles stills")
box("D", 3, "Godot project (R2)", "main.gd · bus.gd · scenes.gd\n7 locations · GLTFDocument at runtime")
box("E", 3, "Screen face + lights", "face.gd SubViewport → emission\nrings + lamp (look.gd) · antenna")
box("F", 3, "Life (R3): gestures.gd", "clip tables + procedural layers\nnod · think · wave · steps · dance", dot=True)
arrow((cols["E"] + BW / 2, lane_y[3]), (cols["F"] - BW / 2, lane_y[3]))
arrow((cols["A"] + BW / 2, lane_y[3]), (cols["B"] - BW / 2, lane_y[3]))
arrow((cols["B"] + BW / 2, lane_y[3]), (cols["C"] - BW / 2, lane_y[3]))
arrow((cols["C"] + BW / 2, lane_y[3]), (cols["D"] - BW / 2, lane_y[3]))
arrow((cols["D"] + BW / 2, lane_y[3]), (cols["E"] - BW / 2, lane_y[3]))

# Header banner
import numpy as np
from PIL import Image
grad = np.linspace(0, 1, 256)[None, :, None]
c0 = np.array([0.055, 0.075, 0.14]); c1 = np.array([0.16, 0.10, 0.27])
ax.imshow(c0 * (1 - grad) + c1 * grad, extent=(0, W, BY0, H), aspect="auto", zorder=0)
for lw, a in [(7, 0.08), (4, 0.18), (1.6, 0.9)]:  # neon underline
    ax.plot([0, W], [BY0, BY0], color="#37d5ff", lw=lw, alpha=a, solid_capstyle="butt", zorder=1)
# Synth's screen face is drawn in code, as it will be in the app (brief 05)
def synth_face(img):
    """Draw Synth's neutral-happy screen face (glowing eyes + equaliser smile) onto the front view (832×1248)."""
    from PIL import ImageDraw, ImageFilter
    S = 4                                                   # supersample for smooth edges
    x0, y0, x1, y1 = 246, 216, 586, 497                     # screen bbox in front.jpg
    Wn, Hn = (x1 - x0) * S, (y1 - y0) * S
    lay = Image.new("L", (Wn, Hn), 0); d = ImageDraw.Draw(lay)
    cx, ey = (x1 - x0) / 2, 118                             # face centre x, eye centre y (screen coords)
    for sx in (-1, 1):                                      # eyes: tall rounded pills
        ex = cx + sx * 72
        d.rounded_rectangle([(ex - 24) * S, (ey - 36) * S, (ex + 24) * S, (ey + 36) * S], radius=24 * S, fill=255)
    # mouth: equaliser bars along a gentle smile
    n, span, my = 9, 150, 186
    for i in range(n):
        t = i / (n - 1) - 0.5
        bx = cx + t * span; by = my + 12 * (1 - 4 * t * t)       # smile curve: centre lowest, ends lifted
        hh = 10 + 16 * (1 - abs(t) * 1.6)
        d.rounded_rectangle([(bx - 6) * S, (by - hh / 2) * S, (bx + 6) * S, (by + hh / 2) * S], radius=6 * S, fill=230)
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
t_title = ax.text(tx, BY0 + 6.5, "Project Synth", fontsize=26, weight="bold", color="white", va="center")
bb = t_title.get_window_extent(renderer=fig.canvas.get_renderer()).transformed(ax.transData.inverted())
ax.text(bb.x1 + 1.6, BY0 + 6.35, "phases 1–4 + 7 built  ·  robot R1–R3 · dance · music · locations (D40)", fontsize=14, color="#b9c6e4", va="center")
ax.text(tx, BY0 + 3.5, "Always listening (VAD) → Whisper → Agent SDK → Kokoro, over a local event bus", fontsize=11.5, color="#dfe6f5", va="center")
ax.text(tx, BY0 + 1.7, "RTX 4070 Laptop GPU (8 GB) · Windows · Gemini avatar + its renderers removed (D31) · 2026-12-12", fontsize=10.5, color="#9aa8c7", va="center")
# call-mode latency bar: heard → speech start
bx, by, bw, bh = 61, BY0 + 2.7, 37, 1.9
ax.text(bx, by + bh + 1.2, "Call turn: key release → Synth speaking (measured over the bus)", fontsize=10.5, color="#dfe6f5", va="center")
ax.text(bx + bw, by + bh + 1.2, "1.9–2.0 s  ✓", fontsize=11.5, color="#7ef0a6", va="center", ha="right", weight="bold")
segs = [(0.15, "#f6e3c2", "STT"), (1.4, "#f3d4d4", "Claude (Haiku) → first sentence 1.4 s"), (0.45, "#cde9d5", "TTS 0.45")]
total = 2.5; s_ = bw / total; x = bx
for ms, c, lab in segs:
    ax.add_patch(Rectangle((x, by), ms * s_, bh, fc=c, ec="#2a3350", lw=0.6, zorder=3))
    if ms > 0.3:
        ax.text(x + ms * s_ / 2, by + bh / 2, lab, ha="center", va="center", fontsize=9.5, color=INK, zorder=4)
    x += ms * s_
ax.add_patch(Rectangle((x, by), bx + bw - x, bh, fc="none", ec="#9aa8c7", lw=0.8, hatch="//", zorder=3))
ax.text(bx + 0.1, by - 0.95, "STT 0.12–0.16 s · VAD 0.08 ms/frame · interrupt ≈ 25 ms · voice + ears + call ≈ 1.2 GB VRAM", fontsize=9, color="#9aa8c7", va="center")

# Not built yet strip
ax.text(1, 10.9, "Designed, not built yet", fontsize=12.5, weight="bold", color=INK, va="center")
ax.text(17.5, 10.9, "(next: Brett lives with always-listening (D38), the escalation (D39) and the transcript window (D40); quiet hours if wanted)",
        fontsize=10, color=MUTED, va="center")
todo = [("Gemini backplates (optional)", "a picture behind the code props of a location"),
        ("Quiet hours", "phase 7 · mute by the clock; synth send mute true by hand until then")]
n = len(todo); gx0, gx1 = 1.5, 98.5; gw = (gx1 - gx0) / n
for i, (t, b) in enumerate(todo):
    cx = gx0 + gw * (i + 0.5)
    ax.add_patch(FancyBboxPatch((cx - gw / 2 + 0.5, 3.6), gw - 1.0, 5.2, boxstyle="round,pad=0,rounding_size=0.6",
                                fc="white", ec=MUTED, lw=1.1, ls="--"))
    ax.text(cx, 7.0, t, ha="center", va="center", fontsize=10.5, weight="bold", color=MUTED)
    ax.text(cx, 5.1, b, ha="center", va="center", fontsize=9, color=MUTED)

# Legend + footer
ax.add_patch(Circle((2.0, 1.6), 0.45, fc=YEL, ec="#9a7500", lw=0.8))
ax.text(3.0, 1.6, "pending: Brett lives with always-listening (false triggers, barge-in, 0.7 s pause) · [escalate] judgement · transcript window placement · clips live · am_fenrir +5 in a call · SessionStart hook · summary default", fontsize=9.2, color=INK, va="center")
ax.add_patch(FancyBboxPatch((70, 1.0), 2.6, 1.2, boxstyle="round,pad=0,rounding_size=0.3", fc="#e9edf2", ec="#8a93a3"))
ax.text(73.2, 1.6, "built and measured (colour = lane)", fontsize=9.8, color=INK, va="center")
ax.add_patch(FancyBboxPatch((88, 1.0), 2.6, 1.2, boxstyle="round,pad=0,rounding_size=0.3", fc="white", ec=MUTED, ls="--"))
ax.text(91.2, 1.6, "designed only", fontsize=9.8, color=INK, va="center")
ax.text(98.5, 10.9, "call mode: heard → speech start 1.9–2.0 s  |  robot window 60 fps, 0.13 ms script  |  53 tests",
        fontsize=9.5, color=MUTED, va="center", ha="right")

fig.savefig(OUT / "avatar-architecture-current.png", dpi=110, facecolor="white")
fig.savefig(OUT / "avatar-architecture-current.svg", facecolor="white")
