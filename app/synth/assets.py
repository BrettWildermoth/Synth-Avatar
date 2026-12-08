"""Sprite asset build (docs/01-design-spec.md section 5): Gemini source set -> assets/build/ for the PC window and the board.

  synth assets            writes plate.png, glow.png, faces/<variant>.png and manifest.json (about a second)

- Framing B: native 1:1 crop of the 848x1264 sources to 480x800 (x 184-664, y 10-810).
- plate   = piping_off (the character with the neon piping dark); the window draws this first.
- glow    = clip(base - piping_off, 0): the piping light alone, recoloured per state and added on top.
- faces   = each expression / mouth variant composited onto the plate inside a feathered diff mask (variant vs base),
            then cut to one fixed face rectangle (the union of all masks, padded). base.png is the plate's own face.
  The glow is subtracted from the variant pixels first so no choker light gets baked into a face sprite.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "assets" / "source" / "gemini"
OUT = REPO / "assets" / "build"
CROP = (184, 10, 664, 810)                       # framing B -> 480x800
SIZE = (480, 800)
VARIANTS = ("blink", "halfblink", "mouth_small", "mouth_ah", "mouth_oo", "happy", "thinking", "puzzled", "concerned")
FACE_BOX = (126, 110, 366, 340)                  # x0, y0, x1, y1 in frame coords: where variants may differ
DIFF_THRESHOLD, FEATHER, DILATE, PAD = 28, 6, 10, 12


def load(name: str, src: Path = SRC) -> np.ndarray:
    return np.asarray(Image.open(src / f"{name}.jpg").convert("RGB").crop(CROP), dtype=np.float32)


def _save(path: Path, arr: np.ndarray) -> None:
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(path)


def build(out: Path = OUT, src: Path = SRC) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    (out / "faces").mkdir(exist_ok=True)
    base, plate = load("base", src), load("piping_off", src)
    glow = np.clip(base - plate, 0, 255)
    x0, y0, x1, y1 = FACE_BOX
    comps, bboxes = {}, {}
    for v in VARIANTS:
        img = load(v, src)
        d = np.abs(img - base).max(2)
        sub = d[y0:y1, x0:x1] > DIFF_THRESHOLD
        sub = ndi.binary_dilation(ndi.binary_opening(sub, iterations=1), iterations=DILATE)
        m = np.zeros(d.shape, bool)
        m[y0:y1, x0:x1] = sub
        mf = ndi.gaussian_filter(m.astype(np.float32), FEATHER)[..., None]
        comps[v] = plate * (1 - mf) + (img - glow) * mf
        ys, xs = np.where(mf[..., 0] > 0.01)
        bboxes[v] = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    rx0 = max(0, min(b[0] for b in bboxes.values()) - PAD)
    ry0 = max(0, min(b[1] for b in bboxes.values()) - PAD)
    rx1 = min(SIZE[0], max(b[2] for b in bboxes.values()) + PAD)
    ry1 = min(SIZE[1], max(b[3] for b in bboxes.values()) + PAD)
    rect = [rx0, ry0, rx1 - rx0, ry1 - ry0]
    _save(out / "plate.png", plate)
    _save(out / "glow.png", glow)
    _save(out / "faces" / "base.png", plate[ry0:ry1, rx0:rx1])
    for v, c in comps.items():
        _save(out / "faces" / f"{v}.png", c[ry0:ry1, rx0:rx1])
    manifest = {
        "size": list(SIZE), "crop": list(CROP), "face_rect": rect,
        "faces": ["base", *VARIANTS], "plate": "plate.png", "glow": "glow.png",
        "variant_bboxes": {v: list(b) for v, b in bboxes.items()},
        "glow_pixels": int((glow.max(2) > 20).sum()),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


def main() -> None:
    m = build()
    print(f"assets -> {OUT}: face rect {m['face_rect']}, {len(m['faces'])} faces, glow {m['glow_pixels']} px")
