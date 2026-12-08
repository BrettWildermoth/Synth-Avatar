"""Phase 2: asset build, the Look state machine, and one headless render."""
import json
import os
import random

import numpy as np
import pytest
from PIL import Image

from synth import assets
from synth.look import BLINK_SEQ, CYAN, MOOD, RED, Look


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("build")
    m = assets.build(out)
    return out, m


def test_assets_build(built):
    out, m = built
    assert m["size"] == [480, 800] and set(m["faces"]) == {"base", *assets.VARIANTS}
    x, y, w, h = m["face_rect"]
    assert 100 < w < 300 and 100 < h < 300 and x >= 0 and y >= 0
    assert (out / "manifest.json").exists() and json.loads((out / "manifest.json").read_text())["face_rect"] == [x, y, w, h]
    plate = np.asarray(Image.open(out / "plate.png"))
    assert plate.shape == (800, 480, 3)
    base_face = np.asarray(Image.open(out / "faces" / "base.png"))
    assert base_face.shape == (h, w, 3) and np.array_equal(base_face, plate[y:y + h, x:x + w])
    # a variant sprite differs from the base face inside the rect, but matches it along the rect border (feathered)
    ah = np.asarray(Image.open(out / "faces" / "mouth_ah.png")).astype(int)
    assert np.abs(ah - base_face.astype(int)).max() > 60
    border = np.concatenate([ah[0] - base_face[0].astype(int), ah[-1] - base_face[-1].astype(int)])
    assert np.abs(border).max() < 12
    # glow: cyan-ish light, only along the piping
    glow = np.asarray(Image.open(out / "glow.png")).astype(int)
    lit = glow.max(2) > 60
    assert 2000 < lit.sum() < 40000
    assert glow[lit][:, 2].mean() > glow[lit][:, 0].mean()        # blue > red


def snap(**k):
    d = {"state": "idle", "emotion": "neutral", "emotion_until": None, "speaking": None}
    d.update(k)
    return d


def test_look_states():
    lk = Look(random.Random(1))
    lk.next_blink = 1e9
    f = lk.frame(snap(), 10.0)
    assert f.face == "base" and f.glow == CYAN and 0.5 <= f.gain <= 0.9 and f.chase is None
    assert lk.frame(snap(state="listening"), 10.0).gain == 1.0
    f = lk.frame(snap(state="thinking"), 10.0)
    assert f.face == "thinking" and f.chase is not None
    assert lk.frame(snap(state="working"), 10.0).chase != lk.frame(snap(state="working"), 10.1).chase
    f = lk.frame(snap(state="error"), 10.0)
    assert f.face == "concerned" and f.glow == RED
    assert lk.frame(snap(state="sleeping"), 10.0).face == "blink"
    f = lk.frame(snap(emotion="happy", emotion_until=20.0), 10.0)
    assert f.face == "happy" and f.glow == MOOD["happy"]
    assert lk.frame(snap(emotion="happy", emotion_until=20.0), 21.0).face == "base"   # ttl expired


def test_look_blink_schedule():
    lk = Look(random.Random(3))
    t = 10.0
    faces = []
    while t < 30.0:
        faces.append(lk.frame(snap(), t).face)
        t += 0.02
    blinks = [i for i in range(1, len(faces)) if faces[i] == "blink" and faces[i - 1] != "blink"]
    assert 3 <= len(blinks) <= 7                                     # every 3-5 s over 20 s
    i = blinks[0]
    assert faces[i - 1] == "halfblink" and faces[i + 3] == "blink" and faces[i + 4] == "halfblink"
    assert sum(d for _, d in BLINK_SEQ) == pytest.approx(0.16)


def test_look_mouth_and_caption():
    lk = Look(random.Random(1))
    lk.next_blink = 1e9
    sp = snap(state="speaking", speaking="u1")
    assert lk.frame(sp, 9.0).mouth_open == 0.0                                      # no level yet
    lk.mouth(0.95, 10.0)
    f = lk.frame(sp, 10.0)
    assert f.face == "base" and f.mouth_open == pytest.approx(1.0) and not f.mouth_oo  # first value lands at once
    lk.mouth(0.6, 10.033, shape=-0.6)
    f = lk.frame(sp, 10.033)
    assert 0.3 < f.mouth_open < 0.95 and f.mouth_oo                                # smoothed on the way down, oo
    opens = []
    for i in range(1, 15):
        lk.mouth(0.6, 10.033 + i * 0.033, shape=-0.6)
        opens.append(lk.frame(sp, 10.033 + i * 0.033).mouth_open)
    assert all(a >= b for a, b in zip(opens, opens[1:])) and opens[-1] == pytest.approx(((0.6 - 0.35) / 0.6) ** 1.2, abs=0.02)
    lk.mouth(0.3, 11.0)
    for i in range(20):
        lk.frame(sp, 11.0 + i * 0.033)
    assert lk.frame(sp, 11.7).mouth_open == 0.0                                    # below the floor -> closed
    lk.mouth(0.9, 12.0)
    assert lk.frame(sp, 12.4).mouth_open == 0.0                                    # stale level (> 0.3 s) -> closed
    lk.mouth(0.9, 13.0)
    assert lk.frame(snap(state="idle"), 13.0).mouth_open == 0.0                    # not speaking: ignore level
    lk.caption("Hello", 1.0, 11.0)
    f = lk.frame(snap(), 11.2)
    assert f.caption == "Hello" and f.caption_alpha == 1.0
    assert 0 < lk.frame(snap(), 11.8).caption_alpha < 0.5
    assert lk.frame(snap(), 12.1).caption is None


def test_headless_render(built, tmp_path):
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    from synth.window import Renderer, render_still
    out, m = built
    import pygame
    pygame.init()
    pygame.display.set_mode((1, 1))
    r = Renderer(out)
    lk = Look(random.Random(1))
    lk.next_blink = 1e9
    px = {}
    for st in ("idle", "error", "sleeping"):
        surf = pygame.Surface(r.size)
        r.draw(surf, lk.frame(snap(state=st), 10.0))
        arr = pygame.surfarray.array3d(surf).astype(int)              # (W, H, 3)
        px[st] = arr[r.lum > 0.5]                                   # brightest piping pixels
    assert px["error"][:, 0].mean() > px["error"][:, 2].mean() + 40    # red piping
    assert px["idle"][:, 2].mean() > px["idle"][:, 0].mean() + 40      # cyan piping
    assert px["sleeping"].mean() < px["idle"].mean() - 30              # dim
    pygame.quit()
    render_still(snap(state="thinking"), tmp_path / "t.png", 10.0)
    assert Image.open(tmp_path / "t.png").size == (480, 800)
