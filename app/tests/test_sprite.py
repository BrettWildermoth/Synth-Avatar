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
    assert m["size"] == [480, 800]
    assert set(m["faces"]) == {"base", *assets.VARIANTS, *(f"{v}_talk" for v in assets.MOODS)}
    assert m["overlays"] == list(assets.MOUTHS)
    x, y, w, h = m["face_rect"]
    assert 100 < w < 300 and 100 < h < 300 and x >= 0 and y >= 0
    assert (out / "manifest.json").exists() and json.loads((out / "manifest.json").read_text())["face_rect"] == [x, y, w, h]
    plate = np.asarray(Image.open(out / "plate.png"))
    assert plate.shape == (800, 480, 3)
    base_face = np.asarray(Image.open(out / "faces" / "base.png"))
    assert base_face.shape == (h, w, 3) and np.array_equal(base_face, plate[y:y + h, x:x + w])
    # a variant sprite differs from the base face inside the rect, but matches it along the rect border (feathered)
    happy = np.asarray(Image.open(out / "faces" / "happy.png")).astype(int)
    assert happy.shape == (h, w, 3) and np.abs(happy - base_face.astype(int)).max() > 60
    border = np.concatenate([happy[0] - base_face[0].astype(int), happy[-1] - base_face[-1].astype(int)])
    assert np.abs(border).max() < 12
    # mouth overlays are RGBA and only touch the lower face; <mood>_talk keeps the eyes but has the neutral mouth
    ah = np.asarray(Image.open(out / "faces" / "mouth_ah.png"))
    assert ah.shape == (h, w, 4)
    mouth_rows = np.where(ah[..., 3].max(1) > 128)[0]                   # feathered edge spills a little above the box
    assert mouth_rows.min() + y >= assets.MOUTH_BOX[1] and ah[..., 3].max() == 255
    talk = np.asarray(Image.open(out / "faces" / "happy_talk.png")).astype(int)
    eyes, mouth = slice(0, assets.TALK_CUT_Y - y - 3 * assets.FEATHER), ah[..., 3] > 128
    assert np.abs(talk[eyes] - happy[eyes]).max() < 30 and np.abs(talk[eyes] - base_face[eyes].astype(int)).max() > 60
    assert np.abs(talk - base_face.astype(int))[mouth].mean() < np.abs(happy - base_face.astype(int))[mouth].mean() / 4
    lower = slice(assets.TALK_CUT_Y - y + 3 * assets.FEATHER, h)         # cheeks, lips, jaw: neutral
    assert np.abs(talk[lower] - base_face[lower].astype(int)).max() < 12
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
    # while speaking the expression stays in the eyes and the mouth goes neutral between words
    f = lk.frame(snap(emotion="happy", emotion_until=20.0, state="speaking", speaking="u"), 10.0)
    assert f.face == "happy_talk" and f.glow == MOOD["happy"] and f.mouth_open == 0.0
    assert lk.frame(snap(state="thinking", speaking="u"), 10.0).face == "thinking_talk"
    assert lk.frame(snap(state="speaking", speaking="u"), 10.0).face == "base"


def test_look_face_crossfade():
    lk = Look(random.Random(1))
    lk.next_blink = 1e9
    happy = snap(emotion="happy", emotion_until=40.0)
    assert lk.frame(happy, 10.0).face_prev is None                                   # first face: no fade
    f = lk.frame(dict(happy, state="speaking", speaking="u"), 20.0)                  # grin -> talk face
    assert f.face == "happy_talk" and f.face_prev == "happy" and f.face_mix == 0.0
    f = lk.frame(dict(happy, state="speaking", speaking="u"), 20.05)
    assert f.face_prev == "happy" and f.face_mix == pytest.approx(0.5)
    assert lk.frame(dict(happy, state="speaking", speaking="u"), 20.2).face_prev is None
    lk.blink_start = 21.0                                                            # a blink is not faded
    f = lk.frame(dict(happy, state="speaking", speaking="u"), 21.05)
    assert f.face == "blink" and f.face_prev is None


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
    assert f.face == "base" and f.mouth_open == pytest.approx(1.0) and f.mouth_oo == 0  # first value lands at once
    lk.mouth(0.6, 10.033, shape=-0.6)
    f = lk.frame(sp, 10.033)
    assert 0.3 < f.mouth_open < 0.95 and 0.2 < f.mouth_oo < 0.8                     # smoothed on the way down and towards oo
    opens = []
    for i in range(1, 15):
        lk.mouth(0.6, 10.033 + i * 0.033, shape=-0.6)
        opens.append(lk.frame(sp, 10.033 + i * 0.033).mouth_open)
    assert all(a >= b for a, b in zip(opens, opens[1:])) and opens[-1] == pytest.approx((0.6 - 0.35) / 0.50, abs=0.02)
    assert lk.frame(sp, 10.5).mouth_oo > 0.95                                        # shape -0.6 -> fully rounded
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
