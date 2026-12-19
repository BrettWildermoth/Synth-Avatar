"""Contact sheets of the retargeted clips (spike): stills from the robot window, a row of front views and a row of
side views per clip, written to tools/robot/mocap_sheets/<clip>.jpg. Needs Godot in tools/godot and Pillow.

  uv run --no-project --with pillow python tools/robot/mocap_sheet.py [clip ...] [--n 12]
"""
import argparse, json, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
GODOT = sorted((ROOT / "tools" / "godot").glob("Godot_v*_console.exe"))[0]
OUT = Path(__file__).resolve().parent / "mocap_sheets"


def shot(clip: str, spec: dict, t: float, yaw: int) -> Path:
    png = OUT / "frames" / f"{clip}_{yaw:02d}_{t:05.2f}.png"
    a = [str(GODOT), "--path", str(ROOT / "app" / "robot"), "--", f"--glb={ROOT / 'assets/robot/synth.glb'}",
         f"--screenshot={png}", "--windowed", "--no-top", "--no-backplates", "--scene=studio", "--state=idle"]
    a += [f"--dance={t}", f"--style={clip}"] if spec.get("loop") else [f"--gesture={clip}", f"--at={t}"]
    if yaw:
        a.append(f"--yaw={yaw}")
    for _ in range(3):                           # six Godot instances at once: a shot can come back without its PNG
        subprocess.run(a, capture_output=True, timeout=120)
        if png.exists():
            break
    return png


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", nargs="*")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--strip", metavar="NAME", help="one sheet NAME.jpg with a row of front views per clip")
    a = ap.parse_args()
    clips = json.loads((ROOT / "app/robot/mocap_clips.json").read_text())
    (OUT / "frames").mkdir(parents=True, exist_ok=True)
    if a.strip:                                   # one sheet for many clips: a row of front views each
        names = a.clips or list(clips)
        jobs = [(n, clips[n], round(clips[n]["len"] * (i + 0.5) / a.n, 2), 0) for n in names for i in range(a.n)]
        with ThreadPoolExecutor(4) as ex:
            pngs = list(ex.map(lambda j: shot(*j), jobs))
        sheet = Image.new("RGB", (200 * a.n, 333 * len(names)), "black")
        d = ImageDraw.Draw(sheet)
        for i, p in enumerate(pngs):
            xy = (200 * (i % a.n), 333 * (i // a.n))
            sheet.paste(Image.open(p).convert("RGB").resize((200, 333)), xy)
            d.text((xy[0] + 5, xy[1] + 5), f"{jobs[i][0]} {jobs[i][2]:.1f}s", fill="white")
        sheet.save(OUT / (a.strip + ".jpg"), quality=88)
        print("wrote", OUT / (a.strip + ".jpg"))
        return
    for name in a.clips or clips:
        spec = clips[name]
        times = [round(spec["len"] * (i + 0.5) / a.n, 2) for i in range(a.n)]
        jobs = [(name, spec, t, yaw) for yaw in (0, 90) for t in times]
        with ThreadPoolExecutor(4) as ex:
            pngs = list(ex.map(lambda j: shot(*j), jobs))
        tiles = [Image.open(p).convert("RGB").resize((240, 400)) for p in pngs]
        sheet = Image.new("RGB", (240 * a.n, 800), "black")
        d = ImageDraw.Draw(sheet)
        for i, im in enumerate(tiles):
            sheet.paste(im, (240 * (i % a.n), 400 * (i // a.n)))
            d.text((240 * (i % a.n) + 6, 400 * (i // a.n) + 6), f"{name} {jobs[i][2]:.2f}s" + (" side" if jobs[i][3] else ""), fill="white")
        sheet.save(OUT / f"{name}.jpg", quality=88)
        print("wrote", OUT / f"{name}.jpg")


if __name__ == "__main__":
    sys.exit(main())
