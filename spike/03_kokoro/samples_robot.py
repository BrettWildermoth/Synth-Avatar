"""Voice samples for Synth the robot (O8, D32): male Kokoro voices pitched up towards the middle.

Pitch shift without a vocoder: Kokoro synthesises at speed 1/f (longer), the audio is resampled by f (shorter) ->
pitch and formants both rise by n semitones (f = 2^(n/12)) and the duration comes back to normal. Clean (no phase
artefacts), ~0 ms extra, and it is what the voice process will do live.

Run from app/.venv:  ..\\app\\.venv\\Scripts\\python samples_robot.py
Writes samples/robot_<voice>_+<n>.wav and samples/_robot_all.wav (every candidate in a row, order in _robot_all.txt).
"""
from __future__ import annotations

import sys
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "app"))
from synth.voice import SR, KokoroSynth  # noqa: E402

VOICES = ("am_michael", "am_fenrir", "bm_george")
SEMITONES = (0, 3, 5)
LINE = ("Hi Brett, Synth here. The build passed and I've flashed the board, so you can try it whenever you like. "
        "One thing: the UART still drops a byte now and then at the higher baud rate.")


def shifted(k: KokoroSynth, text: str, voice: str, semis: float) -> np.ndarray:
    f = 2 ** (semis / 12)
    k.voice, k.speed = voice, 1 / f
    a = k.synth(text)
    if semis == 0:
        return a
    n = int(round(len(a) / f))
    x = np.arange(n) * f
    return np.interp(x, np.arange(len(a)), a).astype(np.float32)


def save(path: Path, a: np.ndarray) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.clip(a, -1, 1) * 32767).astype(np.int16).tobytes())


def main() -> None:
    out = HERE / "samples"; out.mkdir(exist_ok=True)
    k = KokoroSynth(HERE.parents[1] / "app" / "models" / "kokoro")
    gap = np.zeros(int(0.7 * SR), np.float32)
    all_, order = [], []
    for v in VOICES:
        for s in SEMITONES:
            a = shifted(k, LINE, v, s)
            name = f"robot_{v}_+{s}"
            save(out / f"{name}.wav", a)
            all_ += [a, gap]
            order.append(name)
            print(f"{name:26s} {len(a) / SR:5.2f} s")
    save(out / "_robot_all.wav", np.concatenate(all_))
    (out / "_robot_all.txt").write_text("\n".join(order) + "\n")
    print("->", out)


if __name__ == "__main__":
    main()
