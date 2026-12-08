"""Push-to-talk recorder for the Whisper spike.

For each line: press Enter, say the line, press Enter again. 16 kHz mono WAV per line plus
the reference text, in recordings/. Re-run to redo a line: `record.py 7` records line 7 only.
Speak naturally, as you would to Synth; don't over-enunciate.

  .venv/Scripts/python record.py [line numbers...] [--device N]
"""
from __future__ import annotations

import argparse
import json
import queue
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf

HERE = Path(__file__).resolve().parent
OUT = HERE / "recordings"
SR = 16000

LINES = [
    "Hey Synth, are you there?",
    "Synth, check the build and tell me if it passed.",
    "What's the difference between COBS and SLIP framing?",
    "Flash the F469 discovery board and run the panel test.",
    "Okay, that looks good, thanks.",
    "Can you open the results file and read me the latency numbers?",
    "Set the USB CDC baud rate to one one five two hundred.",
    "Synth, how much VRAM is the TensorRT engine using?",
    "Remind me tomorrow to order more JST connectors.",
    "No wait, stop. Actually use the HAL instead of the LL drivers.",
    "I'm typing while I talk. Can you still understand me, Synth?",  # type on the keyboard while saying this
]


def record_one(i: int, text: str, device):
    note = "   <-- TYPE ON THE KEYBOARD WHILE YOU SAY THIS" if i == len(LINES) else ""
    print(f"\n[{i:2d}/{len(LINES)}] \"{text}\"{note}")
    input("      Enter to start... ")
    q: queue.Queue = queue.Queue()
    with sd.InputStream(samplerate=SR, channels=1, dtype="float32", device=device,
                        callback=lambda d, f, t, s: q.put(d.copy())):
        input("      recording -- Enter to stop ")
    chunks = []
    while not q.empty():
        chunks.append(q.get())
    audio = np.concatenate(chunks)[:, 0] if chunks else np.zeros(0, np.float32)
    peak = float(np.abs(audio).max()) if audio.size else 0.0
    path = OUT / f"u{i:02d}.wav"
    sf.write(path, audio, SR, subtype="PCM_16")
    warn = "  (quiet: move the mic closer?)" if peak < 0.05 else ("  (clipping!)" if peak > 0.99 else "")
    print(f"      saved {path.name}: {audio.size / SR:.1f} s, peak {peak:.2f}{warn}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lines", nargs="*", type=int, help="1-based line numbers to (re)record; default all")
    ap.add_argument("--device", type=int, default=None, help="input device index (default: system default)")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    dev = sd.query_devices(a.device if a.device is not None else sd.default.device[0])
    print(f"Mic: {dev['name']} ({dev['hostapi'] and sd.query_hostapis(dev['hostapi'])['name'] or 'MME'})")
    todo = a.lines or list(range(1, len(LINES) + 1))
    for i in todo:
        record_one(i, LINES[i - 1], a.device)
    (OUT / "references.json").write_text(json.dumps({f"u{i:02d}": t for i, t in enumerate(LINES, 1)}, indent=2))
    print(f"\nDone. {len(todo)} file(s) in {OUT}")


if __name__ == "__main__":
    main()
