"""faster-whisper benchmark for the spike, test 2: Brett's 11 push-to-talk recordings (recordings/uNN.wav, 16 kHz).

Per model x compute type:
  load_s        model load (once per call session)
  latency_ms    end of audio -> final text, i.e. transcribe() wall time for the whole file (push-to-talk: the file
                is what we have when the key is released; no streaming)
  wer           word error rate vs references.json after normalisation (case, punctuation, number words)
  synth         how the wake word "Synth" came out in the 4 lines that contain it
  vram          nvidia-smi peak minus the reading before load

  .venv/Scripts/python bench_whisper.py [--models small.en medium.en ...] [--compute float16 int8_float16] [--beam 1 5]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))

import truststore  # noqa: E402

truststore.inject_into_ssl()                      # AVG re-signs TLS; HF downloads need the Windows store
# ctranslate2 on Windows finds cuBLAS/cuDNN through the DLL search path
for d in (HERE / ".venv/Lib/site-packages/nvidia").glob("*/bin"):
    os.add_dll_directory(str(d))
    os.environ["PATH"] = str(d) + os.pathsep + os.environ["PATH"]

from faster_whisper import WhisperModel  # noqa: E402

from bench import GpuLogger, gpu_snapshot, now, save_results, stats  # noqa: E402

REC = HERE / "recordings"
REFS = json.loads((REC / "references.json").read_text())
NUM = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8",
       "nine": "9", "zero": "0", "hundred": "100"}


CONTRACTIONS = {"i'm": "i am", "what's": "what is", "that's": "that is", "it's": "it is", "don't": "do not",
                "can't": "can not", "you're": "you are", "we're": "we are", "let's": "let us"}
GLOSSARY = ("Synth, the assistant. HAL and LL drivers, STM32 F469 discovery board, TensorRT, VRAM, USB CDC baud rate, "
            "COBS and SLIP framing, JST connectors.")


def norm(s: str) -> list[str]:
    s = s.lower().replace("-", " ")
    for a, b in CONTRACTIONS.items():
        s = s.replace(a, b)
    s = re.sub(r"[^a-z0-9' ]+", " ", s)
    s = s.replace("tensor rt", "tensorrt")
    s = re.sub(r"\bok\b", "okay", s)
    words, out = [NUM.get(w, w) for w in s.split()], []
    for w in words:                     # join spoken digit runs: "one one five two hundred" -> 115200
        if w.isdigit() and out and out[-1].isdigit():
            out[-1] += "00" if w == "100" else w
        else:
            out.append(w)
    return out


def wer(ref: list[str], hyp: list[str]) -> tuple[int, int]:
    """Levenshtein word edits, and reference length."""
    d = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, h in enumerate(hyp, 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r != h))
            prev, d[j] = d[j], cur
    return d[len(hyp)], len(ref)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["small.en", "medium.en", "large-v3-turbo", "distil-large-v3"])
    ap.add_argument("--compute", nargs="+", default=["float16", "int8_float16"])
    ap.add_argument("--beam", nargs="+", type=int, default=[1])
    ap.add_argument("--prompt", nargs="+", default=["none"], choices=["none", "glossary"],
                    help="initial_prompt variants: none, or a glossary of project words")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    files = sorted(REC.glob("u*.wav"))
    out = {}
    for name in a.models:
        for ct in a.compute:
            key = f"{name}/{ct}"
            base = float(gpu_snapshot()["memory.used"])
            with GpuLogger(HERE / "results" / f"gpu_{name}_{ct}.csv") as g:
                t = now()
                try:
                    model = WhisperModel(name, device=a.device, compute_type=ct)
                except Exception as e:                       # e.g. compute type unsupported
                    print(f"{key}: FAILED {str(e)[:120]}")
                    continue
                load_s = now() - t
                # warm-up: first call pays for kernel selection
                list(model.transcribe(str(files[0]), language="en", beam_size=1)[0])
                res = {}
                for beam, pv in [(b, p) for b in a.beam for p in a.prompt]:
                    rows, edits, n_ref = [], 0, 0
                    for f in files:
                        t = now()
                        segs, info = model.transcribe(str(f), language="en", beam_size=beam, vad_filter=False,
                                                      condition_on_previous_text=False,
                                                      initial_prompt=GLOSSARY if pv == "glossary" else None)
                        text = " ".join(s.text.strip() for s in segs)
                        ms = (now() - t) * 1000
                        e, n = wer(norm(REFS[f.stem]), norm(text))
                        edits += e; n_ref += n
                        synth = re.findall(r"\b\w*s[iy]n\w*\b", text, re.I) if "Synth" in REFS[f.stem] else None
                        rows.append(dict(file=f.stem, ms=ms, audio_s=info.duration, text=text, edits=e, n=n, synth=synth))
                    rk = f"beam{beam}" + ("_glossary" if pv == "glossary" else "")
                    res[rk] = dict(latency=stats([r["ms"] for r in rows]), wer=edits / n_ref,
                                   errors=edits, words=n_ref, prompt=pv,
                                   synth=[(r["file"], r["synth"]) for r in rows if r["synth"] is not None],
                                   rows=rows)
                    r = res[rk]
                    print(f"{key:28s} {rk:15s}: load {load_s:4.1f} s | latency median {r['latency']['median']:5.0f} ms "
                          f"p90 {r['latency']['p90']:5.0f} max {r['latency']['max']:5.0f} | WER {r['wer']*100:4.1f}% "
                          f"({edits}/{n_ref}) | Synth -> {[s for _, s in r['synth']]}", flush=True)
                del model
            out[key] = dict(model=name, compute=ct, load_s=load_s, vram_delta_mib=g.peak_mib - base, **res)
            print(f"{'':28s} VRAM +{g.peak_mib - base:.0f} MiB")
    p = save_results(HERE / "results" / f"bench_whisper{('_' + a.tag) if a.tag else ''}.json", out)
    print("->", p.name)


if __name__ == "__main__":
    main()
