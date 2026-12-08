"""Kokoro-82M v1.0 (kokoro-onnx / onnxruntime) benchmark for the spike, test 3.

Measures, per backend (GPU = CUDA EP, CPU = CPU EP):
  ttfa      time to first audio: phonemize + synthesise the FIRST sentence of each reply
            (replies = Synth's real Haiku replies from spike 4; every sentence is unseen by the session)
  rtf       synthesis time / audio duration, over every sentence
  stream    a long paragraph streamed sentence by sentence: playback starts when sentence 1 is ready,
            sentence n+1 is synthesised while n plays; any gap = ready(n+1) - end_of_playback(n) > 0
  vram      nvidia-smi peak minus the reading before the model loads

The stock model's STFT node has no CUDA kernel (runs on CPU, ~95 ms per call); GPU runs use
models/kokoro-v1.0-nostft.onnx from fix_stft.py (exact Conv-based DFT).

  .venv/Scripts/python bench_tts.py --backend gpu|cpu [--model FILE] [--voice af_heart] [--samples]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))

import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
import soundfile as sf  # noqa: E402

from bench import GpuLogger, gpu_snapshot, now, save_results, stats  # noqa: E402

ort.set_default_logger_severity(3)
from kokoro_onnx import Kokoro  # noqa: E402

SR = 24000
MODELS = HERE / "models"
SDK = HERE.parent / "04_agent_sdk" / "results" / "bench_sdk.json"

# voice-audition sentences, in Synth's register
SAMPLES = [
    "Hi Brett, I'm here. What are we working on today?",
    "The build passed, and all forty-two tests are green.",
    "The TensorRT engine is using about one point nine gigabytes of VRAM.",
    "Hmm, that's odd. The panel stays black after reset, so let's check the DSI clock first.",
    "No worries, I'll remind you tomorrow morning to order the JST connectors.",
]
PARAGRAPH = (
    "Okay, here's where the spike stands. LivePortrait runs at about thirty frames a second with TensorRT, "
    "which is comfortably over the target. The body layer adds breathing and a little sway for half a millisecond. "
    "Haiku gets to its first sentence in just under a second. Next we measure Whisper, then put the voice and the "
    "face together and check the mouth sync. If all of that holds, the full turn should land inside two and a half seconds."
)


def sentences(text: str) -> list[str]:
    # split after . ! ? including when a closing quote/bracket follows ('"Last Gasp." Keeps it...')
    return [s for s in re.split(r"(?<=[.!?])\s+|(?<=[.!?][\"')\]])\s+", text.strip()) if s]


def replies() -> list[str]:
    d = json.loads(SDK.read_text(encoding="utf-8"))
    d = d.get("results", d)
    out = []
    for cfg in ("haiku-low", "sonnet-low"):
        out += [t["reply"] for t in d[cfg]["turns"] if t.get("reply")]
    return out


def make(backend: str, model: str, tf32: bool = True) -> Kokoro:
    if backend == "gpu":
        ort.preload_dlls()
        prov = [("CUDAExecutionProvider", {"cudnn_conv_algo_search": "DEFAULT", "use_tf32": "1" if tf32 else "0"}),
                "CPUExecutionProvider"]
    else:
        prov = ["CPUExecutionProvider"]
    sess = ort.InferenceSession(str(MODELS / model), providers=prov)
    assert sess.get_providers()[0] == ("CUDAExecutionProvider" if backend == "gpu" else "CPUExecutionProvider")
    return Kokoro.from_session(sess, str(MODELS / "voices-v1.0.bin"))


def synth(k: Kokoro, text: str, voice: str, speed: float = 1.0):
    t = now()
    audio, sr = k.create(text, voice=voice, speed=speed, lang="en-us")
    return audio, (now() - t) * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["gpu", "cpu"], default="gpu")
    ap.add_argument("--model", default=None)
    ap.add_argument("--voice", default="af_heart")
    ap.add_argument("--samples", action="store_true", help="also write voice-audition WAVs")
    ap.add_argument("--no-tf32", action="store_true", help="GPU: full fp32 matmul/conv (default ORT uses TF32)")
    a = ap.parse_args()
    model = a.model or ("kokoro-v1.0-nostft.onnx" if a.backend == "gpu" else "kokoro-v1.0.onnx")
    tag = f"{a.backend}_{Path(model).stem}{'_notf32' if a.no_tf32 else ''}"

    base_mib = float(gpu_snapshot().get("memory.used", "nan").split()[0]) if gpu_snapshot() else float("nan")
    with GpuLogger(HERE / "results" / f"gpu_{tag}.csv") as g:
        t = now()
        k = make(a.backend, model, tf32=not a.no_tf32)
        load_ms = (now() - t) * 1000
        for s in SAMPLES[:2] + ["Okay."]:                       # warm-up (graph + allocator), not timed
            synth(k, s, a.voice)

        # 1. time to first audio + per-sentence RTF over unseen replies
        ttfa, rows = [], []
        for r in replies():
            ss = sentences(r)
            for i, s in enumerate(ss):
                audio, ms = synth(k, s, a.voice)
                dur = len(audio) / SR
                rows.append(dict(chars=len(s), ms=ms, audio_s=dur, rtf=ms / 1000 / dur))
                if i == 0:
                    ttfa.append(ms)
        # 2. streamed paragraph
        ready, durs, t0 = [], [], now()
        for s in sentences(PARAGRAPH):
            audio, _ = synth(k, s, a.voice)
            ready.append((now() - t0) * 1000)
            durs.append(len(audio) / SR * 1000)
        play_end, gaps = ready[0], []
        for i in range(len(ready)):
            start = max(ready[i], play_end)
            if i:
                gaps.append(max(0.0, ready[i] - play_end))
            play_end = start + durs[i]

        if a.samples:
            write_samples(k)
    total_ms = sum(r["ms"] for r in rows)
    total_audio = sum(r["audio_s"] for r in rows)
    out = dict(backend=a.backend, model=model, voice=a.voice, load_ms=load_ms,
               ttfa=stats(ttfa), sentence_ms=stats([r["ms"] for r in rows]),
               rtf_overall=total_ms / 1000 / total_audio, rtf=stats([r["rtf"] * 1000 for r in rows]),
               n_replies=len(ttfa), n_sentences=len(rows),
               stream=dict(first_audio_ms=ready[0], ready_ms=ready, audio_ms=durs, gaps_ms=gaps,
                           any_gap=any(x > 0 for x in gaps)),
               nvidia_smi_peak_mib=g.peak_mib, nvidia_smi_before_mib=base_mib,
               vram_delta_mib=g.peak_mib - base_mib, rows=rows)
    p = save_results(HERE / "results" / f"bench_{tag}.json", out)
    print(f"{tag}: load {load_ms:.0f} ms | TTFA median {out['ttfa']['median']:.0f} ms p90 {out['ttfa']['p90']:.0f} "
          f"max {out['ttfa']['max']:.0f} | sentence median {out['sentence_ms']['median']:.0f} ms | "
          f"RTF {out['rtf_overall']:.3f} | stream first {ready[0]:.0f} ms, gaps {['%.0f' % x for x in gaps]} | "
          f"VRAM +{out['vram_delta_mib']:.0f} MiB -> {p.name}")


def write_samples(k: Kokoro):
    d = HERE / "samples"
    d.mkdir(exist_ok=True)
    gap = np.zeros(int(0.45 * SR), np.float32)
    voices = [v for v in k.get_voices() if v[:2] in ("af", "bf")]
    first = []
    for v in voices:
        clip = []
        for s in SAMPLES:
            audio, _ = k.create(s, voice=v, speed=1.0, lang="en-us")
            clip += [audio.astype(np.float32), gap]
        sf.write(d / f"{v}.wav", np.concatenate(clip), SR)
        a1, _ = k.create(f"Hi, I'm Synth. This is the {v.split('_')[1]} voice.", voice=v, speed=1.0, lang="en-us")
        first += [a1.astype(np.float32), gap]
    sf.write(d / "_all_voices_intro.wav", np.concatenate(first), SR)
    print(f"samples: {len(voices)} voices -> {d}")


if __name__ == "__main__":
    main()
