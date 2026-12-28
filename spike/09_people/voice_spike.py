"""Spike 9b: can a speaker embedding tell Brett's voice from others?  (D49 planning, 2026-12-28)

  python voice_spike.py embed OUT_NPZ WAV...                  one embedding per file (any sample rate; mono or first channel)
  python voice_spike.py segments OUT_NPZ WAV [--min 1.5]      Silero VAD -> one embedding per speech segment of a recording
  python voice_spike.py compare BRETT_NPZ OTHER_NPZ...        same-speaker vs different-speaker cosine similarity
  python voice_spike.py lengths BRETT_WAV...                  how the score falls with clip length (1, 1.5, 2, 3 s chunks)

Model: WeSpeaker ResNet34-LM (VoxCeleb, 256-d) through sherpa-onnx on the CPU. Nothing here is committed but the script.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import sherpa_onnx
import soundfile as sf

HERE = Path(__file__).resolve().parent
MODEL = str(HERE / "models" / "wespeaker_en_voxceleb_resnet34_LM.onnx")
VAD = str(HERE / "models" / "silero_vad_sherpa.onnx")


def extractor():
    cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=MODEL, num_threads=1, debug=False, provider="cpu")
    return sherpa_onnx.SpeakerEmbeddingExtractor(cfg)


def load(path):
    d, sr = sf.read(path, dtype="float32", always_2d=True)
    return d[:, 0], sr


def embed_one(ex, samples, sr):
    t = time.perf_counter()
    s = ex.create_stream()
    s.accept_waveform(sample_rate=sr, waveform=samples)
    s.input_finished()
    e = np.array(ex.compute(s), dtype=np.float32)
    e /= np.linalg.norm(e) + 1e-9
    return e, (time.perf_counter() - t) * 1000


def embed(args):
    ex = extractor()
    feats, names, ms = [], [], []
    for w in args.wavs:
        d, sr = load(w)
        e, dt = embed_one(ex, d, sr)
        feats.append(e)
        names.append(Path(w).stem)
        ms.append(dt)
        print(f"{Path(w).stem:36s} {len(d) / sr:5.1f} s  {dt:6.1f} ms")
    np.savez(args.out, feats=np.array(feats), names=np.array(names))
    print(f"saved {args.out}: {len(feats)} embeddings, {np.mean(ms):.0f} ms mean")


def segments(args):
    d, sr = load(args.wav)
    if sr != 16000:
        import math
        n = int(math.floor(len(d) * 16000 / sr))
        d = np.interp(np.linspace(0, len(d) - 1, n), np.arange(len(d)), d).astype(np.float32)
        sr = 16000
    cfg = sherpa_onnx.VadModelConfig()
    cfg.silero_vad.model = VAD
    cfg.silero_vad.threshold = 0.5
    cfg.silero_vad.min_silence_duration = 0.6
    cfg.silero_vad.min_speech_duration = 0.3
    cfg.sample_rate = sr
    vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=60)
    win = cfg.silero_vad.window_size
    segs = []
    for i in range(0, len(d) - win, win):
        vad.accept_waveform(d[i:i + win])
        while not vad.empty():
            seg = vad.front
            segs.append((seg.start / sr, np.array(seg.samples, dtype=np.float32)))
            vad.pop()
    vad.flush()
    while not vad.empty():
        seg = vad.front
        segs.append((seg.start / sr, np.array(seg.samples, dtype=np.float32)))
        vad.pop()
    ex = extractor()
    feats, names = [], []
    for t0, s in segs:
        if len(s) / sr < args.min:
            continue
        e, _ = embed_one(ex, s, sr)
        feats.append(e)
        names.append(f"{t0:06.1f}s_{len(s) / sr:.1f}s")
    np.savez(args.out, feats=np.array(feats), names=np.array(names))
    print(f"{len(segs)} speech segments, {len(feats)} of {args.min} s or longer -> {args.out}")


def stats(name, v):
    v = np.asarray(v)
    if len(v) == 0:
        print(f"{name:34s} (none)")
        return
    print(f"{name:34s} n={len(v):3d}  min {v.min():+.3f}  mean {v.mean():+.3f}  max {v.max():+.3f}")


def compare(args):
    b = np.load(args.brett)["feats"]
    centroid = b.mean(axis=0)
    centroid /= np.linalg.norm(centroid)
    print(f"Brett: {len(b)} embeddings")
    iu = np.triu_indices(len(b), 1)
    stats("same: pairwise", (b @ b.T)[iu])
    loo = []
    for i in range(len(b)):
        c = np.delete(b, i, axis=0).mean(axis=0)
        loo.append(float(b[i] @ (c / np.linalg.norm(c))))
    stats("same: leave-one-out vs centroid", loo)
    worst = -1.0
    for o in args.others:
        z = np.load(o)
        s = z["feats"] @ centroid
        stats(f"other: {Path(o).stem}", s)
        for n, v in sorted(zip(z["names"], s), key=lambda x: -x[1])[:4]:
            print(f"    {n}: {v:+.3f}")
        worst = max(worst, float(s.max()) if len(s) else -1)
    print(f"\nBrett's weakest same-speaker (LOO) {min(loo):+.3f}; strongest other {worst:+.3f}; gap {min(loo) - worst:+.3f}")


def lengths(args):
    ex = extractor()
    full = []
    for w in args.wavs:
        d, sr = load(w)
        full.append(embed_one(ex, d, sr)[0])
    centroid = np.mean(full, axis=0)
    centroid /= np.linalg.norm(centroid)
    for L in (1.0, 1.5, 2.0, 3.0):
        sims = []
        for w in args.wavs:
            d, sr = load(w)
            n = int(L * sr)
            for i in range(0, len(d) - n + 1, n):
                sims.append(float(embed_one(ex, d[i:i + n], sr)[0] @ centroid))
        stats(f"{L:.1f} s chunks vs full-clip centroid", sims)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("embed")
    e.add_argument("out")
    e.add_argument("wavs", nargs="+")
    s = sub.add_parser("segments")
    s.add_argument("out")
    s.add_argument("wav")
    s.add_argument("--min", type=float, default=1.5)
    c = sub.add_parser("compare")
    c.add_argument("brett")
    c.add_argument("others", nargs="+")
    ln = sub.add_parser("lengths")
    ln.add_argument("wavs", nargs="+")
    a = ap.parse_args()
    {"embed": embed, "segments": segments, "compare": compare, "lengths": lengths}[a.cmd](a)
