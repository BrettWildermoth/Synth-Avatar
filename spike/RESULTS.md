# Spike results

Fill in per `docs/02-spike-plan.md`.

## Environment
- GPU / driver / CUDA: RTX 4070 Laptop GPU, 8188 MiB, driver 617.14, CUDA UMD 13.4 (no toolkit; wheels bring their own runtime). Power limit not reported on this laptop — log power draw + SM clock instead.
- Idle VRAM (desktop only): ~1.4–1.7 GB
- Python: 3.11.18 (uv-managed), one venv per test; uv 0.13.13
- Network: AVG HTTPS scanning re-signs TLS → uv `--system-certs`; Python downloads need the Windows cert store
- Packages + versions: per test, dumped into each `results.json`

## Results
| Measure | Target | Result | Notes |
|---|---|---|---|
| LivePortrait fps at 480×800 (alone) | ≥ 25 fps | **27–29 fps** TensorRT 11.5 fp16 + GPU paste-back (PyTorch: 12) | ✅ thin margin: 34–37 ms vs 40 ms |
| LivePortrait fps with STT+TTS loaded | ≥ 20 fps | | |
| Whisper end-of-speech → text | ≤ 0.5 s | | |
| Kokoro time to first audio | ≤ 0.3 s | | |
| Agent SDK time to first sentence | ≤ 1.5 s | | |
| End of user speech → avatar speaking | ≤ 2.5 s | | |
| Total VRAM, all loaded | ≤ 6 GB | | |
| LivePortrait fps, 5 min sustained | ≥ 20 fps | **28.6 fps** median, p90 36.8 ms, max 49.3 ms (8500 frames) | ✅ no throttling: SM 2295→2280 MHz, 110 W, 76→85 °C (max 88) |
| Agent SDK session start-up | report | | |
| Visual quality | Brett happy | | |
| Mouth sync | looks like talking | | |

## Observations

### 1. LivePortrait — PyTorch (torch 2.3.0+cu121, fp16, paste-back on) — 2026-12-07
Source: framing B 480×800. 250 frames per mode after 25 warm-up; `bench_lp.py`, `results/bench_fp16.json`.

| Mode | ms/frame (median) | p90 | fps seq | fps GPU-bound |
|---|---|---|---|---|
| template `d0` (video-derived) | 81.9 | 87.0 | 12.2 | 15.4 |
| template `talking` | 84.8 | 89.9 | 11.8 | 15.2 |
| template `shake_face` | 85.6 | 89.8 | 11.7 | 15.1 |
| eye + lip retarget only | 88.6 | 94.0 | 11.3 | 14.6 |

Stage split (template `talking`): motion 1.3 · **warp 21.8 · decode 42.3** (GPU) · d2h 5.3 · paste 13.5 ms (CPU).

- GPU not throttled: P0, SM 2.4–2.5 GHz, ~86 W, 78 °C median / 83 °C max, AC + Turbo plan.
  The 64 ms GPU time is the real cost on this part (paper: ~13 ms on a 4090; ~4–5× compute gap).
- VRAM: ~1.7 GB over the desktop baseline (nvidia-smi peak 3.2 GB total). Fits the 6 GB budget.
- Model load 2.3 s; one-off source prep (face detect + features) 1.1 s.
- CPU stages (d2h + paste ≈ 19 ms) can overlap the next frame's GPU work → ceiling ~15 fps from PyTorch.
- onnxruntime-gpu 1.18 can't load its CUDA provider (CUDA 11 libs absent) → face detection on CPU.
  Only affects one-off source prep, not per frame.
- Visual (stills): identity stable, smile/teeth natural, no paste-back seam, hair edges clean on
  `shake_face`. Choker/piping untouched (outside face crop). Clips in `01_liveportrait/clips/` for Brett.

### 1b. LivePortrait — TensorRT 11.5 (pip, no plugin, no CUDA toolkit) — 2026-12-07
`spike/01b_fasterlp/`: `build_engine.py` (ONNX → engine), `bench_trt.py` (reuses the 01 rig; swaps warp+decode
for the engine and does paste-back on the GPU). Results in `01b_fasterlp/results/`.

| Engine | ms/frame | fps | PSNR vs PyTorch fp16 |
|---|---|---|---|
| TRT fp32 | 98–102 | ~10 | 64 dB |
| **TRT fp16** (GridSample kept fp32) | **34–37** (p90 ≤ 38) | **27.4–29.3** | 54–56 dB (visually identical) |

- TRT engine 32–35 ms (vs 64 ms PyTorch); GPU paste-back 0.4 ms + d2h 0.4 ms (vs 19 ms on the CPU).
- VRAM ~1.9 GB over the desktop baseline (nvidia-smi peak 3.5 GB total).
- TRT 8.6 (FasterLivePortrait's requirement) has no Windows pip wheels; **TRT 11 parses the 5-D GridSample
  natively**, so the custom grid_sample_3d plugin isn't needed. TRT 11 is strongly typed → fp16 by
  converting the ONNX (onnxconverter-common), IO kept fp32.
- Engine build: fp32 62 s, fp16 28 s. Engines are GPU-specific (`*.trt` gitignored) — rebuild with
  `build_engine.py --precision fp16` if missing.
- Sustained 5 min (2026-12-08, AC, Turbo): 35.0 ms median, no clock drop. But the GPU sits at ~90 % util and
  ~110 W the whole time → fans loud, and little headroom for Whisper/Kokoro on the same GPU (test 6 will say).
  Supports the design's idea: pre-rendered idle loop, live inference only while speaking / changing state.
- Clips `01b_fasterlp/clips/trt_*.mp4` not yet reviewed by Brett.

## Recommendation
