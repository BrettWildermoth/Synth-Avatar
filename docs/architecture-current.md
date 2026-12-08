# Project Synth — current implementation

> Describes what is **actually built**, not the plan (see `01-design-spec.md` for that).
> Kept in step with `diagrams/avatar-architecture-current.png` — update both in the same commit.
> A copy lives in the claude.ai project "Project Synth" (`project-synth-architecture-current.md`).

**As of:** 2026-12-08, commit 548e7b5 — spike 1b + 1d + 3 + 4

**What exists:** LivePortrait animating the Gemini base image (framing B, 480×800; wide face crop + headroom)
plus a procedural body layer (chest breathing, sway) — variant **V9**, chosen by Brett 2026-12-08, on an RTX 4070 Laptop GPU (8 GB), Windows. Benchmark spike only; no app yet.

## Pipeline (swimlanes: layer × stage)

| Layer | Build once (offline) | Source prep (once, 1.1 s) | Drive (per frame) | Render (per frame) | Compose (per frame) | Output |
|---|---|---|---|---|---|---|
| Files on disk | warping_spade.onnx (stock LivePortrait) | src_framingB_pad.png (framing B + 170 px headroom, background extended) | motion templates .pkl (d0, talking, shake_face) | | | clips/*.mp4, results/*.json, gpu_*.csv |
| Offline build | build_engine.py: ONNX → fp16 (GridSample kept fp32) → TensorRT engine, 28 s | | | | | |
| CPU · Python 3.11 (uv venv per test) | | Face detect + crop (InsightFace, CPU); wide crop scale 2.7 | Driver generator (template ping-pong, or synthetic blink + lip-open) | | | d2h → uint8 frame 0.4 ms, imageio MP4 writer |
| GPU · PyTorch 2.3 cu121 fp16 | | Source features (f_s, keypoints x_s, paste-back mask) | Motion + stitching MLP → x_d, 0.7 ms | | GPU paste-back (grid_sample + mask) 0.4 ms, cut to 480×800 → body layer (chest/bust box rises 2.2 px, bust 3.4 px peak, 8 s breath · sway ±0.8°) 0.55 ms | |
| GPU · TensorRT 11.5 fp16 | | | | Warping + SPADE engine 32–35 ms → 512×512 face crop; 5 min sustained 28.6 fps | | |
| Measurement (spike/common/bench.py) | Shared harness | | Per-stage timers (perf_counter + cuda sync) | Fidelity: PSNR vs PyTorch 54–56 dB | GpuLogger (nvidia-smi → CSV) | Stats → JSON → RESULTS.md |

## Numbers

- Per-frame budget at 25 fps = 40 ms. Idle-GPU timing (V5; V9 the same within noise): **33.7 ms → 29.7 fps** (p90 34.4 ms;
  motion 0.7 · TRT 31.5 · paste 0.4 · body 0.55 · d2h 0.4). Headroom ~6 ms.
- PyTorch-only path: ~12 fps (warp 22 + decode 42 ms on GPU).
- VRAM +1.9 GB over desktop baseline (peak 3.5 GB of 8).
- 5-min sustained: 28.6 fps median, p90 36.8 ms; no throttling (SM 2295→2280 MHz, 110 W, max 88 °C).
- Agent SDK spike (not built into the pipeline): Haiku 5.5 0.95 s to first sentence, session start-up ~2 s.
- Kokoro TTS spike (not built in): GPU 0.15 s to first audio (p90 0.24 s), RTF 0.033, +1.1 GB VRAM; CPU int8 0.6–0.7 s,
  RTF 0.2. The ONNX STFT op has no CUDA kernel — replaced with a Conv DFT (`spike/03_kokoro/fix_stft.py`).

## Pending checks

- Shoulder lifts removed from the idle loop (Brett: too much on a fixed schedule); to be driven by speech
  (sentence starts / energy) in the app, and re-judged then.
- Agent SDK turn-2 latency spike (2.8–4.3 s) — try a warm-up turn.
- Kokoro: voice `af_jessica` / `af_heart` (D16). Patched-STFT GPU audio rang for Brett; the model is chaotic to 1e-7 in
  its STFT input so no implementation "matches" — Brett to listen to stock-GPU (0.2 s) vs patched (0.15 s); GPU vs CPU in test 6.
- Spike tests 2, 5, 6: Whisper → mouth sync → everything together.

## Designed, not built yet

Mic + VAD (push-to-talk) · Whisper STT · Agent SDK session (Max plan; spike measured 0.95 s) · Kokoro TTS (spike measured 0.15–0.2 s GPU) · Event bus (local WebSocket) · MCP server + hooks (Claude Code) · Avatar window (live renderer) · Board bridge (STM32F469I-DISCO companion display).
