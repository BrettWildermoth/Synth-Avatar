# Project Synth — current implementation

> Describes what is **actually built**, not the plan (see `01-design-spec.md` for that).
> Kept in step with `diagrams/avatar-architecture-current.png` — update both in the same commit.
> A copy lives in the claude.ai project "Project Synth" (`project-synth-architecture-current.md`).

**As of:** 2026-12-08, commit 17f7994 — spike 1b + 4

**What exists:** LivePortrait animating the Gemini base image (framing B, 480×800) on an RTX 4070 Laptop GPU (8 GB), Windows. Benchmark spike only; no app yet.

## Pipeline (swimlanes: layer × stage)

| Layer | Build once (offline) | Source prep (once, 1.1 s) | Drive (per frame) | Render (per frame) | Compose (per frame) | Output |
|---|---|---|---|---|---|---|
| Files on disk | warping_spade.onnx (stock LivePortrait) | source_b_480x800.png (framing B crop of base.jpg) | motion templates .pkl (d0, talking, shake_face) | | | clips/*.mp4, results/*.json, gpu_*.csv |
| Offline build | build_engine.py: ONNX → fp16 (GridSample kept fp32) → TensorRT engine, 28 s | | | | | |
| CPU · Python 3.11 (uv venv per test) | | Face detect + crop (InsightFace, onnxruntime CPU) | Driver generator (template ping-pong, or synthetic blink + lip-open) | | | d2h → uint8 frame 0.4 ms, imageio MP4 writer |
| GPU · PyTorch 2.3 cu121 fp16 | | Source features (f_s, keypoints x_s, paste-back mask) | Motion + stitching MLP → x_d, 1.3 ms | | GPU paste-back (grid_sample + mask) 0.4 ms → 480×800 | |
| GPU · TensorRT 11.5 fp16 | | | | Warping + SPADE engine 32–35 ms → 512×512 face crop; 5 min sustained 28.6 fps | | |
| Measurement (spike/common/bench.py) | Shared harness | | Per-stage timers (perf_counter + cuda sync) | Fidelity: PSNR vs PyTorch 54–56 dB | GpuLogger (nvidia-smi → CSV) | Stats → JSON → RESULTS.md |

## Numbers

- Per-frame budget at 25 fps = 40 ms; measured **34–37 ms → 27–29 fps** (p90 ≤ 38 ms). Headroom ~3–6 ms.
- PyTorch-only path: ~12 fps (warp 22 + decode 42 ms on GPU).
- VRAM +1.9 GB over desktop baseline (peak 3.5 GB of 8).
- 5-min sustained: 28.6 fps median, p90 36.8 ms; no throttling (SM 2295→2280 MHz, 110 W, max 88 °C).
- Agent SDK spike (not built into the pipeline): Haiku 5.5 0.95 s to first sentence, session start-up ~2 s.

## Pending checks

- **Hair crown stretches under head pose** (Brett, clip review 2026-12-08): worst with `talking` / `shake_face`,
  minimal with lip/eye retarget only. TensorRT clips preferred over PyTorch.
- Agent SDK turn-2 latency spike (2.8–4.3 s) — try a warm-up turn.
- Spike tests 2, 3, 5, 6: Whisper → Kokoro → mouth sync → everything together.

## Designed, not built yet

Mic + VAD (push-to-talk) · Whisper STT · Agent SDK session (Max plan; spike measured 0.95 s) · Kokoro TTS · Event bus (local WebSocket) · MCP server + hooks (Claude Code) · Avatar window (live renderer) · Board bridge (STM32F469I-DISCO companion display).
