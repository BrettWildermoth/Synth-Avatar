# Spike results

Fill in per `docs/02-spike-plan.md`. The LivePortrait tests (01, 01b, 05 mouth sync, 06 all together, 07
expressions) were removed from the repo with the Gemini avatar on 2026-12-12 (D31); their numbers below stand as the
record. 02 Whisper, 03 Kokoro and 04 Agent SDK remain.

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
| LivePortrait fps with STT+TTS loaded | ≥ 20 fps | **30.6 fps idle, 28.1 fps during turns** (median of 5; worst turn 24.8 while 3 extra sentences were synthesised) | ✅ render p90 34 → 40–62 ms while Whisper/Kokoro run |
| Whisper end-of-speech → text | ≤ 0.5 s | **small.en int8 + glossary prompt: 0.15 s** median (p90 0.20) · large-v3-turbo int8: 0.22 s · medium.en: 0.26–0.31 s | ✅ all models; WER 2 % on 11 lines, "Synth" 4/4 |
| Kokoro time to first audio | ≤ 0.3 s | **GPU stock, TF32 off: 0.20 s** median (p90 0.49 s) · CPU int8 0.6–0.7 s · (patched 0.15 s rejected: audible) | ✅ GPU; ❌ CPU (but RTF 0.2, streams fine) |
| Agent SDK time to first sentence | ≤ 1.5 s | **Haiku 5.5: 0.95 s** median, p90 1.35 s · Opus 5.5: 1.68 s · Sonnet 5.5: 1.50–1.61 s | ✅ Haiku only; worst cases 2.8–4.3 s (mostly turn 2) |
| End of user speech → avatar speaking | ≤ 2.5 s | **1.87 s** median, p90/max **2.20 s** (5 real turns, Haiku) · STT 0.42 + Claude 0.96 + TTS 0.43 + avatar 0.09 | ✅ warm-up turn 2.66 s (first Claude turn 2.0 s) |
| Total VRAM, all loaded | ≤ 6 GB | **4.7 GB** loaded, **5.2 GB** after 6 turns (+2.4 / +2.9 GB over a 2.4 GB desktop baseline) | ✅ Kokoro stays on the GPU (D17 stands) |
| LivePortrait fps, 5 min sustained | ≥ 20 fps | **28.6 fps** median, p90 36.8 ms, max 49.3 ms (8500 frames) | ✅ no throttling: SM 2295→2280 MHz, 110 W, 76→85 °C (max 88) |
| Agent SDK session start-up | report | **1.9–2.0 s** (`connect()`, spawns CLI) | once per call; hide behind push-to-talk |
| Visual quality | Brett happy | TensorRT preferred; crown stretch fixed (headroom + wide crop); **V5 chosen** | ✅ Brett likes V5 (2026-12-08) |
| Mouth sync | looks like talking | template mouth shapes (jaw drop + width) driven by loudness + brightness, lower lip lifted; `spike/05_mouthsync/clips/s1–s3.mp4` | ✅ Brett: on time, D2 "looks the best" (2026-12-09) |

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
- Clip review (Brett, 2026-12-08): TensorRT clips "seemed better"; in both, the top of the hair stretches
  while talking.

### 1c. Hair crown stretch — diagnosis (2026-12-08)
- Not the paste-back seam: the 512 crop is tilted and extends above the image (corners y = 22 and −37), and the
  paste mask is ~1.0 from row 0 to 422, so the whole crown is re-rendered.
- Scales with head pose: mean |Δ| vs source in the crown band (rows 0–140): `talking` 16.6, `shake_face` 12.2,
  `d0` 7.4, lip/eye retarget only 5.3 (≈ re-render floor). Mouth band still moves in retarget mode (8.9).
- Worst frame (`talking` #177): crown smeared upward and blurred, parting lost. The source has only ~10 px
  above the hair, so pose motion makes the warp pull from outside the image.

### 4. Claude Agent SDK — call-mode latency on the Max plan — 2026-12-08
`spike/04_agent_sdk/bench_sdk.py`, claude-agent-sdk 0.2.190 (bundled CLI). One persistent `ClaudeSDKClient`
per config, 10 spoken-style prompts, persona **Synth**, no tools, `setting_sources=[]`, partial messages on.
Auth: `apiKeySource: none` → Max-plan OAuth login (already present from Claude Code; no sign-in needed).
TTFS = first `. ! ?` in the streamed text (what TTS would start on).

| Config | TTFT med | TTFS med | TTFS p90 | TTFS max | 10-turn cost (API-equiv) |
|---|---|---|---|---|---|
| **haiku, effort low** | 0.84 s | **0.95 s** | 1.35 s | 3.74 s | $0.01 |
| haiku, thinking disabled | 0.91 s | 1.02 s | 1.37 s | 3.85 s | — |
| sonnet, effort low | 1.07 s | 1.50 s | 2.48 s | 2.79 s | $0.42 |
| sonnet, default effort | 1.25 s | 1.61 s | 2.88 s | 4.06 s | — |
| opus, effort low | 1.49 s | 1.72 s | 2.24 s | 3.69 s | $0.81 |
| opus, default effort | 1.30 s | 1.68 s | 2.76 s | 4.33 s | $0.21 |

- Haiku is the only model inside 1.5 s. Disabling thinking doesn't help: at low effort it barely thinks on chat.
- 0/60 errors, 0 markdown. Replies run 33–57 words median (2–3 sentences), longer than asked but fine with
  sentence-by-sentence TTS. Opus sounds most natural (e.g. "CANARY_LED … the canary that dies just before the
  watchdog bites"); Haiku is good, slightly more generic.
- **Turn 2 is slow** in most configs (2.8–4.3 s) and some sessions bill a one-off $0.04–0.65 there; the
  CLI appears to do one-off work after the first turn. Mitigation to test: a hidden warm-up turn right after
  `connect()`. Otherwise latency is server TTFT, which varies 0.7–3.6 s turn to turn (see `probe_sdk.py`).
- `ResultMessage.total_cost_usd`, `usage` and `duration_api_ms` are **session cumulative**, not per turn.
- Suggests for O2: Haiku for chat; Opus when Brett asks for real work (accept ~1.7 s, maybe a spoken "one sec").

### 1d. Crown-stretch fixes + body layer — 2026-12-08
`01b_fasterlp/variants.py`, `talking` template, 250 frames, TensorRT fp16. Clips `clips/var_*.mp4`, side by side in
`clips/variants_grid.mp4`; worst-frame strip `results/variants_worst_crown.png`.

| Variant | Crop top in frame (y) | Crown (eye, worst frame) | ms/frame |
|---|---|---|---|
| V0 base (framing B, scale 2.3, full pose) | 22 / −37 | smeared bulge, parting lost | 32.3 |
| V1 + 160 px background above head | 23 / −38 | still smeared | 33.0 |
| **V2 + wider crop (scale 2.7)** | −16 / −89 | **clean, rounded**; face slightly softer | 32.7 |
| **V3 + head pose × 0.4** | −16 / −89 | **clean, sharper, parting visible** | 32.8 |
| V4 + body layer | −16 / −89 | as V3 | 33.6 (body 0.84) |

- The wider crop is what fixes it: the crown has to sit inside the crop, not on its edge. The extra headroom alone
  does nothing, but the wider crop needs it (the crop now starts 16–89 px above the original frame).
- The crown-band |Δ| metric can't tell stretch from correct head motion (V0–V2 all ~18–20); judged by eye.
- Body layer (GPU displacement after paste-back): breathing 2 px / 4.6 s, sway ±0.6° about a pivot below the
  frame, shoulder lift 5 px (0.35 s up, 0.25 s hold, 0.5 s down) at t = 1.4 / 4.9 / 8.1 s. No tearing;
  shoulders, piping and choker move together. In the app the lifts would fire on sentence starts or loud speech.
- Needs Brett's eye on `variants_grid.mp4`: crown, V2 softness, body-layer amplitude.
- Brett asked for **V2 + a stronger body layer** → V5: full head pose, scale 2.7 + headroom, breathing 3 px,
  sway ±1.0°, shoulder lift 8 px, five lifts in 10 s (0.8 / 2.9 / 4.9 / 7.0 / 8.9 s).
  Clip `clips/var_V5_V2_bodyplus.mp4`; side by side with V2 and V4 in `clips/grid_V2_bodyplus.mp4`.
  Body layer 1.1–1.4 ms. Total 39–46 ms in this run, but StarCraft II was using the GPU (37 % util at idle):
  TRT stage 37–42 ms vs 31 ms clean. Re-time on an idle GPU before trusting frame-rate numbers from this run.
- **Brett: "like V5"** → adopted: headroom source, crop scale 2.7, full head pose, stronger body layer.
- **Re-timed on an idle GPU** (300 frames, `results/grid_breathing.json`), median ms:

  | Variant | motion | TRT | paste | body | total | p90 |
  |---|---|---|---|---|---|---|
  | V2 (no body) | 0.75 | 31.3 | 0.39 | — | 32.5 | 33.1 |
  | V5 | 0.70 | 31.5 | 0.39 | 0.55 | 33.3 | 34.0 |
  | V6a calm | 0.75 | 31.9 | 0.43 | 0.57 | 34.0 | 35.0 |
  | V6b calmer | 0.76 | 32.3 | 0.43 | 0.57 | 34.3 | 35.4 |

  Plus d2h ~0.4 ms → V5 ≈ 33.7 ms, **29.7 fps**. Body layer costs 0.55 ms (the earlier 1.1 ms was contention).
  V6 TRT creep (31.3 → 32.3 ms) is the GPU warming over the run, not the variant.
- **Brett: V5 breathing looks like huffing.** Cause: 3 px lift of the whole upper body *including the head*,
  symmetric sine, plus chest widening. V6 (`calm=True`): breath weighted to chest/shoulders (head moves 25 % / 10 %),
  40/60 inhale/exhale, period wanders ±~15 %. V6a 1.5 px / 5.2 s; V6b 1.0 px / 5.8 s, no widening.
  Side by side: `clips/grid_breathing.mp4` (V2 · V5 · V6a · V6b).
- Brett, live feedback: "a little bit calmer" → **V6c** (0.7 px, 6.3 s, head 5 %, sway 0.8°); "slower sine wave" →
  **V6d** (as V6c, 8 s = 7.5 breaths/min); "should be the chest moving, not the shoulders" → **V7a/b** (sternum
  Gaussian, 1.5 px + 1.2 % swell; b = pure sine); "V6d but on the chest" → **V7c** (V6d on the sternum Gaussian);
  chest = red box he marked (frame y ≈ 490–680, full width) → **V7d**: V6d breath (0.7 px, 8 s, 40/60 in/out,
  wandering period) on that band only, 40 px soft edges; head, shoulders and hips 0.00 px from breathing.
  Grids: `clips/grid_breathing2.mp4`, `grid_breathing3.mp4`, `grid_breathing_chest.mp4`, `grid_V6d_chest.mp4`,
  **`grid_chest_box.mp4` (V6d · V7c · V7d)**. Body layer 0.55–0.62 ms in every variant; totals 33.5–34.6 ms.
- Brett: "the region in the box needs to rise and fall, the breasts move up and down slightly", with a tighter box
  (frame x 97–411, y 536–672) → **V8a** (box 1.5 px + bust bump 0.8 px) and **V8b** (2.2 + 1.2 → 3.4 px peak at the bust).
- Brett: "V8b from 0:11 on … before that is the shoulders" → the five scheduled shoulder lifts (0.8–10 s) were too much.
  **V9 adopted** = V8b breathing (8 s, 40/60, wandering period) + sway 0.8°, **no idle shoulder lifts**.
  Timing 33.7 ms (motion 0.7 · TRT 31.8 · paste 0.4 · body 0.54), p90 35.0. Clip `clips/var_V9_adopted.mp4`.

### 2. Speech-to-text — faster-whisper 1.2.1 / CTranslate2 4.9 (CUDA 12 + cuDNN 9 from pip wheels) — 2026-12-08

Input: Brett's 11 push-to-talk lines (`recordings/`, 16 kHz, 3.4–8.6 s; quiet — peaks 0.05–0.12, ≈ −43 dBFS RMS, mic
gain is low). Latency = `transcribe()` wall time on the whole file, i.e. key-release → final text; no streaming.
WER after normalising case, punctuation, contractions, "tensor rt" and spoken digit runs ("one one five two hundred").

| Model / compute | Latency median / p90 (beam 1) | WER, no prompt | WER + glossary prompt | "Synth" (4 lines) | VRAM |
|---|---|---|---|---|---|
| **small.en int8_float16** | **150 / 200 ms** | 8 % | **2 %** | since ×1 → **4/4** | **+0.5–0.7 GB** |
| small.en float16 | 137 / 150 ms | 9 % | 2 % | since ×2 → 4/4 | +0.55 GB |
| medium.en int8_float16 | 278 / 334 ms | 6 % | 2 % | 4/4 | +1.3 GB |
| medium.en float16 | 263 / 302 ms | 4 % | 2 % | 4/4 | +2.0 GB |
| large-v3-turbo int8_float16 | 220 / 222 ms | 2 % | 2 % | 4/4 | +1.3 GB |
| large-v3-turbo float16 | 254 / 281 ms | 5 % | 2 % | 4/4 | +2.5 GB |
| distil-large-v3 (both) | 205–224 ms | 20 % | — | "Eight cents" for "Hey Synth" | +1.3–1.6 GB |

- Everything is well inside the 0.5 s target; the choice is accuracy and VRAM.
- **The glossary prompt is the big lever** (`initial_prompt` = "Synth, the assistant. HAL and LL drivers, STM32 F469
  discovery board, TensorRT, VRAM, USB CDC baud rate, COBS and SLIP framing, JST connectors."): it fixes
  Synth→since, VRAM→"for your RAM", HAL→hell/hull, baud→board on every model, and makes small.en match
  large-v3-turbo. Beam 5 buys nothing (same errors, +25–70 ms). The remaining 2 "errors" are *the build*→*that build* and
  *the latency*→*their latency* on all models — likely what the mic actually got.
- Typing while talking (u11): correct on every model.
- **Decision D18 (Brett, 2026-12-08): small.en int8_float16 + glossary**, 0.15 s, 0.5–0.7 GB; keep large-v3-turbo int8 (0.22 s, 1.3 GB)
  as the upgrade if misrecognitions show up in real use. Caveat: 11 utterances, one speaker, quiet room. In the app the
  glossary can be fed by Claude from the project context (file names, board names, people).
- Raw results: `results/bench_whisper.json` (first pass, naive scorer), `bench_whisper_beam_prompt.json` (beam 1/5 ×
  prompt), `bench_whisper_small_glossary.json`.

### 3. Kokoro-82M v1.0 TTS — kokoro-onnx 0.6.1 / onnxruntime-gpu 1.32 — 2026-12-08

Setup: `spike/03_kokoro/`, Python 3.11 venv, `kokoro-onnx` + `onnxruntime-gpu[cuda,cudnn]` (CUDA 13 + cuDNN 9 from pip
wheels, no toolkit). Models from the kokoro-onnx release (`kokoro-v1.0.onnx` fp32 325 MB, `.fp16`, `.int8`, `voices-v1.0.bin`,
54 voices, 24 kHz). Harness `bench_tts.py`: time to first audio (TTFA) = phonemize + synthesise the **first sentence of
each of 20 real Synth replies** from spike 4 (Haiku + Sonnet; 54 chars median, 230 max), RTF over all 52 sentences,
and a 5-sentence paragraph streamed sentence by sentence (next sentence synthesised while the previous one plays).

- **GPU, stock model, is half CPU.** ORT profiling: the generator's `STFT` op has no CUDA kernel → runs on the CPU,
  95 ms of a 220 ms call. `fix_stft.py` replaces that node with an exact Conv-based DFT (hop 5, Hann 20, 11 bins;
  `kokoro-v1.0-nostft.onnx`). Node output matches to 8e-7; short sentence 2× faster (227 → 107 ms).
- **fp16 ONNX on GPU: no.** Slower than fp32 (288 vs 107 ms) and the audio is badly off (−1.6 dB SNR vs fp32).

| Backend | Load | TTFA median / p90 / max | Per sentence (median) | RTF | Streamed paragraph: first audio, gaps | Memory |
|---|---|---|---|---|---|---|
| **GPU fp32, STFT patched** | 1.3 s | **147 / 239 / 428 ms** | 172 ms | **0.033** | 130 ms, no gaps | +1.1 GB VRAM |
| GPU fp32 stock (STFT on CPU) | 1.3 s | ≈ 200–230 ms short sentence | — | ≈ 0.08 | — | +1.1 GB |
| CPU int8 (2 runs) | 0.5–0.7 s | 575–724 / 2300–2500 / 3500–4300 ms | 980–1250 ms | 0.20–0.24 | 475–570 ms, no gaps | 0 VRAM |
| CPU fp32 | 0.9 s | 801 / 3061 / 4317 ms | 1285 ms | 0.26 | 581 ms, no gaps | 0 VRAM |

- Cost scales with text: GPU ≈ **97 ms + 1.3 ms/char**, CPU int8 ≈ 14 ms/char. So on GPU any first chunk under ~150 chars
  lands inside 0.3 s; the p90/max above come from Sonnet's 200+ char first sentences. **App rule: speak the first clause
  (≤ ~100 chars) as soon as it is complete, don't wait for the full sentence.**
- The ORT CUDA arena cannot be capped: 768 MiB fails on a 230-char sentence, so +1.1 GB is the real GPU cost (82M-param
  model; the activations at 24 kHz are the bulk). Test 6 decides GPU vs CPU: GPU if the VRAM fits, CPU otherwise
  (0.6 s first audio, streaming keeps up at RTF 0.2).
- Patched-STFT audio vs stock CPU audio: waveform SNR only 9 dB, but the stock model's own GPU-vs-CPU SNR is 22 dB —
  the generator takes the phase of near-zero STFT cells (|X| ~ 1e-8), which is numerically arbitrary, so bit-identical
  output is not available on any GPU path. **Brett: listen to `samples/_ab_cpu_stock_then_gpu_patched.wav`** (3 sentences,
  stock CPU then patched GPU each) and say if the patched one sounds any different.
- **Brett heard ringing in the patched-GPU half of the A/B** (that file used `af_heart`). Investigation, 2026-12-08 evening:
  - Not TF32: ORT's CUDA EP defaults to TF32 for fp32 matmul/conv (`use_tf32`); off, the stock model on GPU moves from
    13 dB / 0.086 to 21 dB / 0.043 (SNR / mean |Δ log10 spectrum|) vs stock CPU, but the patched model stays at 7.7 dB / 0.21.
  - Not my DFT: a MatMul formulation (`fix_stft.py ... matmul`, cuBLAS) and the Conv one agree to 1e-7 with each other and
    with a float64 DFT; the apparent 2e-3 GPU error was the GPU's *upstream* sine source differing from the CPU's.
  - **The generator is chaotic at the 1e-7 level in its STFT input.** Graph cut at the STFT output and fed by hand:
    stock values → 227 dB (sanity); my DFT → 7.7 dB; my DFT with the 20 % mathematically-zero cells copied from stock →
    8.6 dB; stock with only those zero cells perturbed to (1e-7, 0) → 19 dB. Phase there is `Atan(im/re)` of rounding
    noise (and re = 0 → NaN, so no "snap to zero" trick). Every implementation — PyTorch at training time, ORT's CPU
    kernel, mine — is a different realisation; "matches stock CPU" is not a quality measure. Only listening is.
  - Fallback measured: **stock model on GPU, TF32 off: TTFA 199 ms median / 488 p90, RTF 0.054**, +1.2 GB — still passes.
  - Listening files (`samples/`, all `af_jessica`, TF32 off): `_abc_jessica_cpu_then_gpuPatchedNoTF32_then_gpuStockNoTF32.wav`
    (3 sentences × stock CPU, patched-conv GPU, stock GPU) and `_ab2_jessica_cpu_stock_then_gpu_matmul.wav`.
    Brett, sighted: the CPU one sounds better in both files.
  - **Blind test** (14 pairs, random order, `samples/blind/`, key + answers in `results/blind_test_2026-12-08.json`):

    | Variant vs stock CPU | prefers stock CPU | prefers variant | same |
    |---|---|---|---|
    | GPU, STFT patch (matmul) | **4** | 0 | 0 |
    | GPU, stock model, TF32 off | 2 | 1 | 1 |
    | CPU int8 | 0 | 1 | 3 |
    | identical controls | 1 | 0 | 1 |

    The patch is reliably audible (4/4) → **rejected**; `fix_stft.py` stays as a documented dead end. Stock-GPU and
    CPU-int8 are indistinguishable from stock CPU at this sample size.
  - **Decision (D17): stock graph on GPU, `use_tf32=0` → 0.20 s to first audio (p90 0.49 s), +1.2 GB VRAM.**
    CPU int8 (0.6–0.7 s) is the fallback if test 6 needs the VRAM. Thread count doesn't help the CPU path
    (20 cores; default ≈ best, 4 threads is 2× slower).
- **Voice audition** (`samples/<voice>.wav`, 15 female en voices, 5 Synth-style sentences each; `_all_voices_intro.wav`
  = one line per voice): **Brett picked `af_jessica`**, also likes `af_heart` (D16) — keep the voice a config setting. `af_heart` was used for the timings above; the voice is
  just a 256-float style vector, so timing is voice-independent.

### 5. Mouth sync — Kokoro audio → lip-open envelope → LivePortrait TRT + body layer — 2026-12-09

`spike/05_mouthsync/render_mouthsync.py` (01b venv). Three `af_jessica` sentences (2.7 / 7.1 / 8.5 s). Per frame: head
pose from the `talking` template at 0.6× (rotation/scale/translation only — the driver's mouth is *not* used), scheduled
blinks, V9 body layer, and the lips from the audio: RMS per 20 ms hop, instant attack / ~60 ms release, normalised to the
95th percentile, `lip_open = 0.45 · env^0.8` into `retarget_lip`. Audio muxed with ffmpeg (imageio-ffmpeg).

- Mouth clearly open on loud hops, closed in pauses (checked frame-by-frame); 88–92 % of hops are "voiced" at the
  0.1 threshold — the release tail bridges short gaps, which reads as natural rather than flappy. Judgement is Brett's.
- Cost: motion + stitching + eye/lip retarget MLPs **1.7–2.1 ms** per frame (was 0.7 without retargeting); frame total
  **33.4–34.0 ms**, unchanged within noise. The envelope itself is microseconds.
- Real-time path for the app: the same per-frame function with `lip_at(t_playback + lookahead)`; the look-ahead is the
  only tunable. Variant with 40 ms look-ahead: `clips/s1_la40.mp4`.
- **Brett, round 1:** on time, but "lips twitching rather than talking". Cause: instant attack / 60 ms release at
  25 fps = per-frame jumps. **B** (attack 40 ms, release 120 ms) and **C** (B + 1.5° head nod following a 300 ms-smoothed
  envelope): C "looks the most like talking".
- **Brett, round 2:** C "looks like she is talking through her teeth", and the lips need sideways motion. Cause:
  `retarget_lip` only parts the lips (keypoints 19/20); the jaw never drops. Fix: **mouth shapes taken from the
  `talking` driver template** — expression deltas on the lower-face keypoints [3, 5, 7, 17, 18, 19, 20] for its most-open
  frame (jaw drop, teeth, tongue), narrowest and widest frames. Opening = smoothed envelope × open shape; width =
  spectral centroid per 20 ms hop (500 Hz "oo" → narrow, 2.5 kHz "ee" → wide), level-gated, 80 ms smoothed, × 0.6.
  **D** (gains 1.0 / 0.6) vs **E** (1.25 / 0.9): "D looks the best".
- **Brett, round 3:** "raise the lower lip slightly to cover the lower teeth". Keypoint 19 is the lower lip (20 is the
  upper lip — lifting it grins). `lip_cover`: kp 19 raised by 0.02 × opening (zero when closed). **D2 chosen → D19.**
- Final per-frame cost unchanged: 33–34 ms with pose, blinks, mouth shapes, nod and body layer. Variants all in
  `render_mouthsync.py` (`--variant`, `--grid`), grids in `clips/s2_grid_*.mp4`.

### 6. Everything together — one GPU, four processes, real turns — 2026-12-09

`spike/06_together/`: `worker_stt.py` (02 venv, small.en int8 + glossary), `worker_tts.py` (03 venv, Kokoro stock graph on
GPU, TF32 off, `af_jessica`), `worker_avatar.py` (01b venv, free-running TRT render loop with the V9 body and D2 mouth,
every frame copied to the CPU as a window would), each behind a JSON-lines TCP socket; `orchestrator.py` (04 venv)
drives one persistent Agent SDK session (Haiku, effort low, no tools). A turn = Brett's recording → STT → Claude streamed
until the first `. ! ?` → Kokoro → `{"speak": wav}` to the avatar → first speaking frame rendered. The rest of the reply
is synthesised sentence by sentence and queued while she speaks, so the STT/TTS load lands on the GPU during real playback.
One hidden warm-up turn after `connect()`, then 5 measured turns; wall-clock stamps shared across the processes.

| Turn | Utterance | STT | Claude → 1st sentence | TTS (sentence 1) | → first frame | **Total** | fps during turn |
|---|---|---|---|---|---|---|---|
| 0 warm-up | "OK, that looks good, thanks." | 330 | 1999 | 270 | 61 | 2661 | 28.7 |
| 1 | "Hey Synth, are you there?" | 325 | 962 | 307 | 67 | **1661** | 28.2 |
| 2 | COBS vs SLIP framing | 419 | 962 | 429 | 57 | **1868** | 24.8 |
| 3 | open the results file, read the latency numbers | 427 | 914 | 411 | 95 | **1847** | 27.8 |
| 4 | remind me to order JST connectors | 394 | 1044 | 537 | 88 | **2063** | 28.5 |
| 5 | use the HAL instead of the LL drivers | 477 | 1048 | 575 | 101 | **2200** | 28.1 |

ms; the fps window is key release → end of sentence 1. Raw: `results/together.json`, console log `results_run.log`.

- **End to end 1.87 s median, 2.20 s worst (target ≤ 2.5 s).** Budget: STT 0.42 · Claude 0.96 · TTS 0.43 · avatar 0.09.
  Claude's first sentence is half of it and the only stage not under local control.
- **VRAM 4.7 GB with everything loaded, 5.2 GB after six turns** (desktop baseline 2.4 GB in this run, 1.4–1.7 GB in
  earlier ones); 0.8 GB under the 6 GB target. Kokoro stays on the GPU (D17 stands); the CPU int8 fallback is not needed.
- **Avatar 30.6 fps idle with everything loaded, 28.1 fps median during turns** (target ≥ 20). Worst turn 24.8 fps: the
  4-sentence COBS/SLIP reply had three extra sentences synthesised while she spoke; render p90 rose from 34 to 62 ms,
  max 89 ms. STT and TTS contend with the render loop for the GPU: STT **0.33–0.48 s** here vs 0.15 s alone, TTS
  **0.31–0.57 s** vs 0.20 s alone (whole sentences, 1.4–5.8 s of audio, RTF ≈ 0.1). Both still inside their own targets.
  In the app the pre-rendered idle loop from the design spec, shown while listening/thinking, hands them the GPU back.
- **The warm-up turn works:** the first Claude turn after `connect()` took 2.0 s to the first sentence, the five after it
  0.91–1.05 s with no turn-2 spike (spike 4 saw 2.8–4.3 s). Keep one hidden turn at session start.
- First-frame latency 57–101 ms after the wav is written: the avatar loop reads the wav, computes the envelope and
  spectral centroid (one STFT pass) on the render thread, then renders one frame. Computing the envelope in the TTS
  worker (or off-thread) makes it one frame, ~33 ms.
- STT text was right on all six utterances (glossary). Haiku answered sensibly; with `tools=[]` it says "I can't open
  files from this session" to the file / reminder / code requests, which is correct for the spike and is what the MCP
  tools give it in the app. Sentence 1 is 1.4–5.8 s of audio, so sentence-level chunks are a good TTS unit; spike 3's
  first-clause rule would trim the 0.5 s TTS cases.
- Harness shutdown was noisy (socket resets after `quit`); tidied in the committed version.

### 8. Desk presence — OpenCV 5.1 (opencv-python-headless) + YuNet face detector — 2026-12-28

`spike/08_presence/presence_spike.py` (own venv; `--list`, `--camera N`, `--seconds S`, `--snap x.jpg`). Question: can a
cheap CPU detector tell "Brett at the desk" from an empty chair at his distance and lighting, and what does it cost?

- Cameras: index 0 (USB2.0 FHD UVC WebCam) opens through DirectShow at 640×480 YUY2 (a 640×360 request is ignored);
  the Media Foundation backend and the IR camera do not open.
- At the desk, 60 s, 279 frames (4.7/s): a face in 50 % of frames, 100 % in the first 5 s facing the screen; the misses
  are Brett in profile, backlit by the window behind him (the detector still scored 0.67 on that frame). Best score
  0.85, face 90–130 px wide. Detect 6.1 ms mean, 7.8 ms p95.
- Away, 57 s: no face, no motion; Brett re-entering in the last 3 s gave 6 face frames at 0.89. No false arrivals from
  the bright window or the empty chair.
- Cost: the spike decoded every frame the camera delivered (`read()` at 30 fps) for 30–40 % of a core. In the service
  the camera thread sleeps to its 5 fps slot (DirectShow `grab()` returns at once, so grabbing every frame spun a
  whole core) and OpenCV is pinned to one thread (its DNN pool spun 35–47 % between frames; one thread: 13 ms a
  detect): ≈ 10 % of one core, no GPU memory. Camera pipeline alone at 5 grabs/s: 3 %.
- Decision (D48): YuNet + a 20 s face hold and a 60 s motion hold; a face is needed to arrive, so a back to the
  camera reads as away after a minute of stillness. Snapshots in the scratchpad only (nothing from the camera is kept).

### 9. Who is there — SFace face embeddings + WeSpeaker voice embeddings, both on the CPU — 2026-12-28

`spike/09_people/face_spike.py` (`capture`, `images`, `compare`) and `voice_spike.py` (`embed`, `segments`, `compare`,
`lengths`), own venv (opencv-python-headless, sherpa-onnx 2.0.4, soundfile). Question for D49: can two small CPU models
tell Brett's face and voice from other people's at his desk, with what thresholds, and what does enrolment need?

**Faces.** SFace (OpenCV zoo, 128-d, 37 MB) on YuNet's aligned 112×112 crop: 16.7 ms mean / 21 ms p95 per face on one
thread, detect included. 60 s at the desk while Brett worked: a face in 81 % of 299 frames (score 0.77 mean), 241
embeddings. Negatives: the eight Gemini pictures of the retired avatar (a synthetic face, from git history) plus
OpenCV's lena and messi samples, ten faces.

- Same person, leave-one-out against the mean of the rest: min +0.27, 5th percentile +0.37, mean +0.61. Pairwise
  frames range from −0.24 to +0.96: the session was mostly Brett in profile looking at the monitor, backlit; the few
  frontal, lit frames score *lowest* against that profile-heavy mean (contact sheet in the scratchpad).
- Different person against Brett's mean: max +0.13 (a Gemini expression); lena and messi below +0.10.
- Enrolment shape matters more than the threshold. The first 20 s only (one pose) against the next 40 s: 5th
  percentile +0.28, mean +0.38. Half the frames enrol, the other half test: one mean vector p5 +0.36; 5 k-means
  prototypes (max over them) p5 +0.58, min +0.33, negatives max +0.19; 8 prototypes p5 +0.66, min +0.46, negatives
  max +0.17; nearest enrolled frame p5 +0.73, min +0.49, negatives max +0.23.
- Best of a window: the max leave-one-out score over any 1 s (5 frames) is ≥ +0.41, over 3 s ≥ +0.49.
- Reading: enrol with several prototypes covering frontal and both profiles (a guided 20 s: look at the camera, turn
  left, turn right), match at ≥ 0.40 on the best face of a 1 s window (negatives top out at 0.19–0.23 with
  prototypes), hold the identity for the presence episode, and keep learning: a frame matched at ≥ 0.55 may be added
  as a prototype, so a one-pose introduction grows into a full set over the first session. OpenCV's 0.363 is for
  frontal pairs; the desk is not frontal.

**Voices.** WeSpeaker ResNet34-LM (VoxCeleb, 256-d, 26 MB ONNX) through sherpa-onnx, one CPU thread: ≈ 30 ms per
second of audio (176 ms mean for Brett's 3.4–8.6 s utterances). Brett = the 11 Whisper-spike recordings
(`spike/02_whisper/recordings`, 16 kHz, his mic). Others = 24 Kokoro samples (every voice, the robot pitch variants
included), four real-speech test files from sherpa-onnx releases, and the one speech-like segment of the 2026-12-19
screen recording, which Whisper shows is the song playing (The Police), a sung male voice.

- Same speaker, leave-one-out against the mean: min +0.62, mean +0.80. Pairwise min +0.47.
- Others against Brett's mean: Kokoro max +0.23 (bm_george), real speakers max +0.10, the sung voice +0.30.
- Clip length: 3 s chunks of his utterances against the full-clip mean min +0.67; 2 s chunks min +0.13 (mean +0.67);
  1.5 s min +0.15; 1 s min +0.08. Chunks of silence and breath drag the short ones down.
- Reading: label an utterance only when it holds ≥ 2.5–3 s of speech (Silero-trimmed), else carry the last label or
  say null; match at ≥ 0.45 (Brett's floor 0.62, strongest other 0.30); the gap is wide enough that a second
  enrolled person needs only one 3 s clip to start, more clips tighten it. The screen-recording test also says:
  music through the mic is the realistic hard negative, not other speakers.
- VAD note: Silero's current GitHub `silero_vad.onnx` (v5, 2.2 MB) returned no speech through sherpa-onnx 2.0.4; the
  build sherpa-onnx publishes (`asr-models/silero_vad.onnx`, 630 KB) worked. The ears already run their own Silero.

**Cost of both in the services:** one face embedding a second while a face is present (17 ms) and one voice embedding
per utterance (≤ 300 ms, off the ears' capture thread) — a few percent of one core, no GPU.

## Recommendation

All eleven measures pass (2026-12-09). The design in `docs/01-design-spec.md` holds as drawn, with these locked in:

- **Avatar:** LivePortrait via TensorRT fp16, wide crop + headroom source, V9 body layer, D2 template mouth — 30 fps
  alone, 28 fps with everything else on the GPU. The sprite fallback is not needed for the PC window; keep it for the board.
- **STT** faster-whisper small.en int8 + glossary prompt (D18). **TTS** Kokoro stock graph on GPU, TF32 off, `af_jessica`
  (D16/D17). **Chat** Haiku, effort low, one persistent session with a hidden warm-up turn (D20); Opus on request.
- **Turn latency 1.9 s median**, Claude's first sentence is half of it. **VRAM 5.2 GB of 8** after use: ~0.8 GB margin,
  enough for large-v3-turbo (+0.6 GB over small.en) if STT accuracy needs it, not for much else.
- Carry into the build: idle loop while listening/thinking (gives STT/TTS the GPU, cuts fan noise), envelope computed off
  the render thread, speak the first clause early, shoulder lifts on speech, Whisper glossary from project context.

Next: Brett reviews this file, then phase 1 of `docs/01-design-spec.md` §6 (event bus + hooks + MCP server).
