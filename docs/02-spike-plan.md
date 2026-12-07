# 02 — Benchmark spike plan

**Purpose:** find out, on Brett's RTX 4070 **Laptop GPU (8 GB, ~6.5 GB free)**, whether the full loop can feel like a real
call before designing further. Throwaway code is fine; numbers and a short write-up are
the deliverable.

**Output:** `spike/RESULTS.md` with the table in section 7 filled in, plus short clips or
screenshots where a visual judgement is needed. Then stop and review with Brett.

## 0. Ground rules

- Work in `spike/` (one subfolder per test). Python venv per spike or one shared venv.
- Check each project's current README for install steps on Windows + CUDA; versions move.
- Record GPU, driver, CUDA, Python and package versions at the top of RESULTS.md.
- Measure with wall-clock timestamps (`time.perf_counter()`), median of ≥10 runs after a warm-up.
- Watch VRAM with `nvidia-smi` while each test runs.

## 1. LivePortrait — face animation

- Repo: KwaiVGI/LivePortrait (PyTorch). Also try the community TensorRT/ONNX build
  (FasterLivePortrait) if the PyTorch fps is short of the target.
- Source image: `assets/source/gemini/base.jpg`, cropped to framing B (x 184–664, y 10–810).
- Drive it with (a) a stock talking-head driving video and (b) the retargeting controls
  for eye-open and lip-open only.
- Measure: fps at 480×800 output (with paste-back/stitching on), VRAM.
- Look at: hair edges, neon piping and choker during head turns; identity drift; mouth
  interior when open.
- Save a 10 s clip of each driver to `spike/01_liveportrait/`.

## 2. Speech-to-text — faster-whisper

- Models: `small.en`, `medium.en`, `large-v3-turbo` (or current equivalent), CUDA, fp16.
- Input: 10 short recorded utterances (2–6 s) of Brett's voice, plus one with keyboard noise.
- Measure: time from end of audio to final text; word error by eye.

## 3. Text-to-speech — Kokoro (fallback Piper)

- Generate the same 5 sentences with every suitable voice; Brett picks a favourite.
- Measure: time to first audio for a single sentence; real-time factor; VRAM if on GPU.
- Also try: one long paragraph streamed sentence by sentence — any gaps between sentences?

## 4. Claude Agent SDK — reply latency on the Max plan

- `pip install claude-agent-sdk` (check current name in the docs); sign in with the Max
  plan (not an API key) and confirm usage shows against the subscription.
- Open **one persistent session**, send 10 short conversational prompts in sequence with
  a call-mode system prompt ("reply in one or two short spoken sentences, no markdown").
- Measure: time to first text token and to first complete sentence, per prompt, for a fast
  model and for the default model.

## 5. Mouth sync

- Feed Kokoro audio for 3 sentences into LivePortrait's lip-open control via an RMS
  envelope (≈20 ms windows, smoothed), synchronised with playback.
- Judge: does it look like she is talking? Note any lag between sound and mouth.

## 6. Everything together

- Load Whisper + Kokoro + LivePortrait in one process (or three on the same GPU).
- Measure total VRAM, and LivePortrait fps while Whisper and Kokoro run.
- Measure the end-to-end turn: end of Brett speaking → avatar starts speaking.

## 6a. Changes agreed 2026-12-07

- Target is the laptop: VRAM budget cut to ≤ 6 GB; record power mode / AC / temps per run.
- One uv venv (Python 3.11) per test; test 6 runs them as separate processes on one GPU.
- LivePortrait: time each stage; measure the **motion-template (.pkl) + retargeting** path,
  not only video driving; FasterLivePortrait (TensorRT) only if PyTorch < 25 fps.
- Agent SDK: measure session start-up separately; call mode with no tools / no setting sources.
- Whisper: push-to-talk end-of-speech (key release); VAD hangover reported separately.
- Kokoro: GPU and CPU (CPU frees VRAM).
- Mouth sync: offline render with muxed audio first, then real time.
- End-to-end: per-stage breakdown of the 2.5 s, not just the total.

## 7. Pass criteria (targets, not hard rules)

| Measure | Target | Result |
|---|---|---|
| LivePortrait fps at 480×800 (alone) | ≥ 25 fps | |
| LivePortrait fps with STT+TTS loaded | ≥ 20 fps | |
| Whisper end-of-speech → text (chosen model) | ≤ 0.5 s | |
| Kokoro time to first audio (1 sentence) | ≤ 0.3 s | |
| Agent SDK time to first sentence (fast model) | ≤ 1.5 s | |
| **End of user speech → avatar starts speaking** | **≤ 2.5 s** | |
| Total VRAM, all loaded | ≤ 6 GB (8 GB card, ~1.4 GB used at idle) | |
| LivePortrait fps after 5 min sustained (+ GPU temp/clock) | ≥ 20 fps, no throttling collapse | |
| Agent SDK session start-up (once per call) | report | |
| Visual quality (hair, piping, mouth) | Brett is happy | |
| Mouth sync | looks like talking | |

If LivePortrait misses badly, record why and fall back to the sprite renderer for the PC
window while investigating (TensorRT build, lower internal resolution, pre-rendered clips).
