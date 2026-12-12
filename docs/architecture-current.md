# Project Synth — current implementation

> Describes what is **actually built**, not the plan (see `01-design-spec.md` for that).
> Kept in step with `diagrams/avatar-architecture-current.png` — update both in the same commit.
> A copy lives in the claude.ai project "Project Synth" (`project-synth-architecture-current.md`).

**As of:** 2026-12-12, D27 — spike complete, **phases 1–5 built** (event bus, hooks, MCP server, console, sprite window, voice, call mode, LivePortrait face)

**What exists:** LivePortrait animating the Gemini base image (framing B, 480×800; wide face crop + headroom)
plus a procedural body layer (chest breathing, sway) — variant **V9**, chosen by Brett 2026-12-08 — and an audio-driven mouth (D19), on an RTX 4070 Laptop GPU (8 GB), Windows. Test 6 ran all of it together: STT, TTS and the avatar loop as three worker
processes plus an orchestrator with a live Agent SDK session, in real turns.

**App, phase 1 (`app/`, package `synth`, Python 3.11, uv):** the event bus (own process, ws 8765 + http 8766, snapshot,
validation, TTL revert), Claude Code **http hooks** → `/hook` → state / summary / notify / session events, the **MCP
server** (`speak`, `set_state`, `show_caption`, `set_mute`, `get_status`, stdio, `.mcp.json`), a **console display**, and
13 tests. Verified end to end with a headless Claude Code run: tool states per call, `speak` → `say` on the console,
Stop → one-sentence summary.

**App, phase 2:** `synth assets` builds the sprite set from the Gemini sources (framing B crop, piping-off plate, glow
layer = base − piping_off, nine face sprites composited with feathered diff masks, one 180×126 face rectangle,
`manifest.json`). `synth window` (pygame-ce, 480×800, borderless, always-on-top, 30 fps, ~8 ms per frame) draws
plate → face sprite → tinted glow → caption from the bus snapshot via the Look state machine (`synth/look.py`):
idle pulse + blinks, listening bright, thinking/working chase, speaking mouth cross-faded from `mouth` level + shape, moods tint the
piping, error red, sleeping dim; `say` / `summary` / `caption` appear as captions. A mood shows its full face before and
after a line; while speaking the `<mood>_talk` sprite keeps the expression in the eyes and the mouth overlays do the talking.

**App, phase 3:** `synth voice` — Kokoro-82M on CUDA (TF32 off, `af_jessica`, 2.3 s load) in its own process, fed by
`say` events: sentence chunks (first clause early), sounddevice playback whose callback is the clock, `speech start/end`
and `mouth` levels at 30 Hz from the D19 envelope, emotion published for the duration, mute honoured, Stop summaries
spoken unless Claude spoke (D24). The MCP `speak` tool now ends in audio and a moving mouth. Mouth timing: the player reads
the envelope at the DAC time (MME buffer 200 ms compensated); level from the 150–1200 Hz vowel band; ah/oo blended by shape.

**App, phase 4 (D25), call mode:** `synth ears` (own venv `app/ears/` with the CUDA 12 wheels faster-whisper needs; the
voice's onnxruntime is CUDA 13 and both ship `nvidia/cudnn`) — hold Right Ctrl (pynput), 16 kHz mic stream, release →
faster-whisper small.en int8 + glossary (D18) → `heard`; every press → `interrupt` first (the voice aborts the output
stream, flushing the 200 ms MME buffer in 5 ms, and closes the open utterances; the core cancels the turn and the SDK
call; key down → silence ≈ 25 ms). `synth call` — one persistent Agent SDK session (Haiku, effort low, hidden warm-up turn, tools off): `heard` →
`transcript user` + `state thinking` → stream → each complete sentence → `say` (the model may lead with a `[happy]` /
`[puzzled]` / `[concerned]` tag, stripped and sent as the emotion) → `transcript synth`; detail after a `---` line →
`transcript screen`; `state idle` after the last `speech end`. `synth console --transcript` is the transcript panel for
now. Measured over the bus with spike recordings: STT 0.12–0.16 s; `heard` → first `say` 1.4–1.5 s (3.4 s when the first
sentence was 140 chars) → `speech start` 1.9–2.0 s, + 0.2 s output buffer. `synth up` runs call mode from one terminal
(bus if needed + window, voice, call, ears from their venv, transcript console; prefixed log; Esc, `q` or Ctrl-C → a
`shutdown` event → every service closes itself in < 1 s, the bus stays; a dead child restarts once; `--windows` for a
console each); all services up in ~5–6.5 s. 41 tests.

**App, phase 5 (D27), the LivePortrait face:** `synth face` in its own venv `app/face/` (torch 2.3 cu121 + TensorRT 11.5
+ numpy 1.26, the spike's stack; the LivePortrait repo, weights and the fp16 engine are read from the spike folders,
`~/.synth/face.json` can point elsewhere). The spike render loop as a library (`synth/face/rig.py`): one face crop of the
padded piping-off source shared by every source (the Gemini variants are pixel-aligned), source features per source,
mood exp deltas measured from the variants under that crop, the D2 template mouth, the 'talking' head-pose loop at 0.6×
(198-frame ping-pong, indexed by wall time), the TRT warp + SPADE engine, GPU paste-back, the piping glow tinted by the
state and added before the V9 body layer. A pure driver (`driver.py`, tested) maps the bus snapshot, the voice's
`mouth` events (level 40 ms, shape 60 ms, 0.3 s hold, 1.5° nod) and time to the per-frame parameters. Moods (spike 7,
2026-12-12): the exp-only delta needs gain ×2 to match the happy variant; the full keypoint delta squints; Brett: the
Gemini happy art itself reads best, the ×2 upper-only delta is good while talking, full-face deltas look mischievous.
So idle + happy renders the happy variant as the source (150 ms cross-fade, two renders per frame for 4 frames),
speaking happy renders the base with the ×2 upper-face delta (300 ms ramp), the other moods use their delta at gain 1.
Neutral idle frames are cached per loop index (≈230 MB RAM, filled during the first idle loop) and replayed at 2 ms, so
the GPU is free while listening and thinking (the spike's contention item). `synth up` starts the face by default
(`--sprite` for the phase 2 window); Esc in the face window stops everything. Measured: load 3.8–4.2 s, live frame
35 ms (28 fps, shown at 25), cached idle frame 2 ms, 24–25 fps on screen, bus shutdown → closed, exit 0. 48 tests.

## Pipeline (swimlanes: layer × stage)

| Layer | Build once (offline) | Source prep (once, 1.1 s) | Drive (per frame) | Render (per frame) | Compose (per frame) | Output |
|---|---|---|---|---|---|---|
| Files on disk | warping_spade.onnx (stock LivePortrait) | src_framingB_pad.png (framing B + 170 px headroom, background extended) | motion templates .pkl (d0, talking, shake_face); speech audio .wav (Kokoro, test lines s1–s3) | | | clips/*.mp4 (with audio), results/*.json, gpu_*.csv |
| Offline build | build_engine.py: ONNX → fp16 (GridSample kept fp32) → TensorRT engine, 28 s | | | | | |
| CPU · Python 3.11 (uv venv per test) | | Face detect + crop (InsightFace, CPU); wide crop scale 2.7 | Driver generator: blinks, nod, audio envelope + spectral centroid → mouth shapes (D19) | | | d2h → uint8 frame 0.4 ms, imageio MP4 writer, speech audio added to clips |
| GPU · PyTorch 2.3 cu121 fp16 | | Source features (f_s, keypoints x_s, paste-back mask) | Motion + stitching MLP: template jaw/lip shapes, lower lip lifted → x_d, 0.7 ms (+1 ms mouth) | | GPU paste-back (grid_sample + mask) 0.4 ms, cut to 480×800 → body layer (chest/bust box rises 2.2 px, bust 3.4 px peak, 8 s breath · sway ±0.8°) 0.55 ms | |
| GPU · TensorRT 11.5 fp16 | | | | Warping + SPADE engine 32–35 ms → 512×512 face crop; 5 min sustained 28.6 fps | | |
| Measurement (spike/common/bench.py) | Shared harness | | Per-stage timers (perf_counter + cuda sync) | Fidelity: PSNR vs PyTorch 54–56 dB | GpuLogger (nvidia-smi → CSV) | Stats → JSON → RESULTS.md |

## Numbers

- Per-frame budget at 25 fps = 40 ms. Idle-GPU timing (V5; V9 the same within noise): **33.7 ms → 29.7 fps** (p90 34.4 ms;
  motion 0.7 · TRT 31.5 · paste 0.4 · body 0.55 · d2h 0.4). Headroom ~6 ms.
- PyTorch-only path: ~12 fps (warp 22 + decode 42 ms on GPU).
- VRAM +1.9 GB over desktop baseline (peak 3.5 GB of 8).
- 5-min sustained: 28.6 fps median, p90 36.8 ms; no throttling (SM 2295→2280 MHz, 110 W, max 88 °C).
- Agent SDK spike (not built into the pipeline): Haiku 5.5 0.95 s to first sentence, session start-up ~2 s.
- Whisper spike (not built in, D18): faster-whisper small.en int8 + glossary prompt, 0.15 s key-release → text (p90 0.20),
  WER 2 % on 11 lines, +0.5–0.7 GB; large-v3-turbo int8 0.22 s / 1.3 GB as the upgrade.
- Mouth sync spike (offline, D19): template jaw/lip shapes driven by the audio envelope + spectral centroid, lower lip
  lifted, head nod; +1 ms per frame (33–34 ms total with pose, blinks, mouth and body layer). Clips `spike/05_mouthsync/clips/`.
- Kokoro TTS spike (not built in): stock graph on GPU, TF32 off (D17): 0.20 s to first audio (p90 0.49 s), RTF 0.054,
  +1.2 GB VRAM; CPU int8 0.6–0.7 s, RTF 0.2. A CUDA STFT patch (0.15 s) was rejected in a blind listening test.
- **All together (test 6, `spike/06_together/`):** key release → avatar speaking **1.87 s median, 2.20 s max** over 5 real
  turns (STT 0.42 · Claude/Haiku 0.96 · TTS 0.43 · avatar 0.09 s); **VRAM 4.7 GB loaded, 5.2 GB after 6 turns**; avatar
  **30.6 fps idle, 28.1 fps during turns** (worst 24.8). STT and TTS run 2–3× slower beside the render loop than alone.
  A hidden warm-up turn after `connect()` removes the turn-2 spike.

## Pending checks

- Shoulder lifts removed from the idle loop (Brett: too much on a fixed schedule); to be driven by speech
  (sentence starts / energy) in the app, and re-judged then.
- GPU contention: STT 0.15 → 0.42 s and TTS 0.20 → 0.43 s beside the 30 fps render loop; render p90 up to 62 ms while a
  sentence is synthesised. App: the idle loop is cached and replayed while listening/thinking (phase 5); the envelope is
  computed in the voice process. Re-measure STT/TTS beside `synth face` in a live call.
- **Robot redesign (2026-12-12, brief `05-synth-robot-brief.md`):** Synth becomes a genderless retro robot; the
  LivePortrait face below is to be retired once the robot renderer works. Plan to be agreed with Brett first.
- Face (phase 5, superseded by the robot redesign): Brett to judge the live look (mouth on the D2 shapes with the voice's envelope, happy source swap,
  blink schedule, 25 fps) in a call; thinking / puzzled / concerned deltas at gain 1 are placeholders (Brett: only happy
  and neutral read in the sprite test). The happy source cross-fade renders twice for 4 frames (~70 ms each).
- `SessionStart` hook events were not seen in the headless runs (the other six hook types were); check in VS Code
  with the console started before the session.
- Voice: Brett to judge the summary-speaking default in real sessions. Mouth timing judged and fixed (four recordings).
- Call mode: live calls (2026-12-09): latency fine; interrupt was slow → every press interrupts + output buffer flushed →
  "much better"; `synth up` + Esc clean shutdown in use. Whisper returns "Thank you." for a press with no speech (the
  classic silence hallucination) — an energy gate before transcription if it bothers. Haiku first-sentence
  time was 1.4 s here vs 0.95 s in the spike, worth a look if it stays there; quiet sentences still get a full-size mouth
  (per-chunk normalisation) — a fixed loudness reference per voice if it shows.

## Designed, not built yet

Robot Synth (3D body + code-drawn screen face, brief 05; replaces the LivePortrait face) · Always-listening + VAD, barge-in by voice, model switching (Opus on request), quiet hours, a transcript window (phase 7 polish).
