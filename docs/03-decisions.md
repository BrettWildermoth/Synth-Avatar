# 03 — Decisions and open questions

## Decided (2026-12-07)

| # | Decision | Why |
|---|---|---|
| D1 | Goal is a **video-call feel**: Brett talks, Claude answers aloud through an animated face | Original intent of the project |
| D2 | **Spoken aloud** with local TTS (Kokoro first, Piper fallback) | Brett's choice; local = low latency, no extra cost |
| D3 | Voice in via **local Whisper** (faster-whisper on the 4070) | Low latency, private |
| D4 | Conversation runs on the **Claude Agent SDK signed in with Brett's Max plan**, one persistent session per call | Covered by the subscription; same engine as Claude Code, so real tasks are possible mid-call |
| D5 | Main avatar is a **PC app** on the monitor; primary renderer **LivePortrait** animating the Gemini base image | Keeps the chosen character; RTX 4070 is enough; natural head/face motion |
| D6 | **Sprite renderer** (Gemini face set) kept as fallback and for the board | Already proven: variants are pixel-aligned, blend is seamless |
| D7 | Character art from **Gemini**: base + 9 expression variants + piping-off; framing **B** (waist-up, native 1:1 crop) | Expressions readable at 480×800; sharper than scaled framing |
| D8 | Neon jacket piping doubles as a **status light** (glow layer recoloured per state) | Extracted cleanly from base vs piping-off |
| D9 | Everything communicates through a local **event bus** (WebSocket, JSON) | Displays interchangeable; MCP, hooks and call mode share one path |
| D10 | Claude Code integration = **MCP server** (`speak`, `set_state`, `show_caption`, `set_mute`, `get_status`) + **hooks** for automatic states | MCP is pull-only; hooks make the avatar react without Claude having to call tools |
| D11 | Board = **desk companion** mirroring state (sprite avatar), not a live video display | USB FS can't stream rendered frames at usable fps |
| D12 | Board firmware: **STM32Cube** (CubeMX + CMake in VS Code) + BSP + **LVGL** + **FreeRTOS**, USB **CDC** on OTG FS | Brett's existing toolchain; BSP has the B-02 panel driver |
| D13 | Board is **rev B-02** → OTM8009A panel; **portrait 480×800** set at panel init | Confirmed by Brett |
| D14 | **Spike first**, then design review, then build | Brett plans before code |
| D15 | The avatar is called **Synth** (2026-12-08) | Brett's choice. Used in the call-mode persona; check Whisper transcribes it reliably; candidate wake word for always-listening |
| D24 | **Voice out = `synth voice` process** (2026-12-09): Kokoro deps as a `voice` dependency group of the one app venv (the CPU `onnxruntime` that kokoro-onnx requires is overridden out, it overwrites the GPU build); sounddevice playback, default output device; **Stop summaries spoken by default** unless Claude `speak`s in that turn (closes O5); config in `~/.synth/voice.json` | Brett: all three as proposed. One venv, one lockfile; GPU workers stay separate processes so their CUDA DLL sets never meet (test 6 lesson). First-clause rule from spike 3 |
| D23 | **Sprite window on pygame-ce** (2026-12-09): borderless 480×800, always-on-top toggle, 30 fps; the Look state machine is pure Python (testable); captions at the bottom; background stays the city (O3 → keep); mouth cross-faded between the closed / small / ah / oo sprites from the level (three discrete frames with thresholds froze the mouth open: Brett's recording 2026-12-09), oo from the spectral shape; **moods during speech** (Brett, 2026-12-09, second recording): the happy grin shows just before and after the line, during it the expression stays in the eyes/cheeks (`<mood>_talk` sprite) and the mouth is neutral between words, mouth sprites are lower-face overlays; the voice publishes the emotion when the `say` arrives, not at first audio. **Mouth on the sound** (Brett, third recording): the player logs the DAC time of every block it fills and reads the envelope at the stream clock (MME buffer = 200 ms, the mouth was measured 270 ms ahead); then (fourth recording, "something off"): the lips flipped ah↔oo 7×/s at a threshold → ah/oo blended continuously by shape (0 … −0.35, 60 ms smoothed); the loudness envelope never closed the mouth inside a line (5 % closed, 1 close/s for 5 syllables/s) → **vowel-band envelope** 150–1200 Hz, 40/60 ms (15 % closed, 1.5 closes/s); opening = (level − 0.35) / 0.50 (Brett picked "B" from a side-by-side); the grin ended by a 70 ms/char guess (2.7 s after a 2 s line) → re-published at speech end with a 1.5 s tail; expression changes cross-fade over 100 ms (the grin → open mouth snapped) | Brett's choice over Qt: simplest frame loop and it blits numpy frames, which the LivePortrait window (phase 5) needs. Transcript panel (phase 4) will be a second window or the terminal |
| D22 | **Claude Code hooks are `http` hooks** posting straight to the bus (2026-12-09); `speak` publishes a `say` request and returns at once | No process per hook: a Python CLI measured 70–180 ms, curl.exe 22 ms, and Pre+PostToolUse fire on every tool call. Verified headless: states, tool names, Stop summary, session end all arrive; silent when the bus is down |
| D21 | **The event bus is its own detached process** (`synth bus`, ws 8765 + http 8766), spawned on demand by the MCP server / CLI, not hosted in the core or the MCP server (2026-12-09) | Each VS Code session spawns an MCP server; a bus hosted there dies with the session. One port owner, one snapshot; the core joins as a client in phase 4 |
| D20 | **Spike complete, all 11 targets met** (2026-12-09, test 6): key release → avatar speaking 1.87 s median / 2.20 s max, 5.2 GB VRAM with everything loaded and used, avatar 28 fps during turns. Chat model is **Haiku, effort low, with a hidden warm-up turn** after connect (closes O2); Kokoro stays on the GPU (closes the D16/D17 fallback) | Nothing else gets built until Brett reviews `spike/RESULTS.md`. Opus on request for real work (~1.7 s). The warm-up turn removed spike 4's turn-2 spike (0.91–1.05 s after it) |
| D19 | Mouth sync is **template mouth shapes driven by the audio envelope** (2026-12-09): jaw-drop / narrow / wide expression deltas from the `talking` driver on the lower-face keypoints; opening = 40 ms attack / 120 ms release loudness envelope; width = spectral centroid; lower lip raised 0.02 × opening; 1.5° head nod on a 300 ms envelope | Brett picked D2 over retarget-lip ("talking through her teeth") and over stronger gains. Amplitude + brightness only, no phoneme visemes; ~1 ms per frame. Look-ahead 0 ms ("on time") |
| D18 | STT is **faster-whisper `small.en`, int8_float16, beam 1, with a glossary `initial_prompt`** (2026-12-08) | 0.15 s key-release → text, WER 2 % on Brett's 11 lines, +0.5–0.7 GB. The glossary (Synth, HAL, LL, F469, TensorRT, VRAM, baud, COBS, SLIP, JST…) fixed every vocabulary miss on every model; large-v3-turbo int8 (0.22 s, 1.3 GB) is the upgrade if real use shows misrecognitions. Glossary to be built from project context in the app |
| D17 | Kokoro runs the **stock ONNX graph on the GPU with TF32 off** (onnxruntime CUDA EP, `use_tf32=0`); the STFT-on-CUDA patch is rejected (2026-12-08) | Blind test: Brett picked the patched audio as worse 4/4; stock-GPU and CPU-int8 were indistinguishable from stock CPU. 0.20 s to first audio. Test 6: 5.2 GB total, so the GPU stays; CPU int8 (0.6 s) remains the fallback |
| D16 | Synth's voice is Kokoro **`af_jessica`**, with `af_heart` as the alternate — a config setting (2026-12-08) | Brett likes both of the 15 English female voices (`spike/03_kokoro/samples/`). Kokoro-82M v1.0 via onnxruntime; GPU, 0.2 s first audio (test 6 confirmed the VRAM fits) |

## Assumed (confirm when convenient)

- A1: Board role is desk companion (D11) — proposed, not explicitly confirmed.
- A2: Push-to-talk first, always-listening later.
- A3: Headset for the first version (avoids echo cancellation work).

## Open

- ~~O1: Which Kokoro voice~~ → D16, `af_jessica`.
- ~~O2: Fast model vs default model for chat~~ → D20, Haiku low effort for chat; Opus on request.
- ~~O3: Background on the PC window~~ → keep the city as-is (D23); captions sit in a translucent box.
- O4: Generate the missing optional assets (mouth "ee", empty background plate) when Gemini quota allows.
- ~~O5: Whether the Stop hook should speak a summary by default~~ → D24: spoken by default when not muted and Claude did not `speak` that turn (`speak_summaries` in `~/.synth/voice.json`).
