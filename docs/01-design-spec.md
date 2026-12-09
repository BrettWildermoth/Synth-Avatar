# 01 — Design specification

Status: **spike complete (2026-12-09, D20), phases 1–3 built** (event bus, hooks, MCP server, console display, sprite
window, voice out — `app/`).
Amendments from the build are marked *(built: …)*. What exists right now: `architecture-current.md`.

## 1. Goal

Make talking to Claude feel like a video call. The avatar is called **Synth** (D15).

- Brett speaks; Claude hears him (speech-to-text).
- Claude answers aloud (text-to-speech) through an animated face on the PC monitor that
  listens, thinks, speaks with mouth movement and reacts with expressions and head motion.
- Claude can also do real work mid-call ("check the build"), because the conversation runs
  on the Claude Agent SDK (the engine behind Claude Code).
- During normal Claude Code coding sessions in VS Code, the same avatar shows what Claude
  is doing (thinking / working / done) and can speak short status lines.
- The STM32F469I-DISCO board on the desk mirrors the avatar's state as a companion display.

Non-goals (for now): multi-user, cloud hosting, the claude.ai web app, sending video of Brett to Claude.

## 2. Architecture overview

```
              ┌────────────────────────── PC (Windows, RTX 4070) ───────────────────────────┐
 mic ──► [audio in + VAD] ──► [STT: faster-whisper] ──► [Conversation core]                  │
                                                        │  Claude Agent SDK session (Max)    │
                                                        │  streaming text ─► sentence split  │
                                                        ▼                                    │
                                            [TTS: Kokoro] ──► speakers                       │
                                                        │ audio level / timing               │
                                                        ▼                                    │
 Claude Code (VS Code) ──► MCP server  ──►  ┌──────────────────────┐ ──► [Avatar window]     │
                     └──► hooks CLI    ──►  │ Event bus (WebSocket) │      LivePortrait       │
                                            └──────────────────────┘ ──► [Board bridge] ─USB─┼─► STM32F469I-DISCO
              └──────────────────────────────────────────────────────────────────────────────┘
```

Every producer publishes **events**; every display subscribes. Displays never talk to
Claude directly. That keeps the PC avatar, the board and any future display interchangeable.

## 3. Components

### 3.1 Event bus
- Local WebSocket server on `127.0.0.1` (port configurable, default 8765), JSON messages.
- *(built, D21)* Runs as its **own detached process** (`synth bus`), not inside the core or the MCP server:
  every VS Code session spawns its own MCP server, so a bus hosted there would die with that session.
  Whoever needs it (`synth-mcp`, the `synth` CLI, later the core) checks the port and spawns it.
- Also listens on **http://127.0.0.1:8766**: `POST /hook` (Claude Code hook payloads), `POST /event`,
  `GET /status` — for hooks and one-shot clients that should not hold a WebSocket open.
- Keeps a **snapshot** (state, emotion + TTL, mute, speaking, caption) and sends it to every new client;
  validates events; broadcasts to every other client; `state` with `ttl_ms` reverts to idle.

### 3.2 Conversation core (`avatar-core`, Python)
- **Audio in:** mic capture, voice activity detection (e.g. Silero VAD). Start with
  **push-to-talk** (global hotkey); add always-listening after the spike. *(built, phase 4, D25: `synth ears`,
  hold Right Ctrl via pynput, 16 kHz sounddevice stream kept open; its own venv `app/ears/` because faster-whisper's
  CUDA 12 wheels and the voice's CUDA 13 onnxruntime both ship `nvidia/cudnn`.)*
- **STT:** faster-whisper on CUDA. Model chosen by the spike (latency vs accuracy). *(built: small.en int8_float16 +
  glossary prompt, 0.12–0.16 s per line; cached model loaded offline-first.)*
- **Claude:** one **persistent** Agent SDK session per call (no per-utterance restarts),
  signed in with Brett's Max plan. Streaming output. *(built: `synth call`, Haiku effort low, hidden warm-up turn,
  tools off for now; `heard` → sentence-by-sentence `say`; `transcript user|synth|screen` events; `interrupt` cancels.
  Measured heard → first say 1.4–1.5 s, → speech start 1.9–2.0 s.)*
- **Call-mode system prompt:** short, natural spoken replies; no markdown, code, paths or
  lists read aloud; anything detailed goes to a side panel / transcript instead.
  Optional `emotion` hint per reply (see 3.4) so the face matches the tone.
- **Model switching:** fast model for chat, stronger model when a real task is requested.
- **Sentence pipeline:** split the stream into sentences → TTS each as it arrives, so
  speech starts before the full reply is generated.
- **TTS:** Kokoro (fallback Piper). Voice chosen in the spike. *(built, phase 3, D24: `synth voice` is its own
  process — Kokoro on CUDA, TF32 off, `af_jessica`; `say` → sentence chunks, first sentence cut at a clause
  boundary past 100 chars; sounddevice callback is the clock; `speech start/end` + `mouth` at 30 Hz from the
  D19 envelope; `muted` drops requests; Stop-hook summaries spoken unless Claude called `speak` that turn.)*
- **Barge-in:** if Brett starts talking while the avatar speaks, stop playback and listen.
- **Echo:** headset first; acoustic echo cancellation only if speakers are needed.
- **Transcript panel:** rolling text of both sides, plus any detailed output. *(built as `synth console --transcript`
  for now: You / Synth / on-screen detail; a window later if the terminal is not enough.)*

### 3.3 Avatar renderer (PC window)
- **Primary: LivePortrait** animating `base` (framing B, waist-up) on the RTX 4070.
  - Drivers: a small library of short **motion clips per state** (idle sway + blinks,
    listening nod, thinking look-away, head tilt for confused, etc.) plus live
    **mouth-open control** driven by the TTS audio level while speaking.
  - To keep GPU load and fan noise down, idle may play a pre-rendered loop; live inference
    runs for speech and state transitions.
- **Fallback: sprite compositor** using the proven Gemini face set (base + masked face
  rectangles + tintable piping glow). Same events, no GPU needed. This is also the art
  path for the board. *(built, phase 2, D23: `synth window`, pygame-ce, 30 fps, ~8 ms a frame; `synth assets`
  builds plate / glow / face sprites + manifest into `assets/build/`; the Look state machine in `synth/look.py`
  implements the table in 3.4 — mouth cross-faded closed → small → ah/oo from the `mouth` level (floor 0.35, span 0.50 of the
  normalised 150–1200 Hz vowel-band envelope, 40/60 ms, so syllable troughs close it; the voice reads the level at the
  DAC time, not at the buffer-fill position, so the mouth is on the sound and not ~200 ms ahead of it), the wide
  mouth blends ah → oo continuously by the spectral `shape`, expression changes cross-fade over 100 ms, oo from the spectral `shape`, blinks
  every 3–5 s, chase = brightness sweep down the glow; `say` / `summary` / `caption` show as captions.
  Moods while speaking: the mood face (grin before and after the line) is swapped for a `<mood>_talk` sprite
  — expression in the eyes and cheeks, neutral mouth — and the mouth sprites are lower-face RGBA overlays,
  so the mouth is neutral between words and the grin never flashes mid-sentence.)*
- **Piping glow = status light:** the jacket's neon piping is a separate glow layer
  (`base − piping_off`) recoloured per state.
- Window: borderless, resizable, optional always-on-top; captions overlay optional.

### 3.4 States and their look

| State | Trigger | Face / motion | Piping |
|---|---|---|---|
| idle | nothing happening | blinks, breathing, slight sway | slow cyan pulse |
| listening | Brett talking / prompt submitted | eyes forward, small nods | brighter cyan |
| thinking | waiting for first token | glance up/aside | light chases along piping |
| working | Claude running tools | focused, occasional glance | faster chase |
| speaking | TTS playing | mouth from audio level, expression from `emotion` | steady |
| happy / puzzled / concerned | `emotion` hint or MCP call | matching expression | tint per mood |
| error | failure reported | concerned | red |
| sleeping | long idle / quiet hours | eyes closed | dim |

### 3.5 Claude Code integration (coding sessions in VS Code)
- **MCP server** (`avatar-mcp`, Python, stdio, registered with `claude mcp add`). Tools:
  - `speak(text, emotion?)` — say a short line aloud
  - `set_state(state, duration_ms?)`
  - `show_caption(text, duration_ms?)`
  - `set_mute(muted)`
  - `get_status()`
- **Hooks** *(built, D22)* use Claude Code's `http` hook type: the hook JSON is POSTed straight to the bus
  (`.claude/settings.json`), no process per hook (a Python CLI cost 70–180 ms per hook on the laptop; hooks
  fire twice per tool call). The bus maps them (`synth/hooks.py`):
  - `SessionStart` / `SessionEnd` → `session` event + idle
  - `UserPromptSubmit` → thinking
  - `PreToolUse` → working (tool name as `detail`); `PostToolUse` → thinking
  - `Stop` → idle + `summary` (first sentence of `last_assistant_message`, code/paths/markdown stripped);
    whether the core speaks it is O5, decided in phase 3
  - `Notification` → `notify` with `kind` = notification type (permission_prompt, idle_prompt, …)
  - If the bus is down the hooks fail silently (checked headless).
- **`speak` never blocks Claude**: it publishes a `say` request and returns; the core (phase 3) turns it into
  audio plus `speech` / `mouth` events. `get_status` returns the bus snapshot.
- Guidance for Claude (in this repo's CLAUDE.md later): use `speak` for short, natural
  status lines only; never read code aloud.

### 3.6 Board bridge and companion display
- Host process subscribes to the bus and sends compact framed messages over **USB CDC**
  (COBS framing + CRC16): state, emotion, mouth level, caption text.
- Board renders the sprite avatar (Gemini face set) at 480×800 portrait. Live 3D/neural
  frames are **not** streamed: USB Full Speed (~1 MB/s practical) cannot carry them.
- Details: `04-board-firmware.md`.

## 4. Event schema (v0, JSON over WebSocket)

```json
{"v":0,"type":"state","state":"thinking","source":"hook","ts":1733560000.12}
{"v":0,"type":"emotion","emotion":"happy","ttl_ms":4000}
{"v":0,"type":"caption","text":"Build passed, flashing now.","ttl_ms":5000}
{"v":0,"type":"speech","phase":"start","utt_id":"u42","text":"Build passed."}
{"v":0,"type":"mouth","utt_id":"u42","level":0.63}          // ~30–60 Hz while speaking
{"v":0,"type":"speech","phase":"end","utt_id":"u42"}
{"v":0,"type":"mute","muted":true}
{"v":0,"type":"say","text":"Build passed.","emotion":"happy","utt_id":"m1a2b3c4"}   // request (MCP speak) → core
{"v":0,"type":"notify","kind":"permission_prompt","text":"Claude needs your permission"}
{"v":0,"type":"summary","text":"Build passed, flashing now."}                     // Stop hook
{"v":0,"type":"session","phase":"start","session_id":"…"}
{"v":0,"type":"snapshot","state":"idle","emotion":"neutral","muted":false,"speaking":null,"clients":2}  // bus → new client
```

Every event also carries `ts` (wall seconds) and `source` (`hook`, `mcp`, `core`, `display`, `cli`, `bus`); hook
events carry `session_id`. With several Claude Code sessions open the latest `state` still wins (v0).

Rules: displays treat unknown types as no-ops; the latest `state` wins; `emotion` decays
after `ttl_ms`; `mouth` only valid between speech start/end.

## 5. Assets

- Source: `assets/source/gemini/` — 848×1264, pixel-aligned (measured offset 0,0 for all).
- Framing **B**: native 1:1 crop of the base to 480×800 (x 184–664, y 10–810) — sharper
  and expressions readable. Re-check the crop window if LivePortrait output size differs.
- Face set: base, blink, halfblink, mouth_small, mouth_ah, mouth_oo, happy, thinking,
  puzzled, concerned. Missing (optional): mouth_ee, empty background plate. Derived at build:
  `<mood>_talk` (mood minus its mouth) and the mouth_* sprites as RGBA overlays limited to the lower face.
- Glow layer: `base − piping_off` (clip ≥ 0), recoloured per state.
- Asset pipeline (sprites/board): composite face variant onto the **piping-off** base
  with a feathered diff mask → cut a fixed face rectangle → convert (RGB888 or dithered
  RGB565) → pack + `manifest.json` (states → layers, frames, fps, loop).

## 6. Phases (after the spike)

1. ~~**Event bus + hooks + MCP server**, with a console "display" that prints events.~~ Built 2026-12-09 (`app/`).
2. ~~**Sprite avatar window** on the PC (fallback renderer) — proves states end to end.~~ Built 2026-12-09.
3. ~~**Voice out:** Kokoro streaming TTS + mouth level events; `speak` tool works.~~ Built 2026-12-09.
4. ~~**Call mode:** push-to-talk → Whisper → Agent SDK → TTS; transcript panel.~~ Built 2026-12-09.
5. **LivePortrait renderer** with motion clips + audio-driven mouth.
6. **Board:** firmware phases in `04-board-firmware.md`, then the USB bridge.
7. Polish: barge-in, always-listening, quiet hours, model switching, settings.

## 7. Risks

| Risk | Mitigation |
|---|---|
| End-to-end latency feels laggy | Streaming everywhere; sentence-level TTS; persistent SDK session; measure in spike |
| LivePortrait artefacts on hair / neon piping during head motion | Spike visual check; limit head motion amplitude; sprite fallback |
| GPU contention (STT + TTS + LivePortrait) | Measure VRAM/latency together in spike; idle loop pre-rendered |
| Avatar speech is echoed into the mic | Headset first; AEC later |
| Agent SDK usage limits | Fast model for chat; long-lived session; monitor usage |
| Spoken replies too long | Call-mode prompt; detail goes to the panel |
