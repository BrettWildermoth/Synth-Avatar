# 01 — Design specification

Status: **draft for review**. Nothing here is built yet. The spike (`02-spike-plan.md`)
validates the risky parts before implementation starts.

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
- Lives in the conversation core process; the MCP server and hooks CLI connect as clients.
  If the core isn't running, the MCP server hosts the bus itself (so coding-session status
  works without call mode).

### 3.2 Conversation core (`avatar-core`, Python)
- **Audio in:** mic capture, voice activity detection (e.g. Silero VAD). Start with
  **push-to-talk** (global hotkey); add always-listening after the spike.
- **STT:** faster-whisper on CUDA. Model chosen by the spike (latency vs accuracy).
- **Claude:** one **persistent** Agent SDK session per call (no per-utterance restarts),
  signed in with Brett's Max plan. Streaming output.
- **Call-mode system prompt:** short, natural spoken replies; no markdown, code, paths or
  lists read aloud; anything detailed goes to a side panel / transcript instead.
  Optional `emotion` hint per reply (see 3.4) so the face matches the tone.
- **Model switching:** fast model for chat, stronger model when a real task is requested.
- **Sentence pipeline:** split the stream into sentences → TTS each as it arrives, so
  speech starts before the full reply is generated.
- **TTS:** Kokoro (fallback Piper). Voice chosen in the spike.
- **Barge-in:** if Brett starts talking while the avatar speaks, stop playback and listen.
- **Echo:** headset first; acoustic echo cancellation only if speakers are needed.
- **Transcript panel:** rolling text of both sides, plus any detailed output.

### 3.3 Avatar renderer (PC window)
- **Primary: LivePortrait** animating `base` (framing B, waist-up) on the RTX 4070.
  - Drivers: a small library of short **motion clips per state** (idle sway + blinks,
    listening nod, thinking look-away, head tilt for confused, etc.) plus live
    **mouth-open control** driven by the TTS audio level while speaking.
  - To keep GPU load and fan noise down, idle may play a pre-rendered loop; live inference
    runs for speech and state transitions.
- **Fallback: sprite compositor** using the proven Gemini face set (base + masked face
  rectangles + tintable piping glow). Same events, no GPU needed. This is also the art
  path for the board.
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
- **Hooks** call a tiny CLI (`avatar-event <event>`) that publishes to the bus:
  - `UserPromptSubmit` → listening→thinking
  - `PreToolUse` / `PostToolUse` → working
  - `Stop` → idle; if Claude didn't `speak` this turn, optionally speak a trimmed summary
    (first sentence, code/paths stripped)
  - `Notification` → attention cue (e.g. waiting for permission)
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
```

Rules: displays treat unknown types as no-ops; the latest `state` wins; `emotion` decays
after `ttl_ms`; `mouth` only valid between speech start/end.

## 5. Assets

- Source: `assets/source/gemini/` — 848×1264, pixel-aligned (measured offset 0,0 for all).
- Framing **B**: native 1:1 crop of the base to 480×800 (x 184–664, y 10–810) — sharper
  and expressions readable. Re-check the crop window if LivePortrait output size differs.
- Face set: base, blink, halfblink, mouth_small, mouth_ah, mouth_oo, happy, thinking,
  puzzled, concerned. Missing (optional): mouth_ee, empty background plate.
- Glow layer: `base − piping_off` (clip ≥ 0), recoloured per state.
- Asset pipeline (sprites/board): composite face variant onto the **piping-off** base
  with a feathered diff mask → cut a fixed face rectangle → convert (RGB888 or dithered
  RGB565) → pack + `manifest.json` (states → layers, frames, fps, loop).

## 6. Phases (after the spike)

1. **Event bus + hooks + MCP server**, with a console "display" that prints events.
2. **Sprite avatar window** on the PC (fallback renderer) — proves states end to end.
3. **Voice out:** Kokoro streaming TTS + mouth level events; `speak` tool works.
4. **Call mode:** push-to-talk → Whisper → Agent SDK → TTS; transcript panel.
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
