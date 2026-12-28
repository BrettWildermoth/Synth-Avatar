# 01 — Design specification

Status: **spike complete (2026-12-09, D20), phases 1–5 built** (event bus, hooks, MCP server, console display, sprite
window, voice out, call mode, LivePortrait face — `app/`). **2026-12-12, D28: Synth is being redesigned as a
genderless retro robot** (brief `05-synth-robot-brief.md`); §3.3, §3.4, §5, §6 below describe the robot, the
retired Gemini / LivePortrait path is kept in short *(retired: …)* notes.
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
                     └──► hooks CLI    ──►  │ Event bus (WebSocket) │      robot Synth (3D)   │
                                            └──────────────────────┘                         │
              └──────────────────────────────────────────────────────────────────────────────┘
```

Every producer publishes **events**; every display subscribes. Displays never talk to
Claude directly. That keeps the PC avatar and any future display interchangeable.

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
  CUDA 12 wheels and the voice's CUDA 13 onnxruntime both ship `nvidia/cudnn`. **Always-listening built, D38:** Silero
  VAD v6 on the open mic, 0.7 s end-of-speech, pre-roll; push-to-talk kept, a tap of the key closes / opens the ears
  (`listen` event).)*
- **STT:** faster-whisper on CUDA. Model chosen by the spike (latency vs accuracy). *(built: small.en int8_float16 +
  glossary prompt, 0.12–0.16 s per line; cached model loaded offline-first.)*
- **Claude:** one **persistent** Agent SDK session per call (no per-utterance restarts),
  signed in with Brett's Max plan. Streaming output. *(built: `synth call`, Haiku effort low, hidden warm-up turn,
  tools off for now; `heard` → sentence-by-sentence `say`; `transcript user|synth|screen` events; `interrupt` cancels.
  Measured heard → first say 1.4–1.5 s, → speech start 1.9–2.0 s.)*
- **Call-mode system prompt:** short, natural spoken replies; no markdown, code, paths or
  lists read aloud; anything detailed goes to a side panel / transcript instead.
  Optional `emotion` hint per reply (see 3.4) so the face matches the tone.
- **Model switching:** fast model for chat, stronger model when a real task is requested. *(built, D39: spoken "use
  Opus" / `model` bus event / MCP `set_model` switch the live session; the fast model answers `[escalate]` when a
  question needs real reasoning and the core re-asks it on Opus, dropping back after the turn.)*
- **Sentence pipeline:** split the stream into sentences → TTS each as it arrives, so
  speech starts before the full reply is generated.
- **TTS:** Kokoro (fallback Piper). Voice chosen in the spike. *(built, phase 3, D24: `synth voice` is its own
  process — Kokoro on CUDA, TF32 off, `af_jessica`; `say` → sentence chunks, first sentence cut at a clause
  boundary past 100 chars; sounddevice callback is the clock; `speech start/end` + `mouth` at 30 Hz from the
  D19 envelope; `muted` drops requests; Stop-hook summaries spoken unless Claude called `speak` that turn.)*
- **Barge-in:** if Brett starts talking while the avatar speaks, stop playback and listen. *(built, D38: a VAD onset
  that survives the echo gate for 250 ms publishes `interrupt`; the voice flushes in ≈ 25 ms.)*
- **Echo:** headset first; acoustic echo cancellation only if speakers are needed. *(Brett uses speakers: no AEC, an
  envelope gate instead — the voice reports its loudness (`rms` in `mouth`), the ears learn the speaker→mic lag and
  gain and ignore a mic envelope that tracks it; measured 26 false onsets / 30 s raw → 0 gated.)*
- **Transcript panel:** rolling text of both sides, plus any detailed output. *(built as `synth console --transcript`
  first: You / Synth / on-screen detail; **the transcript window, D40:** a second native window from the robot
  process, Tab toggles it, plus a daily markdown file under `~/.synth/transcripts/`.)*

### 3.3 Avatar renderer (PC window)

**Synth the robot** (D28–D30): a real-time 3D body with a face drawn in code on its screen, in the same borderless
480×800 portrait window, started by `synth up` and driven by the same bus events as every earlier renderer
(`snapshot`, `state`, `emotion`, `speech`, `mouth`, `caption`, `say`, `summary`, `notify`, `interrupt`, `shutdown`).

- **Body:** one glTF (`.glb`) of rigid parts, each on its own bone, origins on the pivots of the reference sheet
  (`docs/robot-reference-sheet.png`: 1000 mm tall, chibi, head ≈ 40 % of the height). Pearl-gloss shells, satin
  chrome ball joints, bronze trim, cyan emissive rings, black glass screen. Renders in ~1 ms on the 4070, so the GPU
  stays free for Whisper and Kokoro.
- **Screen face:** a texture drawn every frame (eyes that blink / glance / squash, upper lids per mood, no brows, a glowing bar or
  equaliser mouth from the voice's `mouth` level and `shape`), applied as the screen's emissive layer. Captions as now.
- **Status lights:** the ear-pod rings and the chest lamp are the Look table of 3.4 (they replace the jacket piping).
- **Life:** gesture clips (idle breathe / bob, listening lean-in, nod, head tilt, thinking hand-to-chin + look up, wave,
  point, shrug, happy bounce, working head-down) blended with procedural layers (look-at the camera, speech-timed head
  moves, weight shift, micro-motion, blinks), so it never freezes.
- **Renderer:** Godot 4 proposed (glTF, animation blending, built-in WebSocket client, environment reflections and glow
  for chrome and emissives); alternative three.js in a borderless webview (O7). Window: borderless, always-on-top
  toggle, drag to move, Esc stops everything via `shutdown`, same as the earlier windows.

*(retired by D28 and removed from the repo 2026-12-12, D31 — git history before that commit: the **LivePortrait
face** `synth face`, phase 5, D27 — own venv, TensorRT, 35 ms a frame, moods as keypoint deltas with the happy variant
as the source while idle, neutral idle loop cached at 2 ms; and the **sprite window** `synth window`, phase 2, D23 —
pygame-ce, Gemini face set composited per state, mouth cross-faded from the D19 envelope. Everything learned about
the mouth lives on in the voice process: vowel-band envelope at the DAC time, shape from the spectral centroid,
40/60 ms smoothing. Until the robot renderer exists there is no avatar window; `synth up` runs voice, call, ears
and the transcript.)*

### 3.4 States and their look

| State | Trigger | Screen face / body | Ear rings + chest lamp |
|---|---|---|---|
| idle | nothing happening | blinks, slow glance, breathe / bob, weight shift | slow cyan pulse |
| listening | Brett talking / prompt submitted | eyes on the camera, lean-in, small nods | brighter cyan |
| thinking | waiting for first token | eyes up and aside, hand to chin | light chases round the rings |
| working | Claude running tools | eyes down, busy, occasional glance | amber, faster chase |
| speaking | TTS playing | mouth bars from `mouth` level + shape, speech-timed head moves, expression from `emotion` | steady cyan |
| happy / puzzled / concerned | `emotion` hint or MCP call | lid tilt + eye shape; happy bounce / head tilt | tint per mood |
| error | failure reported | drooping lids, slight shrink | red |
| sleeping | long idle / quiet hours *(built, D41: the bus naps her after 20 idle minutes and keeps quiet hours 22:00–07:00, muted with the ears closed)* | eyes closed, screen dimmed, slumped | dim |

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

### 3.6 Board bridge and companion display — dropped
The STM32F469I-DISCO desk companion (USB CDC bridge + sprite firmware) is no longer part of the plan
(D26, 2026-12-12). The former `04-board-firmware.md` is in git history before that commit.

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
{"v":0,"type":"presence","present":true,"since":1798438140.0,"who":"brett","away_s":622}   // the eyes (D48): on change + every 10 s; null = camera off; who (D49): name / "unknown" / null
{"v":0,"type":"enrol","name":"sarah","kind":"voice","seconds":30}          // cli -> eyes (kind face, default) / ears (voice) (D49): capture prototypes; answered by `enrolled` {name, kind, count}; the core's introduction adds voice_id (voice: enrol the held embeddings) or seed (face) (D49 C)
{"v":0,"type":"heard","text":"Can you see me?","utt_id":"h1a2b3c4","ms":150,"speaker":"brett","speaker_score":0.71}   // ears -> core; speaker (D49 B): name / "unknown" / null
```

Every event also carries `ts` (wall seconds) and `source` (`hook`, `mcp`, `core`, `display`, `cli`, `bus`); hook
events carry `session_id`. With several Claude Code sessions open the latest `state` still wins (v0).

Rules: displays treat unknown types as no-ops; the latest `state` wins; `emotion` decays
after `ttl_ms`; `mouth` only valid between speech start/end.

## 5. Assets

- **Robot references:** `assets/source/robot/` — `front.jpg` (master), `side.jpg`, `back.jpg`, `three_quarter.jpg`,
  `head_side.jpg` (Gemini, 2026-12-12, flat `#10131C` background). Parts, sizes, pivots, materials:
  `docs/robot-reference-sheet.png` (front sets heights and widths, side sets depths; the AI views differ by a few %).
- **Mesh:** `assets/robot/synth.glb` built by a script from the parts spec (O6: `bpy` in its own venv, proposed) —
  primitives with bevels, one object per part, origin on its pivot, armature with one bone per part, PBR materials,
  turntable previews rendered headless for review. Rebuilt whenever the spec changes.
- **Screen face:** no image assets; drawn by the renderer from a small parameter set (eye openness / squash / gaze,
  upper-lid drop per mood instead of brows, mouth bar heights from the envelope). Reference mock-up: the banner headshot in
  `tools/diagrams/swim_current.py` (`synth_face`).
- **Gestures:** short clips, keyframed in the renderer's editor or by script, named per state (3.4) and per gesture.

*(removed 2026-12-12, D31: `assets/source/gemini/`, `assets/previews/`, `tools/asset_test/`, `synth assets`, the
LivePortrait spike folders 01 / 01b / 05 / 06 / 07 and `synth face`. Git history before that commit.)*

## 6. Phases (after the spike)

1. ~~**Event bus + hooks + MCP server**, with a console "display" that prints events.~~ Built 2026-12-09 (`app/`).
2. ~~**Sprite avatar window** on the PC (fallback renderer) — proves states end to end.~~ Built 2026-12-09.
3. ~~**Voice out:** Kokoro streaming TTS + mouth level events; `speak` tool works.~~ Built 2026-12-09.
4. ~~**Call mode:** push-to-talk → Whisper → Agent SDK → TTS; transcript panel.~~ Built 2026-12-09.
5. ~~**LivePortrait renderer** with motion clips + audio-driven mouth.~~ Built 2026-12-12 (D27); removed the same day (D28/D31).
6. ~~**Board:** firmware, then the USB bridge.~~ Dropped 2026-12-12 (D26).
7. Polish: barge-in, always-listening, quiet hours, model switching, settings — after the robot.
8. **Robot Synth** (D28–D30, brief 05; plan to be agreed with Brett, O6–O9):
   - R1 **mesh**: scripted build from the parts sheet → `.glb` + turntable stills; Brett judges the look.
   - R2 **renderer**: window, bus client, body in the engine, status lights, the screen face with the mouth bars,
     captions, `synth up` starts it (`synth robot`); measured fps, GPU time, VRAM, STT/TTS beside it.
   - R3 **life**: gesture clips + procedural idle / look-at / speech layers, moods on the lids; Brett's live call.
   - R4 **voice**: genderless voice A/B (O8).
9. **Assistant direction** (Brett, 2026-12-19): desk presence from the webcam → who is at the desk → focus and
   to-do prompts. ~~Desk presence (`synth eyes`, `presence` events, idle / nap / wave on return).~~ Built
   2026-12-28 (D48). ~~Who is at the desk: faces~~ built 2026-12-28 (D49 phase A: a people store of embeddings,
   SFace in the eyes, `who` on `presence`, `synth people enrol / list / forget`). ~~Voices (B)~~ built 2026-12-28
   (WeSpeaker in the ears, `speaker` on `heard`, transcript labels, `enrol --voice`). ~~The introduction (C)~~
   built 2026-12-29 (`Introducer` in the call core: "who is this?" for an unrecognised voice or face, the name by
   pattern or a `[name: X]` tag, `enrol` with `voice_id` / `seed`, "no, it's Sara" renames). Then the to-do
   prompts: to plan.

## 7. Risks

| Risk | Mitigation |
|---|---|
| End-to-end latency feels laggy | Streaming everywhere; sentence-level TTS; persistent SDK session; measure in spike |
| A primitives-built robot looks cheap next to the Gemini art | Bevels, panel lines and PBR materials with an environment map first; Brett judges turntable stills before the renderer is built; hand-modelling (O6 A) stays open |
| The code-drawn face reads as a gadget, not a character | Eyes do the acting: blink timing, gaze, squash, lid tilt (no brows, like EVE); review clips with Brett early |
| A second toolchain (Godot / GDScript) beside Python | Keep the Look rules and the bus parsing small and mirrored in the Python tests; the renderer stays a thin consumer of events |
| Avatar speech is echoed into the mic | Headset first; AEC later |
| Agent SDK usage limits | Fast model for chat; long-lived session; monitor usage |
| Spoken replies too long | Call-mode prompt; detail goes to the panel |
