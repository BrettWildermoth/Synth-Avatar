# Project Synth — current implementation

> Describes what is **actually built**, not the plan (see `01-design-spec.md` for that).
> Kept in step with `diagrams/avatar-architecture-current.png` — update both in the same commit.
> A copy lives in the claude.ai project "Project Synth" (`project-synth-architecture-current.md`).

**As of:** 2026-12-12, D32 — spike complete, **phases 1–4 built** (event bus, hooks, MCP server, console, voice, call
mode); **no avatar window at the moment**: the sprite window (phase 2) and the LivePortrait face (phase 5) built on the
Gemini woman were removed with her on 2026-12-12 (D28 robot redesign, D31 strip; git history before that commit). The
next component is the robot renderer (`05-synth-robot-brief.md`, plan agreed: D32).

**Robot, R1 mesh (D32, in progress):** `tools/robot/build_synth.py` (Blender 4.2 as a pip module in its own venv)
builds every part from bevelled primitives at the sheet's sizes and pivots, with booleans for the screen cavity,
glass and chrome bezel that follow the helmet's curved surface, and exports `assets/robot/synth.glb` (51 parts, 55k
faces, 2.7 MB, 10 s). Parts are a plain node hierarchy with origins on the pivots, no armature (rigid parts need no
skin weights; Godot animates node transforms). Materials: pearl (clearcoat), satin chrome, bronze, cyan emissive,
black glass. Cycles GPU previews in `assets/robot/previews/` (1.6 s a view). Brett to judge before R2.

**App, phase 1 (`app/`, package `synth`, Python 3.11, uv):** the event bus (own process, ws 8765 + http 8766, snapshot,
validation, TTL revert), Claude Code **http hooks** → `/hook` → state / summary / notify / session events, the **MCP
server** (`speak`, `set_state`, `show_caption`, `set_mute`, `get_status`, stdio, `.mcp.json`), a **console display**.
Verified end to end with a headless Claude Code run: tool states per call, `speak` → `say` on the console,
Stop → one-sentence summary.

**App, phase 3:** `synth voice` — Kokoro-82M on CUDA (TF32 off, `af_jessica`, 2.3 s load) in its own process, fed by
`say` events: sentence chunks (first clause early), sounddevice playback whose callback is the clock, `speech start/end`
and `mouth` levels at 30 Hz (level = 150–1200 Hz vowel-band envelope, 40/60 ms; shape = spectral centroid; read at the
DAC time, the 200 ms MME buffer compensated), emotion published for the duration, mute honoured, Stop summaries
spoken unless Claude spoke (D24). These `mouth` events are what the robot's screen mouth will consume (D29).

**App, phase 4 (D25), call mode:** `synth ears` (own venv `app/ears/` with the CUDA 12 wheels faster-whisper needs; the
voice's onnxruntime is CUDA 13 and both ship `nvidia/cudnn`) — hold Right Ctrl (pynput), 16 kHz mic stream, release →
faster-whisper small.en int8 + glossary (D18) → `heard`; every press → `interrupt` first (the voice aborts the output
stream, flushing the 200 ms MME buffer in 5 ms, and closes the open utterances; the core cancels the turn and the SDK
call; key down → silence ≈ 25 ms). `synth call` — one persistent Agent SDK session (Haiku, effort low, hidden warm-up
turn, tools off): `heard` → `transcript user` + `state thinking` → stream → each complete sentence → `say` (the model
may lead with a `[happy]` / `[puzzled]` / `[concerned]` tag, stripped and sent as the emotion) → `transcript synth`;
detail after a `---` line → `transcript screen`; `state idle` after the last `speech end`. `synth console
--transcript` is the transcript panel for now. Measured over the bus with spike recordings: STT 0.12–0.16 s; `heard` →
first `say` 1.4–1.5 s (3.4 s when the first sentence was 140 chars) → `speech start` 1.9–2.0 s, + 0.2 s output buffer.
`synth up` runs call mode from one terminal (bus if needed + voice, call, ears from their venv, transcript console;
prefixed log; Esc, `q` or Ctrl-C → a `shutdown` event → every service closes itself in < 1 s, the bus stays; a dead
child restarts once; `--windows` for a console each); all services up in ~5–6.5 s. VRAM for voice + ears + call ≈ 1.2 GB
over the desktop's 1.8 GB (measured 2026-12-12). 35 tests.

## Pipeline (swimlanes: layer × stage)

| Layer | Sources | Core | Bus | Displays | Avatar | Voice |
|---|---|---|---|---|---|---|
| App · phases 1–3 (`app/synth`, Python 3.11) | Claude Code hooks: http → POST /hook, no process per hook (D22) | MCP server: speak · set_state · caption · mute · status (stdio, .mcp.json) | Event bus: own process (D21), ws 8765, http 8766, snapshot, TTL revert | Console display: one line per event + status-light colour hint | *(designed only)* robot window, brief 05 | Voice (Kokoro): say → chunks → audio, 30 Hz mouth, speech start/end, summaries |
| App · phase 4 · call (`synth call`, ears venv) | Ears (PTT + Whisper): hold Right Ctrl, 16 kHz mic, small.en int8, 0.12–0.16 s, own venv | Call core (Agent SDK): Haiku, low, warm-up 3.8 s, tools off; sentence → say, [mood] tag, --- screen | Transcript: console --transcript, You / Synth / on screen | Interrupt · synth up: every press → stream abort ≈ 25 ms; one terminal, Esc → clean shutdown | | |
| Robot · R1 mesh (`tools/robot/`, bpy venv) | Parts sheet (1000 mm, pivots, materials) | build_synth.py: primitives + bevels + booleans, 51 parts, 55k faces, 10 s | synth.glb: node hierarchy, origin = pivot, no armature | Previews (Cycles GPU): front, 3/4, side, back, head | *(designed only)* Godot 4.8 renderer (R2) | *(designed only)* gestures (R3) |
| Spike · kept (`spike/`, RESULTS.md) | 02 Whisper: small.en int8 + glossary 0.15 s, WER 2 % (D18) | 04 Agent SDK: Haiku 0.95 s to first sentence, warm-up turn (D20) | | | | 03 Kokoro: GPU, TF32 off, 0.20 s to first audio (D16/D17) |

## Numbers

- Call mode over the bus: `heard` → first `say` 1.4–1.5 s → `speech start` 1.9–2.0 s (+0.2 s output buffer);
  interrupt key down → silence ≈ 25 ms; STT 0.12–0.16 s per line.
- Spike test 6 (code removed, D31; numbers stand): key release → avatar speaking **1.87 s median, 2.20 s max** over 5
  real turns (STT 0.42 · Claude/Haiku 0.96 · TTS 0.43 · avatar 0.09 s) with the LivePortrait loop at 28 fps beside it;
  STT and TTS ran 2–3× slower beside that render loop than alone. The robot renderer (~1 ms a frame) should not
  cost them anything; re-measure when it exists.
- Whisper spike (D18): faster-whisper small.en int8 + glossary prompt, 0.15 s key-release → text (p90 0.20), WER 2 % on
  11 lines, +0.5–0.7 GB; large-v3-turbo int8 0.22 s / 1.3 GB as the upgrade.
- Kokoro spike (D17): stock graph on GPU, TF32 off: 0.20 s to first audio (p90 0.49 s), RTF 0.054, +1.2 GB VRAM; CPU
  int8 0.6–0.7 s, RTF 0.2. A CUDA STFT patch (0.15 s) was rejected in a blind listening test.
- Agent SDK spike: Haiku 5.5 0.95 s to first sentence, session start-up ~2 s; a hidden warm-up turn removes the turn-2
  spike.
- Mouth (D19/D23, lives on in the voice process): vowel-band envelope 150–1200 Hz, 40/60 ms attack/release, shape from
  the spectral centroid, read at the DAC time.

## Pending checks

- **Robot R1:** Brett to judge the first-pass stills (`assets/robot/previews/strip.png`): proportions, the helmet and
  screen, the chunkiness of arms and legs, materials. Known first-pass gaps: no panel lines or screws, plain torso
  (no shoulder caps), simple hands.
- **Voice (O8):** Brett to pick a voice and pitch from `spike/03_kokoro/samples/_robot_all.wav` (am_michael /
  am_fenrir / bm_george at +0 / +3 / +5 semitones); the pitch shift goes into the voice process after the pick.
- `SessionStart` hook events were not seen in the headless runs (the other six hook types were); check in VS Code
  with the console started before the session.
- Voice: Brett to judge the summary-speaking default in real sessions. A genderless voice is O8.
- Call mode: live calls (2026-12-09): latency fine; interrupt was slow → every press interrupts + output buffer flushed →
  "much better"; `synth up` + Esc clean shutdown in use. Whisper returns "Thank you." for a press with no speech (the
  classic silence hallucination) — an energy gate before transcription if it bothers. Haiku first-sentence
  time was 1.4 s here vs 0.95 s in the spike, worth a look if it stays there; quiet sentences still get a full-size mouth
  (per-chunk normalisation) — a fixed loudness reference per voice if it shows.

## Designed, not built yet

Robot renderer + screen face + gestures (R2/R3, Godot 4.8; the avatar window) · Always-listening + VAD, barge-in by voice,
model switching (Opus on request), quiet hours, a transcript window (phase 7 polish).
