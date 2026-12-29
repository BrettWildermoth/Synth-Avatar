# Project Synth

**Synth** is a robot avatar for Claude on a Windows PC: a face and a voice, so talking to Claude feels like a video
call instead of a chat window. Synth listens through the microphone, thinks, answers aloud and reacts on screen, and
mirrors what Claude Code is doing while you work. Everything runs locally except the Claude conversation itself.

![Synth in the seven locations](docs/samples/scenes.jpg)

![States: idle, listening, thinking, working, speaking, happy, puzzled, concerned, error, sleeping](docs/samples/states.jpg)

## What it does

- **Call mode.** Always listening: speech is detected by a VAD, transcribed by Whisper, answered by Claude through the
  Agent SDK and spoken by Kokoro, sentence by sentence. Heard to speaking in about 2 s. Talk over Synth and she stops
  (an echo gate keeps her own voice from interrupting her).
- **A robot that reacts.** A chibi retro robot rendered in Godot 4.8 at 60 fps: a code-drawn face on the helmet screen,
  glowing mouth bars driven by the voice, ear rings and a chest lamp as status lights, gesture clips (wave, nod, shrug,
  point, bounce, thinking, listening lean), procedural idle life and idle moves (a stretch, a bow, a laugh) when there
  is nothing to do. Ten states, three moods, fifteen dance styles (fourteen retargeted from motion capture).
- **Claude Code integration.** Hooks post every tool call to a local event bus, so Synth is thinking, working or
  idle as Claude Code is; an MCP server gives Claude `speak`, `set_state`, `show_caption`, `set_mute`, `set_scene`,
  `set_model`, `dance` and `get_status`.
- **Seven locations** built from primitives with Gemini-painted backplates behind them (studio, moon, beach, city,
  office, factory, disco), switched live by voice, event or key. A windowed 480 × 800 mode and a fullscreen mode.
- **Model switching** by voice ("use Opus"), escalation of hard questions from Haiku to Opus, a transcript window
  and a daily transcript file, quiet hours and an idle nap, and a music listener that makes Synth dance to whatever
  the PC is playing, in a style picked from its tempo and energy.
- **Desk presence.** With a webcam, Synth knows when you are at the desk (a face detector and a motion score, on
  the CPU, frames never leave the process): he goes idle the moment you leave, naps after five minutes away and
  waves when you are back after ten. Enrol your face once (`synth people enrol brett`, a 20 s guided capture) and
  he knows who is at the desk; a face he has not met is reported as unknown. Enrol your voice too (`--voice`, 30 s of
  talk) and every line in the transcript is labelled with who said it; another voice shows as "Someone" and the
  model is told. Someone he has not met is asked who they are ("I hear someone else. Who is this?"); "I'm Sarah"
  enrols that voice, and the face if it is at the desk, under the name, and "No, it's Sara" corrects it. Only
  embeddings are stored, never pictures or audio.

![The robot mesh](assets/robot/previews/strip.png)

## How it works

```
mic ──► ears (Silero VAD → faster-whisper) ──► heard ──┐
                                                       ▼
Claude Code hooks ──► event bus (ws 8765 / http 8766) ◄──► call core (Claude Agent SDK) ──► say
MCP server ─────────►        │                                                               │
                             ▼                                                               ▼
                    robot window (Godot 4.8)  ◄── mouth / speech events ── voice (Kokoro on CUDA) ──► speakers
                    transcript window · console
```

Every process is a `synth` sub-command talking to the bus over WebSocket; `synth up` starts them all from one
terminal. The full picture, with measured numbers, is in
[docs/architecture-current.md](docs/architecture-current.md) and the diagram below.

![Architecture](docs/diagrams/avatar-architecture-current.png)

| Measured on the development laptop | |
|---|---|
| Heard → Synth speaking | 1.9–2.0 s (Haiku; the first sentence is spoken while the rest streams) |
| Speech to text | 0.12–0.16 s (faster-whisper small.en int8, 2 % WER on the glossary test) |
| Text to speech, first audio | 0.20 s (Kokoro on the GPU) |
| Interrupt | key down → silence ≈ 25 ms |
| Robot window | 60 fps, 0.13 ms of script per frame |
| GPU memory | about 1.2 GB for voice + ears + call, on top of the desktop |

## Hardware requirements

| | Minimum that works | Developed and measured on |
|---|---|---|
| PC | Windows 10/11 x64 | Windows 11 laptop |
| GPU | Any; without CUDA the voice falls back to Kokoro on the CPU (0.6–0.7 s to first audio) and Whisper runs on the CPU (slower) | NVIDIA RTX 4070 Laptop GPU, 8 GB |
| Memory | 16 GB RAM | 32 GB |
| Disk | about 5 GB: two Python environments with CUDA wheels (≈ 3 GB), Kokoro models (≈ 330 MB), Whisper small.en (≈ 480 MB), Godot (≈ 150 MB) | |
| Audio | A microphone and speakers or a headset. The echo gate was tuned on laptop speakers; a headset makes barge-in trivial | Laptop mic and speakers |
| Display | Any monitor. The window is 480 × 800 portrait; fullscreen uses 16:9 backplates | 1920 × 1080 |
| Camera | Optional: any webcam OpenCV opens through DirectShow, for desk presence (`synth eyes`; without one, `synth up --no-eyes`) | USB FHD webcam at 640 × 480 |

The music listener (`synth beat`) needs a WASAPI output device (any Windows sound card). The eyes (`synth eyes`) run on
the CPU (about 10 % of one core) and fetch their 230 KB face-detector model from the OpenCV zoo on first run.

## Software requirements

- **Windows** (the launcher, loopback capture and the push-to-talk key are Windows-specific).
- **[uv](https://docs.astral.sh/uv/)**, which installs **Python 3.11** and both virtual environments.
- **Claude Code** (CLI or VS Code extension) signed in to a Claude subscription. The call core uses the
  [Claude Agent SDK](https://docs.anthropic.com/en/docs/agent-sdk), which draws on the same subscription; the hooks and
  the MCP server in this repo are picked up by Claude Code when the folder is opened.
- **Godot 4.8** (the `_console.exe` build) in `tools/godot/`, from the
  [Godot releases](https://github.com/godotengine/godot/releases). Nothing is installed; the exe is run with the project
  in `app/robot/`.
- **NVIDIA driver** current enough for CUDA 12 (the ears) and CUDA 13 (the voice's onnxruntime); the CUDA runtimes
  themselves come as pip wheels, no toolkit install.
- **Kokoro model files** `kokoro-v1.0.onnx` and `voices-v1.0.bin` from the
  [kokoro-onnx releases](https://github.com/thewh1teagle/kokoro-onnx/releases), placed in `app/models/kokoro/`.
- Whisper `small.en` downloads itself from Hugging Face on the first run of the ears.
- Optional: Blender 4.2 as a pip module (`tools/robot/`, ≈ 300 MB) only to rebuild the robot mesh; matplotlib only to
  regenerate the architecture diagram.

## Installation

Commands are for `cmd` or PowerShell in the repo root. If a TLS-inspecting antivirus re-signs HTTPS (AVG does), keep
the `UV_SYSTEM_CERTS=1` flag; otherwise it is harmless.

```
git clone https://github.com/BrettWildermoth/Synth-Avatar.git
cd Synth-Avatar

:: 1. the app environment: bus, hooks, MCP, console, voice, call core, launcher, music listener
cd app
set UV_SYSTEM_CERTS=1
uv sync --group voice --group call --group beat --group eyes

:: 2. the ears environment (faster-whisper with CUDA 12 wheels; kept apart from the voice's CUDA 13 onnxruntime)
cd ears
uv sync
cd ..\..

:: 3. Godot 4.8: put Godot_v4.8-stable_win64_console.exe in tools\godot\  (or set SYNTH_GODOT, or `godot` in robot.json)

:: 4. Kokoro: put kokoro-v1.0.onnx and voices-v1.0.bin in app\models\kokoro\

:: 5. check
app\.venv\Scripts\python -m pytest -q app\tests        # 119 tests, no GPU or camera needed
app\.venv\Scripts\synth voice --test "Hello"            # speaks one line (GPU or CPU)
app\.venv\Scripts\synth robot --screenshot r.png        # renders the window to a PNG and quits
```

Claude Code integration needs no install: `.claude/settings.json` holds the http hooks (silent while the bus is down)
and `.mcp.json` the `synth` MCP server; approve the server once when Claude Code asks.

### Installing on another machine (no admin rights needed)

Everything installs per user. Nothing writes to Program Files, registers a service or opens a firewall port (the bus
binds 127.0.0.1 only). On a managed laptop the prerequisites, all user-level:

```
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"   :: uv (or: winget install astral-sh.uv)
```

- **Git for Windows**: the installer offers "Only for me" when run without elevation.
- **Claude Code**: the native installer (`irm https://claude.ai/install.ps1 | iex`) is per user; sign in to the account
  whose subscription should pay for the calls.
- **Godot** and the **Kokoro** files are plain downloads (steps 3 and 4 above). Windows may ask to unblock the Godot exe
  the first time (right-click, Properties, Unblock, or `Unblock-File`); that is not an admin prompt.
- **No NVIDIA GPU**: install the same groups. The CUDA wheels sit unused (about 2.5 GB) and both the voice and the ears
  fall back to the CPU by themselves (Kokoro 0.6–0.7 s to first audio; Whisper small.en int8 a few hundred ms more).
- **Behind a proxy or TLS inspection**: keep `UV_SYSTEM_CERTS=1`; set `HTTPS_PROXY` for the first run of the ears, or
  copy `%USERPROFILE%\.cache\huggingface\hub\models--Systran--faster-whisper-small.en` from a machine that has it.
- **Microphone**: Windows Settings, Privacy, Microphone, "Let desktop apps access your microphone" must be on; a
  managed device can have it locked by policy, in which case the ears cannot open the mic.
- **At a desk among people**: set `"mode": "ptt"` in `%USERPROFILE%\.synth\ears.json` so Synth listens only while Right
  Ctrl is held (the global key listener needs no admin). Transcripts are plain text under `%USERPROFILE%\.synth\transcripts\`.

The only step that can need admin is an NVIDIA driver older than CUDA 12 on a machine that has a GPU.

## Running

```
app\.venv\Scripts\synth up            # bus + robot window + voice + call core + ears + music listener + transcript
```

Press Right Ctrl or say "Hey Synth" to get his attention (dim ear rings = idle), then just talk; he stays
attentive until 30 s pass without a prompt. Speech ends after 0.7 s of silence; talking over Synth cuts him off. `synth up --windows` gives each
service its own console; Esc in the robot window, or `q` / Ctrl-C in the terminal, stops everything cleanly (the bus
stays up for Claude Code). With a webcam, `synth eyes` watches the desk: leaving puts him idle at once, five minutes
away sends him to his nap, and coming back after ten minutes gets a wave (`synth up --no-eyes` skips it,
`synth send watch off` closes the camera while it runs). `synth people enrol brett` teaches him your face in
20 s (he talks you through it); from then on the camera line he gets with every prompt names who is at the desk.
`synth people enrol brett --voice` does the same for your voice (talk for 30 s): the ears then label every
utterance of 2.5 s or more, the transcript shows who spoke, and a voice he has not met is "Someone". Once a
conversation is on, an unrecognised voice or face is asked who they are; "I'm Sarah" (from anyone) enrols them,
"No, it's Sara" within a minute renames (`synth people rename OLD NEW` by hand; `"introduce": false` in call.json
turns the asking off).

| Key (robot window) | |
|---|---|
| **Right Ctrl** hold | push-to-talk instead of open mic; a **tap** closes / opens the ears |
| **"Hey Synth"** | when idle, the one phrase the ears let through (`ears.json` `wake` has the spellings); a press does the same |
| **F** | fullscreen on / off (remembered) |
| **P** | backplates on / off |
| **Tab** | transcript window |
| **T** / **B** | always on top / window border; drag to move |
| **Esc** | stop everything |

| Spoken | |
|---|---|
| "use Opus", "switch to the fast model", "what model are you on?" | model switching, answered locally |
| "take me to the beach" | a location, via the MCP `set_scene` tool |

Useful one-liners:

```
app\.venv\Scripts\synth say "Hello" --emotion happy     # the voice alone
app\.venv\Scripts\synth send scene disco                 # studio moon beach city office factory disco
app\.venv\Scripts\synth send model opus                  # haiku / sonnet / opus
app\.venv\Scripts\synth dance --seconds 30 --bpm 136     # the music listener's pick, else the robot dance
app\.venv\Scripts\synth dance --style twist --seconds 30  # `synth dance --list` shows the styles
app\.venv\Scripts\synth robot --loop charleston --bpm 150 # preview one style, no bus needed
app\.venv\Scripts\synth send gesture bow                  # any one-shot clip, the idle moves included
app\.venv\Scripts\synth send mute true                   # silence; `synth send quiet off` lifts quiet hours
app\.venv\Scripts\synth robot --demo                     # every state, mood and gesture, 3 s each
app\.venv\Scripts\synth robot --fullscreen --scene city
app\.venv\Scripts\synth status                           # the bus snapshot
app\.venv\Scripts\synth eyes --test --seconds 20          # what the camera sees, no bus; --list shows the cameras
app\.venv\Scripts\synth send watch off                   # camera off (presence unknown); `on` reopens it
app\.venv\Scripts\synth people enrol brett               # 20 s guided face capture (synth up running); `list`, `forget NAME`, `rename OLD NEW`
app\.venv\Scripts\synth people enrol brett --voice       # 30 s of talk → voice prototypes (the ears must be open)
```

The complete command reference is in [app/README.md](app/README.md).

## Configuration

Everything lives in `~/.synth/` as JSON and is created with defaults on first use.

| File | Keys |
|---|---|
| `voice.json` | voice, `pitch` (semitones), `device` (unset = the Windows default output, followed when it changes) |
| `ears.json` | push-to-talk key, mic `device` (unset = the Windows default mic, followed when it changes), Whisper model, glossary, `mode` (auto / ptt), VAD and echo-gate knobs, `wake` (how Whisper spells his name), `wake_poll_s` / `wake_window_s` / `wake_tail_s` (listening for the name while music keeps the VAD busy), `speaker` (who is speaking, default on), `speaker_min_s` (2.5), `speaker_carry_s` (60), `speaker_learn_s` / `speaker_learn_gap_s`, `enrol_voice_s` (30), `speaker_threads` (2), `voice_match` (0.45), `voice_learn` (0.60) |
| `call.json` | model, effort, warm-up, `escalate`, `escalate_to`, `sticky`, transcript `log`, the introduction's `introduce`, `introduce_gap_s`, `introduce_reply_s`, `rename_s`, `introduce_face_s` |
| `robot.json` | window position, `top`, `borderless`, `fullscreen`, `backplates`, `scene`, `camera` {distance, aim, height, fov}, `transcript` window, `godot` exe, `idle_moves`, `dance_disco`, `dance_camera` (all default true) |
| `quiet.json` | `enabled`, `from`, `to` (22:00–07:00), `idle_minutes` (20); attention (D47): `active_s` (30 s without a prompt → idle), `dance_idle_s` (idle this long with music → dance); presence (D48): `away_minutes` (5: away from the desk this long → nap) |
| `beat.json` | `auto`, loopback device, `min_confidence`, `styles` (default true: the music picks the dance) |
| `eyes.json` | `camera` (0), `backend` (dshow), `rate` (5 fps), `score` (0.6), `arrive_s` (2), `face_hold_s` (20), `motion_hold_s` (60), `heartbeat_s` (10), `wave_after_min` (10), `greet` (false: a spoken "Welcome back."); who (D49): `identify` (true), `id_period_s` (1), `unknown_after_s` (5), `learn_gap_s` (10), `enrol_s` (20), `face_match` (0.40), `face_learn` (0.55) |
| `up.json` | ears exe, services to skip |

## Repository layout

```
app/              the `synth` package (bus, hooks, MCP, console, robot launcher, voice, call, ears, up, beat, quiet), tests
app/robot/        the Godot 4.8 project: main.gd, face.gd, gestures.gd, scenes.gd, transcript.gd, bus.gd
app/ears/         the Whisper environment (own pyproject, CUDA 12 wheels)
assets/robot/     synth.glb (the mesh) and Cycles preview stills
assets/source/    the Gemini reference views of the robot and the backplate pictures
docs/             design spec, spike plan and results, decisions (D1–D44), architecture (current), briefs, samples/
tools/robot/      build_synth.py (the mesh from the parts sheet), pose_check.py (numeric pose solver), retarget.py
                  (motion capture → app/robot/mocap_clips.json) and mocap_sheet.py (contact sheets of the clips)
tools/diagrams/   the architecture diagram script
spike/            the benchmark spike that chose the stack (Whisper, Kokoro, Agent SDK) with its results
```

## Documentation

- [docs/01-design-spec.md](docs/01-design-spec.md): architecture, events, MCP tools, hooks, phases.
- [docs/03-decisions.md](docs/03-decisions.md): every decision with its reasons, D1 to D43.
- [docs/architecture-current.md](docs/architecture-current.md): what is built, with the measured numbers.
- [docs/05-synth-robot-brief.md](docs/05-synth-robot-brief.md) and the reference sheet: the robot's design.
- [docs/06-backplates-brief.md](docs/06-backplates-brief.md): the backplates, windowed and fullscreen.
- [docs/samples/](docs/samples/): stills of every location, state, emotion and gesture.
- [CHANGELOG.md](CHANGELOG.md): versions.

## Status

A personal project, built in the open with Claude Code. Private repository; no licence granted yet.
