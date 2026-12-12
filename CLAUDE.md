# Project Synth (Avatar) — project handover for Claude Code

A personal home project: give Claude a face and a voice — the avatar is called **Synth** — so talking to it feels like a
video call rather than a chat window. A Gemini-generated character on the PC monitor
listens, thinks, speaks aloud and reacts. (The STM32F469I-DISCO desk companion was dropped 2026-12-12, D26.)
**2026-12-12: Synth is being redesigned as a genderless retro robot. Read "START HERE" below first.**

## How Brett works — read this first

- **Plan before code.** Propose a plan or design and get agreement before writing code
  or committing to a design. Small spikes and measurements are fine when asked for.
- Brett is a senior embedded/mechatronics engineer (STM32, Zephyr, C/C++, Python).
  Skip the basics, be direct, show numbers.
- This is a home project, not ARM Hub work: normal repo file names, no ARM Hub doc styling.

## START HERE (2026-12-12): Synth becomes a robot

**Brett's decision (claude.ai planning chat, 2026-12-12):** a female, human-looking avatar is not the right fit.
Synth must read as a **genderless, friendly, retro-futurist robot**: clearly a machine, not a modern "creepy"
humanoid, not modelled on any film robot. The Gemini character is retired, and so is the LivePortrait face built on
her (phase 5, D27) once the robot works. Record this as **D28** (plus follow-on decisions) before anything else.

Agreed in the planning chat (details in `docs/05-synth-robot-brief.md`):
- **Look:** Gemini robot views in `assets/source/robot/` (`front.jpg` is the master). Big helmet head whose whole front
  is **one large blank screen**; ear pods and chest lamp with cyan rings; chibi proportions; round ball joints everywhere.
- **Face = code** drawn onto the screen every frame (eyes, brows, glowing mouth bars from the voice's `mouth` events).
  Status lights = ear rings + chest lamp (replace the jacket piping).
- **Body = real-time 3D:** rigid parts with origins on the pivots, one bone per part, glTF `.glb`. Sizes, pivot heights
  and the bone list: `docs/robot-reference-sheet.png` (1000 mm tall; front view sets heights/widths, side sets depths).
- **Gestures:** clips (wave, nod, shrug, point, thinking, happy bounce, listening lean) + procedural idle/look-at layers.
- **Voice:** `af_jessica` reads female → a less gendered voice and/or a subtle retro machine effect; A/B with Brett.
- Unchanged: bus, hooks, MCP, voice process, ears, call mode, interrupt, transcript, `synth up`.

**Open for Brett (propose, don't decide):** mesh source (the brief suggests a scripted `bpy` build in its own venv
first; alternatives: Brett models it in Blender/SolidWorks, or AI image-to-3D as reference only), renderer (Godot 4 vs
three.js in a borderless webview), voice option, gesture list and phase order.

**Done 2026-12-12:** D28–D30 + O6–O9 in `03-decisions.md`; design spec §3.3 / §3.4 / §5 / §6 / §7 rewritten for the
robot; brief, sheet, robot views and the diagram committed. **Robot plan proposed to Brett (R1 mesh → R2 renderer +
screen face → R3 life → R4 voice; Godot 4 + scripted `bpy` mesh recommended) — waiting for his approval / picks on
O6–O9.** Don't keep tuning the LivePortrait face or the Gemini moods; don't delete them yet either.

## Current status (2026-12-12, before the robot redesign)

- Design agreed in a claude.ai planning chat; captured in `docs/`.
- Avatar art generated (Gemini) and proven: variants are pixel-aligned with the base and
  the masked face blend is seamless (see `assets/previews/`, `tools/asset_test/`).
- Benchmark spike complete (2026-12-09): all 11 measures pass — `spike/RESULTS.md`, decisions D16–D20.
- Phase 1 built (2026-12-09, D21/D22): `app/` — event bus, Claude Code http hooks, MCP server, console display.
  Verified in Brett's VS Code session (speak → console, states per tool call).
- Phase 2 built (2026-12-09, D23): sprite avatar window (`synth assets`, `synth window`, Look state machine). Brett happy.
- Phase 3 built (2026-12-09, D24): voice out — `synth voice` (Kokoro on CUDA, sounddevice, `speech`/`mouth`
  events, summaries spoken). Mouth tuned over four of Brett's recordings (DAC-time level, vowel-band envelope,
  ah/oo blend, talk faces, face cross-fade; D23 notes).
- **Phase 4 built (2026-12-09, D25): call mode** — `synth ears` (push-to-talk Right Ctrl → Whisper, own venv
  `app/ears/`) + `synth call` (Agent SDK session, sentence-by-sentence `say`, transcript events, interrupt) +
  `synth console --transcript`. **`synth up`** runs it all from one terminal; Esc / q / Ctrl-C → `shutdown` event →
  every service closes itself (< 1 s). 41 tests. Measured over the bus: heard → speech start 1.9–2.0 s. Live calls
  (2026-12-09): latency fine; interrupt was slow → every press now interrupts and the voice flushes its 200 ms output
  buffer (key down → silence ≈ 25 ms) → Brett: "much better".
- **Phase 5 built (2026-12-12, D27): the LivePortrait face** — `synth face` in its own venv `app/face/` (torch 2.3 cu121 +
  TensorRT 11.5); spike render loop as a library, moods as exp deltas (gain ×2, upper face) with the Gemini happy
  variant swapped in as the source while idle, neutral idle loop cached (2 ms/frame), `synth up` starts it by default
  (`--sprite` for the old window). Measured: load ~4 s, live frame 35 ms, 24–25 fps shown. 48 tests. Brett has not yet
  judged it live.
- ~~Next step: Brett's live call with the face~~ → superseded by the robot redesign (START HERE above). Phase 7 items
  (always-listening + VAD barge-in, model switching, transcript window) come after it. Small open item: Whisper says "Thank you." for a press
  with no speech (energy gate).

## Pick up here (2026-12-12, phase 5 done)

- Call mode: `app\.venv\Scripts\synth up` (one terminal: bus + face + voice + call + ears + transcript; Esc / q /
  Ctrl-C stops all cleanly, the bus stays; `--windows` for a console each; `--sprite` for the phase 2 window;
  `--no-window`, `--no-transcript`), or separate terminals: `app\face\.venv\Scripts\synth face`, `synth voice`,
  `synth call` (`app\.venv\Scripts\synth`) and `app\ears\.venv\Scripts\synth ears`; optionally
  `synth console --transcript`. Hold **Right Ctrl**, talk, release. Press again while she speaks to cut her off.
  `synth say "Hello Brett" --emotion happy` still works for the voice alone. `synth face --bench 120 --out f.png` times
  the states headless and writes a strip of stills.
- Deps: `cd app && uv sync --group voice --group call` (stop any running `synth` first, the launcher is replaced), then
  `cd ears && uv sync` for the Whisper venv (CUDA 12 wheels) and `cd face && uv sync` for the LivePortrait venv (torch
  2.3 cu121, TensorRT 11.5, numpy 1.26; `UV_SYSTEM_CERTS=1`). Kokoro models in `app/models/kokoro/` (gitignored); Whisper
  small.en from the Hugging Face cache; the face reads the LivePortrait repo + weights from `spike/01_liveportrait/` and
  the TRT engine from `spike/01b_fasterlp/checkpoints/` (override in `~/.synth/face.json`: `lp_repo`, `engine`).
- Config files: `~/.synth/voice.json`, `~/.synth/ears.json` (key, mic device, glossary), `~/.synth/call.json` (model,
  effort, warmup), `~/.synth/face.json` (window position, model paths, `moods` gains / `source`). Stop summaries are
  spoken by default; `synth send mute true` silences everything.
- Face judgement pending: the D2 mouth with the live envelope, the happy source swap, blink schedule, 25 fps; the
  thinking / puzzled / concerned deltas (gain 1) are placeholders. Spike 7 strips: `spike/07_expressions/results/`.
- `SessionStart` hook not yet seen: start the console *before* opening a new chat and check.
- The hooks in `.claude/settings.json` post to the bus on every tool call; silent when the bus is down.
- Build-phase notes carried over from the spike: idle loop while listening (GPU contention), envelope off the
  render thread, speak the first clause early, shoulder lifts on speech, Whisper glossary from context.

Spike history (all done; test 6 headline: turn 1.87 s median / 2.20 s max, VRAM 5.2 GB, avatar 28 fps during turns):

1. ~~5-min sustained run~~ done 2026-12-08: 28.6 fps, no throttling (110 W, 88 °C max).
2. ~~Clip review~~ done: TensorRT preferred; crown stretch fixed; **V5 adopted** (wide crop + headroom + body layer,
   `spike/01b_fasterlp/variants.py`). Re-timed idle: 29.7 fps. Body layer now **V9**: slow chest/bust breath, sway, no idle shoulder lifts.
3. ~~Test 4 Agent SDK~~ done 2026-12-08: Haiku 0.95 s to first sentence; turn-2 slowness open (try warm-up turn).
4. ~~Test 3 Kokoro~~ done 2026-12-08: **stock graph on GPU, TF32 off: 0.20 s** to first audio (D17); CPU int8 0.6–0.7 s
   as fallback. Voice **`af_jessica`** (alt `af_heart`, D16). A CUDA-STFT patch (0.15 s) failed a blind listening test.
5. ~~Test 2 Whisper~~ done 2026-12-08: all models ≤ 0.3 s; **small.en int8 + glossary prompt 0.15 s, WER 2 %**
   chosen (D18); large-v3-turbo int8 (0.22 s / 1.3 GB) is the upgrade. Mic gain is low (−43 dBFS).
6. ~~Test 5 mouth sync~~ done 2026-12-09: **D2** (template jaw/lip shapes + envelope, D19), on time, 33–34 ms/frame.
7. ~~Test 6 all together~~ done 2026-12-09: headline above; `spike/06_together/` (3 workers + orchestrator), RESULTS §6.

Environment notes: the app venv is `app/.venv` (`cd app && uv sync --group voice`; `synth` entry point). uv is on the user PATH (new shells); Python 3.11 venvs per test (`.venv` in each test
folder, gitignored). Set `UV_SYSTEM_CERTS=1` for uv and use `truststore.inject_into_ssl()` for Python
downloads (AVG HTTPS scanning). Bash-tool `python` is the system 3.13 — use each test's `.venv`.

## Keep the architecture diagram current

`docs/diagrams/avatar-architecture-current.png` (+ `.svg`) and `docs/architecture-current.md`
describe what is **actually built**, not the plan. Update both **in the same commit** whenever:

- a component is built, removed or replaced (move it out of "Designed, not built yet" into the lanes);
- a measured timing, fps, VRAM figure, or a library/version shown in a lane changes;
- a pending check (yellow dot) is completed, or a new one appears;
- a milestone is reached (update the banner's stage label, commit and date).

How:

1. Edit `tools/diagrams/swim_current.py`: lanes, `box(...)` calls, arrows, banner numbers,
   frame-budget bar, not-built strip, pending dots. Max 7 columns; add a lane rather than crowding one.
2. Run `python tools/diagrams/swim_current.py` (matplotlib, numpy, Pillow) — writes PNG + SVG to `docs/diagrams/`.
3. Open the PNG and check for overlapping or clipped labels before committing.
4. Mirror the change in `docs/architecture-current.md` (table, numbers, pending, not built).
5. Tell Brett the diagram changed, so the copy in the claude.ai project "Project Synth" gets refreshed.

## Read in this order

1. `docs/01-design-spec.md` — architecture, components, events, MCP tools, hooks, phases
2. `docs/02-spike-plan.md` — what to measure first, and pass criteria
3. `docs/03-decisions.md` — what is decided, why, and what is still open
4. `docs/architecture-current.md` + `docs/diagrams/avatar-architecture-current.png` — what is actually built now
5. `docs/05-synth-robot-brief.md` + `docs/robot-reference-sheet.png` — the robot redesign (start here)

## Environment

- Windows **laptop**, NVIDIA RTX 4070 **Laptop GPU (8 GB)**, ~1.4 GB used by the desktop at idle;
  AVG HTTPS scanning re-signs TLS — use `--system-certs` with uv and the Windows cert store in Python.
  VS Code with Claude Code
- Claude Max plan (Agent SDK signed in with the plan draws on subscription limits)

## Layout

```
CLAUDE.md                 this file
docs/                     design spec, spike plan, decisions, what is built
assets/source/gemini/     base + expression variants (848×1264 JPG, pixel-aligned)
assets/previews/          blend test, piping recolour test, framing options
tools/asset_test/         scripts that produced the previews (Python, numpy/scipy/Pillow)
spike/                    benchmark spike (done; RESULTS.md)
app/                      the app: package `synth` (bus, hooks, MCP, console, window, voice, ears, call, face), tests, README
                          own venvs: app/ears/ (Whisper, CUDA 12), app/face/ (LivePortrait, torch 2.3 + TensorRT 11.5)
.claude/settings.json     Claude Code http hooks → bus      .mcp.json   `synth` MCP server (project scope)
```
