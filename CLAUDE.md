# Project Synth (Avatar) — project handover for Claude Code

A personal home project: give Claude a face and a voice — the avatar is called **Synth** — so talking to it feels like a
video call rather than a chat window. A Gemini-generated character on the PC monitor
listens, thinks, speaks aloud and reacts. An STM32F469I-DISCO board on the desk acts as a
small companion display that mirrors the avatar's state.

## How Brett works — read this first

- **Plan before code.** Propose a plan or design and get agreement before writing code
  or committing to a design. Small spikes and measurements are fine when asked for.
- Brett is a senior embedded/mechatronics engineer (STM32, Zephyr, C/C++, Python).
  Skip the basics, be direct, show numbers.
- This is a home project, not ARM Hub work: normal repo file names, no ARM Hub doc styling.

## Current status (2026-12-09)

- Design agreed in a claude.ai planning chat; captured in `docs/`.
- Avatar art generated (Gemini) and proven: variants are pixel-aligned with the base and
  the masked face blend is seamless (see `assets/previews/`, `tools/asset_test/`).
- Benchmark spike complete (2026-12-09): all 11 measures pass — `spike/RESULTS.md`, decisions D16–D20.
- Phase 1 built (2026-12-09, D21/D22): `app/` — event bus, Claude Code http hooks, MCP server, console display.
  Verified in Brett's VS Code session (speak → console, states per tool call).
- Phase 2 built (2026-12-09, D23): sprite avatar window (`synth assets`, `synth window`, Look state machine). Brett happy.
- **Phase 3 built (2026-12-09, D24): voice out** — `synth voice` (Kokoro on CUDA, sounddevice, `speech`/`mouth`
  events, summaries spoken). 23 tests. `app/README.md` has the commands.
- **Next step: phase 4, call mode** — push-to-talk → Whisper → Agent SDK → voice, transcript panel
  (`docs/01-design-spec.md` §3.2). Plan first, agree with Brett, then build.

## Pick up here (2026-12-09, phase 3 done)

- Run three terminals: `synth window`, `synth voice`, `synth console` (all `app\.venv\Scripts\synth`); then
  `synth say "Hello Brett" --emotion happy` or ask Claude to speak. Stop summaries are spoken by default
  (`speak_summaries` in `~/.synth/voice.json`); `synth send mute true` silences everything.
- Voice deps: `cd app && uv sync --group voice` (stop any running `synth` first, the launcher is replaced).
  Models in `app/models/kokoro/` (gitignored; copied from `spike/03_kokoro/models/`).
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
4. `docs/04-board-firmware.md` — STM32F469I-DISCO (rev B-02) firmware plan
5. `docs/architecture-current.md` + `docs/diagrams/avatar-architecture-current.png` — what is actually built now

## Environment

- Windows **laptop**, NVIDIA RTX 4070 **Laptop GPU (8 GB)**, ~1.4 GB used by the desktop at idle;
  AVG HTTPS scanning re-signs TLS — use `--system-certs` with uv and the Windows cert store in Python.
  VS Code with Claude Code and the STM32Cube extension
- Claude Max plan (Agent SDK signed in with the plan draws on subscription limits)
- Board: STM32F469I-DISCO **rev B-02** → **OTM8009A** panel, FT6x06 touch, used in **portrait 480×800**

## Layout

```
CLAUDE.md                 this file
docs/                     design spec, spike plan, decisions, board notes
assets/source/gemini/     base + expression variants (848×1264 JPG, pixel-aligned)
assets/previews/          blend test, piping recolour test, framing options
tools/asset_test/         scripts that produced the previews (Python, numpy/scipy/Pillow)
spike/                    benchmark spike (done; RESULTS.md)
app/                      the app: package `synth` (bus, hooks, MCP server, console; phase 1), tests, README
.claude/settings.json     Claude Code http hooks → bus      .mcp.json   `synth` MCP server (project scope)
```
