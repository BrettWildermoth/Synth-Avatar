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

## Current status (2026-12-07)

- Design agreed in a claude.ai planning chat; captured in `docs/`.
- Avatar art generated (Gemini) and proven: variants are pixel-aligned with the base and
  the masked face blend is seamless (see `assets/previews/`, `tools/asset_test/`).
- Spike plan approved 2026-12-07 with changes (8 GB VRAM budget, per-stage latency, sustained run).
- **Next step: run the benchmark spike in `docs/02-spike-plan.md`** and fill in
  `spike/RESULTS.md`. Nothing else gets built until those numbers are in and reviewed
  with Brett.

## Pick up here (paused 2026-12-07, storm shutdown)

Spike progress is in `spike/RESULTS.md`. Done: setup, test 1 LivePortrait (PyTorch 12 fps → **TensorRT fp16
27–29 fps**, passes ≥ 25). Resume with:

1. ~~5-min sustained run~~ done 2026-12-08: 28.6 fps, no throttling (110 W, 88 °C max).
2. ~~Clip review~~ done: TensorRT preferred; crown stretch fixed; **V5 adopted** (wide crop + headroom + body layer,
   `spike/01b_fasterlp/variants.py`). Re-timed idle: 29.7 fps. Body layer now **V9**: slow chest/bust breath, sway, no idle shoulder lifts.
3. ~~Test 4 Agent SDK~~ done 2026-12-08: Haiku 0.95 s to first sentence; turn-2 slowness open (try warm-up turn).
4. ~~Test 3 Kokoro~~ done 2026-12-08: **stock graph on GPU, TF32 off: 0.20 s** to first audio (D17); CPU int8 0.6–0.7 s
   as fallback. Voice **`af_jessica`** (alt `af_heart`, D16). A CUDA-STFT patch (0.15 s) failed a blind listening test.
5. ~~Test 2 Whisper~~ done 2026-12-08: all models ≤ 0.3 s; **small.en int8 + glossary prompt 0.15 s, WER 2 %**
   chosen (D18); large-v3-turbo int8 (0.22 s / 1.3 GB) is the upgrade. Mic gain is low (−43 dBFS).
6. ~~Test 5 mouth sync~~ rendered 2026-12-09: `spike/05_mouthsync/clips/s1–s3.mp4` (+ `s1_la40` look-ahead). Brett to judge.
7. Then: 6 all together (VRAM total, end-to-end turn per stage).

Environment notes: uv is on the user PATH (new shells); Python 3.11 venvs per test (`.venv` in each test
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
spike/                    benchmark spike work goes here (create as needed)
```
