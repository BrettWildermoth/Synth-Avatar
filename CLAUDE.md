# Avatar — project handover for Claude Code

A personal home project: give Claude a face and a voice so talking to it feels like a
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

1. **5-min sustained run** (was interrupted mid-run; no results kept):
   `cd spike/01b_fasterlp && .venv/Scripts/python.exe bench_trt.py --engine fp16 --modes retarget --frames 8500 --no-clips --tag sustained`
   then compare first vs last minute of `results/gpu_trt_fp16_sustained.csv` (SM clock, power, temp) and
   fill the sustained row. Run on AC, Turbo plan.
2. Brett reviews clips: `spike/01_liveportrait/clips/*.mp4` (PyTorch) and `spike/01b_fasterlp/clips/trt_*.mp4`.
3. Then, in the agreed order: test 4 Agent SDK (Brett signs in to Claude once; check no `ANTHROPIC_*`
   env vars) → test 2 Whisper (Brett records 10 utterances) → test 3 Kokoro (GPU and CPU) → 5 mouth sync → 6 all together.

Environment notes: uv is on the user PATH (new shells); Python 3.11 venvs per test (`.venv` in each test
folder, gitignored). Set `UV_SYSTEM_CERTS=1` for uv and use `truststore.inject_into_ssl()` for Python
downloads (AVG HTTPS scanning). Bash-tool `python` is the system 3.13 — use each test's `.venv`.

## Read in this order

1. `docs/01-design-spec.md` — architecture, components, events, MCP tools, hooks, phases
2. `docs/02-spike-plan.md` — what to measure first, and pass criteria
3. `docs/03-decisions.md` — what is decided, why, and what is still open
4. `docs/04-board-firmware.md` — STM32F469I-DISCO (rev B-02) firmware plan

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
