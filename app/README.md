# Project Synth — the app (`synth` package)

Phases 1–5 (2026-12-12): event bus, Claude Code hooks, MCP server, console display, sprite avatar window, voice out,
call mode (push-to-talk → Whisper → Agent SDK → voice, transcript), the LivePortrait face. See `docs/01-design-spec.md`.

```
cd app
set UV_SYSTEM_CERTS=1 && uv sync --group voice --group call   # Python 3.11 venv in app/.venv (AVG re-signs TLS, hence the flag)
cd ears && uv sync && cd ..                 # second venv app/ears/.venv: faster-whisper + CUDA 12 wheels (cannot share with CUDA 13 onnxruntime)
cd face && uv sync && cd ..                 # third venv app/face/.venv: torch 2.3 cu121 + TensorRT 11.5 + numpy 1.x (LivePortrait)
copy ..\spike\03_kokoro\models\kokoro-v1.0.onnx models\kokoro\   # + voices-v1.0.bin (gitignored)
.venv\Scripts\synth console               # a display: prints every event; reconnects if the bus is away
.venv\Scripts\synth send state thinking   # publish one event from a shell (starts the bus if needed)
.venv\Scripts\synth send say "Hello"      # what the MCP speak tool publishes
.venv\Scripts\synth status                # the bus snapshot
.venv\Scripts\synth assets                # build assets/build/ from assets/source/gemini (once, ~1 s)
.venv\Scripts\synth window                # sprite avatar window (phase 2): Esc quit · T always-on-top · B border · drag
face\.venv\Scripts\synth face             # LivePortrait avatar window (phase 5), same keys; ~5 s to load
face\.venv\Scripts\synth face --bench 120 --out f.png   # headless timing per state + a strip of stills, no bus
.venv\Scripts\synth render --state thinking --mouth 0.8 --caption "Hi" --out t.png   # headless still
.venv\Scripts\synth voice                 # voice process: Kokoro on GPU, speaks say requests, mouth events
.venv\Scripts\synth voice --test "Hi"    # speak one line locally, no bus
.venv\Scripts\synth say "Hello Brett" --emotion happy
.venv\Scripts\synth call                   # call core: Agent SDK session (Haiku, low, warm-up), answers `heard` aloud
.venv\Scripts\synth call --text "Hi Synth" # one typed turn, prints the reply, exits
ears\.venv\Scripts\synth ears             # push-to-talk: hold Right Ctrl, release → Whisper → `heard`
ears\.venv\Scripts\synth ears --wav ..\spike\02_whisper\recordings\u01.wav   # a recording as if spoken
.venv\Scripts\synth console --transcript   # call view: You / Synth / on-screen detail only
.venv\Scripts\synth up                     # call mode in one terminal: bus + face + voice + call + ears + transcript
.venv\Scripts\synth up --windows           # ... each service in its own console; --sprite (phase 2 window), --no-window, --no-transcript
.venv\Scripts\synth send shutdown          # every service closes itself (what Esc / q / Ctrl-C in `synth up` sends)
.venv\Scripts\python -m pytest -q         # 48 tests, no GPU
```

| Piece | Where | Notes |
|---|---|---|
| Event bus | `synth/bus.py`, `synth bus` | ws://127.0.0.1:8765 for displays and the core; http://127.0.0.1:8766 `/hook`, `/event`, `/status`. Own detached process; `ensure_running()` spawns it. `SYNTH_BUS_PORT` overrides (http = port + 1) |
| Schema | `synth/events.py` | v0 events, validation, `Snapshot` (state, emotion + TTL, mute, speaking, caption) sent to every new client |
| Hooks | `synth/hooks.py`, `.claude/settings.json` | Claude Code posts hook JSON to `/hook` (`type: http`, no process per hook); mapping to state / notify / summary / session events |
| MCP server | `synth/mcp_server.py`, `.mcp.json` | stdio; tools `speak`, `set_state`, `show_caption`, `set_mute`, `get_status`. Project-scoped: approve once when Claude Code asks |
| Console | `synth/console.py` | one line per event, piping colour hint per state |
| Assets | `synth/assets.py`, `synth assets` | framing B crop → plate (piping off), glow (base − piping_off), face sprites with feathered diff masks, mouth_* as lower-face RGBA overlays, `<mood>_talk` = mood minus its mouth; `manifest.json` in `assets/build/` (gitignored) |
| Look | `synth/look.py` | pure state machine: snapshot + time → face, glow colour/gain/chase, caption. Mouth opening = (level − 0.35) / 0.50 smoothed 40 ms, cross-faded closed → small → wide, where wide blends ah → oo continuously by shape (0 → −0.35); expression changes cross-fade over 100 ms (blinks excepted); blinks every 3–5 s; while speaking a mood uses its `_talk` face (expression in the eyes, neutral mouth between words) |
| Voice | `synth/voice.py`, `synth voice` | own process; Kokoro on CUDA (TF32 off, `af_jessica`); `say` → sentence chunks (first clause early) → sounddevice queue; mouth level = 150–1200 Hz vowel-band envelope (40/60 ms); emotion published at the request and again at speech end with a 1.5 s tail; the callback is the clock for `mouth` at 30 Hz, read at the DAC time (the ~200 ms output buffer is compensated, so the mouth is on the sound, not ahead of it); `speech start/end`; mute; summaries spoken unless Claude spoke (D24); `~/.synth/voice.json` |
| Ears | `synth/ears.py`, `ears/.venv/Scripts/synth ears` | own venv (`app/ears/`, CUDA 12 wheels) and process; pynput global key (Right Ctrl, `~/.synth/ears.json`), 16 kHz mic stream kept open, faster-whisper small.en int8_float16 + glossary prompt (D18), cached model loaded offline (the hub check took 40 s behind AVG). Press → `interrupt` (always; a speaking flag missed presses between sentences and while thinking) + `state listening`; release ≥ 0.3 s → `heard`. STT 0.12–0.16 s |
| Launcher | `synth/up.py`, `synth up` | starts the bus if needed, then window, voice, call, ears (from `ears/.venv`) and the transcript console as children; one terminal with `[voice ]`-style prefixes, transcript lines bare. **Esc** (in the terminal or the avatar window), `q` or Ctrl-C → `shutdown` on the bus → each service closes itself (SDK subprocess ended, audio streams closed, key hook released, window position saved; measured 0.7 s), stragglers killed after 5 s; the bus stays (the MCP server shares it). A child that dies with an error is restarted once. `--windows` = own console each. `~/.synth/up.json`: `ears` exe path, `skip`. All up in ~5–6.5 s (GPU loads overlap) |
| Call core | `synth/call.py`, `synth call` | one persistent Agent SDK session (Haiku, effort low, hidden warm-up, tools off, 3.8 s to connect); `heard` → `transcript user`, `state thinking` → stream → each full sentence → `say` (first one carries the `[happy]`/`[puzzled]`/`[concerned]` tag the model may start with) → `transcript synth`; detail after a `---` line → `transcript screen` (shown, not spoken); `state idle` after the last `speech end`; `interrupt` cancels the turn and the SDK call. `~/.synth/call.json`: model, effort, warmup |
| Window | `synth/window.py`, `synth window` | pygame-ce 480×800, 30 fps; plate → face → tinted glow (additive) → caption; bus client thread with reconnect; position/top/border remembered in `~/.synth/window.json`. The fallback since phase 5 (`synth up --sprite`) |
| Face | `synth/face/`, `face/.venv/Scripts/synth face` | own venv `app/face/` (torch 2.3 cu121, TensorRT 11.5, numpy 1.26; the LivePortrait repo, weights and the TRT engine stay where the spike put them, `~/.synth/face.json` can point elsewhere). `driver.py` (pure, tested): snapshot + `mouth` events + time → Params: 'talking' head-pose loop at 0.6× (198-frame ping-pong, indexed by wall time), fixed blink schedule, D2 mouth (level 40 ms, shape 60 ms, 0.3 s hold, 1.5° nod), moods (D27): idle + happy → the Gemini happy variant is the source (150 ms cross-fade), speaking or other moods → base + the mood's upper-face exp delta (gain ×2 for happy, 300 ms ramp); piping glow / caption from the sprite Look. `rig.py`: one face crop shared by all sources (the variants are pixel-aligned), TRT warp + SPADE, GPU paste-back, tinted glow added before the V9 body layer, neutral idle frames cached per loop index (≈230 MB RAM, fills itself in the first idle loop). `app.py`: pygame window as the sprite's, fps/live/cache log every 10 s, `--bench`. Measured: load 3.8–4.2 s, live frame 35 ms (28 fps, display at 25), cached idle frame 2 ms, 24–25 fps shown |

Call mode: `synth up` (or four terminals: `synth window`, `synth voice`, `synth call`, `ears\.venv\Scripts\synth ears`, + `synth console --transcript`).
Measured over the bus on spike recordings: `heard` → first `say` 1.4–1.5 s (3.4 s for a 140-char first sentence), → `speech start` 1.9–2.0 s
(+0.2 s output buffer). Interrupt: key down → silence ≈ 25 ms (software path < 20 ms, `stream.abort()` 5 ms flushes the 200 ms MME buffer). Phase 5 (2026-12-12) put the LivePortrait face in place of the sprite window; phase 7 adds always-listening and barge-in by VAD, model switching.
