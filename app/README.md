# Project Synth — the app (`synth` package)

Phases 1–3 (2026-12-09): event bus, Claude Code hooks, MCP server, console display, sprite avatar window, voice out.
See `docs/01-design-spec.md`.

```
cd app
set UV_SYSTEM_CERTS=1 && uv sync --group voice   # Python 3.11 venv in app/.venv (AVG re-signs TLS, hence the flag)
copy ..\spike\03_kokoro\models\kokoro-v1.0.onnx models\kokoro\   # + voices-v1.0.bin (gitignored)
.venv\Scripts\synth console               # a display: prints every event; reconnects if the bus is away
.venv\Scripts\synth send state thinking   # publish one event from a shell (starts the bus if needed)
.venv\Scripts\synth send say "Hello"      # what the MCP speak tool publishes
.venv\Scripts\synth status                # the bus snapshot
.venv\Scripts\synth assets                # build assets/build/ from assets/source/gemini (once, ~1 s)
.venv\Scripts\synth window                # sprite avatar window: Esc quit · T always-on-top · B border · drag
.venv\Scripts\synth render --state thinking --mouth 0.8 --caption "Hi" --out t.png   # headless still
.venv\Scripts\synth voice                 # voice process: Kokoro on GPU, speaks say requests, mouth events
.venv\Scripts\synth voice --test "Hi"    # speak one line locally, no bus
.venv\Scripts\synth say "Hello Brett" --emotion happy
.venv\Scripts\python -m pytest -q         # 23 tests, no GPU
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
| Window | `synth/window.py`, `synth window` | pygame-ce 480×800, 30 fps; plate → face → tinted glow (additive) → caption; bus client thread with reconnect; position/top/border remembered in `~/.synth/window.json` |

Phases 4+ add call mode (push-to-talk → Whisper → Agent SDK → voice, transcript panel), LivePortrait, board bridge.
