# Project Synth — the app (`synth` package)

Phase 1 (2026-12-09): event bus, Claude Code hooks, MCP server, console display. See `docs/01-design-spec.md`.

```
cd app
set UV_SYSTEM_CERTS=1 && uv sync          # Python 3.11 venv in app/.venv (AVG re-signs TLS, hence the flag)
.venv\Scripts\synth console               # a display: prints every event; reconnects if the bus is away
.venv\Scripts\synth send state thinking   # publish one event from a shell (starts the bus if needed)
.venv\Scripts\synth send say "Hello"      # what the MCP speak tool publishes
.venv\Scripts\synth status                # the bus snapshot
.venv\Scripts\python -m pytest -q         # 13 tests, no GPU
```

| Piece | Where | Notes |
|---|---|---|
| Event bus | `synth/bus.py`, `synth bus` | ws://127.0.0.1:8765 for displays and the core; http://127.0.0.1:8766 `/hook`, `/event`, `/status`. Own detached process; `ensure_running()` spawns it. `SYNTH_BUS_PORT` overrides (http = port + 1) |
| Schema | `synth/events.py` | v0 events, validation, `Snapshot` (state, emotion + TTL, mute, speaking, caption) sent to every new client |
| Hooks | `synth/hooks.py`, `.claude/settings.json` | Claude Code posts hook JSON to `/hook` (`type: http`, no process per hook); mapping to state / notify / summary / session events |
| MCP server | `synth/mcp_server.py`, `.mcp.json` | stdio; tools `speak`, `set_state`, `show_caption`, `set_mute`, `get_status`. Project-scoped: approve once when Claude Code asks |
| Console | `synth/console.py` | one line per event, piping colour hint per state |

Phases 2+ add the sprite window, Kokoro voice (`say` → `speech`/`mouth` events), call mode, LivePortrait, board bridge.
