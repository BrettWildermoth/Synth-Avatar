# Project Synth — the app (`synth` package)

Phases 1–4 (2026-12-09): event bus, Claude Code hooks, MCP server, console display, voice out, call mode (push-to-talk →
Whisper → Agent SDK → voice, transcript), and the avatar window: **Synth the robot** in Godot (R2, D33; brief
`docs/05-synth-robot-brief.md`). The sprite window and the LivePortrait face built on the earlier Gemini character were
removed 2026-12-12 (D31; git history before that commit). See `docs/01-design-spec.md`.

```
cd app
set UV_SYSTEM_CERTS=1 && uv sync --group voice --group call   # Python 3.11 venv in app/.venv (AVG re-signs TLS, hence the flag)
cd ears && uv sync && cd ..                 # second venv app/ears/.venv: faster-whisper + CUDA 12 wheels (cannot share with CUDA 13 onnxruntime)
copy ..\spike\03_kokoro\models\kokoro-v1.0.onnx models\kokoro\   # + voices-v1.0.bin (gitignored)
.venv\Scripts\synth console               # a display: prints every event; reconnects if the bus is away
.venv\Scripts\synth send state thinking   # publish one event from a shell (starts the bus if needed)
.venv\Scripts\synth send say "Hello"      # what the MCP speak tool publishes
.venv\Scripts\synth status                # the bus snapshot
.venv\Scripts\synth robot                 # the avatar window (Godot 4.8 from tools/godot): Esc quit · T always-on-top · B border · drag
.venv\Scripts\synth robot --no-transcript       # start with the transcript window hidden (Tab in the robot window toggles it; D40)
.venv\Scripts\synth robot --no-backplates       # code-only locations, no Gemini pictures (P in the robot window toggles them; D42)
.venv\Scripts\synth robot --fullscreen          # fullscreen on the window's monitor (F toggles it, remembered; D43); the 16:9 plates
.venv\Scripts\synth robot --screenshot w.png --size 1920x1080 --scene moon   # a still at the fullscreen framing
.venv\Scripts\synth robot --screenshot r.png --bench 300   # PNG after 2 s, timings for 300 frames, quit
.venv\Scripts\synth robot --demo                          # every state, mood and gesture, 3 s each, no bus needed
.venv\Scripts\synth robot --screenshot t.png --state thinking --gesture wave --at 0.5   # a posed still (--yaw=90, --aabb, --pose=joint:x,y,z after `--` on the Godot exe)
.venv\Scripts\synth send gesture wave               # one-shot clips: wave nod shrug point bounce beat nod_small + mocap (D44): explain stretch wait fidget laugh bow peekaboo teapot happy
.venv\Scripts\synth dance --seconds 30 --bpm 136        # the dance (D35); --style twist / --list (D44); --stop ends it; MCP tool `dance` does the same
.venv\Scripts\synth beat                                 # music listener (D36): dances to whatever the PC plays, picks the style (D44); --file x.wav offline
.venv\Scripts\synth eyes                                 # desk presence (D48) + who (D49): webcam → YuNet faces + motion → `presence` events; SFace → who; --list cameras; --test prints, no bus
.venv\Scripts\synth people enrol brett                   # who Synth knows (D49): a 20 s guided face capture into ~/.synth/people/; `--voice` = 30 s of talk (D49 B); `people list`, `people forget NAME`, `people rename OLD NEW`
.venv\Scripts\synth send scene disco                     # locations (D37): studio moon beach city office factory disco; MCP set_scene
.venv\Scripts\synth voice                 # voice process: Kokoro on GPU, speaks say requests, mouth events
.venv\Scripts\synth voice --test "Hi"    # speak one line locally, no bus
.venv\Scripts\synth say "Hello Brett" --emotion happy
.venv\Scripts\synth call                   # call core: Agent SDK session (Haiku, low, warm-up), answers `heard` aloud
.venv\Scripts\synth call --text "Hi Synth" # one typed turn, prints the reply, exits
.venv\Scripts\synth send model opus          # switch the call's model (haiku / sonnet / opus); or say "use Opus"; MCP set_model
ears\.venv\Scripts\synth ears             # always listening: VAD → Whisper → `heard`; talk over Synth to cut her off;
                                           #   hold Right Ctrl = push-to-talk, tap it = ears off / on; --mode ptt = hold only
ears\.venv\Scripts\synth ears --wav ..\spike\02_whisper\recordings\u01.wav   # a recording as if spoken
.venv\Scripts\synth console --transcript   # call view: You / Synth / on-screen detail only
.venv\Scripts\synth up                     # call mode in one terminal: bus + robot + voice + call + ears + beat + eyes + transcript
.venv\Scripts\synth up --windows           # ... each service in its own console; --no-window, --no-transcript
.venv\Scripts\synth send listen off        # close the ears (on = open again); the robot dims its ear rings
.venv\Scripts\synth send quiet off         # quiet hours off for the session (on = back on); ~/.synth/quiet.json has the window
.venv\Scripts\synth bus --restart          # replace the running bus (after a bus/quiet code change); every service reconnects in ~2 s
.venv\Scripts\synth send shutdown          # every service closes itself (what Esc / q / Ctrl-C in `synth up` sends)
.venv\Scripts\python -m pytest -q         # tests, no GPU
```

| Piece | Where | Notes |
|---|---|---|
| Event bus | `synth/bus.py`, `synth bus` | ws://127.0.0.1:8765 for displays and the core; http://127.0.0.1:8766 `/hook`, `/event`, `/status`. Own detached process; `ensure_running()` spawns it. `SYNTH_BUS_PORT` overrides (http = port + 1). **Quiet hours + nap (D41, `synth/quiet.py`):** 22:00–07:00 by default (`~/.synth/quiet.json`: enabled, from, to, idle_minutes) → mute, ears closed, sleeping; a tap of Right Ctrl or a word wakes her for the night; `synth send quiet off` / `on`; 20 idle minutes → sleeping (nothing muted), any activity wakes her; `synth status` shows `asleep` |
| Schema | `synth/events.py` | v0 events, validation, `Snapshot` (state, emotion + TTL, mute, speaking, caption) sent to every new client |
| Hooks | `synth/hooks.py`, `.claude/settings.json` | Claude Code posts hook JSON to `/hook` (`type: http`, no process per hook); mapping to state / notify / summary / session events |
| MCP server | `synth/mcp_server.py`, `.mcp.json` | stdio; tools `speak`, `set_state`, `show_caption`, `dance`, `set_scene`, `set_model`, `set_mute`, `get_status`. Project-scoped: approve once when Claude Code asks |
| Console | `synth/console.py` | one line per event, status-light colour hint per state |
| Voice | `synth/voice.py`, `synth voice` | own process; Kokoro on CUDA (TF32 off, `am_fenrir` pitched up 5 semitones by resampling, D32); `say` → sentence chunks (first clause early) → sounddevice queue; mouth level = 150–1200 Hz vowel-band envelope (40/60 ms); emotion published at the request and again at speech end with a 1.5 s tail; the callback is the clock for `mouth` at 30 Hz, read at the DAC time (the ~200 ms output buffer is compensated, so the mouth is on the sound, not ahead of it); `speech start/end`; mute; summaries spoken unless Claude spoke (D24); `~/.synth/voice.json` |
| Ears | `synth/ears.py`, `synth/speaker.py`, `ears/.venv/Scripts/synth ears` | own venv (`app/ears/`, CUDA 12 wheels, sherpa-onnx) and process. **Who is speaking (D49 B):** every utterance ≥ 2.5 s is embedded with WeSpeaker ResNet34 (CPU, 2 threads, in a thread beside Whisper) and matched against the voice prototypes in `~/.synth/people/` → `speaker` / `speaker_score` on `heard`; shorter ones carry the last label 60 s; a voice enrolment (`enrol` kind voice) collects every utterance ≥ 2 s for 30 s. **Always listening (D38):** Silero VAD v6 (faster-whisper's ONNX, CPU, 0.08 ms/frame) on the open 16 kHz mic; speech = 3 voiced frames (300 ms pre-roll), ends after 0.7 s silence, < 0.4 s or < −55 dBFS dropped; faster-whisper small.en int8_float16 + glossary (D18), `no_speech_prob` gate against "Thank you.". **Barge-in:** while Synth speaks an onset must beat the echo gate for 250 ms (mic envelope vs the voice's `rms` in `mouth`, lag + gain learned live; corr < 0.5, level > 2.5× predicted) → `interrupt` + `state listening`. Hold Right Ctrl = push-to-talk (VAD paused), tap = `listen` off/on. `~/.synth/ears.json`: mode auto/ptt, thresholds. STT 0.12–0.16 s |
| Eyes | `synth/eyes.py`, `synth eyes` | own process (D48): a camera thread grabs 5 frames a second through DirectShow, YuNet (OpenCV, one thread, 13 ms) + an 80×45 frame-difference motion score; `Presence` (pure): present after 2 s of faces, held 20 s past the last face or 60 s on motion after a face; `presence` {present, since, away_s} on change + every 10 s; `watch` {on} closes / opens the camera; ≈ 10 % of a core, no GPU, frames stay in the process. **Who (D49):** the best face embedded once a second with SFace (128-d, 17 ms) and matched against `synth/people.py` (prototypes per person in `~/.synth/people/`, cosine ≥ 0.40, learn ≥ 0.55); `Identity` holds the name for the episode, "unknown" after 5 s without a match; `enrol` events run the 20 s capture. Config `~/.synth/eyes.json` |
| Launcher | `synth/up.py`, `synth up` | starts the bus if needed, then the robot window, voice, call, ears (from `ears/.venv`) and the transcript console as children; one terminal with `[robot]`-style prefixes, transcript lines bare. **Esc** (in the terminal or the robot window), `q` or Ctrl-C → `shutdown` on the bus → each service closes itself (SDK subprocess ended, audio streams closed, key hook released; measured 0.7 s), stragglers killed after 5 s; the bus stays (the MCP server shares it). A child that dies with an error is restarted once. `--windows` = own console each. `~/.synth/up.json`: `ears` exe path, `skip`. All up in ~5–6.5 s (GPU loads overlap) |
| Robot | `synth/robot.py`, `synth robot`, `robot/` (Godot project) | finds Godot (`robot.json` `godot`, `SYNTH_GODOT`, `tools/godot/*_console.exe`, PATH) and runs `--path app/robot -- --glb=assets/robot/synth.glb`. `main.gd` builds the scene in code: body via GLTFDocument at runtime (no import step), studio `scene` preset (sky reflections, glow, 3 lights), camera from `robot.json` (`distance`, `aim`, `height`, `fov`), screen face = `face.gd` in a SubViewport bound as the screen's emission texture, status lights = ear rings + chest lamp (`look.gd`, the 3.4 table) + antenna tip flashing while thinking, captions, `bus not connected`; `bus.gd` mirrors `events.Snapshot`. **Locations (D37) + backplates (D42):** `scenes.gd`, seven presets from primitives (the office: Synth behind a desk, a window behind him) with Brett's Gemini pictures on an unshaded quad far behind the props (`assets/source/backplates/`; `--backplates=DIR`, P toggles, remembered in `robot.json` `backplates`). **Fullscreen (D43):** F / `--fullscreen` / `robot.json` `fullscreen`; the camera keeps its vertical fov, the location is rebuilt for the aspect and the `*_wide.jpg` plates are used, zoomed to fill the background. **Transcript window (D40):** `transcript.gd`, a second native window (Tab, close = hide, remembered in `robot.json` `transcript`) with You / Synth / on-screen detail / model switches / interruptions, selectable text. **Life (R3, D34):** `gestures.gd` clips as keyframe tables (state clips: listening lean, thinking hand-to-chin, working, sleeping, concerned; one-shots: nod, beat, bounce, wave, shrug, point) + procedural breath, weight shift, look-at, glance follow, micro-motion; triggered by state edges, speech, moods, the `gesture` event and a hello wave. 60 fps at vsync, 0.13 ms script per frame |
| Call core | `synth/call.py`, `synth call` | one persistent Agent SDK session (Haiku, effort low, hidden warm-up, tools off, 3.8 s to connect); the introduction (D49 C): `Introducer` asks who an unrecognised voice / face is, reads the name (pattern or `[name: X]` tag), posts `enrol` with `voice_id` / `seed`, renames on "no, it's Sara"; `heard` → `transcript user`, `state thinking` → stream → each full sentence → `say` (first one carries the `[happy]`/`[puzzled]`/`[concerned]` tag the model may start with) → `transcript synth`; detail after a `---` line → `transcript screen` (shown, not spoken); `state idle` after the last `speech end`; `interrupt` cancels the turn and the SDK call. **Model switching (D39):** "use Opus" / "switch to the fast model" / "what model are you on?" answered locally and applied with the SDK's `set_model` (5–15 ms, history kept); `model` {name} event from the CLI / MCP; the model may reply `[escalate]` → "Let me think harder about that" and the same question on Opus, back to Haiku after the turn. Every turn is appended to `~/.synth/transcripts/YYYY-MM-DD.md` (D40). `~/.synth/call.json`: model, effort, warmup, escalate, escalate_to, sticky, log |

Call mode: `synth up` (or four terminals: `synth robot`, `synth voice`, `synth call`, `ears\.venv\Scripts\synth ears`, + `synth console --transcript`).
Measured over the bus on spike recordings: `heard` → first `say` 1.4–1.5 s (3.4 s for a 140-char first sentence), → `speech start` 1.9–2.0 s
(+0.2 s output buffer). Interrupt: key down → silence ≈ 25 ms (software path < 20 ms, `stream.abort()` 5 ms flushes the 200 ms MME buffer).
Next: whatever Brett picks; the robot, locations, backplates (D42), fullscreen (D43) and phase 7 (D38–D41) are built.
