# Project Synth — current implementation

> Describes what is **actually built**, not the plan (see `01-design-spec.md` for that).
> Kept in step with `diagrams/avatar-architecture-current.png` — update both in the same commit.
> A copy lives in the claude.ai project "Project Synth" (`project-synth-architecture-current.md`).

**As of:** 2027-01-01, D49 phase C live (v0.13.2) — spike complete, **phases 1–4 built** (event bus, hooks, MCP server, console, voice, call
mode) and **the robot avatar window (R1 mesh + R2 renderer + R3 life)**. The sprite window (phase 2) and the LivePortrait face
(phase 5) built on the Gemini woman were removed with her on 2026-12-12 (D28 robot redesign, D31 strip; git history
before that commit). Phase 7 (D38–D41) and the backplates (D42) followed.

**Robot, R1 mesh (D32, in progress):** `tools/robot/build_synth.py` (Blender 4.2 as a pip module in its own venv)
builds every part from bevelled primitives at the sheet's sizes and pivots, with booleans for the screen cavity,
glass and chrome bezel that follow the helmet's curved surface, and exports `assets/robot/synth.glb` (51 parts, 55k
faces, 2.4 MB, 10 s). Parts are a plain node hierarchy with origins on the pivots, no armature (rigid parts need no
skin weights; Godot animates node transforms). Materials: pearl (clearcoat), satin chrome, bronze, cyan emissive,
black glass. Cycles GPU previews in `assets/robot/previews/` (1.6 s a view). Brett: chunkier arms (done), thumbs
forward (done), an antenna that flashes while thinking (done); strip approved.

**Robot, R2 renderer (D33):** `synth robot` runs the Godot 4.8 project `app/robot/` (exe in `tools/godot/`, gitignored).
The body is loaded at runtime with GLTFDocument, so there is no editor import; the scene is built in code: studio
preset (sky reflections on the chrome, flat #10131C background, glow, key / fill / rim lights, floor disc), camera
from `~/.synth/robot.json`. The screen face (`face.gd`) is drawn every frame into a 660×546 SubViewport bound as the
screen's emission texture: eyes that blink every 3–5 s, glance while idle, look up-aside while thinking, squash into
crescents when happy, half-lidded while thinking, one narrowed when puzzled, outer lids drooping when
concerned (no brows, EVE-style, Brett's call); the mouth, low on the screen, is nine glowing bars along a smile curve
whose heights follow the voice's `mouth` level (40 ms smoothed, held 0.3 s) and spread with the `shape`. Status
lights: the ear rings and
chest lamp take the 3.4 Look table (`look.gd`), the antenna tip flashes at 3 Hz while thinking and 6 Hz while
working. `bus.gd` mirrors `events.Snapshot` (state, emotion TTL, speech, mouth, captions, shutdown, interrupt).
Measured: 60 fps at vsync, 126 draw calls; `synth up` starts it first and a bus `shutdown` closes it in < 1 s; Esc in
the window stops the whole stack.

**Robot, R3 life (D34):** `gestures.gd` keeps every clip as a keyframe table per joint (15 joint nodes: pelvis, torso,
neck, shoulders, elbows, wrists, hips, knees, ankles) and evaluates it in code: pose = rest + state clip (idle,
listening lean-in, thinking with the hand on the bottom-right corner of the helmet and the head tilted to it,
working head-down hands-forward, sleeping slump, concerned; 0.25 s cross-fade) + one one-shot (nod, small nod, speech
beat, happy bounce with a real crouch and hop, wave, shrug, point) + procedural layers (breath, weight shift every
10–20 s, head counter-rotation so the eyes stay on the camera, head follows the screen glance at 30 %, micro-motion,
puzzled tilt) + clamps. Triggers: state edges, speech start, mouth level peaks, the happy mood, a hello wave when the
bus appears or a Claude Code session starts, and the new `gesture` bus event. **Dance (D35):** a looping 16-beat clip
(robot snaps, shimmy, boogie-round turn) run at the live BPM from a downbeat, knee-dip groove and beat-pumped lights,
started by the `dance` event (`synth dance`, MCP `dance`), re-timed by `beat` events from the music listener.
**Music listener (D36):** `synth beat` hears the PC's output (WASAPI loopback), tracks tempo and beat phase, publishes
`beat` {bpm, t0} once a second while locked and keeps a `dance` alive, so Synth dances to whatever is playing (lock in
about 5 s, 136–138 BPM on Brett's sample).
**Dance styles + idle moves (D44):** `tools/robot/retarget.py` turns CMU motion-capture takes (BVH) into clips in the
same table format, offline: `app/robot/mocap_clips.json`, 14 dances (D44 + six more, D45) + 9 one-shots, key poses on the half-beats held
then snapped (robotic), facing locked to the camera, every key pose solved clear of the helmet (6 mm). The music
listener measures onsets per second and section changes; `synth/styles.py` picks the dance by tempo fit (half / normal
/ double time) and energy, holds it 32 beats and rotates; the pick rides on `dance` as `style`, an asked style
(`synth dance --style`, MCP, "do the twist") wins until the dance ends; the window switches on an 8-beat phrase edge.
Idle: a random mocap one-shot after 30 s idle, 45–120 s apart; a stretch on waking; `idle_moves` in `robot.json`.
**Dance camera + disco (D46):** while a dance plays the window cuts to the disco and back (`dance_disco`) and the
camera becomes a music-video camera (`dance_camera`): one shot per 8-beat phrase of the music, cut on the phrase
edge, six shots in turn (orbit, push-in to the chest, wide and low, high looking down, crane up, pull-out), smooth
inside the shot plus a 12 mm dip on every beat, yaw within 45° of the static framing so the face stays on camera,
1.3–2.8 m, 0.2–1.3 m high, eased back to the static framing in 1 s when the dance ends; the far backplate turns to
face the camera so its edge never shows (the office view behind its wall hole stays put).
0.3 ms script per frame with a mocap dance. 86 tests.
**Always-listening (D38, phase 7):** `synth ears` runs Silero VAD on the open mic, segments speech (0.7 s
end-of-speech, 300 ms pre-roll) and Whispers it; while Synth speaks an onset must beat an echo gate (the voice's own
loudness, lag and gain learned live) for 250 ms before it interrupts her — 26 false onsets per 30 s raw, 0 gated, on
the laptop speakers. Push-to-talk stays; a tap closes the ears (`listen` event, dim ear rings). Whisper's no-speech
probability drops the "Thank you." hallucination.
**Model switching (D39, phase 7):** the call core switches the live Agent SDK session (`set_model`, 5–15 ms, history
kept): "use Opus" / "go back to Haiku" / "what model are you on?" spoken, `synth send model opus`, MCP `set_model`;
Haiku answers `[escalate]` on a question that needs real reasoning and the core re-asks it on Opus for that turn.
**Transcript window (D40, phase 7):** `transcript.gd` opens a second native window from the robot process with the
call as it happens (You / Synth / on-screen detail / model switches / interruptions, selectable, Tab toggles,
remembered in robot.json); the call core appends every turn to `~/.synth/transcripts/<date>.md`.
**Quiet hours + nap (D41, phase 7):** the bus keeps a schedule (22:00–07:00 by default, `~/.synth/quiet.json`):
muted, ears closed, asleep; a tap of Right Ctrl or a word wakes her for the rest of the night; `synth send quiet off`
disables it. Outside the window 20 idle minutes send her to sleep (nothing muted) and any activity wakes her.
**Active / idle attention (D47):** the bus keeps a `mode`: a press of Right Ctrl or an utterance opening with
"Hey Synth" makes him active (every utterance is a prompt, the clock restarts at the end of each answer); 30 s
without a prompt makes him idle (dim ear rings), where the ears transcribe each onset silently and let through
only what opens with his name; anything else (the song's words, someone else) is dropped. The music listener's
dances are dropped by the bus until he has been idle 30 s; asked-for dances pass. With music on the VAD never
pauses, so a running capture is Whispered every 2 s for his name (v0.9.1). `quiet.json` `active_s`,
`dance_idle_s`; `ears.json` `wake`, `wake_poll_s`, `wake_window_s`, `wake_tail_s`; `synth send mode active|idle`.

**Desk presence (D48, phase 8):** `synth eyes` (in `synth up`) reads the webcam five times a second, finds faces with
YuNet (OpenCV, 230 KB, 13 ms on one CPU thread) and scores motion on an 80×45 thumbnail; `Presence` makes that
present / away (2 s of faces to arrive; held 20 s past the last face or 60 s on motion after one) and publishes
`presence` on change and every 10 s. The bus idles him the moment he leaves, naps him after 5 min away and wakes
him when he is back; the window waves when he returns after 10 min; the transcript notes it. `synth send watch
off` closes the camera. About 10 % of one core, no GPU; frames stay in the process. The call core tells the
model about the camera (system prompt) and puts a camera line in front of every prompt — "(camera: Brett at
the desk for 12 min)", "not seen for N min", "off" — so "can you see me?" gets a true answer (v0.10.1).
First step of Brett's assistant direction.

**Who is there (D49, phase A):** the eyes embed the best face once a second with SFace (OpenCV zoo, 128-d, 17 ms
with the detection) and match it against `people.py`, a store of prototypes per person in `~/.synth/people/`
(embeddings only; a new one averages into the nearest prototype within 0.80 or starts one; at most 12). `Identity`
holds the name for the presence episode, says "unknown" after 5 s without a match once anyone is enrolled, and
learns a prototype from frames matched at ≥ 0.55 (one per 10 s). `synth people enrol NAME` is a 20 s guided capture
spoken by Synth; `list`, `forget`. `presence.who` and the snapshot's `who` feed the call's camera line ("Brett at
the desk", "someone not recognised") and the console. Spike 9 thresholds: match 0.40 (Brett's weakest 1 s
best-of 0.41 against prototypes, other faces ≤ 0.23). Brett enrolled and judged it live (12 prototypes, "he can see me").

**Who is speaking (D49, phase B):** `speaker.py` in the ears venv wraps WeSpeaker ResNet34-LM through sherpa-onnx
(256-d, CPU, 2 threads, ≈ 100 ms per utterance, run in a thread beside Whisper so a turn costs ≈ 50 ms more) and
`SpeakerId` labels every utterance of ≥ 2.5 s of speech against the voice prototypes of the same people store
(match ≥ 0.45; learn ≥ 0.60 at ≥ 3 s, one per minute; merge 0.85; at most 8). `heard` carries `speaker` (name /
"unknown" / null) and `speaker_score`; shorter utterances carry the last label for 60 s. The call writes the label
into the transcript event and the daily file (You / Sarah / Someone) and puts `(speaker: Brett)` or `(speaker:
someone not recognised)` in front of the prompt; the transcript window and the console show it. `synth people
enrol NAME --voice` asks for 30 s of talk (the ears collect every utterance ≥ 2 s), `--wav FILE...` enrols offline.
Spike 9 thresholds: Brett ≥ 0.62 against himself, Kokoro ≤ 0.23, real speakers ≤ 0.10, the sung voice 0.30;
3 s chunks hold, 2 s do not.

**The introduction (D49, phase C):** `Introducer` in the call core (pure, tested). An utterance the ears cannot
match carries a `voice_id` on `heard` (`SpeakerId._stranger`: one id per stranger while their embeddings stay
within `voice_same` 0.60, held `voice_id_s` 600 s); the call answers the prompt and adds "I hear someone else. Who
is this?", once per voice per `introduce_gap_s` (600 s). An unrecognised face at the desk (`who` "unknown") while
a conversation is on (mode active) is asked "Hi, I don't think we've met. Who is this?" at the next quiet moment
(bus state idle, no turn running), once per 600 s, never in idle mode. The next `heard` within
`introduce_reply_s` (60 s) is read for the name by `parse_name` ("I'm Sarah", "This is Sarah Jones", "Sarah here",
"Sarah"; a correction in front is skipped; everyday words are not names); anything else goes to the model with a
bracket in front, and the model may lead with `[name: Sarah]` (stripped by the splitter; also for an unprompted
"Synth, this is Sarah"). Then "Nice to meet you, Sarah" and `enrol` kind voice with the `voice_id` (the ears'
`enrol_voice_id` turns the held embeddings into prototypes at once) and / or `enrol` kind face with `seed` (the
eyes start the set from the unrecognised frames they hold, then capture 20 s) when an unrecognised face is at the
desk; the `enrolled` answers become transcript `note` lines (window, console, daily file). "No, it's Sara" within
`rename_s` (60 s) renames (`People.rename`; a face capture that lands later is moved too); `synth people rename
OLD NEW`. Optional event fields only (`heard.voice_id`, `enrol.voice_id`, `enrol.seed`): no bus restart. v0.13.1 (after
the live test): the face question needs `who` unknown for `introduce_face_s` (30 s); the ears close a running capture
when the voice's `speech start` arrives (the echo gate guards only the onset, and his voice keeps the VAD voiced: a
capture that opened between two sentences swallowed the whole reply as "Someone"); the call core ignores a `heard`
whose words are nearly all words it said in the last two minutes (6+ words, 90 %; transcript `note`).

```mermaid
stateDiagram-v2
    [*] --> Idle
    Idle --> Active: Right Ctrl, or "Hey Synth" (the ears poll the running capture every 2 s)
    Active --> Active: prompt → thinking → answer (the 30 s clock restarts when the answer ends)
    Active --> Idle: 30 s without a prompt
    Idle --> Dancing: music locked · state idle · idle for 30 s (the bus drops the listener's dances until then)
    Dancing --> Active: a press or his name (the dance and the disco end within 1.5 s)
    Dancing --> Idle: the music stops or the beat is lost (the dance lapses, the disco is held 8 s)
```

Dancing is a sub-state of idle: the mode stays idle, the window shows the disco and the dance camera. Asked-for
dances (`synth dance`, MCP, "do the twist") bypass the gate. The same machine is the bottom strip of the diagram.

Restless feet: small steps in place every 7–15 s. **Locations (D37):** `scenes.gd` builds seven presets from primitives
(studio, moon, beach, city, office behind a desk, factory, disco with beat-driven lights), switched live by the `scene` event,
`robot.json`, MCP `set_scene` or `--scene`. **Backplates (D42):** Brett's Gemini pictures on an unshaded quad far behind
the props (moon / beach / city 30 m, factory 15 m, the office view 8 m behind a hole in the wall), horizon at eye
height, fog applied; P toggles them, `--no-backplates` for a still. **Fullscreen (D43):** F toggles fullscreen
(remembered, `--fullscreen`); the camera keeps its vertical fov so Synth stays the same size and the sides of the
location appear; on a landscape window the 16:9 `<name>_wide.jpg` plates are used, zoomed ×1.6 (Brett's mock) so
their content fills the background; `--size 1920x1080` renders that framing headlessly. No part passes through another
(checked from the side with `--yaw`). `synth robot --demo` walks every state, mood and clip for review. 0.13 ms
script time per frame. 37 tests.

**App, phase 1 (`app/`, package `synth`, Python 3.11, uv):** the event bus (own process, ws 8765 + http 8766, snapshot,
validation, TTL revert), Claude Code **http hooks** → `/hook` → state / summary / notify / session events, the **MCP
server** (`speak`, `set_state`, `show_caption`, `set_mute`, `get_status`, stdio, `.mcp.json`), a **console display**.
Verified end to end with a headless Claude Code run: tool states per call, `speak` → `say` on the console,
Stop → one-sentence summary.

**App, phase 3:** `synth voice` — Kokoro-82M on CUDA (TF32 off, `am_fenrir` pitched up 5 semitones by resampling (D32), 2.3 s load) in its own process, fed by
`say` events: sentence chunks (first clause early), sounddevice playback whose callback is the clock, `speech start/end`
and `mouth` levels at 30 Hz (level = 150–1200 Hz vowel-band envelope, 40/60 ms; shape = spectral centroid; read at the
DAC time, the 200 ms MME buffer compensated), emotion published for the duration, mute honoured, Stop summaries
spoken unless Claude spoke (D24). With no `device` pinned the output follows the Windows default (headphones plugged
in mid-session): `audiodev.py` asks the MMDevice API once a second (1.5 ms), and the player reopens its stream when
idle, or after 3 s when a sentence is not draining (118 ms; PortAudio is re-initialised, its device list is a start-up
snapshot). The ears do the same for the default mic (164 ms). These `mouth` events are what the robot's screen mouth will consume (D29).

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
| App · phases 1–3 (`app/synth`, Python 3.11) | Claude Code hooks: http → POST /hook, no process per hook (D22) · Eyes (`synth eyes`, D48/D49): webcam → YuNet faces + motion → `presence`; SFace → `who` (people store) | MCP server: speak · set_state · caption · mute · dance · set_scene · set_model · status (stdio, .mcp.json) | Event bus: own process (D21), ws 8765, http 8766, snapshot, TTL revert, quiet hours + nap keeper (D41), active / idle attention + music-dance gate (D47), presence → idle at once / nap after 5 min away / wake (D48) | Console display: one line per event + status-light colour hint | Robot window (`synth robot`, Godot 4.8): body + screen face + lights, 7 locations + backplates, fullscreen (F), a wave when Brett is back after 10 min (D48), 60 fps | Voice (Kokoro): say → chunks → audio, 30 Hz mouth, speech start/end, summaries |
| App · phase 4 · call (`synth call`, ears venv) | Ears (VAD + Whisper): always listening (Silero, 0.08 ms/frame), barge-in by voice behind an echo gate, hold Right Ctrl = PTT, tap = ears off; idle mode: "Hey Synth" first (D47); small.en int8 0.12–0.16 s; who is speaking: a WeSpeaker embedding per utterance ≥ 2.5 s beside Whisper (+ 50 ms), `speaker` on `heard` (D49 B); own venv | Call core (Agent SDK): Haiku, low, warm-up 3.8 s, tools off; sentence → say, [mood] tag, --- screen; model switching: spoken / `model` event / MCP, [escalate] → Opus for one turn (D39); the introduction: "who is this?" for an unrecognised voice / face, the name by pattern or [name: X], `enrol` by voice_id / seed, rename (D49 C) | Transcript: a second native window from the robot process (Tab), You / Synth / on screen / model, + console --transcript and a daily .md file (D40) | Interrupt · synth up: every press → stream abort ≈ 25 ms; one terminal, Esc → clean shutdown | Music listener (`synth beat`): WASAPI loopback → onsets → tempo + phase; lock ≈ 5 s; `beat` + `dance` events | |
| Robot · R1 mesh + R2 renderer + R3 life | Parts sheet (1000 mm, pivots, materials) | build_synth.py: primitives + bevels + booleans, 54 parts, 50k faces, 10 s | synth.glb: node hierarchy, origin = pivot, no armature | Godot project app/robot: bus.gd · look.gd · face.gd · main.gd · scenes.gd (7 locations) | Screen face SubViewport + lights + antenna | gestures.gd: clip tables + procedural layers, `gesture` + `dance` events, demo mode |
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

**Sample stills:** `samples/` holds a JPG of every location with and without its backplate (windowed and fullscreen), every state, emotion and
one-shot clip, plus a labelled sheet per group (`samples/README.md` has the commands that regenerate them).

## Pending checks

- **Robot R3:** Brett to judge the clips live (`synth robot --demo`, then a call): timing of the nods and beats, the
  thinking pose, the bounce, the wave on connect; mouth bars on a real line; the camera framing (`robot.json`
  `camera`). Known gaps: no panel lines or screws on the mesh, plain torso, the chase on the rings is a brightness
  sweep (one material), the MCP `speak` tool cannot ask for a gesture yet (send `gesture` separately).
- **Locations + backplates (D37, D42, D43):** confirmed live by Brett (2026-12-13): fullscreen works, "all looks good".
  Open only if it shows later: a 2× upscale of the wide plates if they look soft at 1920 px.
- **Dance styles + idle moves (D44):** Brett, live (2026-12-16): the Charleston at 150 BPM "worked well"; 2026-12-19:
  the seven other dances shown over the bus and the nine one-shots triggered by name, "they look good". 2026-12-28,
  after a week of use: the chooser on real music "looks okay", the idle one-shots are "okay".
- **Six more dances (D45, 2026-12-19):** russian, conductor, drums, twists, jog, squats, from a scan of 33 CMU takes;
  15 styles in all. Brett, live (2026-12-19): "they all look good".
- **Dance camera + disco (D46, 2026-12-19):** a dance cuts to the disco and back, and the camera runs one shot per
  8-beat phrase (orbit, push-in, wide-low, high, crane, pull-out) with a dip on the beat. Checked in headless stills
  (`docs/samples/dance_camera.jpg`). Brett, live (2026-12-19): the first run jumped every second (v0.8.1 fixed the
  phrase clock), the second flashed back to the moon (v0.8.2 holds the disco through gaps): "that has resolved the
  issue".
- **Active / idle attention (D47, 2026-12-19):** built to Brett's process (press or "Hey Synth" → active, 30 s →
  idle, idle 30 s + music → dance). Brett, live (2026-12-19): he danced after about a minute and "Hey Synth, stop"
  ended it, after a few tries; v0.9.1 polls the running capture for his name every 2 s (music keeps the VAD voiced,
  so captures ran to 30 s). Brett, live (2026-12-19), after the fix: "it all good", "we are good, with the
  movements and the process". Open only if it shows: a spelling of his name Whisper uses that is not in `wake` (the
  ears log "not for me" with the text it heard).
- **The introduction (D49 C, 2026-12-29):** checked offline in the ears venv with the real embedder: two Kokoro
  female voices (af_sarah, af_heart) share one voice_id, a male one gets another, Brett labels at 0.70–0.76
  beside them, and after `enrol_voice_id` the same clip labels Sarah at 1.0; 122 tests cover the question, the
  reply, the model's tag, the gate and the rename. **Brett, live (2026-12-29): "appeared to work"** with the Kokoro clips (the question, "Nice to meet you, Sarah",
  the voice enrolment, the Sarah label on the replayed clip). v0.13.1 closed what the transcript showed (Synth's
  own speech captured as Someone; the face question for Brett in profile). **Still to see:** a real second voice;
  the face question for a genuine stranger at the desk (mode active, a quiet moment, unknown for 30 s); whether
  10 min is the right gap.
- **"bus not connected" (2026-12-29):** the window showed it after a few minutes of idle; the machine was shut down
  before anything could be read. v0.13.1 adds `~/.synth/logs/bus.log`, logs a client handler or clock tick that
  raises, and makes the window retry a handshake that hangs 5 s. If it shows again: the log's tail and the
  `[robot]` lines of the `synth up` terminal say which side dropped.
- **The voice went silent (2026-12-29, 13:17:52):** a default-output change, a reopen that failed, and every
  sentence queued while the core waited for speech ends. v0.13.2 recovers the reopen (a failed PortAudio
  terminate no longer blocks the re-initialise), repeats the warning every 30 s with the error text, and drops
  speech while the output is down (events flow, a "no audio output" caption on the window). The exact error text
  was never read; if it recurs, the `[voice]` lines say which.
- **Who is speaking (D49 B, 2026-12-28):** checked offline in the ears venv: Brett's held-out spike recording
  labels brett at 1.0 against the eight prototypes from the other ten, three Kokoro voices come back unknown at
  0.11–0.31, a turn costs ≈ 50 ms more. **Live (2026-12-28):** his transcript lines read **Brett** from the
  recording prototypes alone; the mic enrolment landed on the third try (8 prototypes; v0.12.1 / v0.12.2 fixed the
  idle-mode drop and an unbroken utterance outliving the window). **Still to see:** a second voice in the room as
  "Someone", and whether short replies keep his label. Phase A was judged the same day: enrolled, `who`
  = brett, "he can see me"; still to watch: recognition in profile over a long session.
- **Desk presence (D48, 2026-12-28):** spike at Brett's desk (a face in 50 % of frames backlit and in profile, 100 %
  facing the screen; the empty desk 57 s clean), the service checked for 20 s in `--test` mode (arrival after 2 s,
  heartbeats). **Brett to judge live:** idle at once when he leaves, the nap after 5 min, the wave on return,
  false arrivals from the window behind the chair; `eyes.json` `face_hold_s` / `motion_hold_s` if he flickers.
  Known limits: only key poses are collision-checked, feet can slide, loops are forced closed.
- **Music (D36):** Brett to try `synth beat` with real music (Spotify / YouTube); half-time locks on slow songs and the
  8 s window after a tempo change are the known limits; `min_confidence` in `beat.json` if it locks on speech or noise.
- Voice: Brett picked `am_fenrir` +5 (O8 closed); in the voice process, to be heard in a call.
- `SessionStart` hook events were not seen in the headless runs (the other six hook types were); check in VS Code
  with the console started before the session.
- Voice: Brett to judge the summary-speaking default in real sessions. A genderless voice is O8.
- **Always-listening (D38):** barge-in confirmed live by Brett (2026-12-12). Still to live with: false triggers from room noise or the TV, barge-in while Synth is
  mid-sentence at his normal speaker volume, the 0.7 s end-of-speech pause (ears.json `end_silence`), and whether the
  tap-to-close toggle is the right control. Knobs: `echo_k`, `echo_corr`, `barge_frames`, `min_dbfs`.
- **Quiet hours (D41):** Brett to live with the defaults (22:00–07:00, 20 min nap) and say if the night wake-up
  (tap or a word) and the hand-mute rule feel right.
- **Transcript window (D40):** up in Brett's session (2026-12-12); he places it and says whether it should start hidden; a monospace font for the
  on-screen detail if the default reads badly.
- **Model switching (D39):** Brett to judge the escalation prompt in real calls: does Haiku escalate the right
  questions and leave small talk alone (`escalate: false` in call.json turns it off; `sticky: true` stays on Opus)?
- Call mode: live calls (2026-12-09): latency fine; interrupt was slow → every press interrupts + output buffer flushed →
  "much better"; `synth up` + Esc clean shutdown in use. ~~Whisper returns "Thank you." for a press with no speech~~
  → gated on `no_speech_prob` (D38). Haiku first-sentence
  time was 1.4 s here vs 0.95 s in the spike, worth a look if it stays there; quiet sentences still get a full-size mouth
  (per-chunk normalisation) — a fixed loudness reference per voice if it shows.

## Designed, not built yet

Nothing from the design spec. Of Brett's assistant direction (2026-12-19): desk presence (D48), who is at the desk
by face (D49 A), who is speaking (D49 B) and the introduction (D49 C) are built. Left: focus monitoring with prompts
from Brett's to-do list (where the list lives, how often he may nag): a planning conversation first.
