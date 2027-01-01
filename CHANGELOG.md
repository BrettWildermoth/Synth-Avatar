# Changelog

All notable changes to Project Synth. Versions are git tags on `main` (`vX.Y.Z`); the same number is in
`app/pyproject.toml`. D-numbers refer to `docs/03-decisions.md`. Dates are the day the work landed.

## [0.13.2] - 2027-01-01

### Fixed
- **The voice went silent after a default-output change (2026-12-29, 13:17:52).** Windows reported a new default
  output, the voice closed its stream to follow it, the reopen failed ("could not open the new default output") and
  it stayed silent: every sentence queued, the call core waiting for speech ends that never came, one warning in
  the log. A fresh process could open the device and reopen after a close the whole time, so the fault is in the
  process state, most likely a PortAudio re-initialise that failed once and left every later refresh failing on
  the terminate call before it reached the open. `refresh_portaudio` now tolerates a failed terminate, the reopen
  warning repeats every 30 s with the error text, and while no output stream is open the player releases queued
  speech at once (the `speech` events flow, the core goes idle, the audio is dropped) and the window shows a
  "no audio output" error caption every 30 s.
- Tests no longer write into the real daily transcript (an autouse fixture keeps them in a temp folder; the suite
  had put 73 lines into 2026-12-29.md). 122 tests.

## [0.13.1] - 2026-12-29

### Fixed
- **Synth's own voice came back as "Someone" (the D49 C live test).** A capture that opened in a gap of his speech
  (between two sentences, or just before a reply) ran on through the whole reply: the echo gate guards only the
  onset and his voice keeps the VAD voiced. One such capture became a voice prototype for Sarah, after which his
  own voice was labelled Sarah. The ears now close a running capture on the voice's `speech start` (what was said
  before it is kept; a snippet under `min_speech` is dropped; anyone still talking becomes a barge-in). As a
  second layer the call core ignores a `heard` whose words are nearly all words it said in the last two minutes
  (6+ words, 90 %), with a transcript note, and never asks "Who is this?" for it.
- **The face question fired for Brett.** It asked twice in a row when his own recognition lapsed in profile. It
  now needs `who` unknown for `introduce_face_s` (call.json, 30 s) first.
- **"bus not connected" after a few minutes of idle** (2026-12-29; cause unknown, the machine was shut down before
  anything could be read). The detached bus now logs to `~/.synth/logs/bus.log` (1 MB x 3), a client handler or a
  clock tick that raises is logged instead of dying silently, and the window gives a websocket handshake 5 s
  before it retries (a half-open socket had no retry) and prints the close code when the bus is lost.

### Changed
- Brett's live verdict on the introduction: "appeared to work" (the question, "Nice to meet you, Sarah", the voice
  enrolment and the Sarah label on the replayed clip were all in the transcript). 119 tests.

## [0.13.0] - 2026-12-29

### Added
- **The introduction (D49 phase C).** Synth asks who an unrecognised person is and enrols them from the answer.
  An utterance the ears cannot match now carries a `voice_id` on `heard` (the same stranger keeps one id while
  their embeddings stay within 0.60, held 10 min); the call answers the prompt and adds "I hear someone else. Who
  is this?", once per voice per 10 min. An unrecognised face at the desk while a conversation is on (mode active)
  is asked "Hi, I don't think we've met. Who is this?" at the next quiet moment (bus state idle, no turn running),
  once per 10 min; never in idle mode. The next utterance within 60 s is read for the name by pattern ("I'm
  Sarah", "This is Sarah Jones", "Sarah here", "Sarah"; anyone may answer); anything else goes to the model with a
  bracket and the model may lead with a `[name: Sarah]` tag (stripped, never spoken; it also works for an
  unprompted "Synth, this is Sarah"). Then "Nice to meet you, Sarah": `enrol` kind voice with the `voice_id` (the
  ears turn the held embeddings into prototypes at once, no 30 s of talking) and / or `enrol` kind face with
  `seed` (the eyes start the set from the unrecognised frames already seen, then capture 20 s) when an
  unrecognised face is at the desk. The `enrolled` answers become transcript notes ("Sarah: 2 voice prototypes";
  a new `note` role in the transcript window, the console and the daily file). "No, it's Sara" within a minute
  renames (a face capture landing later follows); `synth people rename OLD NEW` does it by hand (`People.rename`
  merges into an existing person). `Introducer` + `parse_name` in `call.py` (pure, tested); call.json: `introduce`
  (true), `introduce_gap_s` (600), `introduce_reply_s` (60), `rename_s` (60); ears.json: `voice_same` (0.60),
  `voice_id_s` (600). Optional event fields only (`heard.voice_id`, `enrol.voice_id`, `enrol.seed`): no bus
  restart. Checked offline in the ears venv: two Kokoro female voices share one id, a male one gets another, Brett
  labels at 0.70–0.76 beside them, and the enrolled id labels Sarah at 1.0 afterwards. Three Kokoro test clips in
  `test recordings/` (gitignored) for the live test. 117 tests.

## [0.12.2] - 2026-12-28

### Fixed
- **Voice enrolment, second miss.** Brett's second `--voice` run (in active mode this time) still reported nothing:
  he read aloud without a pause, so the one capture outlived the 30 s window and its embedding arrived after the
  ears had already answered count 0. The ears now hold the enrolment open until the running utterance has landed,
  the CLI says "That's enough, thank you" at the end and waits up to 20 s more. Also: utterances collected for an
  enrolment are no longer sent to the call as prompts (Synth was answering his reading), and the eyes ignore an
  `enrol` of kind voice (they had run a face capture beside it). Third run: 8 voice prototypes; his lines in the
  transcript read **Brett** from the spike-recording prototypes alone.

## [0.12.1] - 2026-12-28

### Fixed
- **Voice enrolment in idle mode.** Brett's first `synth people enrol brett --voice` ended with "no utterance of 2 s
  or more was heard": run from the terminal, Synth was in idle mode, where the listener drops everything without his
  name before the speaker code sees it. While a voice enrolment is running the listener now feeds every utterance
  to it, wake word or not (`SpeakerId.enrolling`). 108 tests.

## [0.12.0] - 2026-12-28

### Added
- **Who is speaking (D49 phase B).** The ears embed every utterance of 2.5 s or more with WeSpeaker ResNet34
  (sherpa-onnx, CPU, 2 threads, ≈ 50 ms beside Whisper) and match it against the voice prototypes in
  `~/.synth/people/`: `heard` carries `speaker` (name / "unknown" / null) and `speaker_score`; shorter utterances
  carry the last label for 60 s. A good match (≥ 0.60, ≥ 3 s) adds a prototype, one per minute, so the voice set
  grows over a session. The transcript window and the daily file label each line (You / Sarah / Someone), the
  console shows the name, and the model gets `(speaker: Brett)` or `(speaker: someone not recognised)` in front
  of the prompt. `synth people enrol NAME --voice [--seconds 30]` (talk for 30 s, Synth prompts) or `--wav FILE...`
  (offline, in the ears venv) enrol a voice; `enrol` events carry `kind`. `app/synth/speaker.py` (`WeSpeaker`,
  `SpeakerId`), `app/models/wespeaker/` fetched on first use (26 MB). ears.json: `speaker`, `speaker_min_s`,
  `speaker_carry_s`, `speaker_learn_s`, `speaker_learn_gap_s`, `enrol_voice_s`, `speaker_threads`, `voice_match`,
  `voice_learn`. Checked: Brett's held-out recording labels brett at 1.0, three Kokoro voices unknown at
  0.11–0.31. The ears venv gains `sherpa-onnx` (`cd app\ears` then `uv sync`). 107 tests.

### Fixed
- `synth ears --wav` and `people enrol --wav` accept stereo and other sample rates (down-mixed, resampled).
- Phase A judged live: Brett enrolled (12 face prototypes), `who` = brett, "he can see me".

## [0.11.2] - 2026-12-28

### Fixed
- **CLI imports.** The v0.11.1 enrol block imported `json`, `time` and `uuid` inside `main()`, which made them locals
  for the whole function: `synth people enrol` crashed at the first spoken prompt (`uuid`) and `synth status` at its
  print (`json`). The three are module-level imports now. Brett's crashed run had already posted the event, so the
  eyes enrolled him anyway: 12 face prototypes, `who` = brett on the bus.

## [0.11.1] - 2026-12-28

### Fixed
- **`synth people enrol` waits for the eyes' answer.** Brett's first enrolment (2026-12-28) produced nothing: the
  `enrol` event went out while the eyes were still reconnecting after `synth bus --restart` and was dropped, while
  the command talked him through the three prompts as if the capture were running. It now listens on the bus
  first, checks the bus accepted the event, speaks the prompts while waiting for `enrolled`, and says plainly
  when no answer comes (eyes down or reconnecting: run it again) or when no face was seen.

## [0.11.0] - 2026-12-28

### Added
- **Who is at the desk (D49, phase A of three).** `app/synth/people.py`: a store of face embeddings per person
  (`~/.synth/people/<name>.npz`, prototypes only: no pictures), matched by cosine similarity; `synth people list`,
  `synth people enrol NAME` (a 20 s guided capture: Synth says "Look at the camera", "turn to your left", "to your
  right"; the eyes add every frame to NAME's prototypes and publish `enrolled`), `synth people forget NAME`. The
  eyes embed the best face once a second with SFace (OpenCV zoo, 128-d, 17 ms with the detection) and `Identity`
  (pure, tested) holds the name for the presence episode, says "unknown" after 5 s without a match once someone is
  enrolled, and adds a prototype whenever a frame matches at >= 0.55 (one per 10 s), so an enrolment grows to cover
  his poses. `presence` events and the snapshot carry `who` (a name, "unknown", null); the call's camera line says
  "(camera: Brett at the desk for 12 min)" / "someone not recognised" / "someone"; the console shows the name.
  Thresholds from spike 9 (`spike/09_people/`, RESULTS section 9): match 0.40 (Brett's weakest 1 s best-of 0.41
  against prototypes, other faces at most 0.23), merge 0.80, 12 prototypes. `eyes.json`: `identify`, `id_period_s`,
  `unknown_after_s`, `learn_gap_s`, `enrol_s`, `face_match`, `face_learn`. Voices (B) and the introduction flow (C,
  "who is this?" enrolling face and voice from the answer) follow. 102 tests.

## [0.10.1] - 2026-12-28

### Fixed
- **The call knows about the camera (D48).** Asked "can you see me?" he said no: the call core had never heard of
  the eyes. The system prompt now describes the camera (a face detector: he knows present / away and for how
  long, never an image) and every prompt to the model starts with a camera line built from the bus's
  `snapshot`, `presence` and `watch` events: "(camera: Brett at the desk for 12 min)", "(camera: Brett not
  seen for 3 min)", "(camera: off)"; nothing when the eyes are not running. The line is for the model only:
  the transcript keeps what Brett said. Also the v0.10.0 lock had been written offline without the OpenCV
  entry, so `uv sync --group eyes` installed nothing and the eyes died on `import cv2`; re-locked online.

## [0.10.0] - 2026-12-28

### Added
- **Desk presence from the webcam (D48, phase 8).** `synth eyes` (part of `synth up`; `--no-eyes`) reads the
  webcam five times a second, finds faces with YuNet (OpenCV's 230 KB detector, 13 ms a frame on one CPU thread)
  and scores motion on a thumbnail; `synth.eyes.Presence` turns that into present / away (present after 2 s of
  faces; held 20 s past the last face, or 60 s on motion after a face; away after that) and publishes a
  `presence` event on each change and every 10 s {present, since, away_s}. Frames never leave the process. The
  bus: leaving the desk puts him idle at once (attention), away 5 min sends him to his nap and coming back wakes
  him (`quiet.json` `away_minutes`). The window waves when he is back after 10 min (`eyes.json` `wave_after_min`;
  `greet: true` adds a spoken "Welcome back."), the transcript notes "(you are back after N min)" / "(you
  have left the desk)", the console a `PRESENCE` line. `synth send watch off` closes the camera (present → null)
  and `on` reopens it; snapshot `present`, `present_since`, `watching`. `synth eyes --list` shows the cameras,
  `--test` prints what it sees without the bus. Config `~/.synth/eyes.json` (camera 0, DirectShow, rate, score,
  the holds). Dependency group `eyes` (`opencv-python-headless`); the model is fetched once into
  `app/models/yunet/` (gitignored). Spike in `spike/08_presence/` (RESULTS §8): at the desk a face in 50 % of
  frames backlit and in profile, 100 % facing the screen; the empty desk 57 s without a face or motion.

## [0.9.1] - 2026-12-19

### Fixed
- **"Hey Synth" took several tries while music played.** The ears only looked for his name when a capture ended,
  and with music on the VAD stays voiced, so a capture ran to `max_speech` (30 s) before Whisper saw it (Brett, live,
  2026-12-19). In idle mode the last 4 s of a running capture are now Whispered every 2 s and his name anywhere in
  them (after hey / okay / ...) wakes him at once; the prompt then ends at the first pause or 5 s later
  (`ears.json` `wake_poll_s`, `wake_window_s`, `wake_tail_s`). The name may also follow the song's words in the
  text: it must open the text, or follow a lead word anywhere.

## [0.9.0] - 2026-12-19

### Added
- **Active / idle attention (D47).** Brett's process after judging the dance camera live: PTT or "Hey Synth" →
  active; in active mode every utterance is a prompt and the clock restarts at the end of each answer; 30 s
  without a prompt → idle; idle for 30 s with music playing → dance. The bus owns the mode (`synth.attention`,
  snapshot `mode`, a `mode` event on each change, `synth send mode active|idle` forces it; `quiet.json`
  `active_s`, `dance_idle_s`, both 30) and drops the music listener's `dance` events until he has been idle long
  enough (asked-for dances always pass; one log line per change of the gate's answer). In idle mode the ears
  publish nothing on a speech onset: the segment is transcribed and gets through only when it opens with his name
  (`ears.json` `wake`, the spellings Whisper uses), as a press would: `interrupt`, `state listening`, `heard` with
  the words after the name ("Hey Synth" alone when nothing followed, so Claude answers). Anything else, the song's
  words or someone else in the room, is dropped and logged. Hold Right Ctrl works as before in either mode. The
  ear rings run dim in idle mode. A dance Brett ended himself cuts back from the disco after 1.5 s, not 8.

### Changed
- The bus clock ticks every second (the quiet Keeper still every 5 s). 86 tests.

## [0.8.2] - 2026-12-19

### Fixed
- **The dance-time disco flashed back to the old location.** The dance flag drops for a few seconds whenever the music
  listener loses the beat (its 4 s dance refreshes stop until it locks again, about 5 s) or Brett speaks over the
  music, and the window cut back to the location on every drop and to the disco again on the next refresh (Brett's
  second recording, 2026-12-19). The disco is now held through gaps: 8 s for a music-driven dance, 1.5 s (once the
  camera has eased home) for a dance that was asked for. The bus snapshot gained `dance_auto` for the distinction.

## [0.8.1] - 2026-12-19

### Fixed
- **Dance camera jumped every second.** The camera's phrase clock was derived from the bus's beat time, which the
  music listener re-publishes every second while it is locked on music, so the phrase position was thrown back each
  time and the shot cut mid-move (Brett's screen recording, 2026-12-19). The window now integrates its own beat count
  from the frame time and the live BPM; only the small on-beat dip still reads the bus's beat phase. Headless stills
  keep the deterministic form.

## [0.8.0] - 2026-12-19

### Added
- **Disco while dancing (D46).** A dance cuts the location to the disco and the dance's end cuts back to the location
  that was showing; a `scene` request during the dance changes where it comes back to. `"dance_disco": false` in
  `robot.json` keeps the current location.
- **Dance camera (D46).** While a dance plays the camera moves like a music video: one shot per 8-beat phrase of the
  music, cut on the phrase edge, six shots in turn from a random start (orbit, push-in to the chest, wide and low,
  high looking down, crane up, pull-out), smooth inside the shot with a 12 mm dip on every beat. Yaw stays within 45°
  of the static framing so the face stays on camera, 1.3–2.8 m away, 0.2–1.3 m high; when the dance ends the camera
  eases back to the static framing in a second. The far backplates (moon, beach, city, factory) turn to face the
  camera so their edge never shows. `"dance_camera": false` in `robot.json` turns it off; stills and `--loop`
  previews stay static unless `--dance-camera` is given (`docs/samples/dance_camera.jpg` is such a strip).

## [0.7.0] - 2026-12-19

### Added
- **Six more dance styles (D45).** Brett asked for the fifteen the planning chat thought were needed before the dancing
  stops looking repetitive. A scan of 33 CMU takes (every "dance" in the index plus exercise routines, rhymes, air
  drums, conducting, martial forms) for a strong beat with little travel gave six that read on Synth: **russian**
  (Cossack squat-kicks, 120 BPM), **conductor** (105), **drums** (air drums, 90), **twists** (side twists, arms out,
  69), **jog** (on the spot, 100) and **squats** (58). All six are auto-picked by the music listener and can be asked
  for (`synth dance --style russian`, MCP, "do the Russian dance", "do some air drums", "do the running man").
  Dropped after contact sheets: a forearm roll (too small to read), a second side-twist take, the robot walk (dull,
  turns from the camera), tai chi (too continuous to snap), salsa and jumping twists (travel). 15 styles in all.
- `retarget.py`: a clip's `energy` can be set in `CLIPS` when the measured figure is wrong (jogging measured 0 because
  only the legs move); `mocap_sheet.py` retries a frame whose PNG did not appear and runs four Godot instances, not six.

### Notes
- CLAUDE.md: after a `git pull` that touches `app/synth/`, `synth bus --restart` as well as `synth up` (an old bus
  rejected the new gesture names with 400 while the new voice announced them).
- Brett, live (2026-12-19): the seven D44 dances and the nine one-shots "look good"; the six new ones, on the window
  after the bus fix below: "they all look good".

### Fixed
- The bus re-reads `mocap_clips.json` when its mtime changes, so a clip built after the bus started is accepted
  (the six were rejected with 400 until a restart). The window still loads its clips at start.

## [0.6.0] - 2026-12-15

### Added
- **Dance styles from motion capture (D44).** Eight looping dances retargeted offline from the CMU motion-capture
  library onto Synth's 15 joints: twist, groove (the Cabbage Patch), jacks, sidestep, sway, charleston, and on request
  only chicken and macarena; the hand-made robot dance stays as `dance`. `tools/robot/retarget.py` (numpy, no Blender)
  reads the BVH takes, maps the human pose joint by joint, snaps it to key poses on the half-beats (held, then a quick
  move: it stays a robot), keeps Synth facing the camera and pushes every key pose out of the helmet, ears and chest
  (6 mm clearance). The clips are a generated table, `app/robot/mocap_clips.json`; the takes themselves are not in
  the repo.
- **The music picks the style.** `synth beat` now also measures how busy the music is (onsets per second, whatever
  the volume) and when it changes section; `synth/styles.py` scores each dance on tempo fit (a clip may run in half or
  double time to stay near the tempo it was captured at) and energy, holds a style for 32 beats, rotates among the
  ones that fit about as well, and changes sooner on a new section. The style rides on the `dance` event; the robot
  switches on the edge of an 8-beat phrase. `"styles": false` in `beat.json` keeps the hand-made dance.
- **A style on request:** `synth dance --style twist` (`synth dance --list`), the MCP `dance` tool's `style`, or said
  aloud in a call ("do the twist", "do the chicken dance", "stop dancing"). An asked style holds until the dance ends.
  `synth robot --loop twist --bpm 130` previews one style with no bus.
- **Idle moves.** After 30 s with nothing to do Synth now and then plays a mocap one-shot (stretch, wait, fidget,
  laugh, bow, peekaboo, teapot, happy; 45–120 s apart, never the same twice running), stretches when it wakes from a
  nap, and sometimes swaps the speech beat for a longer "explain" gesture. Any work, speech or listening stops the
  move. `"idle_moves": false` in `robot.json` turns it off; all of them are `gesture` names (`synth send gesture bow`).

### Notes
- Checked from the window's log with the screen locked (styles switch over the bus on the phrase edge, idle moves
  fire, 0.3 ms of script a frame); 78 tests. Brett, live (2026-12-16): the Charleston at 150 BPM at the disco "worked well". The other dances and the
  idle moves are not yet judged on screen, and the chooser has only heard synthetic click tracks, not real music.
- Motion data: CMU Graphics Lab Motion Capture Database (mocap.cs.cmu.edu), created with funding from NSF EIA-0196217.

## [0.5.2] - 2026-12-15

### Fixed
- Synth kept talking through the laptop speakers after the Windows default output was switched to headphones
  (Brett, live). The voice opened its stream once on the default of that moment and PortAudio never looks again. With
  no `device` pinned in `voice.json` the player now follows the default: `synth/audiodev.py` asks the MMDevice API for
  the default endpoint once a second (ctypes, 1.5 ms, no new package) and the stream is reopened when nothing is
  playing, or after 3 s when a sentence is not draining (the old device was unplugged); what is queued carries on on
  the new device. Reopen measured 118 ms.
- The ears follow the default microphone the same way (a headset's mic; not while an utterance is being captured;
  164 ms), unless `device` is set in `ears.json`.

## [0.5.1] - 2026-12-15

### Fixed
- `synth ears` on a machine without Whisper in the Hugging Face cache failed with "outgoing traffic has been disabled"
  instead of downloading the model: the cached-first retry set `HF_HUB_OFFLINE` back to 0, but huggingface_hub reads
  that variable once at import. The loop now passes `local_files_only` to `WhisperModel` (cached first, then online).
  Found setting up a second laptop (RTX PRO 2000 Blackwell); a clean cache downloads and is ready on CUDA in 60 s.

## [0.5.0] - 2026-12-13

### Added
- Fullscreen mode for the robot window: **F** toggles it, `synth robot --fullscreen`, remembered in `robot.json`
  `fullscreen`. The camera keeps its vertical fov, so Synth stays the same size and the sides of the location come
  into view (D43).
- 16:9 Gemini backplates (`assets/source/backplates/*_wide.jpg`: moon, beach, city, factory) picked automatically on a
  landscape window, each with its own horizon row. `synth robot --screenshot x.png --size 1920x1080` renders the
  fullscreen framing headlessly.
- Sample stills at the fullscreen framing in `docs/samples/fullscreen/`.
- This changelog, version tags, and the root `README.md` (requirements, installation, running, configuration).

### Changed
- Backplates are zoomed so their content fills the background (×1.6 after Brett's mock; moon 1.3, city 2.0 windowed /
  1.0 fullscreen, office view 0.86) instead of a thin strip at eye height.
- The city keeps none of its code towers when its plate is present (they masked it); the office window is bigger and
  lower (1.8 × 1.25 m) with the view raised so the skyline clears Synth's head; the studio's stage disc widens on a wide
  window.
- Version 0.5.0 in `app/pyproject.toml` and `app/ears/pyproject.toml` (both were 0.1.0 since phase 1).

### Fixed
- A `--no-backplates` still no longer saves its flag into `robot.json`, which had switched every plate off (found while
  building D42; the same rule applies to `--fullscreen`).

## [0.4.0] - 2026-12-12

### Added
- Gemini backplates behind the code locations (D42): an unshaded quad far behind the props with the picture's horizon
  at eye height, fog applied; moon / beach / city at 30 m, the factory at 15 m, the office view 8 m behind a hole in the
  back wall. **P** toggles them, `synth robot --no-backplates` for a code-only still.
- The office redone: Synth stands behind a desk with one big window behind him (monitor, keyboard, mug, anglepoise lamp,
  plant, bookcase).
- `docs/samples/`: a still of every location with and without its plate, every state, emotion and gesture, with
  labelled sheets and a README of the commands.

### Fixed
- Screenshot runs ignore live bus captions and the "bus not connected" notice.

## [0.3.0] - 2026-12-12

Phase 7: the call feels like a call.

### Added
- Always listening with barge-in by voice (D38): Silero VAD on the open mic, an echo gate against the speakers so Synth's
  own voice does not interrupt her; push-to-talk kept (hold Right Ctrl), a tap closes / opens the ears (`listen` event).
  Whisper's "Thank you." hallucination on silence is gated.
- Model switching (D39): say "use Opus" / "back to Haiku", `synth send model opus`, MCP `set_model`; the live Agent SDK
  session switches with its history kept. Haiku may answer `[escalate]` and the core re-asks on Opus for that turn.
- Transcript window (D40): a second native window from the robot process (Tab toggles) with You / Synth / on-screen
  detail / model switches / interruptions; the call core also writes `~/.synth/transcripts/<date>.md`.
- Quiet hours and nap (D41): the bus sleeps her 22:00–07:00 (muted, ears closed; a tap or a word wakes her) and after
  20 idle minutes; `~/.synth/quiet.json`, `synth send quiet off`; `synth bus --restart` swaps a running bus.

## [0.2.0] - 2026-12-12

Synth becomes a genderless retro robot (D28–D37); the Gemini woman, the sprite window and the LivePortrait face are
removed from the repo (D31), the STM32 desk companion is dropped (D26).

### Added
- Robot mesh built by script (`tools/robot/build_synth.py`, Blender as a pip module) from the parts sheet → `assets/robot/synth.glb` (R1).
- Godot 4.8 avatar window `synth robot` (R2, D33): body loaded at runtime, code-drawn face on the screen, ear rings and
  chest lamp as status lights, antenna.
- Life (R3, D34): gesture clips as keyframe tables (wave, nod, shrug, point, bounce, thinking, listening lean, sleeping,
  concerned) plus procedural breath, weight shift, look-at and micro-motion; `gesture` event; `synth robot --demo`.
- Dance (D35): a looping clip at the live BPM; `synth dance`, MCP `dance`.
- Music listener (D36): `synth beat` hears the PC's output over WASAPI loopback, locks a tempo in about 5 s and dances.
- Locations (D37): seven presets from primitives (studio, moon, beach, city, office, factory, disco); `scene` event, MCP
  `set_scene`, `synth robot --scene`.
- Voice `am_fenrir` pitched up 5 semitones (D32).

## [0.1.0] - 2026-12-09

The benchmark spike is complete (D20: 1.87 s turn, 5.2 GB VRAM, 28 fps) and phases 1–4 are built.

### Added
- Event bus (own process, WebSocket + HTTP, snapshot, TTL revert), Claude Code http hooks, MCP server (`speak`,
  `set_state`, `show_caption`, `set_mute`, `get_status`), console display (D21, D22).
- Voice out: Kokoro on CUDA, `say` → sentence chunks → audio, `mouth` events for the face (D24).
- Call mode (D25): push-to-talk ears (faster-whisper small.en in its own venv), the Agent SDK call core (one persistent
  session, sentence-by-sentence speech, transcript events, interrupt), `synth up` to run everything from one terminal,
  Esc / q / Ctrl-C for a clean shutdown.
- Measured over the bus: heard → Synth speaking 1.9–2.0 s; interrupt key down → silence ≈ 25 ms.

[0.13.2]: https://github.com/BrettWildermoth/Synth-Avatar/compare/v0.13.1...v0.13.2
[0.13.1]: https://github.com/BrettWildermoth/Synth-Avatar/compare/v0.13.0...v0.13.1
[0.13.0]: https://github.com/BrettWildermoth/Synth-Avatar/compare/v0.12.2...v0.13.0
[0.12.2]: https://github.com/BrettWildermoth/Synth-Avatar/compare/v0.12.1...v0.12.2
[0.12.1]: https://github.com/BrettWildermoth/Synth-Avatar/compare/v0.12.0...v0.12.1
[0.12.0]: https://github.com/BrettWildermoth/Synth-Avatar/compare/v0.11.2...v0.12.0
[0.11.2]: https://github.com/BrettWildermoth/Synth-Avatar/compare/v0.11.1...v0.11.2
[0.11.1]: https://github.com/BrettWildermoth/Synth-Avatar/compare/v0.11.0...v0.11.1
[0.11.0]: https://github.com/BrettWildermoth/Synth-Avatar/compare/v0.10.1...v0.11.0
[0.10.1]: https://github.com/BrettWildermoth/Synth-Avatar/compare/v0.10.0...v0.10.1
[0.10.0]: https://github.com/BrettWildermoth/Synth-Avatar/compare/v0.9.1...v0.10.0
[0.9.1]: https://github.com/BrettWildermoth/Synth-Avatar/compare/v0.9.0...v0.9.1
[0.9.0]: https://github.com/BrettWildermoth/Synth-Avatar/compare/v0.8.2...v0.9.0
[0.8.2]: https://github.com/BrettWildermoth/Synth-Avatar/compare/v0.8.1...v0.8.2
[0.8.1]: https://github.com/BrettWildermoth/Synth-Avatar/compare/v0.8.0...v0.8.1
[0.8.0]: https://github.com/BrettWildermoth/Synth-Avatar/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/BrettWildermoth/Synth-Avatar/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/BrettWildermoth/Synth-Avatar/compare/v0.5.2...v0.6.0
[0.5.2]: https://github.com/BrettWildermoth/Synth-Avatar/compare/v0.5.1...v0.5.2
[0.5.1]: https://github.com/BrettWildermoth/Synth-Avatar/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/BrettWildermoth/Synth-Avatar/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/BrettWildermoth/Synth-Avatar/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/BrettWildermoth/Synth-Avatar/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/BrettWildermoth/Synth-Avatar/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/BrettWildermoth/Synth-Avatar/releases/tag/v0.1.0
