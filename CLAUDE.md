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

## The introduction, phase C built (2026-12-29, D49; v0.13.2) — judged "appeared to work"; next: plan the to-do prompts

Brett (2026-12-29): "yes, build it, and make the Sarah test clip". **Built (C):** `Introducer` + `parse_name` in
`app/synth/call.py` (pure, tested). The ears put a `voice_id` on every unrecognised utterance (`SpeakerId._stranger`:
one id per stranger while the embeddings stay within `voice_same` 0.60, held `voice_id_s` 600 s). The call answers the
stranger's prompt and adds "I hear someone else. Who is this?" (once per voice per `introduce_gap_s` 600 s); an
unrecognised face at the desk while mode is active is asked "Hi, I don't think we've met. Who is this?" at a quiet
moment (`Core.tick()`: bus state idle, no turn; once per 600 s; never in idle mode). The next `heard` within
`introduce_reply_s` 60 s is read by pattern (anyone may answer: "I'm Sarah", "This is Sarah Jones", "Sarah here",
"Sarah"); otherwise the model gets a bracket and may lead with `[name: Sarah]` (the splitter strips it; it also works
for an unprompted "Synth, this is Sarah"). Then "Nice to meet you, Sarah" and `enrol` kind voice with the `voice_id`
(the ears' `enrol_voice_id` makes prototypes from the held embeddings at once) and / or kind face with `seed` (the
eyes seed from `Identity.recent`, then capture 20 s) when `who` is unknown; the `enrolled` answers become transcript
`note` lines (window, console, daily file). "No, it's Sara" within `rename_s` 60 s renames (`People.rename`, a late
face capture follows; `synth people rename OLD NEW`). Optional event fields only (`heard.voice_id`, `enrol.voice_id`,
`enrol.seed`): **no bus restart**; ears, eyes, call and the window changed: restart `synth up`. Offline check with the
real embedder: af_sarah + af_heart share one id, bm_george another, Brett 0.70–0.76, the enrolled id → Sarah 1.0.
122 tests. **Brett's live test (2026-12-29): "appeared to work"**: clip 1 was answered and asked about, "I'm Sarah"
got "Nice to meet you, Sarah" and the voice enrolled, the replayed clip was labelled **Sarah**. Two holes showed in the
transcript, fixed in **v0.13.1**: Synth's own speech was captured as "Someone" lines (a capture that opened in a gap
of his speech ran on through the whole reply: the echo gate guards only the onset and his voice keeps the VAD voiced;
one such capture became a Sarah voice prototype, cleared with `synth people forget sarah`) -> the ears close a running
capture on `speech start` (what was said before is kept) and the call core ignores a `heard` whose words are nearly
all words it said in the last two minutes (6+ words, 90 %; transcript note); the face question fired for Brett when
his recognition lapsed in profile -> it needs `who` unknown for `introduce_face_s` 30 s. Also: the window showed "bus
not connected" after a few minutes idle (cause unknown; the machine was shut down before anything could be read) ->
the detached bus logs to `~/.synth/logs/bus.log`, a handler / clock tick that raises is logged, the window retries a
handshake that hangs 5 s and prints the close code when the bus is lost. **v0.13.2 (2027-01-01):** the voice went silent at 13:17:52 on 2026-12-29: Windows reported a default-output
change, the voice closed its stream to follow it, the reopen failed ("could not open the new default output") and
it stayed silent with every sentence queued and one warning logged; a fresh process could open the device and
reopen after a close the whole time, so the fault is process state (most likely a PortAudio re-initialise that
failed once, after which every refresh failed on the terminate call before reaching the open). Now
`refresh_portaudio` tolerates a failed terminate, the reopen warning repeats every 30 s with the error text, and
while no output stream is open the player releases queued speech at once (events flow, the core goes idle, the
audio is dropped) with a "no audio output" error caption on the window. **Brett's next step:** restart `synth up`
(voice, ears, call, window changed) and `synth bus --restart` (the bus log and guards); if "bus not connected"
shows again, send the tail of `~/.synth/logs/bus.log` and the `[robot]` lines of the `synth up` terminal; if he
goes silent again, the `[voice]` lines (the full text in the parentheses) and whether the window showed the
"no audio output" caption. Still unseen: a real
second voice; the face question for a stranger. Then the last assistant item: focus monitoring + to-do prompts (plan
before code: where the list lives, how often he may nag).

## Who is speaking, phase B built (2026-12-28, D49; v0.12.2) — judged "labels work"; the section is history

Phase A judged live the same day: Brett enrolled (12 face prototypes), `who` = brett, "he can see me"; then "start phase
B". **Built (B):** `app/synth/speaker.py` in the ears venv: `WeSpeaker` (ResNet34-LM through sherpa-onnx, 256-d, CPU,
2 threads, ≈ 100 ms per utterance; model fetched once into `app/models/wespeaker/`, done on this laptop) and
`SpeakerId` (pure, tested): every utterance ≥ 2.5 s of speech is embedded in a thread beside Whisper (a turn costs
≈ 50 ms more) and matched against the `voice` prototypes of the same people store (match ≥ 0.45, learn ≥ 0.60 at ≥ 3 s
one per minute, merge 0.85, at most 8); shorter utterances carry the last label for 60 s; nothing is labelled until
someone has a voice enrolled. `heard` carries `speaker` (name / "unknown" / null) + `speaker_score` (optional fields:
no bus restart). The call puts `(speaker: Brett)` / `(speaker: someone not recognised)` in front of the prompt (the
system prompt explains it) and writes the label into the `transcript` event and the daily file (**Brett:** /
**Someone:** / **You:** when unlabelled); the transcript window and the console show it. `synth people enrol NAME
--voice [--seconds 30]` (Synth: "Talk to me for 30 seconds"; the ears collect every utterance ≥ 2 s; the ears answer
`enrolled` kind voice) and `--wav FILE...` (offline, needs the ears venv). ears.json keys: `speaker`, `speaker_min_s`,
`speaker_carry_s`, `speaker_learn_s`, `speaker_learn_gap_s`, `enrol_voice_s`, `speaker_threads`, `voice_match`,
`voice_learn`. Brett's voice is already enrolled from the ten Whisper-spike recordings (8 prototypes); the held-out
eleventh labels brett at 1.0 and three Kokoro voices come back unknown at 0.11–0.31. v0.12.1: Brett's first `--voice`
enrolment collected nothing because he was in idle mode, where the listener drops everything without his name; a
running voice enrolment now gets every utterance. v0.12.2: his second run (active mode) also got 0 because one unbroken
read-aloud capture outlived the 30 s window; the ears now wait for the running utterance, the CLI closes with "That's
enough, thank you" (+ 20 s wait), enrolment utterances are not sent to the call, the eyes ignore voice enrolments.
Third run: "Brett: 8 voice prototypes"; the transcript already labelled his lines **Brett** before it. 108 tests. **Brett's next step:**
stop `synth up`, `cd app\ears` then `uv sync` (sherpa-onnx), `synth up` again (no bus restart); talk and watch the
transcript window label the lines **Brett**; if his label is weak on the live mic, `app\.venv\Scripts\synth people
enrol brett --voice` adds mic prototypes; a second person talking should show as **Someone**. Then **C** (plan before
code; the open points are in the A section below and in architecture-current "Designed, not built yet").

## Who is there, phase A built (2026-12-28, D49; v0.11.0) — judged with B ("he can see me"); the section is history

Brett (2026-12-28): "do we need to create a model of my face so he can recognise me" → a few stored embeddings, not a
trained model; his asks: an unknown face is asked who they are and enrolled from the answer, the same for voices ("I hear
someone else, who is it?"), and the transcript labels each line with the speaker. Plan agreed in three phases: **A faces**,
**B voices**, **C the introduction**; spike first ("use recordings for the voice"): `spike/09_people/`, RESULTS §9. Faces:
SFace 17 ms; Brett's 60 s at the desk is mostly profile + backlit, the frontal frames scored *lowest* against a
profile-heavy mean, so a person is 5–12 **prototypes**, not one vector (p5 +0.58–0.66 vs other faces ≤ +0.23;
best-of-1-s ≥ +0.41; a one-pose enrolment generalised badly). Voices: WeSpeaker ResNet34 via sherpa-onnx, 30 ms per
second of audio; Brett ≥ +0.62, Kokoro ≤ +0.23, real speakers ≤ +0.10, the song in the dance recording +0.30; 3 s chunks
hold, 2 s and under do not. **Built (A):** `app/synth/people.py` (`~/.synth/people/<name>.npz`, embeddings only; add =
average into the nearest prototype within 0.80 or start one, merge the closest past 12; match ≥ 0.40, learn ≥ 0.55 one
per 10 s; `reload_if_changed()` once a second), `Identity` in `eyes.py` (best face embedded once a second; the name held
for the presence episode; "unknown" after 5 s without a match once anyone is enrolled; the `enrol` capture), `presence`
+ snapshot `who` (name / "unknown" / null), `enrol` / `enrolled` events, `synth people list | enrol NAME [--seconds 20]
[--quiet] | forget NAME` (enrol: the bus must be the new one; Synth says "Look at the camera" / "turn to your left" / "to
your right"), the call's camera line ("Brett at the desk" / "someone not recognised" / "someone" / "nobody seen"), console
PRESENCE shows who. The SFace model (37 MB) is fetched once into `app/models/sface/` (done on this laptop). 102 tests.
**Brett's next step:** restart `synth up` (eyes + call changed) and `synth bus --restart` (new events, snapshot `who`), then
`synth people enrol brett` while sitting at the desk; check `who` in `synth status` and ask "can you see me?"; watch
whether he stays recognised in profile over a session (learned prototypes should grow to cover it; `synth people list`
shows the count). Then **B** (ears: a WeSpeaker embedding per utterance ≥ 3 s of speech via sherpa-onnx in the ears
venv, `speaker` on `heard`, transcript + window labels, `synth people enrol NAME --voice`) and **C** (the introduction:
an unknown face while present, or an unknown voice in active mode → "Hi, I don't think we've met. Who is this?" once per
unknown per 10 min, never mid-answer, never in idle mode without the wake word; the reply's voice must match the unknown
voice; name by pattern then the model; "Nice to meet you, Sarah"; face crops for 20 s + that voice clip enrolled; "no,
it's Sara" within a minute renames). Open for C: an unknown person counts as present (proposed yes); ask about an
unknown face only once a conversation is on (proposed). Plan B and C before code.

## Desk presence built (2026-12-28, D48; v0.10.1) — judged with D49; the section is history

First step of Brett's assistant direction (2026-12-19: camera ID of him and others, know when he is at the desk, prompt a
to-do item when he looks idle; "the movements first"). 2026-12-28, movements done: "clean up now. then the desk presence";
plan agreed and spiked (`spike/08_presence/`, RESULTS §8). `app/synth/eyes.py` = `synth eyes`, part of `synth up`
(`--no-eyes`): webcam (camera 0, DirectShow; the IR camera and MSMF do not open) → 5 fps → YuNet faces + a motion score →
`Presence` (pure, tested) → `presence` {present, since, away_s} on change + every 10 s; `watch` {on} closes / opens the
camera. Bus: away → `mode idle` at once (attention.py), away `away_minutes` 5 → nap, back → wake (quiet.py). Window: a wave
when back after 10 min, transcript lines, console `PRESENCE`. Costs: OpenCV pinned to one thread (its DNN pool spun 35–47 %
of a core between frames) and the camera thread sleeps to its 5 fps slot (DirectShow grab() never waits; grabbing every
frame spun a core): ≈ 10 % of one core, no GPU. Call (v0.10.1): the system prompt describes the camera and every prompt
to the model starts with a camera line from the bus (`(camera: Brett at the desk for 12 min)` / `not seen for N min` /
`off`; nothing without eyes) — first live try he said he could not see Brett. 94 tests. First live start (2026-12-28):
the v0.10.0 lock had been written offline without the OpenCV entry, `uv sync` installed nothing and the eyes died on
`import cv2` (re-locked online, `133f781`); then a second `synth up` was started while the first still ran and the
first one's `shutdown` closed everything (one `synth up` at a time). **Brett's next step:** restart `synth up`; judge
idle on leaving, the nap, the wave on return, false arrivals from the bright window, and "can you see me?". Then plan face identification (enrol /
forget, unknown faces) and the focus / to-do prompts (where the list lives, how often he may nag) — plan before code.

## Active / idle attention built (2026-12-19, D47; v0.9.1) — Brett: "it all good"

Brett's process once the dance camera worked: **PTT or "Hey Synth" → active → 30 s without a prompt → idle → idle 30 s
& music → dance**; in active mode every utterance is a prompt and the clock restarts at the end of each answer.
`app/synth/attention.py` in the bus owns the `mode` (snapshot + `mode` event; `synth send mode active|idle`;
`quiet.json` `active_s` 30, `dance_idle_s` 30) and drops the music listener's `dance` events until he has been idle
30 s (asked-for dances pass; music events never count as activity; the 20 min nap clock is unchanged). In idle mode
the ears publish nothing on an onset: the capture is transcribed and only an utterance opening with his name gets
through (`wake_text()`, spellings in `ears.json` `wake`) as interrupt + listening + `heard` {text after the name, or
"Hey Synth" alone; wake: true}; the rest is logged "not for me". PTT and barge-in while he speaks are unchanged.
Rings dim in idle mode (look.gd); a dance Brett ended cuts back from the disco after 1.5 s (`dance_cut` in bus.gd).
87 tests. **Brett, live (2026-12-19):** he danced after about a minute and "Hey Synth, stop" ended it, but it took a
few "Hey Synth"s: the name was only looked for when a capture ended, and music keeps the VAD voiced so captures ran
to `max_speech` 30 s. **v0.9.1:** in idle mode `_poll()` Whispers the last 4 s of a running capture every 2 s and his
name anywhere after a lead word (hey / okay / ...) wakes him at once; the prompt ends at silence or 5 s later
(`ears.json` `wake_poll_s`, `wake_window_s`, `wake_tail_s`). **Brett, live (2026-12-19), after the fix: "it all good",
"we are good, with the movements and the process".** The state machine (idle → active → idle, idle → dancing → active
/ idle) is the bottom strip of the architecture diagram and a Mermaid block in `docs/architecture-current.md`; keep
both current when the process changes. If Whisper spells his name some other way, the ears log "not for me: ...":
add the spelling to `wake`. The movements and the process are done; next is Brett's pick (see the assistant goal in
memory: camera, desk presence, idle-focus prompts).

## Dance camera + disco built (2026-12-19, D46; v0.8.0) — Brett: "that has resolved the issue"

Brett's asks after the six dances: while a dance plays, cut to the disco (`_dance_scene()` in main.gd: remembers the
location, cuts back when the dance ends; a `scene` event during the dance changes where it returns to) and move the
camera like a music video (`_dance_camera()`: one shot per 8-beat phrase of the music, cut on the phrase edge, six
shots in a fixed order from a random start: orbit, push-in, wide-low, high, crane, pull-out; smooth within the shot,
a 12 mm dip on every beat; yaw within 45° of the static framing, 1.3–2.8 m, 0.2–1.3 m high; eases back to the static
framing in 1 s). The far backplate turns to face the camera (`_face_plate`; the office view behind its hole is left).
Both are `robot.json` `dance_disco` / `dance_camera` (default true); stills and `--loop` previews stay static unless
`--dance-camera` is given, which is how the strip in `docs/samples/dance_camera.jpg` was made. First live run: the camera
jumped every second (the phrase clock read the bus's beat time, which `synth beat` re-publishes each second while locked);
v0.8.1 integrates the beat count in the window instead. Second run: the disco flashed back to the location whenever the
listener's dance refreshes lapsed; v0.8.2 holds the disco through gaps (`DISCO_HOLD_MUSIC_S` 8 s for a music-driven
dance, `DISCO_HOLD_S` 1.5 s for an asked-for one; the snapshot's `dance_auto` tells them apart). Brett, live (2026-12-19):
"restarted synth and that has resolved the issue".

## Six more dances built (2026-12-19, D45; v0.7.0)

15 dance styles now: russian, conductor, drums, twists, jog, squats join the D44 set (all auto-picked; `synth dance
--style russian`, "do the Russian dance" / "air drums" / "side twists" / "the conductor" / "squats" / "the running
man"). Picked from a scan of 33 CMU takes; the dropped ones and why are in D45. Workflow that worked: `retarget.py scan
FILE` on candidates (good: beat strength > 0.5, sway < ~120 mm), add trial rows to `CLIPS`, `build NAME...`,
`mocap_sheet.py NAME... --n 8`, look at the sheets (a window with the dancer standing still or bending to the floor
means t0 is off: move it by a few seconds and rebuild). The BVH takes live in `tools/robot/mocap/` (gitignored):
`retarget.py fetch` pulls every file named in `CLIPS` from the github mirror. Brett, live (2026-12-19): "they all look
good". The bus re-reads `mocap_clips.json` when it changes (no `synth bus --restart` for new clips; the window still
loads them at start). **Brett's next asks (2026-12-19):** switch the location to the disco while a dance plays, and a
camera that moves like a music video during dances instead of the static framing. Plan before code.

## Mocap dances + idle moves built (2026-12-15, D44; v0.6.0)

Eight dance styles and nine one-shots retargeted offline from CMU motion capture (no account; Mixamo needs an Adobe
sign-in): `tools/robot/retarget.py` (`fetch`, `scan`, `build`; the `CLIPS` table at the top sets take, start, beat
period) → `app/robot/mocap_clips.json`; `tools/robot/mocap_sheet.py NAME...` renders contact sheets to
`tools/robot/mocap_sheets/`. Brett: "keep it robotic" (key poses held then snapped). `synth beat` picks the style from
tempo + energy (`app/synth/styles.py`), `synth dance --style twist` / MCP / "do the twist" asks for one, `synth robot
--loop NAME --bpm N` previews. Idle moves play after 30 s idle (`robot.json` `idle_moves`). Brett, live
(2026-12-16, the Charleston at 150 BPM at the disco): "worked well". 2026-12-19, live: all seven other dances shown
(20 s each at their captured tempo, no complaints) and the nine one-shots: "they look good". Brett (2026-12-28): the
chooser on real music "looks okay", the idle one-shots are "okay". Still unseen: "do the twist" said in a call. Open question from Brett (2026-12-19): the other
agent said about 15 dance styles are needed before the dancing stops looking repetitive; there are 9 (6 auto-picked,
chicken + macarena on request, the hand-made `dance`), so that is not done.

**After a `git pull` that touches `app/synth/` (events, bus): `synth bus --restart` as well as restarting `synth up`.**
The bus outlives `synth up` by design, so an old bus keeps running the old event tables and rejects new event types or
gesture names with HTTP 400 while the new voice still announces them (2026-12-19: the idle moves were spoken, not played). The detached bus logs to `~/.synth/logs/bus.log` (v0.13.1).

## Fullscreen built (2026-12-13, D43) — next: whatever Brett picks

**F** in the robot window toggles fullscreen (remembered in `robot.json` `fullscreen`; `synth robot --fullscreen`). The
camera keeps its vertical fov, so Synth stays the same height and the sides of the location appear; on a landscape
window `_plate()` uses Brett's 16:9 `<name>_wide.jpg` plates (moon, beach, city, factory; horizons in
`docs/06-backplates-brief.md`) and every plate is zoomed (×1.6, Brett's mock) so its content fills the background.
`synth robot --screenshot x.png --size 1920x1080` renders that framing headlessly. Brett, live: "fullscreen works", "all looks good" (plates
signed off; a 2× upscale of the wide plates only if they ever look soft).

**Versioning (2026-12-13):** semver tags `vX.Y.Z` on main, the version in `app/pyproject.toml` (+ `app/ears/`), and
`CHANGELOG.md` at the repo root (Keep a Changelog style, newest first, D-numbers in the entries). Bump the minor
version and add a changelog entry when a feature lands; tag the commit. The root `README.md` is the public face of
the GitHub repo (what it is, images, requirements, install, run): keep it current when commands or requirements
change. Remote: `origin` = github.com/BrettWildermoth/Synth-Avatar (private); git uses `http.sslBackend schannel`.

## Backplates built (2026-12-12, D42) — next: whatever Brett picks

Brett's Gemini pictures (`assets/source/backplates/`, brief `docs/06-backplates-brief.md`) sit on an unshaded quad far
behind the props of moon, beach, city (30 m), factory (15 m) and the office (8 m, behind a hole in the back wall);
`_plate()` in `scenes.gd`. The office was redone on Brett's direction: Synth stands behind a desk with one big window
behind him, the skyline through it. **P** in the robot window toggles the plates (remembered in `robot.json`
`backplates`), `synth robot --no-backplates` makes a code-only still. Brett still to judge each location with and
without (the moon plate is photoreal next to the stylised props). Nothing is left from the design spec.

The robot redesign below (START HERE) is done (phases R1–R3, D28–D34); kept for history.

## START HERE (2026-12-12): Synth becomes a robot

**Brett's decision (claude.ai planning chat, 2026-12-12):** a female, human-looking avatar is not the right fit.
Synth must read as a **genderless, friendly, retro-futurist robot**: clearly a machine, not a modern "creepy"
humanoid, not modelled on any film robot. The Gemini character is retired, and so is the LivePortrait face built on
her (phase 5, D27) once the robot works. Record this as **D28** (plus follow-on decisions) before anything else.

Agreed in the planning chat (details in `docs/05-synth-robot-brief.md`):
- **Look:** Gemini robot views in `assets/source/robot/` (`front.jpg` is the master). Big helmet head whose whole front
  is **one large blank screen**; ear pods and chest lamp with cyan rings; chibi proportions; round ball joints everywhere.
- **Face = code** drawn onto the screen every frame (eyes with lids per mood, no brows, glowing mouth bars from the voice's `mouth` events).
  Status lights = ear rings + chest lamp (replace the jacket piping).
- **Body = real-time 3D:** rigid parts with origins on the pivots, one bone per part, glTF `.glb`. Sizes, pivot heights
  and the bone list: `docs/robot-reference-sheet.png` (1000 mm tall; front view sets heights/widths, side sets depths).
- **Gestures:** clips (wave, nod, shrug, point, thinking, happy bounce, listening lean) + procedural idle/look-at layers.
- **Voice:** `am_fenrir` pitched up 5 semitones (Brett's pick from the samples, D32; `pitch` in `~/.synth/voice.json`).
- Unchanged: bus, hooks, MCP, voice process, ears, call mode, interrupt, transcript, `synth up`.

**Decided (D32, 2026-12-12):** Godot 4.8 renderer (`tools/godot/`, gitignored), scripted `bpy` mesh (`tools/robot/`
venv), a male Kokoro voice pitched up towards the middle (Brett picks voice + semitones from
`spike/03_kokoro/samples/_robot_all.wav`), core five gestures first, order voice samples → R1 mesh → R2 renderer → R3 life.

**Done 2026-12-12:** D28–D30 + O6–O9 in `03-decisions.md`; design spec §3.3 / §3.4 / §5 / §6 / §7 rewritten for the
robot; brief, sheet, robot views and the diagram committed. Plan approved with D32; voice samples generated;
R1 built and approved (`tools/robot/build_synth.py` → `assets/robot/synth.glb`; chunky arms, thumbs forward,
antenna). **R2 built (D33): `synth robot` = Godot 4.8 project `app/robot/`, started by `synth up`. R3 built (D34):
gesture clips as tables in `gestures.gd` + procedural life, `gesture` event, `synth robot --demo`. Dance built (D35):
`synth dance --seconds 30 --bpm 136` / MCP `dance`, a looping clip at the live BPM. Music listener built (D36): `synth beat`
(WASAPI loopback → tempo → `beat` + `dance` events, lock ≈ 5 s; part of `synth up`, `--no-beat`; `uv sync --group beat`).
Locations built (D37): `scenes.gd`, seven presets, `synth send scene disco` / MCP `set_scene` / `--scene`. **Phase 7 part 1 built
(D38): always-listening + barge-in by voice in `synth ears` (Silero VAD, echo gate against the speakers, tap Right Ctrl = ears
off/on, `listen` event, "Thank you." gated). **Part 2 built (D39): model switching — say "use Opus" / `synth send model opus` /
MCP `set_model`, live `set_model` on the session; Haiku answers `[escalate]` and the core re-asks on Opus for that turn.
Part 3 built (D40): the transcript window, a second native Godot window (Tab toggles; `robot.json` `transcript`) + a daily
`~/.synth/transcripts/<date>.md`. Brett, live: "barge-in works, transcript window is up". **Quiet hours + nap built
(D41): the bus sleeps her 22:00–07:00 (muted, ears closed; a tap or a word wakes her) and after 20 idle minutes;
`~/.synth/quiet.json`, `synth send quiet off`; `synth bus --restart` swaps a running bus (the services reconnect). Phase 7 complete. Backplates built (D42). Next: whatever Brett picks.** Face settled with
Brett: no brows, eyes 40×60 mm at 98 mm, 58 mm from centre, mouth 135 mm wide at 198 mm. Next: Brett judges the clips
(`--demo`, then a live call), then locations (O10) and phase 7. **D31 (same day, Brett):** everything built on the Gemini woman is gone from the repo — her images, the
preview scripts, spikes 01 / 01b / 05 / 06 / 07, the sprite assets / Look / window, the LivePortrait face and venv,
pygame / Pillow / scipy. There is **no avatar window** until the robot renderer exists; `synth up` runs voice + call +
ears + transcript. The spike numbers stand in `spike/RESULTS.md`; git history before the D31 commit has the code.

## Current status (2026-12-12, after the D31 strip)

- Design agreed in a claude.ai planning chat; captured in `docs/`.
- ~~Avatar art generated (Gemini) and proven~~ → removed (D31).
- Benchmark spike complete (2026-12-09): all 11 measures pass — `spike/RESULTS.md`, decisions D16–D20 (the
  LivePortrait test folders are gone, D31; 02 Whisper, 03 Kokoro, 04 Agent SDK remain).
- Phase 1 built (2026-12-09, D21/D22): `app/` — event bus, Claude Code http hooks, MCP server, console display.
  Verified in Brett's VS Code session (speak → console, states per tool call).
- ~~Phase 2 built (2026-12-09, D23): sprite avatar window~~ → removed (D31).
- Phase 3 built (2026-12-09, D24): voice out — `synth voice` (Kokoro on CUDA, sounddevice, `speech`/`mouth`
  events, summaries spoken). Mouth tuned over four of Brett's recordings (DAC-time level, vowel-band envelope,
  ah/oo blend, talk faces, face cross-fade; D23 notes).
- **Phase 4 built (2026-12-09, D25): call mode** — `synth ears` (push-to-talk Right Ctrl → Whisper, own venv
  `app/ears/`) + `synth call` (Agent SDK session, sentence-by-sentence `say`, transcript events, interrupt) +
  `synth console --transcript`. **`synth up`** runs it all from one terminal; Esc / q / Ctrl-C → `shutdown` event →
  every service closes itself (< 1 s). Measured over the bus: heard → speech start 1.9–2.0 s. Live calls
  (2026-12-09): latency fine; interrupt was slow → every press now interrupts and the voice flushes its 200 ms output
  buffer (key down → silence ≈ 25 ms) → Brett: "much better".
- ~~Phase 5 built (2026-12-12, D27): the LivePortrait face~~ → removed the same day (D28/D31). 35 tests remain.
- ~~Next step: Brett's live call with the face~~ → superseded by the robot redesign (START HERE above). Phase 7 items
  (always-listening + VAD barge-in, model switching, transcript window) come after it. ~~Small open item: Whisper says "Thank you." for a press
  with no speech~~ → gated (D38).

## Pick up here (2026-12-12, after D31)

- Call mode: `app\.venv\Scripts\synth up` (one terminal: bus + robot window + voice + call + ears + beat + eyes + transcript; Esc in
  the window or the terminal, q or Ctrl-C stops all cleanly, the bus stays; `--windows` for a console each;
  `--no-window`, `--no-transcript` for the console one, `--no-eyes` without a camera; **Tab** in the robot window toggles the transcript window, **P** the backplates, **F** fullscreen), or separate terminals: `synth robot`, `synth voice`, `synth call`
  (`app\.venv\Scripts\synth`) and `app\ears\.venv\Scripts\synth ears`; optionally `synth console --transcript`.
  `synth robot --screenshot r.png --bench 300` checks the window headlessly; `synth robot --demo` cycles every state,
  mood and clip; posed stills: `--state thinking --gesture wave --at 0.5` (+ `--yaw=90` after `--` for a side view when
  running the Godot exe directly; `--aabb` prints every part's world box and `--pose=joint:x,y,z;...` adds joint degrees for
  sweeps). Clip tables: `app/robot/gestures.gd` (body faces +Z; sign notes in its header). Poses are solved numerically,
  not by hand: `tools/robot/pose_check.py solve X Y Z` / `side X Y Z` / `corner nx ny nz` (numpy FK of the right arm +
  helmet distance field) and `pose_check.py check '<json>'` (Godot world boxes, overlap report) — hand-derived Euler poses failed every time.
  Just talk (always listening, D38): speech ends after 0.7 s of silence; talking over Synth cuts her off. Hold **Right
  Ctrl** to push-to-talk instead, tap it to close / open the ears (`synth send listen off`); `--mode ptt` = hold only. `synth say "Hello Brett" --emotion happy` works for the voice alone.
- Deps: `cd app && uv sync --group voice --group call --group beat --group eyes` (stop any running `synth` first, the launcher is replaced), then
  `cd ears && uv sync` for the Whisper venv (CUDA 12 wheels; `UV_SYSTEM_CERTS=1`). Robot mesh: `cd tools/robot && uv
  sync` (bpy 4.2, ~300 MB) then `.venv\Scripts\python build_synth.py` (10 s + 8 s of Cycles stills; `--no-render`).
  Diagram: `python tools/diagrams/swim_current.py` needs matplotlib + Pillow (the `tools/robot/.venv` has Pillow and
  numpy; add matplotlib there, or any venv with the three). Kokoro models in
  `app/models/kokoro/` (gitignored); Whisper small.en from the Hugging Face cache.
- Config files: `~/.synth/voice.json`, `~/.synth/ears.json` (key, mic device, glossary, `wake` spellings), `~/.synth/call.json` (model,
  effort, warmup, escalate, escalate_to, sticky, introduce, introduce_gap_s, introduce_reply_s, rename_s, introduce_face_s), `~/.synth/up.json` (ears exe, skip), `~/.synth/beat.json` (auto, device, min_confidence, styles), `~/.synth/quiet.json` (enabled, from, to, idle_minutes, `active_s`, `dance_idle_s`, `away_minutes`), `~/.synth/eyes.json` (camera, backend, rate, score, the holds, greet, wave_after_min), `~/.synth/robot.json` (window pos/top/border, `transcript` {show,pos,size,top}, `godot` exe,
  `camera` {distance, aim, height, fov}, `scene`, `backplates`, `fullscreen`, `idle_moves`, `dance_disco`, `dance_camera`). Stop summaries are spoken by default; `synth send mute true`
  silences everything. (The stale `~/.synth/window.json` / `face.json` and the gitignored LivePortrait leftovers, 13.5 GB,
  were deleted 2026-12-28.)
- `SessionStart` hook not yet seen: start the console *before* opening a new chat and check.
- The hooks in `.claude/settings.json` post to the bus on every tool call; silent when the bus is down.
- Build-phase notes carried over from the spike, still relevant to the robot: envelope off the render thread (it is
  in the voice process), speak the first clause early, speech-timed body moves, Whisper glossary from context.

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
CLAUDE.md                 this file          README.md  the GitHub front page (requirements, install, run)   CHANGELOG.md  versions
docs/                     design spec, spike plan, decisions, what is built; samples/ = stills of every location (with /
                          without its backplate), state, emotion and gesture (docs/samples/README.md says how to remake them)
assets/source/robot/      Gemini views of Synth the robot (front.jpg master, side, back, three_quarter, head_side)
tools/diagrams/           the architecture diagram script
tools/robot/              build_synth.py: the robot mesh from the parts sheet (bpy venv) → assets/robot/synth.glb + previews/
                          retarget.py: CMU mocap (BVH, fetched to mocap/, gitignored) → app/robot/mocap_clips.json; mocap_sheet.py
tools/godot/              Godot 4.8 exe (gitignored; download from godotengine releases)
assets/robot/             synth.glb (built) + previews/ (Cycles stills)
spike/                    benchmark spike (done; RESULTS.md; 02 Whisper, 03 Kokoro, 04 Agent SDK, common)
app/                      the app: package `synth` (bus, hooks, MCP, console, robot, voice, ears, call, beat, eyes, up), tests, README
                          own venv: app/ears/ (Whisper, CUDA 12); app/robot/ = the Godot 4.8 project (GDScript)
.claude/settings.json     Claude Code http hooks → bus      .mcp.json   `synth` MCP server (project scope)
```
