"""`synth` command: bus | console | mcp | status | robot | voice | say | send | call | ears | up."""
from __future__ import annotations

import time
import uuid
import argparse
import asyncio
import json
import logging
import sys


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="synth", description="Project Synth phase 1: bus, displays, MCP")
    sub = ap.add_subparsers(dest="cmd", required=True)
    bu = sub.add_parser("bus", help="run the event bus (ws 8765, http 8766)")
    bu.add_argument("--stop", action="store_true", help="ask the running bus to exit (services reconnect to the next one)")
    bu.add_argument("--restart", action="store_true", help="stop the running bus and start a fresh detached one")
    c = sub.add_parser("console", help="console display: print every event")
    c.add_argument("--transcript", action="store_true", help="call-mode transcript only (You / Synth / on screen)")
    cl = sub.add_parser("call", help="call mode core: Agent SDK session, speaks replies to `heard` (phase 4)")
    cl.add_argument("--model", default=None, help="chat model (default from ~/.synth/call.json, haiku)")
    cl.add_argument("--text", metavar="LINE", help="one typed turn instead of the bus, print the reply, exit")
    u = sub.add_parser("up", help="call mode from one terminal: bus + robot + voice + call + ears + transcript")
    u.add_argument("--windows", action="store_true", help="each service in its own console window")
    u.add_argument("--no-window", action="store_true", help="without the avatar window")
    u.add_argument("--no-transcript", action="store_true", help="without the transcript console")
    u.add_argument("--no-beat", action="store_true", help="without the music listener")
    u.add_argument("--no-eyes", action="store_true", help="without the webcam presence")
    e = sub.add_parser("ears", help="always listening (VAD, barge-in) or push-to-talk + Whisper; run from app/ears/.venv")
    e.add_argument("--wav", metavar="FILE", help="transcribe a 16 kHz wav and publish it as `heard` (no mic)")
    e.add_argument("--test", action="store_true", help="print transcripts locally, do not use the bus")
    e.add_argument("--mode", choices=("auto", "ptt"), help="auto = always listening (default), ptt = hold Right Ctrl only")
    b = sub.add_parser("beat", help="music listener: WASAPI loopback -> tempo -> `beat` events; Synth dances to it (O11)")
    b.add_argument("--file", metavar="WAV", help="track a wav file offline and print what it hears")
    b.add_argument("--device", help="loopback device name substring (default: the default output)")
    b.add_argument("--no-auto", dest="auto", action="store_false", default=None, help="publish beats only, no dance")
    b.add_argument("--seconds", type=float, help="stop after this long (tests)")
    ey = sub.add_parser("eyes", help="desk presence: webcam -> face detector + motion -> `presence` events (D48)")
    ey.add_argument("--list", action="store_true", help="which camera indices open, and their size")
    ey.add_argument("--camera", type=int, help="camera index (default from ~/.synth/eyes.json, 0)")
    ey.add_argument("--seconds", type=float, help="stop after this long (tests)")
    ey.add_argument("--test", action="store_true", help="print what it sees, do not use the bus")
    pe = sub.add_parser("people", help="who Synth knows (D49): `people list`, `people enrol NAME` (20 s guided face capture), "
                                       "`people forget NAME`, `people rename OLD NEW`")
    pe.add_argument("action", choices=("list", "enrol", "forget", "rename"))
    pe.add_argument("name", nargs="?", help="the person (enrol / forget / rename)")
    pe.add_argument("new", nargs="?", help="rename: the new name")
    pe.add_argument("--seconds", type=float, help="enrol: how long the capture runs (default 20 for the face, 30 for the voice)")
    pe.add_argument("--voice", action="store_true", help="enrol: the voice (talk for --seconds) instead of the face")
    pe.add_argument("--wav", nargs="+", metavar="FILE", help="enrol --voice: from wav files instead of the mic (needs sherpa-onnx: use app\\ears\\.venv\\Scripts\\synth)")
    pe.add_argument("--quiet", action="store_true", help="enrol: print the guidance only, do not have Synth say it")
    sub.add_parser("mcp", help="MCP server for Claude Code (stdio); starts the bus if needed")
    sub.add_parser("status", help="print the bus snapshot")
    ro = sub.add_parser("robot", help="the avatar window: Synth the robot in Godot (R2)")
    ro.add_argument("--screenshot", metavar="PNG", help="write a PNG after 2 s and quit")
    ro.add_argument("--bench", type=int, metavar="N", help="print timings for N frames and quit")
    ro.add_argument("--windowed", action="store_true", help="with a title bar")
    ro.add_argument("--no-top", dest="top", action="store_false", default=None, help="not always on top")
    ro.add_argument("--demo", action="store_true", help="cycle every state, mood and gesture, 3 s each (no bus needed)")
    ro.add_argument("--state", help="fixed state for a screenshot (idle, listening, thinking, ...)")
    ro.add_argument("--emotion", help="fixed emotion for a screenshot")
    ro.add_argument("--gesture", help="one-shot clip for a screenshot (wave, nod, shrug, point, bounce)")
    ro.add_argument("--loop", metavar="CLIP", help="dance one style until the window closes, no bus needed (`synth dance --list`)")
    ro.add_argument("--bpm", type=float, help="tempo for --loop (default 120)")
    ro.add_argument("--at", type=float, default=0.5, help="seconds into the gesture at the screenshot (default 0.5)")
    ro.add_argument("--scene", help="location: studio moon beach city office factory disco (default from robot.json)")
    ro.add_argument("--transcript", dest="transcript", action="store_true", default=None, help="show the transcript window (Tab toggles it)")
    ro.add_argument("--no-transcript", dest="transcript", action="store_false", help="start with the transcript window hidden")
    ro.add_argument("--fullscreen", action="store_true", help="start fullscreen (F toggles; remembered in robot.json)")
    ro.add_argument("--size", metavar="WxH", help="window size for a still, e.g. 1920x1080 for the fullscreen framing")
    ro.add_argument("--no-backplates", dest="backplates", action="store_false", default=None, help="code-only locations, no Gemini backplates (P toggles live)")
    v = sub.add_parser("voice", help="voice process: Kokoro on GPU, speaks `say` requests from the bus (phase 3)")
    v.add_argument("--test", metavar="LINE", help="speak one line locally without the bus and exit")
    sy = sub.add_parser("say", help="publish a say request for the voice process, e.g. `synth say \"Hello Brett\"`")
    sy.add_argument("text")
    sy.add_argument("--emotion", choices=("neutral", "happy", "puzzled", "concerned"))
    d = sub.add_parser("dance", help="the robot dances, e.g. `synth dance --seconds 30 --bpm 136 --style twist`; "
                                     "`synth dance --list`; `synth dance --stop`")
    d.add_argument("--seconds", type=float, default=16.0)
    d.add_argument("--bpm", type=float, default=120.0)
    d.add_argument("--style", help="a dance style (see --list); without it the music listener picks, else the hand-made dance")
    d.add_argument("--list", action="store_true", help="print the dance styles and quit")
    d.add_argument("--stop", action="store_true")
    s = sub.add_parser("send", help="publish one event, e.g. `synth send state thinking`, `synth send say \"Hi\"`, `synth send listen off`, `synth send quiet off`, `synth send mode active`, `synth send watch off`")
    s.add_argument("type")
    s.add_argument("value", nargs="?")
    s.add_argument("--ttl", type=int, help="ttl_ms for state / emotion / caption")
    a = ap.parse_args(argv)

    if a.cmd == "bus":
        from .bus import Bus, ensure_running, log_to_file, stop
        if a.stop or a.restart:
            print("bus stopped" if stop() else "no bus was running")
            if a.restart:
                print("bus started" if ensure_running() else "bus did not start")
            return
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
        log_to_file()
        asyncio.run(Bus().serve())
    elif a.cmd == "console":
        from .console import run
        try:
            asyncio.run(run(transcript=a.transcript))
        except KeyboardInterrupt:
            pass
    elif a.cmd == "call":
        from .call import run as call_run
        try:
            asyncio.run(call_run(model=a.model, text=a.text))
        except KeyboardInterrupt:
            pass
    elif a.cmd == "up":
        from .up import main as up_main
        skip = tuple(s for s, off in (("robot", a.no_window), ("transcript", a.no_transcript), ("beat", a.no_beat),
                                      ("eyes", a.no_eyes)) if off)
        up_main(windows=a.windows, skip=skip)
    elif a.cmd == "ears":
        from .ears import run as ears_run
        try:
            ears_run(wav=a.wav, test=a.test, mode=a.mode)
        except KeyboardInterrupt:
            pass
    elif a.cmd == "mcp":
        from .mcp_server import main as mcp_main
        mcp_main()
    elif a.cmd == "status":
        from .bus import status
        print(json.dumps(status(), indent=1))
    elif a.cmd == "robot":
        from .robot import run as robot_run
        sys.exit(robot_run(screenshot=a.screenshot, bench=a.bench, windowed=a.windowed, top=a.top, demo=a.demo,
                           state=a.state, emotion=a.emotion, gesture=a.gesture, at=a.at, scene=a.scene, transcript=a.transcript,
                           backplates=a.backplates, fullscreen=a.fullscreen, size=a.size, loop=a.loop, bpm=a.bpm))
    elif a.cmd == "voice":
        from .voice import run as voice_run
        voice_run(a.test)
    elif a.cmd == "say":
        from .bus import ensure_running, post
        from .events import make
        if not ensure_running():
            sys.exit("bus not running and could not be started")
        ev = make("say", "cli", text=a.text, utt_id=f"c{uuid.uuid4().hex[:8]}")
        if a.emotion:
            ev["emotion"] = a.emotion
        print(post("/event", ev))
    elif a.cmd == "eyes":
        from .eyes import list_cameras, run as eyes_run
        if a.list:
            list_cameras()
        else:
            try:
                eyes_run(camera=a.camera, seconds=a.seconds, test=a.test)
            except KeyboardInterrupt:
                pass
    elif a.cmd == "people":
        from .people import People, display, slug
        if a.action == "list":
            lines = People().summary()
            print("\n".join(lines) if lines else "nobody enrolled yet: synth people enrol NAME (with synth eyes running)")
            return
        if not a.name:
            sys.exit(f"people {a.action}: a name is needed")
        try:
            name = slug(a.name)
        except ValueError as e:
            sys.exit(str(e))
        if a.action == "forget":
            print(f"forgot {display(name)}" if People().forget(name) else f"{display(name)} was not enrolled")
            return
        if a.action == "rename":
            if not a.new:
                sys.exit("people rename OLD NEW: the new name is needed")
            try:
                new = slug(a.new)
            except ValueError as e:
                sys.exit(str(e))
            print(f"renamed {display(name)} to {display(new)}" if People().rename(name, new) else f"{display(name)} was not enrolled")
            return
        kind = "voice" if a.voice or a.wav else "face"
        secs = a.seconds or (30.0 if kind == "voice" else 20.0)
        if a.wav:                                                    # offline: embed the files here (the ears venv)
            try:
                from .speaker import WeSpeaker
                embed = WeSpeaker()
            except ImportError:
                sys.exit("sherpa-onnx is not in this venv: run app\\ears\\.venv\\Scripts\\synth people enrol NAME --voice --wav ...")
            from .ears import SR, _load_wav
            people, n, used = People(), 0, 0
            for f in a.wav:
                audio = _load_wav(f)
                if len(audio) < 2 * SR:
                    print(f"skipped {f}: under 2 s")
                    continue
                n, used = people.add("voice", name, embed(audio)), used + 1
            print(f"{display(name)}: {n} voice prototypes from {used} files")
            return
        from websockets.sync.client import connect
        from .bus import HOST, PORT, ensure_running, post
        from .events import make
        if not ensure_running():
            sys.exit("bus not running and could not be started")
        with connect(f"ws://{HOST}:{PORT}") as ws:                 # listen first, so the eyes' answer cannot be missed
            snap = json.loads(ws.recv())
            if kind == "face" and snap.get("present") is not True:
                print(f"note: the eyes say present={snap.get('present')}: sit at the desk facing the camera")
            if kind == "voice" and not snap.get("ears_open", True):
                print("note: the ears are closed (tap Right Ctrl, or `synth send listen on`)")
            import urllib.error
            try:
                post("/event", make("enrol", "cli", name=name, kind=kind, seconds=secs))
            except urllib.error.HTTPError as e:                      # 400: an old bus without the event
                sys.exit(f"the bus refused the enrol event ({e.read().decode(errors='replace')}); `synth bus --restart`")
            t0 = time.time()
            if kind == "voice":
                steps = [(0.0, f"Talk to me for {secs:.0f} seconds. Read anything aloud, in your normal voice."),
                         (secs / 2, "Keep going, halfway there."), (secs, "That's enough, thank you.")]
            else:
                steps = [(0.0, "Look at the camera."), (secs / 3, "Now turn a little to your left."),
                         (2 * secs / 3, "And a little to your right.")]
            done = None
            tail = 20.0 if kind == "voice" else 8.0                     # the ears wait for the last utterance to end
            while time.time() < t0 + secs + tail and done is None:
                if steps and time.time() >= t0 + steps[0][0]:
                    _, text = steps.pop(0)
                    print(text)
                    if not a.quiet:
                        post("/event", make("say", "cli", text=text, utt_id=f"p{uuid.uuid4().hex[:8]}"))
                try:
                    ev = json.loads(ws.recv(timeout=0.25))
                except TimeoutError:
                    continue
                if ev.get("type") == "enrolled" and ev.get("name") == name and ev.get("kind", "face") == kind:
                    done = ev
        who = "ears" if kind == "voice" else "eyes"
        if done is None:
            sys.exit(f"the {who} did not report an enrolment: `synth {who}` may be down or reconnecting to the bus "
                     "(it does after `synth bus --restart`); wait a few seconds and run this again")
        n = int(done.get("count") or 0)
        if n:
            print(f"{display(name)}: {n} {kind} prototypes")
        elif kind == "voice":
            print("nothing enrolled: no utterance of 2 s or more was heard; are the ears open and the mic working?")
        else:
            print("nothing enrolled: no face was seen; is the camera on (`synth send watch on`) and your face in view?")
    elif a.cmd == "beat":
        from .beat import run as beat_run
        try:
            beat_run(file=a.file, device=a.device, auto=a.auto, seconds=a.seconds)
        except KeyboardInterrupt:
            pass
    elif a.cmd == "dance":
        from .bus import ensure_running, post
        from .events import make
        from .styles import dances
        if a.list:
            for name, c in dances().items():
                print("%-11s %5.0f BPM  energy %.2f  %s%s" % (name, c["bpm"], c["energy"], c.get("about", ""),
                                                             "" if c.get("auto", True) else "  (on request only)"))
            return
        if a.style and a.style not in dances():
            sys.exit(f"unknown style {a.style!r}: one of {', '.join(dances())}")
        if not ensure_running():
            sys.exit("bus not running and could not be started")
        extra = {"style": a.style} if a.style and not a.stop else {}
        print(post("/event", make("dance", "cli", seconds=0.0 if a.stop else a.seconds, bpm=a.bpm, **extra)))
    elif a.cmd == "send":
        from .bus import ensure_running, post
        from .events import make
        key = {"state": "state", "emotion": "emotion", "caption": "text", "say": "text", "summary": "text",
               "mute": "muted", "notify": "kind", "gesture": "name", "dance": "seconds", "scene": "name",
               "listen": "open", "model": "name", "quiet": "on", "mode": "mode", "watch": "on", "enrol": "name"}.get(a.type)
        if key == "seconds" and a.value is not None:
            a.value = float(a.value)
        fields = {}
        if key:
            v = a.value
            fields[key] = (v.lower() in ("1", "true", "on")) if key in ("muted", "open", "on") else v
        if a.type == "say":
            fields["utt_id"] = "cli"
        if a.ttl:
            fields["ttl_ms"] = a.ttl
        if not ensure_running():
            sys.exit("bus not running and could not be started")
        print(post("/event", make(a.type, "cli", **fields)))


if __name__ == "__main__":
    main()
