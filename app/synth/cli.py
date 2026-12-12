"""`synth` command: bus | console | mcp | status | assets | window | face | voice | say | render | send | call | ears | up."""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="synth", description="Project Synth phase 1: bus, displays, MCP")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("bus", help="run the event bus (ws 8765, http 8766)")
    c = sub.add_parser("console", help="console display: print every event")
    c.add_argument("--transcript", action="store_true", help="call-mode transcript only (You / Synth / on screen)")
    cl = sub.add_parser("call", help="call mode core: Agent SDK session, speaks replies to `heard` (phase 4)")
    cl.add_argument("--model", default=None, help="chat model (default from ~/.synth/call.json, haiku)")
    cl.add_argument("--text", metavar="LINE", help="one typed turn instead of the bus, print the reply, exit")
    u = sub.add_parser("up", help="call mode from one terminal: bus + face + voice + call + ears + transcript")
    u.add_argument("--windows", action="store_true", help="each service in its own console window")
    u.add_argument("--sprite", action="store_true", help="the phase 2 sprite window instead of the LivePortrait face")
    u.add_argument("--no-window", action="store_true", help="without the avatar window")
    u.add_argument("--no-transcript", action="store_true", help="without the transcript console")
    e = sub.add_parser("ears", help="push-to-talk + Whisper (phase 4); run from app/ears/.venv")
    e.add_argument("--wav", metavar="FILE", help="transcribe a 16 kHz wav and publish it as `heard` (no mic)")
    e.add_argument("--test", action="store_true", help="print transcripts locally, do not use the bus")
    sub.add_parser("mcp", help="MCP server for Claude Code (stdio); starts the bus if needed")
    sub.add_parser("status", help="print the bus snapshot")
    sub.add_parser("assets", help="build the sprite assets (assets/build/) from the Gemini sources")
    fa = sub.add_parser("face", help="LivePortrait avatar window (phase 5); run from app/face/.venv")
    fa.add_argument("--top", dest="top", action="store_true", default=None, help="always on top (remembered)")
    fa.add_argument("--no-top", dest="top", action="store_false")
    fa.add_argument("--windowed", action="store_true", help="with a title bar (remembered)")
    fa.add_argument("--bench", type=int, metavar="N", help="headless: time N frames per state, no window, no bus")
    fa.add_argument("--out", metavar="PNG", help="with --bench: write a strip of stills")
    w = sub.add_parser("window", help="sprite avatar window (phase 2)")
    w.add_argument("--top", dest="top", action="store_true", default=None, help="always on top (remembered)")
    w.add_argument("--no-top", dest="top", action="store_false")
    w.add_argument("--windowed", action="store_true", help="with a title bar (remembered)")
    v = sub.add_parser("voice", help="voice process: Kokoro on GPU, speaks `say` requests from the bus (phase 3)")
    v.add_argument("--test", metavar="LINE", help="speak one line locally without the bus and exit")
    sy = sub.add_parser("say", help="publish a say request for the voice process, e.g. `synth say \"Hello Brett\"`")
    sy.add_argument("text")
    sy.add_argument("--emotion", choices=("neutral", "happy", "puzzled", "concerned"))
    r = sub.add_parser("render", help="headless still of one state, e.g. `synth render --state thinking --out t.png`")
    r.add_argument("--state", default="idle")
    r.add_argument("--emotion", default="neutral")
    r.add_argument("--mouth", type=float, default=0.0)
    r.add_argument("--caption")
    r.add_argument("--out", required=True)
    s = sub.add_parser("send", help="publish one event, e.g. `synth send state thinking` or `synth send say \"Hi\"`")
    s.add_argument("type")
    s.add_argument("value", nargs="?")
    s.add_argument("--ttl", type=int, help="ttl_ms for state / emotion / caption")
    a = ap.parse_args(argv)

    if a.cmd == "bus":
        from .bus import Bus
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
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
        skip = tuple(s for s, off in (("face", a.no_window or a.sprite), ("window", a.no_window or not a.sprite),
                                      ("transcript", a.no_transcript)) if off)
        up_main(windows=a.windows, skip=skip)
    elif a.cmd == "ears":
        from .ears import run as ears_run
        try:
            ears_run(wav=a.wav, test=a.test)
        except KeyboardInterrupt:
            pass
    elif a.cmd == "mcp":
        from .mcp_server import main as mcp_main
        mcp_main()
    elif a.cmd == "status":
        from .bus import status
        print(json.dumps(status(), indent=1))
    elif a.cmd == "assets":
        from .assets import main as assets_main
        assets_main()
    elif a.cmd == "window":
        from .window import run
        run(top=a.top, borderless=None if not a.windowed else False)
    elif a.cmd == "face":
        from .face.app import bench, run as face_run
        if a.bench:
            print(json.dumps(bench(a.bench, a.out), indent=1))
        else:
            face_run(top=a.top, borderless=None if not a.windowed else False)
    elif a.cmd == "voice":
        from .voice import run as voice_run
        voice_run(a.test)
    elif a.cmd == "say":
        import uuid
        from .bus import ensure_running, post
        from .events import make
        if not ensure_running():
            sys.exit("bus not running and could not be started")
        ev = make("say", "cli", text=a.text, utt_id=f"c{uuid.uuid4().hex[:8]}")
        if a.emotion:
            ev["emotion"] = a.emotion
        print(post("/event", ev))
    elif a.cmd == "render":
        import time
        from pathlib import Path
        from .look import Look
        from .window import render_still
        look = Look()
        now = time.time()
        if a.mouth:
            look.mouth(a.mouth, now)
        if a.caption:
            look.caption(a.caption, 10, now)
        snap = {"state": a.state, "emotion": a.emotion, "speaking": "u" if a.mouth else None}
        render_still(snap, Path(a.out), now, look)
        print(a.out)
    elif a.cmd == "send":
        from .bus import ensure_running, post
        from .events import make
        key = {"state": "state", "emotion": "emotion", "caption": "text", "say": "text", "summary": "text",
               "mute": "muted", "notify": "kind"}.get(a.type)
        fields = {}
        if key:
            v = a.value
            fields[key] = (v.lower() in ("1", "true", "on")) if key == "muted" else v
        if a.type == "say":
            fields["utt_id"] = "cli"
        if a.ttl:
            fields["ttl_ms"] = a.ttl
        if not ensure_running():
            sys.exit("bus not running and could not be started")
        print(post("/event", make(a.type, "cli", **fields)))


if __name__ == "__main__":
    main()
