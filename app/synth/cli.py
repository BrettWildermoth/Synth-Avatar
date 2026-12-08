"""`synth` command: bus | console | mcp | send | status."""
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
    sub.add_parser("console", help="console display: print every event")
    sub.add_parser("mcp", help="MCP server for Claude Code (stdio); starts the bus if needed")
    sub.add_parser("status", help="print the bus snapshot")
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
            asyncio.run(run())
        except KeyboardInterrupt:
            pass
    elif a.cmd == "mcp":
        from .mcp_server import main as mcp_main
        mcp_main()
    elif a.cmd == "status":
        from .bus import status
        print(json.dumps(status(), indent=1))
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
