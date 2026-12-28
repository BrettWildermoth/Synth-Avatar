"""Console display: subscribes to the bus and prints every event, one line each, plus the snapshot on connect.

  synth console                 reconnects every 2 s if the bus is away.
  synth console --transcript    call-mode view: You / Synth / on-screen detail only.
"""
from __future__ import annotations

import asyncio
import json
import time

import websockets
from websockets.asyncio.client import connect

from .bus import HOST, PORT

PIPING = {"idle": "cyan pulse", "listening": "cyan bright", "thinking": "chase", "working": "chase fast",
          "speaking": "steady", "error": "red", "sleeping": "dim"}


def fmt(ev: dict) -> str:
    t = ev.get("type")
    ts = time.strftime("%H:%M:%S", time.localtime(ev.get("ts", time.time())))
    src = ev.get("source", "?")
    if t == "snapshot":
        extra = f"  muted" if ev.get("muted") else ""
        return (f"{ts} [bus] snapshot: state={ev['state']} emotion={ev['emotion']} clients={ev.get('clients')}"
                f"{extra}  speaking={ev.get('speaking')}")
    if t == "state":
        d = f" ({ev['detail']})" if ev.get("detail") else ""
        ttl = f" for {ev['ttl_ms']} ms" if ev.get("ttl_ms") else ""
        return f"{ts} [{src}] STATE {ev['state'].upper()}{d}{ttl}   piping: {PIPING.get(ev['state'], 'tint')}"
    if t == "say":
        em = f" [{ev['emotion']}]" if ev.get("emotion") else ""
        return f"{ts} [{src}] SAY{em}: {ev['text']!r}"
    if t == "summary":
        return f"{ts} [{src}] summary: {ev['text']!r}"
    if t == "caption":
        return f"{ts} [{src}] caption: {ev['text']!r} ({ev.get('ttl_ms')} ms)"
    if t == "notify":
        return f"{ts} [{src}] NOTIFY {ev['kind']}: {ev.get('text')!r}"
    if t == "session":
        return f"{ts} [{src}] session {ev['phase']} {ev.get('session_id', '')[:8]} {ev.get('detail') or ''}"
    if t == "mouth":
        return f"{ts} [{src}] mouth {ev['level']:.2f}"
    if t == "heard":
        who = f" [{ev['speaker']}]" if ev.get("speaker") else ""
        return f"{ts} [{src}] HEARD{who} ({ev.get('ms', 0):.0f} ms): {ev['text']!r}"
    if t == "transcript":
        return f"{ts} [{src}] {ev['role']}: {ev['text']!r}"
    if t == "interrupt":
        return f"{ts} [{src}] INTERRUPT"
    if t == "presence":
        p = ev.get("present")
        who = "at the desk" if p else ("away" if p is False else "camera off")
        if p and ev.get("who"):
            who += f" ({ev['who']})"
        back = f" (after {ev['away_s']:.0f} s away)" if ev.get("away_s") else ""
        return f"{ts} [{src}] PRESENCE {who}{back}"
    rest = {k: v for k, v in ev.items() if k not in ("v", "type", "ts", "source")}
    return f"{ts} [{src}] {t} {json.dumps(rest)}"


def transcript_line(ev: dict) -> str | None:
    """Call-mode transcript: what Brett said, what Synth said, and what she put on screen. None for anything else."""
    t = ev.get("type")
    ts = time.strftime("%H:%M:%S", time.localtime(ev.get("ts", time.time())))
    if t == "heard":
        from .call import speaker_label
        return f"{ts}  {speaker_label(ev.get('speaker')) + ':':<7}{ev['text']}"
    if t == "transcript" and ev.get("role") == "synth":
        return f"{ts}  Synth: {ev['text']}"
    if t == "transcript" and ev.get("role") == "screen":
        body = "\n".join("         " + line for line in ev["text"].splitlines())
        return f"{ts}  [on screen]\n{body}"
    if t == "transcript" and ev.get("role") == "note":              # the core's notes (D49 C: enrolments, renames)
        return f"{ts}  ({ev['text']})"
    if t == "interrupt":
        return f"{ts}  (interrupted)"
    if t == "model" and ev.get("source") == "core":
        return f"{ts}  (model: {ev['name']}, {ev.get('reason', '')})"
    if t == "state" and ev.get("state") == "error":
        return f"{ts}  (error: {ev.get('detail') or ''})"
    return None


async def run(host: str = HOST, port: int = PORT, transcript: bool = False) -> None:
    uri = f"ws://{host}:{port}"
    while True:
        try:
            async with connect(uri) as ws:
                print(f"-- connected to {uri}", flush=True)
                async for raw in ws:
                    ev = json.loads(raw)
                    if ev.get("type") == "shutdown":
                        return
                    line = transcript_line(ev) if transcript else fmt(ev)
                    if line is not None:
                        print(line, flush=True)
        except (OSError, websockets.ConnectionClosed, websockets.InvalidHandshake) as e:
            print(f"-- bus not available ({e.__class__.__name__}); retrying", flush=True)
        await asyncio.sleep(2)
