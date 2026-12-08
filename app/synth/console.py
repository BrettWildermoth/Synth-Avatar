"""Console display: subscribes to the bus and prints every event, one line each, plus the snapshot on connect.

  synth console            reconnects every 2 s if the bus is away.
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
    rest = {k: v for k, v in ev.items() if k not in ("v", "type", "ts", "source")}
    return f"{ts} [{src}] {t} {json.dumps(rest)}"


async def run(host: str = HOST, port: int = PORT) -> None:
    uri = f"ws://{host}:{port}"
    while True:
        try:
            async with connect(uri) as ws:
                print(f"-- connected to {uri}", flush=True)
                async for raw in ws:
                    print(fmt(json.loads(raw)), flush=True)
        except (OSError, websockets.ConnectionClosed, websockets.InvalidHandshake) as e:
            print(f"-- bus not available ({e.__class__.__name__}); retrying", flush=True)
        await asyncio.sleep(2)
