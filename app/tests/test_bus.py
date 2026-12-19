import asyncio
import json
import socket

import pytest
from websockets.asyncio.client import connect

from synth import bus as busmod
from synth.bus import Bus
from synth.events import make


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
async def bus():
    b = Bus(port=free_port(), http_port=free_port())
    task = asyncio.create_task(b.serve())
    for _ in range(100):
        if busmod.port_open(b.port) and busmod.port_open(b.http_port):
            break
        await asyncio.sleep(0.02)
    yield b
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass


async def recv(ws, timeout=2.0):
    return json.loads(await asyncio.wait_for(ws.recv(), timeout))


async def test_snapshot_then_broadcast(bus):
    async with connect(f"ws://127.0.0.1:{bus.port}") as a, connect(f"ws://127.0.0.1:{bus.port}") as b:
        snap_a, snap_b = await recv(a), await recv(b)
        assert snap_a["type"] == "snapshot" and snap_a["state"] == "idle"
        assert snap_b["clients"] == 2
        await a.send(json.dumps(make("state", "display", state="thinking")))
        ev = await recv(b)
        assert ev["type"] == "state" and ev["state"] == "thinking"
        assert bus.snapshot.state == "thinking"
        # sender does not get its own event back; an invalid one gets an error
        await a.send(json.dumps(make("state", "display", state="nope")))
        err = await recv(a)
        assert err["type"] == "error" and "unknown state" in err["error"]
        await a.send("not json")
        assert (await recv(a))["error"] == "not JSON"


async def test_http_hook_event_status(bus):
    async with connect(f"ws://127.0.0.1:{bus.port}") as d:
        await recv(d)
        payload = {"session_id": "s1", "hook_event_name": "PreToolUse", "tool_name": "Edit", "tool_input": {}}
        assert await asyncio.to_thread(busmod.post, "/hook", payload, bus.http_port) == 204
        ev = await recv(d)
        assert ev["type"] == "state" and ev["state"] == "working" and ev["detail"] == "Edit" and ev["source"] == "hook"
        assert await asyncio.to_thread(busmod.post, "/event", make("say", "mcp", text="Hi", utt_id="m1"), bus.http_port) == 204
        assert (await recv(d))["text"] == "Hi"
        with pytest.raises(Exception):
            await asyncio.to_thread(busmod.post, "/event", {"v": 0, "type": "state"}, bus.http_port)   # 400
        st = await asyncio.to_thread(busmod.status, bus.http_port)
        assert st["state"] == "working" and st["clients"] == 1 and st["session_id"] == "s1"


async def test_state_ttl_reverts_to_idle(bus):
    async with connect(f"ws://127.0.0.1:{bus.port}") as d:
        await recv(d)
        await asyncio.to_thread(busmod.post, "/event", make("state", "mcp", state="happy", ttl_ms=150), bus.http_port)
        assert (await recv(d))["state"] == "happy"
        ev = await recv(d)
        assert ev["state"] == "idle" and ev["source"] == "bus"
        # a new state inside the ttl cancels the revert
        await asyncio.to_thread(busmod.post, "/event", make("state", "mcp", state="happy", ttl_ms=150), bus.http_port)
        await recv(d)
        await asyncio.to_thread(busmod.post, "/event", make("state", "hook", state="working"), bus.http_port)
        assert (await recv(d))["state"] == "working"
        with pytest.raises(asyncio.TimeoutError):
            await recv(d, timeout=0.4)


async def test_stop_endpoint_is_accepted(bus, monkeypatch):
    """POST /stop replies 204 and schedules the exit (patched out here); stop() returns False with no bus."""
    import threading
    started = []
    monkeypatch.setattr(threading, "Timer", lambda *a, **k: started.append(a) or type("T", (), {"start": lambda s: None})())
    assert busmod.post("/stop", {}, http_port=bus.http_port) == 204
    await asyncio.sleep(0.05)
    assert started and started[0][0] == 0.2
    assert busmod.stop(port=free_port()) is False


async def test_music_dances_wait_for_idle_attention(bus):
    """D47: a `dance` from the music listener passes only in idle mode; a press makes him active and holds them."""
    bus.attention.dance_idle_s = 0.0
    async with connect(f"ws://127.0.0.1:{bus.port}") as a, connect(f"ws://127.0.0.1:{bus.port}") as b:
        assert (await recv(a))["mode"] == "idle" and (await recv(b))["type"] == "snapshot"
        await a.send(json.dumps(make("dance", "beat", seconds=4, bpm=120, style="twist")))
        assert (await recv(b))["type"] == "dance"                                     # idle: it passes
        await a.send(json.dumps(make("interrupt", "core")))                           # Brett presses to talk
        assert (await recv(b))["type"] == "interrupt"
        ev = await recv(b)
        assert ev["type"] == "mode" and ev["mode"] == "active" and bus.snapshot.mode == "active"
        await a.send(json.dumps(make("dance", "beat", seconds=4, bpm=120)))
        with pytest.raises(asyncio.TimeoutError):
            await recv(b, 0.3)                                                        # held
        await a.send(json.dumps(make("dance", "cli", seconds=4, bpm=120)))
        assert (await recv(b))["source"] == "cli"                                     # asked for: passes
        bus.attention.active_s = 0.0                                                  # "30 s" without a prompt
        ev = await recv(b, 2.5)
        assert ev["type"] == "mode" and ev["mode"] == "idle"
        await a.send(json.dumps(make("dance", "beat", seconds=4, bpm=120)))
        assert (await recv(b))["source"] == "beat"
        st = await asyncio.to_thread(busmod.status, bus.http_port)
        assert st["mode"] == "idle"
