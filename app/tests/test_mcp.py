"""MCP tools: the bus is replaced by a recorder, and the server is also driven once over real stdio."""
import os
import sys

import pytest
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from synth import bus as busmod
from synth import mcp_server as m


@pytest.fixture
def sent(monkeypatch):
    out = []
    monkeypatch.setattr(busmod, "post", lambda path, ev, *a, **k: out.append((path, ev)) or 204)
    monkeypatch.setattr(busmod, "status", lambda *a, **k: {"state": "idle", "clients": 1})
    return out


async def test_tools_publish(sent):
    assert await m.speak("Build passed.", emotion="happy") == "ok"
    assert await m.speak("x", emotion="angry") != "ok"
    assert await m.set_state("thinking", duration_ms=500) == "ok"
    assert await m.set_state("dancing") != "ok"
    assert await m.show_caption("Flashing now") == "ok"
    assert await m.set_mute(True) == "ok"
    assert (await m.get_status())["state"] == "idle"
    types = [ev["type"] for _, ev in sent]
    assert types == ["say", "state", "caption", "mute"]
    say, state = sent[0][1], sent[1][1]
    assert say["text"] == "Build passed." and say["emotion"] == "happy" and say["utt_id"].startswith("m")
    assert state["ttl_ms"] == 500 and all(ev["source"] == "mcp" for _, ev in sent)


async def test_bus_unreachable_reports(monkeypatch):
    def boom(*a, **k):
        raise OSError("refused")
    monkeypatch.setattr(busmod, "post", boom)
    monkeypatch.setattr(busmod, "status", boom)
    assert (await m.speak("hi")).startswith("bus not reachable")
    assert "error" in await m.get_status()


async def test_stdio_lists_tools(monkeypatch):
    """Spawn the real server over stdio (bus auto-start disabled) and list its tools."""
    params = StdioServerParameters(command=sys.executable, args=["-m", "synth.cli", "mcp"],
                                   env={**os.environ, "SYNTH_BUS_PORT": "1"})   # port 1: nothing listens, spawn fails fast
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            names = sorted(t.name for t in (await s.list_tools()).tools)
            assert names == ["dance", "get_status", "set_model", "set_mute", "set_scene", "set_state", "show_caption", "speak"]
            res = await s.call_tool("set_state", {"state": "nope"})
            assert "unknown state" in res.content[0].text
