"""MCP server for Claude Code (D10): speak, set_state, show_caption, dance, set_scene, set_model, set_mute, get_status. stdio.

Registered in .mcp.json at the repo root. Makes sure the bus is running, then publishes over the bus's HTTP port
(no persistent connection to look after). `speak` returns at once: it publishes a `say` request; the core (phase 3)
turns that into audio and speech/mouth events.
"""
from __future__ import annotations

import logging
import uuid

import anyio
from mcp.server.mcpserver import MCPServer

from . import bus
from .events import EMOTIONS, MODELS, SCENES, STATES, make
from .styles import dances

log = logging.getLogger("synth.mcp")
server = MCPServer(
    "synth",
    instructions=("Synth is the avatar on Brett's monitor. Use speak for short, natural spoken status lines only "
                  "(one sentence, no code, paths or lists). The avatar's state follows your work automatically; "
                  "set_state only for something the hooks can't see."),
)


async def _publish(ev: dict) -> str:
    try:
        await anyio.to_thread.run_sync(bus.post, "/event", ev)
        return "ok"
    except OSError as e:
        return f"bus not reachable: {e}"


@server.tool()
async def speak(text: str, emotion: str | None = None) -> str:
    """Say a short line aloud through the avatar (one natural sentence; no code, paths or markdown).
    emotion: optional neutral | happy | puzzled | concerned."""
    if emotion is not None and emotion not in EMOTIONS:
        return f"unknown emotion {emotion!r}; use one of {', '.join(EMOTIONS)}"
    ev = make("say", "mcp", text=text.strip(), utt_id=f"m{uuid.uuid4().hex[:8]}")
    if emotion:
        ev["emotion"] = emotion
    return await _publish(ev)


@server.tool()
async def set_state(state: str, duration_ms: int | None = None) -> str:
    """Set the avatar's state (idle, listening, thinking, working, speaking, happy, puzzled, concerned, error,
    sleeping). With duration_ms it reverts to idle afterwards."""
    if state not in STATES:
        return f"unknown state {state!r}; use one of {', '.join(STATES)}"
    ev = make("state", "mcp", state=state)
    if duration_ms:
        ev["ttl_ms"] = int(duration_ms)
    return await _publish(ev)


@server.tool()
async def show_caption(text: str, duration_ms: int = 5000) -> str:
    """Show a short caption under the avatar for duration_ms (default 5 s)."""
    return await _publish(make("caption", "mcp", text=text.strip(), ttl_ms=int(duration_ms)))


@server.tool()
async def dance(seconds: float = 16.0, bpm: float = 120.0, style: str = "") -> str:
    """Make the avatar dance for `seconds` (0 stops) at `bpm` beats per minute (40..240). Use it when Brett asks
    Synth to dance or celebrate. `style` picks the dance: dance (the robot dance), twist, groove, jacks, sidestep,
    sway, charleston, chicken, macarena, russian, conductor, drums, twists, jog, squats; leave it empty and the music
    listener picks one that suits what is playing."""
    if not 40 <= bpm <= 240:
        return "bpm must be 40..240"
    if style and style not in dances():
        return f"unknown style {style!r}: one of {', '.join(dances())}"
    extra = {"style": style} if style else {}
    return await _publish(make("dance", "mcp", seconds=max(0.0, float(seconds)), bpm=float(bpm), **extra))


@server.tool()
async def set_scene(name: str) -> str:
    """Change the location around the avatar: studio, moon, beach, city, office, factory or disco."""
    if name not in SCENES:
        return f"unknown scene {name!r}; use one of {', '.join(SCENES)}"
    return await _publish(make("scene", "mcp", name=name))


@server.tool()
async def set_model(name: str) -> str:
    """Switch the call-mode model Synth answers with: haiku (fast, default), sonnet or opus (strongest)."""
    if name not in MODELS:
        return f"unknown model {name!r}; use one of {', '.join(MODELS)}"
    return await _publish(make("model", "mcp", name=name))


@server.tool()
async def set_mute(muted: bool) -> str:
    """Mute or unmute the avatar's voice."""
    return await _publish(make("mute", "mcp", muted=bool(muted)))


@server.tool()
async def get_status() -> dict:
    """Current avatar state, emotion, mute flag, whether it is speaking, and how many displays are connected."""
    try:
        return await anyio.to_thread.run_sync(bus.status)
    except OSError as e:
        return {"error": f"bus not reachable: {e}"}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(name)s %(levelname)s %(message)s")   # stderr; stdout is MCP
    if not bus.ensure_running():
        log.warning("could not start the bus; tools will report 'bus not reachable'")
    server.run(transport="stdio")
