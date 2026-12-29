"""The event bus (D9): one WebSocket hub on 127.0.0.1, plus a plain-HTTP ingest port for hooks and one-shot clients.

  ws://127.0.0.1:8765          every client may publish; each event is validated, applied to the snapshot and
                               broadcast to every *other* client. New clients get a `snapshot` event first.
  http://127.0.0.1:8766/hook   POST a Claude Code hook payload -> synth.hooks.to_events -> publish
  http://127.0.0.1:8766/event  POST one event
  http://127.0.0.1:8766/status GET the snapshot (what the MCP get_status tool returns)
  http://127.0.0.1:8766/stop   POST: the bus exits (`synth bus --stop`; the services reconnect to the next one)

Runs as its own process (`synth bus`); `ensure_running()` spawns it detached if the port is closed (D21).
Keeps quiet hours and the long-idle nap (synth.quiet, D41): a clock task every TICK_S, the Keeper's events go out as
source bus with `by: quiet`.
Keeps the attention mode (synth.attention, D47): a press or a wake-phrase `heard` -> `mode active`, 30 s without a
prompt -> `mode idle`; a `dance` from the music listener is dropped unless he has been idle 30 s.
The eyes' `presence` (D48): leaving the desk -> idle at once; coming back changes nothing until he speaks.
"""
from __future__ import annotations

import asyncio
import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import websockets
from websockets.asyncio.server import ServerConnection, serve

from . import hooks
from .attention import Attention
from .events import Snapshot, make, validate
from .quiet import Keeper, config as quiet_config

HOST = "127.0.0.1"
PORT = int(os.environ.get("SYNTH_BUS_PORT", "8765"))
HTTP_PORT = PORT + 1
TICK_S = 5.0                                     # quiet-hours / nap clock
ATTN_TICK_S = 1.0                                # attention clock (D47): active -> idle after active_s
log = logging.getLogger("synth.bus")
LOG_DIR = Path.home() / ".synth" / "logs"


def log_to_file(path: Path | None = None) -> Path:
    """The detached bus has no console (stdout is DEVNULL): keep its log in ~/.synth/logs/bus.log, 1 MB x 3. Added
    after the window showed "bus not connected" for minutes (2026-12-29) and nothing was left to read."""
    path = path or LOG_DIR / "bus.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    h = RotatingFileHandler(path, maxBytes=1 << 20, backupCount=3, encoding="utf-8")
    h.setFormatter(logging.Formatter("%(asctime)s %(name)s %(message)s"))
    logging.getLogger().addHandler(h)
    return path


class Bus:
    def __init__(self, host: str = HOST, port: int = PORT, http_port: int = HTTP_PORT, quiet: dict | None = None):
        self.host, self.port, self.http_port = host, port, http_port
        cfg = quiet_config() if quiet is None else quiet
        self.keeper = Keeper(cfg)
        self.attention = Attention(cfg)                    # active / idle + the music-dance gate (D47)
        self.clients: set[ServerConnection] = set()
        self.snapshot = Snapshot()
        self.loop: asyncio.AbstractEventLoop | None = None
        self._revert: asyncio.TimerHandle | None = None
        self.n_events = 0

    # -- publishing ----------------------------------------------------------------------------------------------
    async def publish(self, ev: dict, sender: ServerConnection | None = None) -> None:
        err = validate(ev)
        if err:
            log.warning("dropped event: %s (%s)", err, ev)
            if sender is not None:
                await sender.send(json.dumps(make("error", "bus", error=err)))
            return
        ev.setdefault("ts", time.time())
        if ev["type"] == "dance" and ev.get("source") == "beat" and float(ev.get("seconds", 16)) > 0:
            was = self.attention.dance_ok                   # the music listener may only dance him when idle (D47)
            ok = self.attention.allows_dance(ev["ts"], self.snapshot)
            if ok != was:
                log.info("music dances %s (%s)", "allowed" if ok else "held", self.attention.why(ev["ts"], self.snapshot))
            if not ok:
                return
        ev = self.keeper.filter(ev)
        self.snapshot.apply(ev)
        self.n_events += 1
        if ev["type"] == "state":
            self._schedule_revert(ev.get("ttl_ms"))
        data = json.dumps(ev)
        dead = []
        for c in self.clients:
            if c is sender:
                continue
            try:
                await c.send(data)
            except websockets.ConnectionClosed:
                dead.append(c)
        for c in dead:
            self.clients.discard(c)
        for extra in self.keeper.observe(ev, self.snapshot):
            await self.publish(extra)
        for extra in self.attention.observe(ev, self.snapshot):
            await self.publish(extra)
        self._sync_keeper()

    def _sync_keeper(self) -> None:
        self.snapshot.quiet_hours = self.keeper.enabled
        self.snapshot.asleep = self.keeper.asleep

    async def _clock(self) -> None:
        n = 0
        while True:
            await asyncio.sleep(ATTN_TICK_S)
            n += 1
            try:
                for ev in self.attention.tick(time.time(), self.snapshot):
                    await self.publish(ev)
                if n % max(1, round(TICK_S / ATTN_TICK_S)) == 0:
                    for ev in self.keeper.tick(time.time(), self.snapshot):
                        await self.publish(ev)
                    self._sync_keeper()
            except Exception:                                    # noqa: BLE001 - one bad tick must not stop the clock
                log.exception("clock tick failed")

    def publish_threadsafe(self, ev: dict) -> None:
        assert self.loop is not None
        self.loop.call_soon_threadsafe(lambda: asyncio.ensure_future(self.publish(ev)))

    def _schedule_revert(self, ttl_ms) -> None:
        """set_state(state, duration_ms): back to idle when the duration ends, unless another state arrived."""
        if self._revert:
            self._revert.cancel()
            self._revert = None
        if ttl_ms:
            self._revert = self.loop.call_later(
                ttl_ms / 1000, lambda: asyncio.ensure_future(self.publish(make("state", "bus", state="idle"))))

    # -- websocket side ----------------------------------------------------------------------------------------------
    async def handler(self, ws: ServerConnection) -> None:
        self.clients.add(ws)
        self.snapshot.clients = len(self.clients)
        log.info("client connected (%d)", len(self.clients))
        try:
            await ws.send(json.dumps(self.snapshot.event()))
            async for raw in ws:
                try:
                    ev = json.loads(raw)
                except ValueError:
                    await ws.send(json.dumps(make("error", "bus", error="not JSON")))
                    continue
                await self.publish(ev, sender=ws)
        except websockets.ConnectionClosed:
            pass
        except Exception:                                        # noqa: BLE001 - logged, not a silent drop
            log.exception("client handler failed")
        finally:
            self.clients.discard(ws)
            self.snapshot.clients = len(self.clients)
            log.info("client left (%d)", len(self.clients))

    # -- http side ---------------------------------------------------------------------------------------------------
    def _http_server(self) -> ThreadingHTTPServer:
        bus = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):          # quiet
                pass

            def _reply(self, code: int, body: bytes = b"", ctype="application/json"):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if body:
                    self.wfile.write(body)

            def do_GET(self):
                if self.path == "/status":
                    self._reply(200, json.dumps(bus.snapshot.current()).encode())
                else:
                    self._reply(404)

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                try:
                    payload = json.loads(self.rfile.read(n) or b"{}")
                except ValueError:
                    return self._reply(400, b'{"error":"not JSON"}')
                if self.path == "/hook":
                    for ev in hooks.to_events(payload):
                        bus.publish_threadsafe(ev)
                    return self._reply(204)
                if self.path == "/stop":
                    self._reply(204)
                    log.info("stop requested over http")
                    threading.Timer(0.2, lambda: os._exit(0)).start()
                    return
                if self.path == "/event":
                    err = validate(payload)
                    if err:
                        return self._reply(400, json.dumps({"error": err}).encode())
                    bus.publish_threadsafe(payload)
                    return self._reply(204)
                self._reply(404)

        return ThreadingHTTPServer((self.host, self.http_port), H)

    async def serve(self) -> None:
        self.loop = asyncio.get_running_loop()
        httpd = self._http_server()
        threading.Thread(target=httpd.serve_forever, daemon=True, name="synth-http").start()
        clock = asyncio.create_task(self._clock())
        async with serve(self.handler, self.host, self.port, max_size=1 << 20) as server:
            log.info("bus on ws://%s:%d, http://%s:%d", self.host, self.port, self.host, self.http_port)
            try:
                await server.serve_forever()
            finally:
                clock.cancel()


# -- helpers for one-shot clients (MCP server, CLI) --------------------------------------------------------------------
def port_open(port: int = PORT, host: str = HOST, timeout: float = 0.2) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def stop(port: int = PORT, timeout: float = 5.0) -> bool:
    """Ask a running bus to exit (POST /stop); True once the port is closed. False if none was running."""
    if not port_open(port):
        return False
    try:
        post("/stop", {}, http_port=port + 1)
    except OSError:
        pass
    t0 = time.time()
    while time.time() - t0 < timeout:
        if not port_open(port):
            return True
        time.sleep(0.1)
    return False


def ensure_running(port: int = PORT, timeout: float = 5.0) -> bool:
    """Start a detached `synth bus` if nothing is listening. Returns True once the port answers."""
    if port_open(port):
        return True
    flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    subprocess.Popen([sys.executable, "-m", "synth.cli", "bus"], creationflags=flags, close_fds=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    t0 = time.time()
    while time.time() - t0 < timeout:
        if port_open(port):
            return True
        time.sleep(0.05)
    return False


def post(path: str, payload: dict, http_port: int = HTTP_PORT, timeout: float = 1.0) -> int:
    req = urllib.request.Request(f"http://{HOST}:{http_port}{path}", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status


def status(http_port: int = HTTP_PORT, timeout: float = 1.0) -> dict:
    with urllib.request.urlopen(f"http://{HOST}:{http_port}/status", timeout=timeout) as r:
        return json.loads(r.read())
