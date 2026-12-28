"""D41: quiet hours and the long-idle nap (the Keeper with a fixed clock, no bus) + one round trip through the bus."""
import asyncio
import json
import time
from datetime import datetime
from types import SimpleNamespace

from websockets.asyncio.client import connect

from synth.events import validate
from synth.quiet import Keeper
from test_bus import bus  # noqa: F401  (the fixture)


def at(h: int, m: int = 0, day: int = 12) -> float:
    """Local wall time on 2026-12-<day> as unix seconds (the Keeper reads localtime)."""
    return time.mktime(datetime(2026, 12, day, h, m).timetuple())


def snap(state="idle", muted=False, ears_open=True):
    return SimpleNamespace(state=state, muted=muted, ears_open=ears_open)


def kinds(evs):
    return [(e["type"], e.get("state", e.get("muted", e.get("open")))) for e in evs]


def test_window_wraps_midnight_and_can_be_empty():
    k = Keeper({"from": "22:00", "to": "07:00"})
    assert k.in_window(at(23)) and k.in_window(at(3)) and k.in_window(at(22, 0))
    assert not k.in_window(at(7, 0)) and not k.in_window(at(12))
    assert Keeper({"from": "13:00", "to": "14:00"}).in_window(at(13, 30))
    assert not Keeper({"from": "09:00", "to": "09:00"}).in_window(at(9))
    assert not Keeper({"enabled": False}).in_window(at(23))


def test_enter_and_leave_quiet_hours():
    k = Keeper(now=at(21, 59))
    assert k.tick(at(21, 59), snap()) == []
    evs = k.tick(at(22), snap())
    assert kinds(evs) == [("mute", True), ("listen", False), ("state", "sleeping")] and k.asleep == "quiet"
    assert all(validate(e) is None and e["source"] == "bus" and e["by"] == "quiet" for e in evs)
    assert k.tick(at(23), snap("sleeping", True, False)) == []       # nothing more while inside
    # a hook state in the night is turned into sleeping; detail kept
    f = k.filter({"type": "state", "state": "working", "detail": "Bash", "source": "hook"})
    assert f["state"] == "sleeping" and f["detail"] == "Bash"
    evs = k.tick(at(7, 0), snap("sleeping", True, False))
    assert kinds(evs) == [("mute", False), ("listen", True), ("state", "idle")] and k.asleep is None


def test_a_hand_mute_before_the_window_stays_muted_after():
    k = Keeper(now=at(21))
    k.observe({"type": "mute", "muted": True, "source": "cli"}, snap(muted=True), at(21))
    evs = k.tick(at(22), snap(muted=True))
    assert kinds(evs)[0] == ("mute", True)
    evs = k.tick(at(7), snap("sleeping", True, False))
    assert kinds(evs) == [("listen", True), ("state", "idle")]      # no unmute: it was Brett's


def test_brett_wakes_her_in_the_night_with_a_tap_and_stays_awake():
    k = Keeper(now=at(21))
    k.tick(at(23), snap())
    evs = k.observe({"type": "listen", "open": True, "source": "core"}, snap("sleeping", True, True), at(23, 5))
    assert kinds(evs) == [("mute", False), ("state", "idle")] and k.asleep is None
    assert k.tick(at(23, 6), snap()) == []                           # awake until the window ends ...
    assert k.tick(at(2), snap()) == []
    assert k.tick(at(8), snap()) == []
    evs = k.tick(at(22, 0, day=13), snap())                          # ... and the next night it starts again
    assert kinds(evs)[-1] == ("state", "sleeping")
    # a `heard` wakes her too (the core's thinking state follows, so no idle from here)
    evs = k.observe({"type": "heard", "text": "hey", "utt_id": "h1", "source": "core"}, snap("sleeping", True, False), at(23, 0, day=13))
    assert kinds(evs) == [("mute", False), ("listen", True)]
    assert k.filter({"type": "state", "state": "thinking", "source": "core"})["state"] == "thinking"


def test_quiet_event_disables_and_reenables_the_schedule():
    k = Keeper(now=at(21))
    k.tick(at(23), snap())
    evs = k.observe({"type": "quiet", "on": False, "source": "cli"}, snap("sleeping", True, False), at(23, 1))
    assert kinds(evs) == [("mute", False), ("listen", True), ("state", "idle")] and not k.enabled
    assert k.tick(at(23, 2), snap()) == []
    k.observe({"type": "quiet", "on": True, "source": "cli"}, snap(), at(23, 3))
    assert kinds(k.tick(at(23, 4), snap()))[-1] == ("state", "sleeping")


def test_long_idle_nap_and_wake():
    k = Keeper({"idle_minutes": 20}, now=at(10))
    assert k.tick(at(10, 19), snap()) == []
    assert kinds(k.tick(at(10, 20), snap())) == [("state", "sleeping")] and k.asleep == "nap"
    assert k.tick(at(10, 25), snap("sleeping")) == []
    evs = k.observe({"type": "say", "text": "hi", "utt_id": "u", "source": "mcp"}, snap("sleeping"), at(10, 30))
    assert kinds(evs) == [("state", "idle")] and k.asleep is None
    assert k.tick(at(10, 49), snap()) == []
    assert kinds(k.tick(at(10, 50), snap())) == [("state", "sleeping")]
    evs = k.observe({"type": "state", "state": "working", "source": "hook"}, snap("working"), at(10, 51))
    assert evs == [] and not k.napping                               # a state of its own wakes her without an idle
    assert k.tick(at(11, 10), snap("working")) == []                 # not idle: no nap while Claude Code works
    assert kinds(k.tick(at(11, 11), snap("idle"))) == [("state", "sleeping")]


async def test_quiet_off_round_trip_through_the_bus(bus):
    bus.keeper.enabled = True
    async with connect(f"ws://127.0.0.1:{bus.port}") as ws:
        s = json.loads(await asyncio.wait_for(ws.recv(), 2))
        assert s["type"] == "snapshot" and s["quiet_hours"] is True and s["asleep"] is None
        await ws.send(json.dumps({"v": 0, "type": "quiet", "ts": 0, "source": "cli", "on": False}))
        await asyncio.sleep(0.1)
    assert bus.keeper.enabled is False and bus.snapshot.quiet_hours is False


def test_away_from_the_desk_naps_her_and_coming_back_wakes_her():
    """D48: the eyes' presence. Away 5 min -> nap; back -> idle; at the desk, heartbeats keep the idle nap away."""
    k = Keeper({"idle_minutes": 20, "away_minutes": 5}, now=at(10))
    assert k.observe({"type": "presence", "present": False, "since": at(10, 1), "source": "core"}, snap(), at(10, 1)) == []
    assert k.tick(at(10, 5), snap()) == []
    assert kinds(k.tick(at(10, 6), snap())) == [("state", "sleeping")] and k.asleep == "nap"
    evs = k.observe({"type": "presence", "present": True, "since": at(10, 8), "away_s": 420, "source": "core"},
                    snap("sleeping"), at(10, 8))
    assert kinds(evs) == [("state", "idle")] and k.asleep is None
    k.observe({"type": "presence", "present": True, "since": at(10, 8), "source": "core"}, snap(), at(10, 30))
    assert k.tick(at(10, 40), snap()) == []                                     # 10 min since the last heartbeat
    assert kinds(k.tick(at(10, 51), snap())) == [("state", "sleeping")]         # ... 21 min: the idle nap as before
