"""Following the Windows default audio device (headphones plugged in, default switched in the sound settings).

PortAudio binds a stream to one device when it is opened and takes its device list as a snapshot when it initialises,
so a stream opened on "the default" stays on the old device and sounddevice cannot even see the new default. Here:

  default_endpoint("render" | "capture")  the id of the Windows default endpoint, asked from the MMDevice API directly
                                          (ctypes, 1.5 ms measured, no extra package); None when there is none / not Windows
  Follower                                polls it and says when a stream should be reopened: at once when idle, after
                                          `busy_s` when busy (a device that was unplugged never becomes idle)
  refresh_portaudio()                     re-initialise PortAudio so the next stream opens on the new default; every
                                          stream of this process must be closed first

Used by the voice (output) and the ears (mic) when no `device` is pinned in their config.
"""
from __future__ import annotations

import logging
import sys
import threading
from typing import Callable

log = logging.getLogger("synth.audiodev")
FLOWS = {"render": 0, "capture": 1}                               # EDataFlow
_tls = threading.local()


def default_endpoint(flow: str = "render") -> str | None:
    """Endpoint id string of the default device for the console role (what PortAudio's default follows at start)."""
    if sys.platform != "win32":
        return None
    try:
        return _default_endpoint(FLOWS[flow])
    except Exception as e:                                           # noqa: BLE001
        if not getattr(_tls, "warned", False):
            _tls.warned = True
            log.warning("default %s device not readable (%s); it will not be followed", flow, e)
        return None


def _default_endpoint(flow: int) -> str | None:
    import ctypes
    from ctypes import wintypes

    class GUID(ctypes.Structure):
        _fields_ = [("a", wintypes.DWORD), ("b", wintypes.WORD), ("c", wintypes.WORD), ("d", ctypes.c_ubyte * 8)]

    ole32 = ctypes.windll.ole32
    ole32.CLSIDFromString.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(GUID)]
    ole32.CoCreateInstance.argtypes = [ctypes.POINTER(GUID), ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(GUID),
                                       ctypes.POINTER(ctypes.c_void_p)]
    ole32.CoCreateInstance.restype = ctypes.c_long
    ole32.CoInitializeEx.argtypes = [ctypes.c_void_p, wintypes.DWORD]
    ole32.CoInitializeEx.restype = ctypes.c_long
    ole32.CoTaskMemFree.argtypes = [ctypes.c_void_p]
    ole32.CoTaskMemFree.restype = None

    def guid(s: str) -> GUID:
        g = GUID()
        if ole32.CLSIDFromString(s, ctypes.byref(g)) != 0:
            raise OSError(f"bad GUID {s}")
        return g

    def method(obj: ctypes.c_void_p, index: int, *argtypes):
        vtbl = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        return ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *argtypes)(vtbl[index])

    def release(obj: ctypes.c_void_p) -> None:
        method(obj, 2)(obj)                                          # IUnknown::Release

    if not getattr(_tls, "com", False):                              # once per thread; S_FALSE / changed mode are fine
        ole32.CoInitializeEx(None, 0)
        _tls.com = True
    enum = ctypes.c_void_p()
    hr = ole32.CoCreateInstance(ctypes.byref(guid("{BCDE0395-E52F-467C-8E3D-C4579291692E}")), None, 23,   # CLSCTX_ALL
                                ctypes.byref(guid("{A95664D2-9614-4F35-A746-DE8DB63617E6}")), ctypes.byref(enum))
    if hr != 0 or not enum:
        raise OSError(f"MMDeviceEnumerator 0x{hr & 0xFFFFFFFF:08X}")
    try:
        dev = ctypes.c_void_p()                                      # IMMDeviceEnumerator::GetDefaultAudioEndpoint
        hr = method(enum, 4, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p))(enum, flow, 0, ctypes.byref(dev))
        if hr != 0 or not dev:
            return None                                              # E_NOTFOUND: no device of that kind right now
        try:
            pid = ctypes.c_void_p()                                  # IMMDevice::GetId
            hr = method(dev, 5, ctypes.POINTER(ctypes.c_void_p))(dev, ctypes.byref(pid))
            if hr != 0 or not pid:
                raise OSError(f"IMMDevice.GetId 0x{hr & 0xFFFFFFFF:08X}")
            try:
                return ctypes.wstring_at(pid.value)
            finally:
                ole32.CoTaskMemFree(pid)
        finally:
            release(dev)
    finally:
        release(enum)


def refresh_portaudio() -> None:
    """Make sounddevice see the current devices and default. Close this process's streams before calling."""
    import sounddevice as sd
    try:
        sd._terminate()
    except Exception as e:                                           # noqa: BLE001
        log.debug("PortAudio terminate: %s", e)                    # already down: an _initialize() that failed
    sd._initialize()                                                 # left it so, and every refresh stopped here


def device_name(kind: str) -> str:
    """Name of sounddevice's default "output" / "input" device, for the log."""
    try:
        import sounddevice as sd
        return str(sd.query_devices(kind=kind)["name"])
    except Exception:                                                # noqa: BLE001
        return "?"


class Follower:
    """When to reopen a stream that was opened on the default device.

    `due(now, busy)` is cheap to call every loop: it asks Windows at most every `every` s and returns the new endpoint
    id when the stream should be reopened now, else None. The caller reopens and calls `done(id)`; if reopening
    fails it does not, and `due` offers the same id again on the next poll. `have_stream=False` (the last reopen
    failed) asks for a reopen even on the endpoint already recorded."""

    def __init__(self, flow: str, endpoint_of: Callable[[], str | None] | None = None, every: float = 1.0,
                 busy_s: float = 3.0, enabled: bool = True):
        self.endpoint_of = endpoint_of or (lambda: default_endpoint(flow))
        self.every, self.busy_s, self.enabled = every, busy_s, enabled
        self.endpoint = self.endpoint_of() if enabled else None
        self._at = -1e9
        self._since: float | None = None                             # when the pending change was first seen

    def due(self, now: float, busy: bool = False, have_stream: bool = True) -> str | None:
        if not self.enabled or now - self._at < self.every:
            return None
        self._at = now
        cur = self.endpoint_of()
        if cur is None or (cur == self.endpoint and have_stream):
            self._since = None
            return None
        if self._since is None:
            self._since = now
        if busy and now - self._since < self.busy_s:
            return None
        return cur

    def done(self, endpoint: str) -> None:
        self.endpoint, self._since = endpoint, None
