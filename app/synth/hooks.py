"""Claude Code hook payloads -> bus events (docs/01-design-spec.md section 3.5).

Claude Code POSTs each hook's JSON (the same object a command hook gets on stdin) to the bus at /hook; this module is
the pure mapping so it can be unit-tested with fixtures. Unknown hook events map to nothing.

  SessionStart      -> session start, state idle
  UserPromptSubmit  -> state thinking
  PreToolUse        -> state working   (detail = tool name)
  PostToolUse       -> state thinking
  Stop              -> state idle, summary (first sentence of last_assistant_message, code / paths stripped)
  SubagentStop      -> nothing (the parent session is still working)
  Notification      -> notify kind=notification_type (permission_prompt, idle_prompt, ...)
  SessionEnd        -> session end, state idle
"""
from __future__ import annotations

import re

from .events import make

SUMMARY_MAX = 160
_FENCE = re.compile(r"```.*?```", re.S)
_INLINE = re.compile(r"`[^`]*`")
_PATH = re.compile(r"(?:[A-Za-z]:\\|/|\.{1,2}/)?(?:[\w.-]+[\\/])+[\w.-]+")       # a/b/c.py, C:\x\y, ./z
_MD = re.compile(r"[*_#>]+")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s")


def summary(text: str | None) -> str | None:
    """First spoken-friendly sentence of a reply, or None if nothing is left after stripping."""
    if not text:
        return None
    t = _FENCE.sub(" ", text)
    t = _INLINE.sub(" ", t)
    t = _PATH.sub(" ", t)
    t = _MD.sub("", t)
    t = re.sub(r"\s+", " ", t).strip()
    if not t:
        return None
    first = _SENTENCE_END.split(t, 1)[0].strip()
    if len(first) > SUMMARY_MAX:
        first = first[:SUMMARY_MAX].rsplit(" ", 1)[0] + "…"
    return first or None


def to_events(payload: dict) -> list[dict]:
    name = payload.get("hook_event_name")
    sid = payload.get("session_id")
    ev = lambda type, **f: make(type, "hook", session_id=sid, **f)  # noqa: E731
    if name == "SessionStart":
        return [ev("session", phase="start", detail=payload.get("source")), ev("state", state="idle")]
    if name == "UserPromptSubmit":
        return [ev("state", state="thinking")]
    if name == "PreToolUse":
        return [ev("state", state="working", detail=payload.get("tool_name"))]
    if name == "PostToolUse":
        return [ev("state", state="thinking", detail=payload.get("tool_name"))]
    if name == "Stop":
        out = [ev("state", state="idle")]
        s = summary(payload.get("last_assistant_message"))
        if s:
            out.append(ev("summary", text=s))
        return out
    if name == "Notification":
        return [ev("notify", kind=payload.get("notification_type", "unknown"), text=payload.get("message"))]
    if name == "SessionEnd":
        return [ev("session", phase="end", detail=payload.get("reason")), ev("state", state="idle")]
    return []
