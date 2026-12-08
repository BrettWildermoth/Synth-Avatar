from synth.hooks import summary, to_events

SID = "9f1c0c8e-0000-4000-8000-000000000001"


def hook(name, **f):
    return {"session_id": SID, "transcript_path": "C:/x/t.jsonl", "cwd": "C:/x", "hook_event_name": name, **f}


def types(evs):
    return [(e["type"], e.get("state") or e.get("phase") or e.get("kind") or e.get("text")) for e in evs]


def test_session_and_prompt():
    assert types(to_events(hook("SessionStart", source="startup"))) == [("session", "start"), ("state", "idle")]
    assert types(to_events(hook("UserPromptSubmit", prompt="hi"))) == [("state", "thinking")]
    assert types(to_events(hook("SessionEnd", reason="other"))) == [("session", "end"), ("state", "idle")]
    assert to_events(hook("SessionStart"))[0]["session_id"] == SID


def test_tools():
    ev = to_events(hook("PreToolUse", tool_name="Bash", tool_input={"command": "ls"}, tool_use_id="t1"))
    assert types(ev) == [("state", "working")] and ev[0]["detail"] == "Bash"
    assert types(to_events(hook("PostToolUse", tool_name="Bash", tool_response="x"))) == [("state", "thinking")]


def test_stop_summary_and_notify():
    ev = to_events(hook("Stop", stop_hook_active=False,
                        last_assistant_message="Build passed, flashing now. Next I'll check `uart_init()` in src/uart.c."))
    assert types(ev) == [("state", "idle"), ("summary", "Build passed, flashing now.")]
    assert types(to_events(hook("Stop", last_assistant_message="```c\nint x;\n```"))) == [("state", "idle")]
    ev = to_events(hook("Notification", notification_type="permission_prompt", message="Claude needs permission"))
    assert types(ev) == [("notify", "permission_prompt")] and ev[0]["text"] == "Claude needs permission"
    assert to_events(hook("SubagentStop")) == []
    assert to_events({"hook_event_name": "PreCompact"}) == []


def test_summary_strips():
    assert summary("**Done.** See `docs/01-design-spec.md` for details") == "Done."
    assert summary("Updated C:\\Source\\Home\\Avatar\\CLAUDE.md and ./tools/x.py, all tests pass!") == "Updated and , all tests pass!"
    assert summary("") is None and summary(None) is None
    long = "word " * 60
    s = summary(long)
    assert len(s) <= 161 and s.endswith("…")
