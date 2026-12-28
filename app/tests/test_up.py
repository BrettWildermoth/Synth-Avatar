"""`synth up`: command assembly, log prefixing, restart-once, clean stop — all without the real services."""
import io
import sys

from synth.up import commands, prefix, run


def test_commands_cover_call_mode_and_skip():
    cmds = commands(exe="py")
    assert list(cmds) == ["robot", "voice", "call", "ears", "beat", "eyes", "transcript"]
    assert cmds["eyes"] == ["py", "-m", "synth.cli", "eyes"]
    assert cmds["robot"] == ["py", "-m", "synth.cli", "robot"]
    assert cmds["voice"] == ["py", "-m", "synth.cli", "voice"]
    assert cmds["transcript"] == ["py", "-m", "synth.cli", "console", "--transcript"]
    assert cmds["ears"][-1] == "ears" and cmds["ears"][0].replace("\\", "/").endswith("ears/.venv/Scripts/synth.exe")
    assert commands(skip=("transcript",), ears="E:/x/synth.exe", exe="py")["ears"] == ["E:/x/synth.exe", "ears"]
    assert "transcript" not in commands(skip=("transcript",), exe="py")


def test_prefix_leaves_transcript_bare():
    assert prefix("voice", "ready") == "[voice] ready"
    assert prefix("call", "up") == "[call ] up"
    assert prefix("transcript", "You: hi") == "You: hi"


def test_run_prefixes_output_and_restarts_once_on_error():
    out = io.StringIO()
    cmds = {"voice": [sys.executable, "-c", "print('hello'); raise SystemExit(3)"],
            "transcript": [sys.executable, "-c", "print('You: hi')"]}
    run(cmds, restarts=1, out=out, stop=lambda: None)
    lines = out.getvalue().splitlines()
    assert lines.count("[voice] hello") == 2                            # ran, restarted once, gave up
    assert lines.count("[voice] exited (3); restarting") == 1 and lines.count("[voice] exited (3)") == 1
    assert lines.count("You: hi") == 1 and "[transcript] exited (0)" in lines     # a clean exit is not restarted
    assert lines[-1] == "synth up: done"


def test_window_closing_stops_the_rest_cleanly(tmp_path):
    """Esc in a quit_on service (the avatar window) -> it exits 0 -> stop() -> the voice sees it and exits; the
    stubborn ears get killed."""
    flag = tmp_path / "shutdown"
    waits = f"import os,time\nwhile not os.path.exists({str(flag)!r}): time.sleep(0.05)\nprint('bye')"
    cmds = {"window": [sys.executable, "-c", "print('closing')"],
            "voice": [sys.executable, "-c", waits],
            "ears": [sys.executable, "-c", "import time; time.sleep(30)"]}
    out = io.StringIO()
    run(cmds, out=out, stop=lambda: flag.write_text("1"), grace=1.0, quit_on=("window",))
    text = out.getvalue()
    assert "window closed: stopping voice, ears" in text
    assert "[voice] bye" in text and "[voice] stopped" in text
    assert "[ears] killed after 1 s" in text and text.rstrip().endswith("synth up: done")


def test_run_reports_missing_executable():
    out = io.StringIO()
    run({"ears": ["Z:/nowhere/synth.exe", "ears"]}, out=out, stop=lambda: None)
    assert "not found" in out.getvalue() and "cd app/ears && uv sync" in out.getvalue()
