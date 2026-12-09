"""`synth up`: command assembly, log prefixing, restart-once, all without the real services."""
import io
import sys

from synth.up import commands, prefix, run


def test_commands_cover_call_mode_and_skip():
    cmds = commands(exe="py")
    assert list(cmds) == ["window", "voice", "call", "ears", "transcript"]
    assert cmds["voice"] == ["py", "-m", "synth.cli", "voice"]
    assert cmds["transcript"] == ["py", "-m", "synth.cli", "console", "--transcript"]
    assert cmds["ears"][-1] == "ears" and cmds["ears"][0].replace("\\", "/").endswith("ears/.venv/Scripts/synth.exe")
    assert commands(skip=("window", "transcript"), ears="E:/x/synth.exe", exe="py")["ears"] == ["E:/x/synth.exe", "ears"]
    assert "window" not in commands(skip=("window",), exe="py")


def test_prefix_leaves_transcript_bare():
    assert prefix("voice", "ready") == "[voice ] ready"
    assert prefix("window", "28 fps") == "[window] 28 fps"
    assert prefix("transcript", "You: hi") == "You: hi"


def test_run_prefixes_output_and_restarts_once():
    out = io.StringIO()
    cmds = {"voice": [sys.executable, "-c", "print('hello'); raise SystemExit(3)"],
            "transcript": [sys.executable, "-c", "print('You: hi')"]}
    run(cmds, restarts=1, out=out)
    lines = out.getvalue().splitlines()
    assert lines.count("[voice ] hello") == 2                           # ran, restarted once, gave up
    assert lines.count("[voice] exited (3); restarting") == 1 and lines.count("[voice] exited (3)") == 1
    assert lines.count("You: hi") == 2 and "[transcript] exited (0)" in lines


def test_run_reports_missing_executable():
    out = io.StringIO()
    run({"ears": ["Z:/nowhere/synth.exe", "ears"]}, out=out)
    assert "not found" in out.getvalue() and "uv sync" in out.getvalue()
