"""`synth robot`: Godot discovery and command line, no Godot needed."""
from pathlib import Path

from synth.robot import GLB, PROJECT, argv, godot_exe


def test_godot_exe_prefers_config_then_env_then_console_build(tmp_path):
    assert godot_exe({"godot": "C:/g/godot.exe"}, tmp_path, {}) == Path("C:/g/godot.exe")
    assert godot_exe({}, tmp_path, {"SYNTH_GODOT": "D:/godot.exe"}) == Path("D:/godot.exe")
    (tmp_path / "Godot_v4.8-stable_win64.exe").write_bytes(b"")
    assert godot_exe({}, tmp_path, {}).name == "Godot_v4.8-stable_win64.exe"
    (tmp_path / "Godot_v4.8-stable_win64_console.exe").write_bytes(b"")
    assert godot_exe({}, tmp_path, {}).name == "Godot_v4.8-stable_win64_console.exe"   # stdout reaches synth up
    assert godot_exe({}, tmp_path / "nowhere", {"PATH": ""}) is None


def test_argv_passes_user_args_after_double_dash(tmp_path):
    a = argv("g.exe", "x.glb", project=Path("p"), screenshot=str(tmp_path / "s.png"), bench=30, windowed=True, top=False,
             bus="ws://127.0.0.1:9000")
    assert a[:4] == ["g.exe", "--path", "p", "--"]
    assert "--glb=x.glb" in a and "--bench=30" in a and "--windowed" in a and "--no-top" in a and "--bus=ws://127.0.0.1:9000" in a
    assert any(s.startswith("--screenshot=") and s.endswith("s.png") for s in a)
    assert f"--glb={GLB}" in argv("g.exe") and str(PROJECT).endswith("robot")
    b = argv("g.exe", demo=True, state="thinking", gesture="wave", at=0.4)
    assert "--demo" in b and "--state=thinking" in b and "--gesture=wave" in b and "--at=0.4" in b
    assert "--at=0.5" not in argv("g.exe", at=0.5)                   # `at` only matters with a gesture
    assert "--scene=moon" in argv("g.exe", scene="moon")
    assert "--transcript=0" in argv("g.exe", transcript=False) and "--transcript" not in " ".join(argv("g.exe"))
    assert "--no-backplates" in argv("g.exe", backplates=False) and "--no-backplates" not in argv("g.exe")
    assert any(x.startswith("--backplates=") and x.endswith("backplates") for x in argv("g.exe"))
    assert "--fullscreen" in argv("g.exe", fullscreen=True) and "--fullscreen" not in argv("g.exe")
    assert "--size=1920x1080" in argv("g.exe", size="1920x1080") and not any(x.startswith("--size") for x in argv("g.exe"))
