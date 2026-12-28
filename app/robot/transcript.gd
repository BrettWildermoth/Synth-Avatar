## Transcript window (D40, phase 7 part 3): a second OS window from the robot process that shows the call as it
## happens — what Brett said (`heard`), what Synth said (`transcript` synth), what she put on screen (`transcript`
## screen, monospace), model switches (`model` from the core) and interruptions. Resizable with a title bar; Tab in the
## robot window shows / hides it; closing it hides it; position, size and shown/hidden are remembered in robot.json
## under `transcript`. Text is selectable (Ctrl-C or the right-click menu copies). The last MAX_LINES lines are kept.
## Needs display/window/subwindows/embed_subwindows=false (project.godot) so the Window is native, not embedded.
extends Window

const MAX_LINES := 400
const BG := Color(0.063, 0.075, 0.11)
const DIM := "#8a93a3"
const YOU := "#5ad7ff"
const SYNTH := "#eef2f8"

var text_box: RichTextLabel
var lines: Array[String] = []
var shown := true


func setup(c: Dictionary) -> void:
	title = "Synth transcript"
	min_size = Vector2i(320, 200)
	var sz: Array = c.get("size", [560, 420])
	size = Vector2i(int(sz[0]), int(sz[1]))
	if c.has("pos"):
		position = Vector2i(int(c["pos"][0]), int(c["pos"][1]))
	else:
		var main_pos := DisplayServer.window_get_position(0)
		var main_size := DisplayServer.window_get_size(0)
		position = Vector2i(main_pos.x + main_size.x + 12, main_pos.y)
	shown = bool(c.get("show", true))
	visible = shown
	always_on_top = bool(c.get("top", false))
	unresizable = false
	transient = false
	exclusive = false
	wrap_controls = false
	var bg := ColorRect.new()
	bg.color = BG
	bg.set_anchors_preset(Control.PRESET_FULL_RECT)
	add_child(bg)
	var margin := MarginContainer.new()
	margin.set_anchors_preset(Control.PRESET_FULL_RECT)
	for side in ["left", "right", "top", "bottom"]:
		margin.add_theme_constant_override("margin_" + side, 10)
	add_child(margin)
	text_box = RichTextLabel.new()
	text_box.bbcode_enabled = true
	text_box.scroll_following = true
	text_box.selection_enabled = true
	text_box.context_menu_enabled = true
	text_box.fit_content = false
	text_box.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	text_box.size_flags_vertical = Control.SIZE_EXPAND_FILL
	text_box.add_theme_font_size_override("normal_font_size", 15)
	text_box.add_theme_font_size_override("mono_font_size", 13)
	text_box.add_theme_color_override("default_color", Color(SYNTH))
	margin.add_child(text_box)
	close_requested.connect(func() -> void: set_shown(false))
	_append("[color=%s]%s  transcript window — Tab in the robot window hides and shows it[/color]" % [DIM, _clock()])


func set_shown(on: bool) -> void:
	shown = on
	visible = on


func toggle() -> void:
	set_shown(not shown)


## What robot.json remembers.
func state() -> Dictionary:
	return {"show": shown, "pos": [position.x, position.y], "size": [size.x, size.y], "top": always_on_top}


## One bus event -> a line (or nothing).
func add(ev: Dictionary) -> void:
	var t: String = ev.get("type", "")
	var stamp := _clock(float(ev.get("ts", 0.0)))
	match t:
		"heard":
			var who := "You"                                        # D49 B: the ears' voice match, when they had one
			var sp = ev.get("speaker")
			if sp is String:
				who = "Someone" if sp == "unknown" else String(sp).replace("-", " ").capitalize()
			_append("[color=%s]%s[/color]  [color=%s][b]%s[/b][/color]    %s" % [DIM, stamp, YOU, who, _esc(str(ev.get("text", "")))])
		"transcript":
			var role: String = ev.get("role", "")
			var body := _esc(str(ev.get("text", "")))
			if role == "synth":
				_append("[color=%s]%s[/color]  [b]Synth[/b]  %s" % [DIM, stamp, body])
			elif role == "screen":
				_append("[color=%s]%s  on screen:[/color]\n[code]%s[/code]" % [DIM, stamp, body])
			elif role == "note":                                   # the call core's notes (D49 C: enrolments, renames)
				_append("[color=%s]%s  (%s)[/color]" % [DIM, stamp, body])
		"model":
			if ev.get("source", "") == "core":
				_append("[color=%s]%s  model: %s (%s)[/color]" % [DIM, stamp, ev.get("name", ""), ev.get("reason", "")])
		"interrupt":
			_append("[color=%s]%s  (interrupted)[/color]" % [DIM, stamp])
		"presence":                                            # the eyes (D48): only changes reach this window
			if ev.get("present") == true:
				var away := float(ev.get("away_s", 0.0))
				var after := ""
				if away >= 90.0:
					after = " after %d min" % int(round(away / 60.0))
				elif away > 0.0:
					after = " after %d s" % int(round(away))
				_append("[color=%s]%s  (you are back%s)[/color]" % [DIM, stamp, after])
			elif ev.get("present") == false:
				_append("[color=%s]%s  (you have left the desk)[/color]" % [DIM, stamp])
		"state":
			if ev.get("state", "") == "error":
				_append("[color=#ff7777]%s  error: %s[/color]" % [stamp, _esc(str(ev.get("detail", "")))])


func _append(line: String) -> void:
	lines.append(line)
	if lines.size() > MAX_LINES:
		lines = lines.slice(lines.size() - MAX_LINES)
		text_box.clear()
		for l in lines:
			text_box.append_text(l + "\n")
	else:
		text_box.append_text(line + "\n")


func _input(e: InputEvent) -> void:
	if e is InputEventKey and e.pressed and e.keycode == KEY_C and e.ctrl_pressed and text_box.get_selected_text() != "":
		DisplayServer.clipboard_set(text_box.get_selected_text())
	elif e is InputEventKey and e.pressed and e.keycode == KEY_TAB:
		set_shown(false)


static func _esc(s: String) -> String:
	return s.replace("[", "[lb]")


static func _clock(ts: float = 0.0) -> String:
	var t := ts if ts > 0.0 else Time.get_unix_time_from_system()
	var d := Time.get_datetime_dict_from_unix_time(int(t) + _tz_offset())
	return "%02d:%02d:%02d" % [d["hour"], d["minute"], d["second"]]


static func _tz_offset() -> int:
	return int(Time.get_time_zone_from_system().get("bias", 0)) * 60
