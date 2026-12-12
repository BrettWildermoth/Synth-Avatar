## Synth the robot: the avatar window (R2, D32). Builds the scene in code: the glb body (loaded at runtime with
## GLTFDocument, no editor import), a studio environment ("scene" preset, more to come: beach, moon, city, office,
## factory, disco), the screen face as a SubViewport texture on the `screen` mesh, status lights on the ear rings and
## chest lamp (Look), captions, the bus client. Keys as the earlier windows: Esc quits (synth up then stops the rest),
## T always-on-top, B border, drag to move. ~/.synth/robot.json: pos, top, borderless, glb, scene, camera.
## User args (after `--`): --glb=PATH  --bus=ws://host:port  --screenshot=PATH (write a PNG after 2 s and quit)
## --bench=N (print timings for N frames and quit).
extends Node3D

const Look = preload("res://look.gd")            # preloads: no editor class cache needed
const BusT = preload("res://bus.gd")
const FaceT = preload("res://face.gd")

const FACE_PX := Vector2i(660, 546)
const STATS_EVERY := 10.0

var cfg := {}
var bus
var face
var face_vp: SubViewport
var body: Node3D
var parts := {}                                  # name -> MeshInstance3D
var light_mats: Array[StandardMaterial3D] = []
var antenna_mat: StandardMaterial3D
var caption_label: Label
var caption_panel: PanelContainer
var status_label: Label
var cam: Camera3D
var t0 := 0.0
var drag_from := Vector2i(-1, -1)
var stats_t := 0.0
var stats_n := 0
var stats_ms := 0.0
var screenshot_path := ""
var bench_n := 0
var args := {}


func _ready() -> void:
	for a in OS.get_cmdline_user_args():
		var kv: PackedStringArray = a.trim_prefix("--").split("=", true, 1)
		args[kv[0]] = kv[1] if kv.size() > 1 else "1"
	cfg = _load_cfg()
	screenshot_path = args.get("screenshot", "")
	bench_n = int(args.get("bench", "0"))
	_window()
	_scene(cfg.get("scene", "studio"))
	_body(args.get("glb", cfg.get("glb", "")))
	_face()
	_ui()
	bus = BusT.new(args.get("bus", cfg.get("bus", "ws://127.0.0.1:8765")))
	t0 = Time.get_unix_time_from_system()
	stats_t = t0
	print("robot: ready (%d parts, %s)" % [parts.size(), DisplayServer.window_get_size()])


# -- setup --------------------------------------------------------------------------------------------------------
func _cfg_path() -> String:
	var home := OS.get_environment("USERPROFILE")
	if home == "":
		home = OS.get_environment("HOME")
	return home.path_join(".synth").path_join("robot.json")


func _load_cfg() -> Dictionary:
	var f := FileAccess.open(_cfg_path(), FileAccess.READ)
	if f == null:
		return {}
	var d = JSON.parse_string(f.get_as_text())
	return d if typeof(d) == TYPE_DICTIONARY else {}


func _save_cfg() -> void:
	var p := DisplayServer.window_get_position()
	cfg["pos"] = [p.x, p.y]
	cfg["top"] = DisplayServer.window_get_flag(DisplayServer.WINDOW_FLAG_ALWAYS_ON_TOP)
	cfg["borderless"] = DisplayServer.window_get_flag(DisplayServer.WINDOW_FLAG_BORDERLESS)
	DirAccess.make_dir_recursive_absolute(_cfg_path().get_base_dir())
	var f := FileAccess.open(_cfg_path(), FileAccess.WRITE)
	if f:
		f.store_string(JSON.stringify(cfg, " "))


func _window() -> void:
	if cfg.has("pos"):
		DisplayServer.window_set_position(Vector2i(int(cfg["pos"][0]), int(cfg["pos"][1])))
	DisplayServer.window_set_flag(DisplayServer.WINDOW_FLAG_ALWAYS_ON_TOP, bool(cfg.get("top", true)) and not args.has("no-top"))
	DisplayServer.window_set_flag(DisplayServer.WINDOW_FLAG_BORDERLESS, bool(cfg.get("borderless", true)) and not args.has("windowed"))


func _scene(preset: String) -> void:
	var env := Environment.new()
	var sky := Sky.new()
	var sm := ProceduralSkyMaterial.new()
	sm.sky_top_color = Color(0.35, 0.45, 0.6)
	sm.sky_horizon_color = Color(0.7, 0.72, 0.78)
	sm.ground_bottom_color = Color(0.12, 0.12, 0.14)
	sm.ground_horizon_color = Color(0.5, 0.5, 0.55)
	sky.sky_material = sm
	env.sky = sky
	env.background_mode = Environment.BG_COLOR
	env.background_color = Color(0.063, 0.075, 0.11)          # #10131C like the Gemini views
	env.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
	env.ambient_light_sky_contribution = 1.0
	env.ambient_light_energy = 0.6
	env.reflected_light_source = Environment.REFLECTION_SOURCE_SKY
	env.tonemap_mode = Environment.TONE_MAPPER_FILMIC
	env.glow_enabled = true
	env.glow_intensity = 0.7
	env.glow_bloom = 0.05
	env.glow_hdr_threshold = 1.1
	env.ssao_enabled = true
	var we := WorldEnvironment.new()
	we.environment = env
	add_child(we)
	var key := DirectionalLight3D.new()
	key.light_energy = 1.6
	key.rotation_degrees = Vector3(-38, 35, 0)
	key.shadow_enabled = true
	add_child(key)
	var fill := OmniLight3D.new()
	fill.light_energy = 1.2
	fill.omni_range = 4.0
	fill.position = Vector3(-1.2, 0.9, 1.4)
	add_child(fill)
	var rim := OmniLight3D.new()
	rim.light_energy = 1.0
	rim.light_color = Color(0.7, 0.9, 1.0)
	rim.omni_range = 4.0
	rim.position = Vector3(0.8, 1.4, -1.2)
	add_child(rim)
	cam = Camera3D.new()
	var c: Dictionary = cfg.get("camera", {})
	var dist: float = float(c.get("distance", 2.0))
	var aim_y: float = float(c.get("aim", 0.6))
	cam.fov = float(c.get("fov", 42.0))
	cam.position = Vector3(0, aim_y + float(c.get("height", 0.08)), dist)
	add_child(cam)
	cam.look_at(Vector3(0, aim_y, 0))
	cam.current = true
	# a floor disc so the robot stands on something
	var floor := MeshInstance3D.new()
	var pm := CylinderMesh.new()
	pm.top_radius = 1.2; pm.bottom_radius = 1.2; pm.height = 0.02
	floor.mesh = pm
	var fm := StandardMaterial3D.new()
	fm.albedo_color = Color(0.09, 0.1, 0.14)
	fm.roughness = 0.35
	fm.metallic = 0.2
	floor.material_override = fm
	floor.position.y = -0.01
	add_child(floor)


func _body(glb: String) -> void:
	if glb == "":
		glb = ProjectSettings.globalize_path("res://").path_join("../../assets/robot/synth.glb")
	var doc := GLTFDocument.new()
	var state := GLTFState.new()
	var err := doc.append_from_file(glb, state)
	if err != OK:
		push_error("robot: cannot load %s (%d)" % [glb, err])
		print("robot: cannot load %s (%d)" % [glb, err])
		return
	body = doc.generate_scene(state)
	body.name = "Synth"
	add_child(body)
	_collect(body)
	# status lights: the ear rings and the chest lamp get one emissive material each (updated per frame)
	for n in ["ear_ring_L", "ear_ring_R", "lamp", "antenna_tip"]:
		if parts.has(n):
			var m := StandardMaterial3D.new()
			m.albedo_color = Color(0.02, 0.05, 0.06)
			m.emission_enabled = true
			m.emission = Look.CYAN
			m.emission_energy_multiplier = 4.0
			parts[n].material_override = m
			if n == "antenna_tip":
				antenna_mat = m
			else:
				light_mats.append(m)
	print("robot: body %s, %d parts" % [glb.get_file(), parts.size()])


func _collect(n: Node) -> void:
	if n is MeshInstance3D:
		parts[n.name] = n
	for c in n.get_children():
		_collect(c)


func _face() -> void:
	face_vp = SubViewport.new()
	face_vp.size = FACE_PX
	face_vp.render_target_update_mode = SubViewport.UPDATE_ALWAYS
	face_vp.transparent_bg = false
	face_vp.disable_3d = true
	face_vp.render_target_clear_mode = SubViewport.CLEAR_MODE_ALWAYS
	add_child(face_vp)
	face = FaceT.new()
	face.size = Vector2(FACE_PX)
	face_vp.add_child(face)
	if parts.has("screen"):
		var m := StandardMaterial3D.new()
		m.albedo_color = Color(0.012, 0.014, 0.02)
		m.roughness = 0.1
		m.clearcoat_enabled = true
		m.emission_enabled = true
		m.emission = Color.BLACK                           # the operator is ADD: texture + colour, so the colour is black
		m.emission_energy_multiplier = 2.2
		parts["screen"].material_override = m
		# the ViewportTexture is only valid once the SubViewport has rendered: bind it a frame later
		await get_tree().process_frame
		await get_tree().process_frame
		var tex := face_vp.get_texture()
		m.emission_texture = tex
		print("robot: face texture %s rid %s" % [tex.get_size(), tex.get_rid().is_valid()])


func _ui() -> void:
	var layer := CanvasLayer.new()
	add_child(layer)
	caption_panel = PanelContainer.new()
	var sb := StyleBoxFlat.new()
	sb.bg_color = Color(0, 0, 0, 0.55)
	sb.set_corner_radius_all(10)
	sb.content_margin_left = 12; sb.content_margin_right = 12
	sb.content_margin_top = 8; sb.content_margin_bottom = 8
	caption_panel.add_theme_stylebox_override("panel", sb)
	caption_panel.anchor_left = 0.03; caption_panel.anchor_right = 0.97
	caption_panel.anchor_top = 1.0; caption_panel.anchor_bottom = 1.0
	caption_panel.offset_top = -120; caption_panel.offset_bottom = -16
	caption_panel.grow_vertical = Control.GROW_DIRECTION_BEGIN
	caption_label = Label.new()
	caption_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	caption_label.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	caption_label.add_theme_font_size_override("font_size", 20)
	caption_panel.add_child(caption_label)
	caption_panel.visible = false
	layer.add_child(caption_panel)
	status_label = Label.new()
	status_label.position = Vector2(12, 10)
	status_label.add_theme_font_size_override("font_size", 16)
	status_label.add_theme_color_override("font_color", Color(1.0, 0.47, 0.47))
	status_label.text = "bus not connected"
	layer.add_child(status_label)


# -- per frame ----------------------------------------------------------------------------------------------------
func _process(_delta: float) -> void:
	var now := Time.get_unix_time_from_system()
	var t_frame := Time.get_ticks_usec()
	bus.poll(now)
	if bus.quit:
		print("robot: shutdown from the bus")
		_quit()
		return
	var snap: Dictionary = bus.current(now)
	face.update(snap, now)
	var l: Dictionary = Look.lights(snap, now)
	for m in light_mats:
		m.emission = l["color"]
		m.emission_energy_multiplier = Look.energy(l)
	if antenna_mat:
		antenna_mat.emission = l["color"]
		antenna_mat.emission_energy_multiplier = Look.antenna(snap, l, now)
	_motion(snap, now)
	# captions + status
	if snap["caption"] != "":
		caption_label.text = snap["caption"]
		caption_label.modulate.a = snap["caption_alpha"]
		caption_panel.visible = true
	else:
		caption_panel.visible = false
	status_label.visible = not bus.connected
	# stats every 10 s: fps, process ms
	stats_n += 1
	stats_ms += (Time.get_ticks_usec() - t_frame) / 1000.0
	if now - stats_t >= STATS_EVERY:
		var fps := stats_n / (now - stats_t)
		print("robot: %.1f fps, %.2f ms process, %d draw calls, %s" % [fps, stats_ms / stats_n,
			  RenderingServer.get_rendering_info(RenderingServer.RENDERING_INFO_TOTAL_DRAW_CALLS_IN_FRAME), snap["state"]])
		stats_t = now
		stats_n = 0
		stats_ms = 0.0
	if screenshot_path != "" and now - t0 > 2.0:
		await RenderingServer.frame_post_draw
		get_viewport().get_texture().get_image().save_png(screenshot_path)
		face_vp.get_texture().get_image().save_png(screenshot_path.get_basename() + "_face.png")
		print("robot: screenshot ", screenshot_path)
		screenshot_path = ""
		if bench_n == 0:
			_quit()
	if bench_n > 0 and now - t0 > 2.0 + bench_n / 60.0:
		print("robot: bench done, fps %.1f" % Engine.get_frames_per_second())
		_quit()


## Procedural life (R2 minimum, R3 adds clips): breathing bob on the torso, a slow head sway, a nod on speech.
func _motion(snap: Dictionary, now: float) -> void:
	if body == null:
		return
	var t := now - t0
	var torso := body.find_child("torso", true, false)
	var head := body.find_child("neck_ball", true, false)
	if torso:
		torso.position.y = torso.position.y * 0.0 + 0.0 + 0.004 * sin(t * TAU / 4.5) + _base_y(torso, "torso")
	if head:
		var lvl: float = snap["level"]
		var st: String = snap["state"]
		var pitch := -1.5 * lvl + 1.0 * sin(t * TAU / 7.0)
		var yaw := 2.5 * sin(t * TAU / 11.0)
		var roll := 0.0
		if st == "thinking":
			pitch -= 4.0; yaw += 8.0; roll = -3.0
		elif st == "listening":
			pitch += 3.0
		elif st == "sleeping":
			pitch += 10.0
		elif snap["emotion"] == "puzzled":
			roll = 7.0
		var want := Vector3(deg_to_rad(pitch), deg_to_rad(yaw), deg_to_rad(roll))
		head.rotation = head.rotation.lerp(want, 0.08)


var _base := {}
func _base_y(n: Node3D, key: String) -> float:
	if not _base.has(key):
		_base[key] = n.position.y
	return _base[key]


# -- input ---------------------------------------------------------------------------------------------------------
func _unhandled_input(e: InputEvent) -> void:
	if e is InputEventKey and e.pressed and not e.echo:
		match e.keycode:
			KEY_ESCAPE:
				_quit()
			KEY_T:
				var f := not DisplayServer.window_get_flag(DisplayServer.WINDOW_FLAG_ALWAYS_ON_TOP)
				DisplayServer.window_set_flag(DisplayServer.WINDOW_FLAG_ALWAYS_ON_TOP, f)
			KEY_B:
				var f := not DisplayServer.window_get_flag(DisplayServer.WINDOW_FLAG_BORDERLESS)
				DisplayServer.window_set_flag(DisplayServer.WINDOW_FLAG_BORDERLESS, f)
	elif e is InputEventMouseButton and e.button_index == MOUSE_BUTTON_LEFT:
		drag_from = DisplayServer.mouse_get_position() - DisplayServer.window_get_position() if e.pressed else Vector2i(-1, -1)
	elif e is InputEventMouseMotion and drag_from.x >= 0:
		DisplayServer.window_set_position(DisplayServer.mouse_get_position() - drag_from)


func _notification(what: int) -> void:
	if what == NOTIFICATION_WM_CLOSE_REQUEST:
		_quit()


func _quit() -> void:
	_save_cfg()
	print("robot: closed")
	get_tree().quit(0)
