## Synth the robot: the avatar window (R2, D32). Builds the scene in code: the glb body (loaded at runtime with
## GLTFDocument, no editor import), a studio environment ("scene" preset, more to come: beach, moon, city, office,
## factory, disco), the screen face as a SubViewport texture on the `screen` mesh, status lights on the ear rings and
## chest lamp (Look), captions, the bus client, the transcript window (transcript.gd, D40; Tab toggles it). Keys as the
## earlier windows: Esc quits (synth up then stops the rest),
## T always-on-top, B border, Tab transcript window, P backplates on/off (D42), F fullscreen (D43), drag to move.
## ~/.synth/robot.json: pos, top, borderless, fullscreen, glb, scene, camera, transcript, backplates, idle_moves,
## dance_disco (cut to the disco while a dance plays, D46), dance_camera (music-video camera while dancing, D46).
## User args (after `--`): --glb=PATH  --backplates=DIR  --no-backplates  --bus=ws://host:port  --screenshot=PATH (write a PNG after 2 s and quit)
## --fullscreen (start fullscreen; F toggles)  --size=WxH (window size for a still, e.g. 1920x1080 to check the fullscreen framing)
## --bench=N (print timings for N frames and quit)  --demo (cycle every state, mood and gesture, 3 s each, no bus)
## --state=S --emotion=E --gesture=G --at=SECONDS (fixed pose for a screenshot: the gesture is `at` s in at 2 s)
## --yaw=DEG (orbit the camera: 90 = from the robot's left side)  --joints (print the joint rest transforms)
## --aabb (print world boxes of every part with the screenshot)  --pose=joint:x,y,z;... (degrees added, for sweeps)
## --dance=T (screenshot T s into the dance at 120 BPM)  --scene=NAME (location: studio moon beach city office factory disco).
## --dance-camera (a still from the dance camera; stills are static otherwise)  --no-dance-camera  --no-idle
## Life (R3): gestures.gd clips layered on the joint nodes + procedural breath, weight shift, look-at, beats, moods.
extends Node3D

const Look = preload("res://look.gd")            # preloads: no editor class cache needed
const BusT = preload("res://bus.gd")
const FaceT = preload("res://face.gd")
const GesturesT = preload("res://gestures.gd")
const ScenesT = preload("res://scenes.gd")
const TranscriptT = preload("res://transcript.gd")

const FACE_PX := Vector2i(660, 546)
const STATS_EVERY := 10.0
const DEMO_STEP := 3.0
const PHRASE_S := 4.0                            # 8 beats of a dance clip (authored at 0.5 s a beat)
const IDLE_FIRST := [40.0, 80.0]                 # idle moves (D44): the first one this long after start-up,
const IDLE_AFTER := 30.0                         # never sooner than this after Synth last did something,
const IDLE_GAP := [45.0, 120.0]                  # and this long apart
const TALK_CHANCE := 0.2                         # share of speech gestures that are a mocap "talk" clip
# the demo script: [state, emotion, gesture or ""]
const DEMO := [["idle", "neutral", ""], ["idle", "neutral", "wave"], ["listening", "neutral", ""],
			   ["thinking", "neutral", ""], ["working", "neutral", ""], ["speaking", "neutral", "nod"],
			   ["idle", "happy", "bounce"], ["idle", "puzzled", "shrug"], ["idle", "concerned", ""],
			   ["idle", "neutral", "point"], ["idle", "neutral", "dance"], ["idle", "neutral", "dance"],
			   ["idle", "neutral", "dance"], ["error", "neutral", ""], ["sleeping", "neutral", ""]]

var cfg := {}
var bus
var face
var gestures
var dance_clip := "dance"                        # the looping clip the dance state plays (D44: the `style` of the dance)
var style_fixed := false                         # --style / --loop: ignore the bus's style
var phrase := 0                                  # 8-beat phrase of the running dance clip (styles switch on its edge)
var idle_moves := true                           # random idle one-shots (robot.json idle_moves)
var dance_disco := true                          # D46: cut to the disco for the length of a dance (robot.json dance_disco)
var dance_camera := true                         # D46: music-video camera while dancing (robot.json dance_camera)
var scene_before := ""                           # the location to come back to after a dance-time disco
var disco_off_t := 0.0                           # when the dance stopped while at the dance-time disco (0 = dancing)
const DISCO_HOLD_S := 1.5                        # an asked-for dance: cut back once the camera has eased home
const DISCO_HOLD_MUSIC_S := 8.0                  # a music-driven dance: ride through the listener losing the beat
var cam_home := Vector3.ZERO                     # the static framing: camera position
var cam_aim := Vector3.ZERO                      # ... and the point it looks at
var cam_target := Vector3.ZERO                   # the dance camera's current position and aim
var cam_target_aim := Vector3.ZERO
var cam_blend := 0.0                             # 1 = on the dance camera; eased back to the static framing after
var cam_dancing := false
var cam_off_t := 0.0                             # when the dance camera let go
var cam_shot0 := 0                               # where in the shot list this dance started
var cam_beats := 0.0                             # the camera's own beat count since the dance began (see _dance_camera)
var cam_prev_now := 0.0
var plate_node: MeshInstance3D                   # the far backplate, turned to face the moving camera (null: none)
var next_idle := 0.0
var was_dancing := false
var last_idle := ""
var joints := {}                                 # name -> Node3D
var joint_base := {}                             # name -> [rotation, position] at rest
var last_state := "idle"
var last_emotion := "neutral"
var was_speaking := false
var waved := false
var next_small_nod := 0.0
var last_beat := 0.0
var weight_shift := 0.0                          # target pelvis x, mm
var next_step := 0.0                             # restless feet: next step in place
var weight_shift_at := 0.0
var demo := false
var demo_i := -1
var demo_t0 := 0.0
var demo_level := 0.0
var face_vp: SubViewport
var body: Node3D
var parts := {}                                  # name -> MeshInstance3D
var light_mats: Array[StandardMaterial3D] = []
var ring_mats: Array[StandardMaterial3D] = []    # the two ear rings: dim while the ears are closed (D38)
var antenna_mat: StandardMaterial3D
var caption_label: Label
var caption_panel: PanelContainer
var status_label: Label
var cam: Camera3D
var t0 := 0.0
var drag_from := Vector2i(-1, -1)
var win_pos := Vector2i(-1, -1)                  # the windowed position while fullscreen
var stats_t := 0.0
var stats_n := 0
var stats_ms := 0.0
var screenshot_path := ""
var bench_n := 0
var args := {}
var scene_root: Node3D
var scene := {}
var scene_name := ""
var transcript: Window                            # the transcript window (D40); null in headless runs
var pose_override := {}                           # --pose=joint:x,y,z;joint:x,y,z (degrees, added to the pose)


func _ready() -> void:
	for a in OS.get_cmdline_user_args():
		var kv: PackedStringArray = a.trim_prefix("--").split("=", true, 1)
		args[kv[0]] = kv[1] if kv.size() > 1 else "1"
	cfg = _load_cfg()
	screenshot_path = args.get("screenshot", "")
	bench_n = int(args.get("bench", "0"))
	demo = args.has("demo")
	for item in String(args.get("pose", "")).split(";", false):
		var jv: PackedStringArray = item.split(":", true, 1)
		var v: PackedStringArray = jv[1].split(",")
		pose_override[jv[0]] = Vector3(float(v[0]), float(v[1]), float(v[2]))
	_window()
	_scene(args.get("scene", cfg.get("scene", "studio")))
	_body(args.get("glb", cfg.get("glb", "")))
	_face()
	_ui()
	_transcript()
	gestures = GesturesT.new()
	bus = BusT.new(args.get("bus", cfg.get("bus", "ws://127.0.0.1:8765")))
	t0 = Time.get_unix_time_from_system()
	stats_t = t0
	demo_t0 = t0
	waved = args.has("gesture") or args.has("state") or args.has("emotion")   # posed screenshots: no hello wave
	if args.has("style") and gestures.has(args["style"]):     # which looping clip is "the dance", whatever the bus says
		dance_clip = args["style"]
		style_fixed = true
	if args.has("loop") and gestures.has(args["loop"]):       # live preview: dance this clip at --bpm, no bus needed
		dance_clip = args["loop"]
		style_fixed = true
	idle_moves = bool(cfg.get("idle_moves", true)) and not args.has("no-idle")
	for k in ["screenshot", "bench", "demo", "loop", "dance", "gesture", "state", "emotion", "pose"]:
		if args.has(k):
			idle_moves = false                                 # stills, previews and timing runs stay repeatable
	next_idle = t0 + randf_range(IDLE_FIRST[0], IDLE_FIRST[1])
	var still := screenshot_path != "" or bench_n > 0 or args.has("dance") or args.has("loop")
	dance_disco = bool(cfg.get("dance_disco", true)) and not still and not args.has("scene")
	dance_camera = bool(cfg.get("dance_camera", true)) and not args.has("no-dance-camera")
	if still and not args.has("dance-camera"):
		dance_camera = false                               # stills and previews keep the static framing
	if args.has("gesture"):                       # screenshot of a pose: start it so it is `at` s in at the 2 s shot
		gestures.play(args["gesture"], t0 + 2.0 - float(args.get("at", "0.5")))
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


## Remember where Brett put the window and how; never from a headless / test run (screenshot, bench, demo, posed) and
## never a position off the screen (the title-bar offset used to accumulate run after run until it was off-screen).
func _save_cfg() -> void:
	if _headless() or args.has("windowed") or args.has("no-top"):
		return
	if transcript:
		cfg["transcript"] = transcript.state()
	var p := win_pos if _fullscreen() else DisplayServer.window_get_position()
	if _on_screen(p):
		cfg["pos"] = [p.x, p.y]
	if not args.has("fullscreen"):                       # F is remembered, a command-line override is not
		cfg["fullscreen"] = _fullscreen()
	cfg["top"] = DisplayServer.window_get_flag(DisplayServer.WINDOW_FLAG_ALWAYS_ON_TOP)
	if not args.has("no-backplates"):                   # the P key is remembered, a command-line override is not
		cfg["backplates"] = ScenesT.plates_on
	cfg["borderless"] = DisplayServer.window_get_flag(DisplayServer.WINDOW_FLAG_BORDERLESS)
	DirAccess.make_dir_recursive_absolute(_cfg_path().get_base_dir())
	var f := FileAccess.open(_cfg_path(), FileAccess.WRITE)
	if f:
		f.store_string(JSON.stringify(cfg, " "))


static func _on_screen(p: Vector2i) -> bool:
	for i in DisplayServer.get_screen_count():
		var r := Rect2i(DisplayServer.screen_get_position(i), DisplayServer.screen_get_size(i))
		if r.grow(-40).has_point(p + Vector2i(40, 40)):
			return true
	return false


func _window() -> void:
	if cfg.has("pos") and _on_screen(Vector2i(int(cfg["pos"][0]), int(cfg["pos"][1]))):
		DisplayServer.window_set_position(Vector2i(int(cfg["pos"][0]), int(cfg["pos"][1])))
	DisplayServer.window_set_flag(DisplayServer.WINDOW_FLAG_ALWAYS_ON_TOP, bool(cfg.get("top", true)) and not args.has("no-top"))
	DisplayServer.window_set_flag(DisplayServer.WINDOW_FLAG_BORDERLESS, bool(cfg.get("borderless", true)) and not args.has("windowed"))
	if args.has("size"):                                                 # a still at another size (1920x1080 = the fullscreen framing)
		var wh: PackedStringArray = String(args["size"]).to_lower().split("x")
		if wh.size() == 2:
			DisplayServer.window_set_size(Vector2i(int(wh[0]), int(wh[1])))
	elif args.has("fullscreen") or (bool(cfg.get("fullscreen", false)) and not _headless() and not args.has("windowed")):
		_set_fullscreen(true)


func _fullscreen() -> bool:
	return DisplayServer.window_get_mode() == DisplayServer.WINDOW_MODE_FULLSCREEN


## Fullscreen on the window's monitor (D43): the camera keeps its vertical fov, so Synth stays the same height and the
## sides of the location come into view; the location is rebuilt for the new aspect (wide backplates).
func _set_fullscreen(on: bool) -> void:
	if on == _fullscreen():
		return
	if on:
		win_pos = DisplayServer.window_get_position()
		DisplayServer.window_set_mode(DisplayServer.WINDOW_MODE_FULLSCREEN)
	else:
		DisplayServer.window_set_mode(DisplayServer.WINDOW_MODE_WINDOWED)
		DisplayServer.window_set_size(Vector2i(480, 800))
		if win_pos.x >= 0:
			DisplayServer.window_set_position(win_pos)
	print("robot: fullscreen ", "on" if on else "off", " ", DisplayServer.window_get_size())


## The location again for the current window aspect / plate switch (P, F).
func _rebuild_scene() -> void:
	var n := scene_name
	scene_name = ""
	_scene_statics()
	_set_scene(n)
	_layout()


func _scene_statics() -> void:
	var c: Dictionary = cfg.get("camera", {})
	var ws := DisplayServer.window_get_size()
	ScenesT.plates_on = not args.has("no-backplates") and bool(cfg.get("backplates", true))
	ScenesT.plates_dir = String(args.get("backplates", ""))
	ScenesT.eye_y = float(c.get("aim", 0.6)) + float(c.get("height", 0.08))
	ScenesT.cam_yaw = deg_to_rad(float(args.get("yaw", c.get("yaw", 0.0))))
	ScenesT.cam_dist = float(c.get("distance", 2.0))
	ScenesT.aspect = float(ws.x) / float(maxi(ws.y, 1))
	ScenesT.vfov = float(c.get("fov", 42.0))


func _scene(preset: String) -> void:
	var c: Dictionary = cfg.get("camera", {})
	var dist: float = float(c.get("distance", 2.0))
	var aim_y: float = float(c.get("aim", 0.6))
	var yaw := deg_to_rad(float(args.get("yaw", c.get("yaw", 0.0))))     # orbit: 90 = from the robot's left side
	_scene_statics()
	_set_scene(preset)
	cam = Camera3D.new()
	cam.fov = float(c.get("fov", 42.0))
	cam.position = Vector3(dist * sin(yaw), aim_y + float(c.get("height", 0.08)), dist * cos(yaw))
	add_child(cam)
	cam.look_at(Vector3(0, aim_y, 0))
	cam.current = true
	cam_home = cam.position
	cam_aim = Vector3(0, aim_y, 0)


## Build (or rebuild) the location around the robot: scenes.gd presets, switched live by the `scene` bus event.
func _set_scene(name: String) -> void:
	if name == scene_name or not ScenesT.NAMES.has(name):
		if not ScenesT.NAMES.has(name):
			print("robot: unknown scene ", name)
		return
	if scene_root:
		remove_child(scene_root)
		scene_root.queue_free()
	scene_root = Node3D.new()
	scene_root.name = "scene"
	add_child(scene_root)
	scene = ScenesT.build(name, scene_root)
	scene_name = name
	plate_node = scene_root.find_child("backplate", true, false) as MeshInstance3D
	if plate_node and Vector2(plate_node.position.x, plate_node.position.z).length() < 10.0:
		plate_node = null                                  # the office view sits behind a hole in the wall: leave it
	print("robot: scene ", name)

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
				if n.begins_with("ear_ring"):
					ring_mats.append(m)
	for j in GesturesT.JOINTS:
		var n: Node3D = body.find_child(j, true, false)
		if n:
			joints[j] = n
			joint_base[j] = [n.rotation, n.position]
			if args.has("joints"):
				var par := n.get_parent() as Node3D
				print("robot: joint %s rot %s pos %s  parent %s rot %s" % [j, n.rotation_degrees, n.position, par.name, par.rotation_degrees])
	print("robot: body %s, %d parts, %d joints" % [glb.get_file(), parts.size(), joints.size()])


## --aabb: world-space bounding box of every part (mm) and every joint origin, for pose checks.
func _print_aabbs() -> void:
	for j in joints:
		var n: Node3D = joints[j]
		print("robot: joint %s world %s" % [j, n.global_position * 1000.0])
	if joints.has("shoulder_R"):
		_print_tree(joints["shoulder_R"], "")
	for name in parts:
		var m: MeshInstance3D = parts[name]
		var a: AABB = m.global_transform * m.get_aabb()
		print("robot: aabb %s min %s max %s" % [name, a.position * 1000.0, a.end * 1000.0])


func _print_tree(n: Node3D, indent: String) -> void:
	var extra := ""
	if n is MeshInstance3D:
		var a: AABB = (n as MeshInstance3D).get_aabb()
		extra = " mesh %s..%s" % [a.position * 1000.0, a.end * 1000.0]
	print("robot: tree %s%s pos %s rot %s%s" % [indent, n.name, n.position * 1000.0, n.rotation_degrees, extra])
	for c in n.get_children():
		if c is Node3D:
			_print_tree(c, indent + "  ")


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


## The transcript window (D40): a native second window, remembered in robot.json `transcript`; `--transcript=0|1`
## overrides shown / hidden; never in a headless run.
func _transcript() -> void:
	if _headless() or args.has("windowed"):
		return
	transcript = TranscriptT.new()
	var c: Dictionary = cfg.get("transcript", {})
	if args.has("transcript"):
		c = c.duplicate()
		c["show"] = args["transcript"] != "0"
	add_child(transcript)
	transcript.setup(c)
	print("robot: transcript window %s at %s, %s" % ["shown" if transcript.shown else "hidden", transcript.position, "embedded" if transcript.is_embedded() else "native"])


## Caption width for the window: the full width of the 480 px window, at most 900 px centred when fullscreen.
func _layout() -> void:
	if caption_panel == null:
		return
	var half := minf(0.47, 450.0 / float(maxi(DisplayServer.window_get_size().x, 1)))
	caption_panel.anchor_left = 0.5 - half
	caption_panel.anchor_right = 0.5 + half


func _headless() -> bool:
	return screenshot_path != "" or bench_n > 0 or demo or args.has("state") or args.has("gesture")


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
	caption_panel.anchor_left = 0.03; caption_panel.anchor_right = 0.97            # _layout() narrows it on a wide window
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
	_layout()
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
	if demo:
		snap = _demo_snap(snap, now)
	elif args.has("state") or args.has("emotion") or args.has("gesture"):   # posed shot: fixed state (idle by default)
		snap["state"] = args.get("state", "idle")
		snap["emotion"] = args.get("emotion", "neutral")
		snap["speaking"] = snap["state"] == "speaking"
	if args.has("loop"):                                                    # preview: dance until the window closes
		snap["dance"] = true
		snap["bpm"] = float(args.get("bpm", "120"))
		snap["dance_t0"] = t0
	if args.has("dance"):                                                   # posed shot T s into the dance
		snap["dance"] = true
		snap["bpm"] = 120.0
		snap["dance_t0"] = t0 + 2.0 - float(args["dance"])
	if snap["dance"] and (snap["state"] == "listening" or snap["state"] == "sleeping"):
		bus.dance_until = -1.0                                               # Brett talks: the dance stops
		bus.dance_cut = snap["state"] == "listening"                        # ... and the disco goes with it (D47)
		snap["dance"] = false
		snap["dance_cut"] = bus.dance_cut
	if snap["dance"]:
		snap["emotion"] = "happy"
	face.update(snap, now)
	var l: Dictionary = Look.lights(snap, now)
	var pulse := 1.0
	if snap["dance"]:                                                       # rings and lamp pump on the beat
		var ph := fmod((now - float(snap["dance_t0"])) * float(snap["bpm"]) / 60.0, 1.0)
		pulse = 0.6 + 1.4 * maxf(0.0, 1.0 - ph * 2.5)
	var ears := 1.0 if snap.get("ears_open", true) else 0.12
	for m in light_mats:
		m.emission = l["color"]
		m.emission_energy_multiplier = Look.energy(l) * pulse * (ears if ring_mats.has(m) else 1.0)
	if antenna_mat:
		antenna_mat.emission = l["color"]
		antenna_mat.emission_energy_multiplier = Look.antenna(snap, l, now)
	_motion(snap, now)
	_dance_scene(snap, now)
	var beat_phase := fmod((now - float(snap["dance_t0"])) * float(snap["bpm"]) / 60.0, 1.0) if snap["dance"] else fmod(now * 2.0, 1.0)
	ScenesT.tick(scene, now, beat_phase, snap["dance"])
	_dance_camera(snap, now)
	# captions + status
	if snap["caption"] != "" and (demo or screenshot_path == ""):              # a still never shows a live caption
		caption_label.text = snap["caption"]
		caption_label.modulate.a = snap["caption_alpha"]
		caption_panel.visible = true
	else:
		caption_panel.visible = false
	status_label.visible = not bus.connected and not demo and screenshot_path == ""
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
		if args.has("aabb"):
			_print_aabbs()
		screenshot_path = ""
		if bench_n == 0:
			_quit()
	if bench_n > 0 and now - t0 > 2.0 + bench_n / 60.0:
		print("robot: bench done, fps %.1f" % Engine.get_frames_per_second())
		_quit()


## D46: the location while dancing. With `dance_disco`, a dance cuts to the disco and the dance's end cuts back to the
## location that was showing; a `scene` event during the dance changes where we come back to. Otherwise the `scene`
## event is applied as it arrives.
func _dance_scene(snap: Dictionary, now: float) -> void:
	var want := ""
	if bus.scene != "" and not args.has("scene"):
		want = bus.scene
	var dancing: bool = snap.get("dance", false)
	if scene_before != "":                                 # at the disco for a dance
		if want != "":
			scene_before = want
		if dancing:
			disco_off_t = 0.0
			return
		# The dance flag drops for a few seconds whenever the music listener loses the beat (its 4 s refreshes stop
		# until it locks again) or Brett speaks over the music; cutting back on every drop flashed the old location
		# (Brett's 2026-12-19 recording). Hold the disco through short gaps; a dance asked for, or one Brett ended
		# himself with a press or his name (D47), cuts back as soon as the camera has eased home.
		if disco_off_t == 0.0:
			disco_off_t = now
		var lapse: bool = snap.get("dance_auto", false) and not snap.get("dance_cut", false)
		var hold := DISCO_HOLD_MUSIC_S if lapse else DISCO_HOLD_S
		if now - disco_off_t >= hold:
			var back := scene_before
			scene_before = ""
			disco_off_t = 0.0
			_set_scene(back)
		return
	var showing := want if want != "" else scene_name
	if dance_disco and dancing and showing != "disco":
		scene_before = showing
		_set_scene("disco")
		return
	if want != "" and want != scene_name:
		_set_scene(want)


## D46: a music-video camera while dancing. One shot per 8-beat phrase of the music, cut on the phrase edge, never the
## same shot twice running (orbit, push-in, wide and low, high, crane, pull-out), smooth within the shot plus a small
## dip on every beat; yaw within 45 degrees of the static framing so the face stays on camera, 1.3-2.8 m, 0.2-1.3 m
## high. When the dance ends the camera eases back to the static framing in a second. The far backplate turns to
## face the camera so its edge never shows.
const SHOTS := 6
func _dance_camera(snap: Dictionary, now: float) -> void:
	var dancing: bool = snap.get("dance", false) and dance_camera
	if dancing and not cam_dancing:
		cam_shot0 = 0 if screenshot_path != "" else randi() % SHOTS
		cam_beats = 0.0
	elif cam_dancing and not dancing:
		cam_off_t = now
	cam_dancing = dancing
	var dt := clampf(now - cam_prev_now, 0.0, 0.1) if cam_prev_now > 0.0 else 0.0
	cam_prev_now = now
	cam_blend = 1.0 if dancing else 1.0 - clampf((now - cam_off_t) / 1.0, 0.0, 1.0)
	var yaw0 := atan2(cam_home.x, cam_home.z)
	if cam_blend <= 0.0:
		if cam.position != cam_home:
			cam.position = cam_home
			cam.look_at(cam_aim)
			_face_plate(yaw0)
		return
	if dancing:
		# The phrase clock is integrated here, not read from the bus: the music listener re-publishes the last beat time
		# (dance_t0) every second, which is fine for the body's beat phase but would throw the phrase position back each
		# time and cut the shot mid-move (Brett's 2026-12-19 recording). Stills get the deterministic form.
		var bpm := float(snap["bpm"])
		if screenshot_path != "":
			cam_beats = (now - float(snap["dance_t0"])) * bpm / 60.0
		else:
			cam_beats += dt * bpm / 60.0
		var ph := fposmod((now - float(snap["dance_t0"])) * bpm / 60.0, 1.0)   # beat phase from the bus (continuous)
		var pi := int(floor(cam_beats / 8.0))
		var e := smoothstep(0.0, 1.0, fmod(cam_beats / 8.0, 1.0))
		var dir := 1.0 if pi % 2 == 0 else -1.0
		var D := Vector2(cam_home.x, cam_home.z).length()
		var A := cam_aim.y
		var yaw := yaw0
		var dist := D
		var h := cam_home.y
		var aim := A
		match (pi + cam_shot0) % SHOTS:
			0:                                                 # orbit
				yaw = yaw0 + dir * deg_to_rad(lerpf(-40.0, 40.0, e))
			1:                                                 # push in to the chest
				dist = D * lerpf(1.1, 0.8, e)
				h = A + 0.15
				aim = A + 0.1
				yaw = yaw0 + dir * deg_to_rad(8.0)
			2:                                                 # wide and low
				dist = D * 1.35
				h = A - 0.35
				aim = A + 0.1
				yaw = yaw0 + dir * deg_to_rad(lerpf(-10.0, 10.0, e))
			3:                                                 # high, looking down
				dist = D * 1.1
				h = A + 0.7
				aim = A - 0.1
				yaw = yaw0 + dir * deg_to_rad(lerpf(15.0, -15.0, e))
			4:                                                 # crane up
				dist = D * 1.15
				h = lerpf(A - 0.4, A + 0.5, e)
				yaw = yaw0 + dir * deg_to_rad(lerpf(15.0, -15.0, e))
			5:                                                 # pull out
				dist = D * lerpf(0.75, 1.3, e)
				h = A + 0.1
				yaw = yaw0 - dir * deg_to_rad(8.0)
		var beat := maxf(0.0, 1.0 - ph * 2.5)                 # the beat: a dip and a nudge forward
		h -= 0.012 * beat
		dist -= 0.01 * beat
		yaw = clampf(yaw, yaw0 - deg_to_rad(45.0), yaw0 + deg_to_rad(45.0))
		dist = clampf(dist, 1.3, 2.8)
		h = clampf(h, 0.2, 1.3)
		cam_target = Vector3(dist * sin(yaw), h, dist * cos(yaw))
		cam_target_aim = Vector3(0, aim, 0)
	var k := smoothstep(0.0, 1.0, cam_blend)
	cam.position = cam_home.lerp(cam_target, k)
	cam.look_at(cam_aim.lerp(cam_target_aim, k))
	_face_plate(atan2(cam.position.x, cam.position.z))


func _face_plate(yaw: float) -> void:
	if plate_node == null or not is_instance_valid(plate_node):
		return
	var r := Vector2(plate_node.position.x, plate_node.position.z).length()
	plate_node.position = Vector3(-r * sin(yaw), plate_node.position.y, -r * cos(yaw))
	plate_node.rotation = Vector3(0, yaw, 0)


## Life (R3): triggers from the snapshot edges, then pose = rest + state clip + one-shot + procedural layers.
func _motion(snap: Dictionary, now: float) -> void:
	if body == null or joints.is_empty():
		return
	var t := now - t0
	var st: String = snap["state"]
	var em: String = snap["emotion"]
	var speaking: bool = snap["speaking"]
	var lvl: float = snap["level"]
	var dancing: bool = snap.get("dance", false)
	# -- triggers ------------------------------------------------------------------------------------------------
	if dancing and gestures.busy(now) and gestures.shot != "beat" and gestures.shot != "nod_small":
		gestures.cancel(now)
	if st != last_state:
		if last_state == "listening" and st == "thinking":
			gestures.play("nod", now)                 # heard you
		if st == "listening" or st == "sleeping":
			gestures.cancel(now)
		elif gestures.busy(now) and gestures.meta(gestures.shot, "kind", "") == "idle":
			gestures.cancel(now)                      # something to do: the idle move stops
		if last_state == "sleeping" and st == "idle" and idle_moves and gestures.has("stretch"):
			gestures.play("stretch", now)             # waking up
		last_state = st
	if em != last_emotion:
		if em == "happy":
			gestures.play("bounce", now)
		last_emotion = em
	if speaking and not was_speaking:
		gestures.play("nod_small", now)
	if was_speaking and not speaking and gestures.busy(now) and gestures.meta(gestures.shot, "kind", "") == "talk":
		gestures.cancel(now)
	was_speaking = speaking
	if not waved and bus.connected and t > 0.6:   # hello when the window comes up on a live bus
		waved = true
		gestures.play("wave", now)
	if transcript:
		for ev in bus.lines:
			transcript.add(ev)
	bus.lines.clear()
	for g in bus.gestures:                        # `gesture` events (synth send gesture wave) + session start
		gestures.play(g, now)
	bus.gestures.clear()
	if bus.interrupted:
		gestures.cancel(now)
		bus.interrupted = false
	if st == "listening" and now >= next_small_nod:
		next_small_nod = now + randf_range(2.0, 3.2)
		if not gestures.busy(now):
			gestures.play("nod_small", now)
	if speaking and lvl > 0.45 and now - last_beat > 1.5 and not gestures.busy(now):
		last_beat = now
		var talk: Array = gestures.of_kind("talk")     # now and then a longer hand gesture instead of the beat
		gestures.play(talk.pick_random() if (idle_moves and not talk.is_empty() and randf() < TALK_CHANCE) else "beat", now)
	if st != "idle" or speaking or dancing or em != "neutral":
		next_idle = maxf(next_idle, now + IDLE_AFTER)  # idle moves only once Synth has been idle for a while
	elif idle_moves and now >= next_idle and not gestures.busy(now):
		var moves: Array = gestures.of_kind("idle")
		moves.erase(last_idle)
		if not moves.is_empty():
			last_idle = moves.pick_random()
			gestures.play(last_idle, now)
			next_idle = now + float(gestures.meta(last_idle, "len", 4.0)) + randf_range(IDLE_GAP[0], IDLE_GAP[1])
			print("robot: idle move ", last_idle)
	if now >= next_step:                          # restless feet: a small step in place every 7-15 s
		next_step = now + randf_range(7.0, 15.0)
		if (st == "idle" or st == "listening" or st == "thinking") and not gestures.busy(now) and not dancing:
			gestures.play("step_L" if randf() < 0.5 else "step_R", now)
	if now >= weight_shift_at:                    # idle weight shift every 10-20 s
		weight_shift_at = now + randf_range(10.0, 20.0)
		weight_shift = randf_range(-8.0, 8.0) if st == "idle" else 0.0
	# -- state clip ----------------------------------------------------------------------------------------------
	var clip: String = GesturesT.STATE_CLIP.get(st, "idle")
	if em == "concerned" and clip == "idle":
		clip = "concerned"
	if dancing:                                   # the dance is the state clip, run at the live tempo from the downbeat
		var want: String = snap.get("style", "")
		if style_fixed:
			want = dance_clip
		elif not gestures.has(want) or gestures.meta(want, "kind", "dance") != "dance":
			want = "dance"                         # no style given (or an unknown one): the hand-made dance
		if gestures.state_clip != dance_clip or not was_dancing:     # the dance starts
			dance_clip = want
			gestures.cancel(now)
			gestures.set_state_clip(dance_clip, now)
			gestures.state_t0 = float(snap["dance_t0"])
			print("robot: dance ", dance_clip)
		elif want != dance_clip:                   # another style: change on the edge of an 8-beat phrase
			var edge := int(floor((now - gestures.state_t0) * gestures.state_rate / PHRASE_S))
			if edge != phrase:
				dance_clip = want
				gestures.set_state_clip(dance_clip, now)
				print("robot: dance ", dance_clip)
		clip = dance_clip
		gestures.state_rate = float(snap["bpm"]) / 120.0 * gestures.mult(dance_clip, float(snap["bpm"]))
		phrase = int(floor((now - gestures.state_t0) * gestures.state_rate / PHRASE_S))
	else:
		gestures.state_rate = 1.0
	was_dancing = dancing
	gestures.set_state_clip(clip, now)
	var pose: Dictionary = gestures.pose(now)
	if dancing:                                   # groove: knees dip on every beat, head bobs
		var ph := fmod((now - float(snap["dance_t0"])) * float(snap["bpm"]) / 60.0, 1.0)
		var dip := 4.0 * maxf(0.0, 1.0 - ph * 2.0)
		_legs(pose, "L", dip)
		_legs(pose, "R", dip)
		_add(pose, "neck_ball", Vector3(3.0 * maxf(0.0, 1.0 - ph * 2.0), 0, 0), Vector3.ZERO)
	for j in pose_override:                                                                              # --pose sweep
		_add(pose, j, pose_override[j], Vector3.ZERO)
	# -- procedural layers (degrees, mm) -------------------------------------------------------------------------
	_add(pose, "torso", Vector3.ZERO, Vector3(0, 4.0 * sin(t * TAU / 4.5), 0))                      # breath
	_add(pose, "pelvis", Vector3(0, 0, -0.18 * _pelvis_x), Vector3(_pelvis_x, 0, 0))                  # weight shift
	_pelvis_x = lerpf(_pelvis_x, weight_shift, 0.01)
	var free := absf(_pelvis_x) * 0.8                                                                  # the unloaded leg relaxes
	var fl := "L" if _pelvis_x > 0.0 else "R"
	_legs(pose, fl, free)
	var kb := 0.8 + 0.8 * sin(t * TAU / 4.5 - 1.0)                                                     # knees breathe
	_legs(pose, "L", kb)
	_legs(pose, "R", kb)
	var torso_rot: Vector3 = pose["torso"][0] if pose.has("torso") else Vector3.ZERO
	var head := Vector3(-0.6 * torso_rot.x, -0.6 * torso_rot.y, 0.0)                                   # look-at: counter the lean
	head += Vector3(0.3 * face.gaze.y, 0.3 * face.gaze.x, 0.0)                                         # follow the glance a little
	head += Vector3(1.0 * sin(t * TAU / 7.0), 2.5 * sin(t * TAU / 11.0), 0.0)                          # slow sway
	head += Vector3(0.3 * sin(t * 5.3), 0.3 * sin(t * 4.1 + 1.0), 0.2 * sin(t * 3.7 + 2.0))             # micro-motion
	if em == "puzzled":
		head.z += 7.0
	_add(pose, "neck_ball", head, Vector3.ZERO)
	_add(pose, "shoulder_L", Vector3(1.5 * sin(t * TAU / 9.0), 0, 0.3 * sin(t * 4.7)), Vector3.ZERO)
	_add(pose, "shoulder_R", Vector3(1.5 * sin(t * TAU / 9.0 + 1.0), 0, 0.3 * sin(t * 4.3)), Vector3.ZERO)
	if st == "working":                                                                                  # busy hands
		_add(pose, "wrist_ball_L", Vector3(6.0 * sin(t * 9.0), 0, 0), Vector3.ZERO)
		_add(pose, "wrist_ball_R", Vector3(6.0 * sin(t * 11.0 + 1.0), 0, 0), Vector3.ZERO)
	if st == "thinking":                                                                                 # fingers tap
		_add(pose, "wrist_ball_R", Vector3(-3.0 * maxf(0.0, sin(t * 7.0)), 0, 0), Vector3.ZERO)   # fingers tap
	# -- apply ---------------------------------------------------------------------------------------------------
	for j in joints:
		var n: Node3D = joints[j]
		var base: Array = joint_base[j]
		var rot: Vector3 = pose[j][0] if pose.has(j) else Vector3.ZERO
		var pos: Vector3 = pose[j][1] if pose.has(j) else Vector3.ZERO
		if j == "neck_ball":
			rot = Vector3(clampf(rot.x, -25.0, 25.0), clampf(rot.y, -35.0, 35.0), clampf(rot.z, -15.0, 15.0))
		n.rotation = base[0] + Vector3(deg_to_rad(rot.x), deg_to_rad(rot.y), deg_to_rad(rot.z))
		n.position = base[1] + pos / 1000.0


var _pelvis_x := 0.0


## Fold one leg by `a` degrees with the foot kept flat (hip -a, knee +2a, ankle -a; thigh and shin are equal).
static func _legs(pose: Dictionary, side: String, a: float) -> void:
	_add(pose, "hip_ball_" + side, Vector3(-a, 0, 0), Vector3.ZERO)
	_add(pose, "knee_" + side, Vector3(2.0 * a, 0, 0), Vector3.ZERO)
	_add(pose, "ankle_ball_" + side, Vector3(-a, 0, 0), Vector3.ZERO)


static func _add(pose: Dictionary, j: String, rot: Vector3, pos: Vector3) -> void:
	if not pose.has(j):
		pose[j] = [Vector3.ZERO, Vector3.ZERO]
	pose[j][0] += rot
	pose[j][1] += pos


## Demo mode: no bus needed; walks DEMO every DEMO_STEP s with the step as caption and a fake mouth level while speaking.
func _demo_snap(snap: Dictionary, now: float) -> Dictionary:
	var i := int((now - demo_t0) / DEMO_STEP) % DEMO.size()
	var step: Array = DEMO[i]
	if i != demo_i:
		demo_i = i
		if step[2] != "" and step[2] != "dance":
			gestures.play(step[2], now + 0.4)
		print("robot: demo %d/%d %s" % [i + 1, DEMO.size(), step])
	var s := snap.duplicate()
	s["state"] = step[0]
	s["emotion"] = step[1]
	s["speaking"] = step[0] == "speaking"
	s["caption"] = "%s / %s%s" % [step[0], step[1], ("  +" + step[2]) if step[2] != "" else ""]
	s["caption_alpha"] = 1.0
	if s["speaking"]:
		demo_level = clampf(0.5 + 0.5 * sin(now * 9.0) * sin(now * 2.3), 0.0, 1.0)
		s["level"] = demo_level
		s["shape"] = sin(now * 1.7)
	s["connected"] = true
	s["dance"] = step[2] == "dance"
	s["bpm"] = 120.0
	s["dance_t0"] = demo_t0
	return s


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
			KEY_TAB:
				if transcript:
					transcript.toggle()
			KEY_P:
				cfg["backplates"] = not ScenesT.plates_on
				_rebuild_scene()
				print("robot: backplates ", "on" if ScenesT.plates_on else "off")
			KEY_F:
				_set_fullscreen(not _fullscreen())
				await get_tree().process_frame                                     # the new size is in before the rebuild
				_rebuild_scene()
	elif e is InputEventMouseButton and e.button_index == MOUSE_BUTTON_LEFT and not _fullscreen():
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
