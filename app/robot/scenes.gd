## Locations (O10 / D37): the world around Synth, built from primitives in code. build(name, root) fills `root` with the
## environment, lights, floor and props for one preset and returns a dictionary of the things tick() animates each
## frame (disco lights on the beat, the factory beacon, the sea). The robot stands at the origin facing +Z; the camera
## (main.gd) is not touched. Presets: studio, moon, beach, city, office, factory, disco.
## Backplates (D42, docs/06-backplates-brief.md): a Gemini picture on an unshaded quad far behind the props (moon, beach,
## city at 30 m; factory at 15 m, an interior; the office view 8 m behind a hole in the back wall) with its horizon row
## at the camera's eye height. main.gd sets `plates_on`, `plates_dir`, `eye_y`, `cam_yaw`, `aspect`, `vfov` before
## build(); a missing file = no plate. Fullscreen (D43): on a landscape window `<name>_wide.jpg` (16:9) is preferred
## and the quad is grown to cover the view, so a portrait plate still fills a wide window (cropped, soft).
extends RefCounted

const NAMES := ["studio", "moon", "beach", "city", "office", "factory", "disco"]
const PLATE_DIST := 30.0                              # m behind the robot; the view is 25 m tall there at fov 42
const PLATE_ZOOM := 1.6                               # the plate is this much taller than the view (Brett's mock): big content, cropped

static var plates_on := true
static var plates_dir := ""
static var eye_y := 0.68                              # camera height (aim + height in robot.json)
static var cam_yaw := 0.0                             # radians, the camera orbit (--yaw)
static var cam_dist := 2.0                            # camera distance from the origin (robot.json camera.distance)
static var aspect := 0.6                              # window width / height (480 x 800 = 0.6; fullscreen 16:9 = 1.78)
static var vfov := 42.0                               # vertical fov, degrees (the camera keeps it in every aspect)


static func build(name: String, root: Node3D) -> Dictionary:
	match name:
		"moon":
			return _moon(root)
		"beach":
			return _beach(root)
		"city":
			return _city(root)
		"office":
			return _office(root)
		"factory":
			return _factory(root)
		"disco":
			return _disco(root)
		_:
			return _studio(root)


## Per-frame animation. `phase` is the beat phase 0..1 (from the dance clock when dancing, else a 120 BPM free clock).
static func tick(scene: Dictionary, now: float, phase: float, dancing: bool) -> void:
	match scene.get("kind", ""):
		"disco":
			var ball: Node3D = scene["ball"]
			ball.rotation.y = now * 0.4
			var spots: Array = scene["spots"]
			for i in spots.size():
				var s: SpotLight3D = spots[i]
				var a := now * (0.5 + 0.17 * i) + i * TAU / spots.size()
				s.look_at(Vector3(0.9 * sin(a), 0.0, 0.9 * cos(a) + 0.2), Vector3.UP)
				s.light_energy = (4.0 if dancing else 2.5) * (0.5 + 0.5 * maxf(0.0, 1.0 - phase * 2.0))
			var tiles: Array = scene["tiles"]
			var beat: int = int(now * 2.0) if not dancing else int(scene.get("beat", 0))
			for i in tiles.size():
				var m: StandardMaterial3D = tiles[i]
				var on := ((i * 7 + beat * 3) % 5) < 2
				m.emission_energy_multiplier = (2.5 if on else 0.3) * (0.6 + 0.4 * maxf(0.0, 1.0 - phase * 1.5))
			scene["beat"] = scene.get("beat", 0) + (1 if phase < scene.get("last_phase", 0.0) else 0)
			scene["last_phase"] = phase
		"factory":
			var beacon: OmniLight3D = scene["beacon"]
			beacon.light_energy = 3.0 * maxf(0.0, sin(now * 3.0))
			var bm: StandardMaterial3D = scene["beacon_mat"]
			bm.emission_energy_multiplier = 1.0 + 5.0 * maxf(0.0, sin(now * 3.0))


# -- shared pieces -------------------------------------------------------------------------------------------------------
static func _env(root: Node3D, bg: Color, top: Color, horizon: Color, ground: Color, ambient := 0.6, glow := 0.7) -> Environment:
	var env := Environment.new()
	var sky := Sky.new()
	var sm := ProceduralSkyMaterial.new()
	sm.sky_top_color = top
	sm.sky_horizon_color = horizon
	sm.ground_bottom_color = ground
	sm.ground_horizon_color = horizon.darkened(0.3)
	sky.sky_material = sm
	env.sky = sky
	env.background_mode = Environment.BG_COLOR
	env.background_color = bg
	env.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
	env.ambient_light_sky_contribution = 1.0
	env.ambient_light_energy = ambient
	env.reflected_light_source = Environment.REFLECTION_SOURCE_SKY
	env.tonemap_mode = Environment.TONE_MAPPER_FILMIC
	env.glow_enabled = true
	env.glow_intensity = glow
	env.glow_bloom = 0.05
	env.glow_hdr_threshold = 1.1
	env.ssao_enabled = true
	var we := WorldEnvironment.new()
	we.environment = env
	root.add_child(we)
	return env


static func _sun(root: Node3D, energy: float, rot: Vector3, color := Color.WHITE, shadow := true) -> DirectionalLight3D:
	var l := DirectionalLight3D.new()
	l.light_energy = energy
	l.light_color = color
	l.rotation_degrees = rot
	l.shadow_enabled = shadow
	root.add_child(l)
	return l


static func _omni(root: Node3D, pos: Vector3, energy: float, color := Color.WHITE, range_m := 4.0) -> OmniLight3D:
	var l := OmniLight3D.new()
	l.light_energy = energy
	l.light_color = color
	l.omni_range = range_m
	l.position = pos
	root.add_child(l)
	return l


static func _mat(albedo: Color, rough := 0.6, metal := 0.0, emission := Color.BLACK, energy := 1.0) -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	m.albedo_color = albedo
	m.roughness = rough
	m.metallic = metal
	if emission != Color.BLACK:
		m.emission_enabled = true
		m.emission = emission
		m.emission_energy_multiplier = energy
	return m


static func _mesh(root: Node3D, mesh: Mesh, mat: Material, pos: Vector3, rot := Vector3.ZERO, scale := Vector3.ONE) -> MeshInstance3D:
	var mi := MeshInstance3D.new()
	mi.mesh = mesh
	mi.material_override = mat
	mi.position = pos
	mi.rotation_degrees = rot
	mi.scale = scale
	root.add_child(mi)
	return mi


static func _box(root: Node3D, size: Vector3, mat: Material, pos: Vector3, rot := Vector3.ZERO) -> MeshInstance3D:
	var b := BoxMesh.new()
	b.size = size
	return _mesh(root, b, mat, pos, rot)


static func _cyl(root: Node3D, r: float, h: float, mat: Material, pos: Vector3, rot := Vector3.ZERO, r_top := -1.0) -> MeshInstance3D:
	var c := CylinderMesh.new()
	c.top_radius = r if r_top < 0.0 else r_top
	c.bottom_radius = r
	c.height = h
	return _mesh(root, c, mat, pos, rot)


static func _sphere(root: Node3D, r: float, mat: Material, pos: Vector3, scale := Vector3.ONE) -> MeshInstance3D:
	var s := SphereMesh.new()
	s.radius = r
	s.height = 2.0 * r
	return _mesh(root, s, mat, pos, Vector3.ZERO, scale)


static func _plane(root: Node3D, size: Vector2, mat: Material, pos := Vector3.ZERO) -> MeshInstance3D:
	var p := PlaneMesh.new()
	p.size = size
	return _mesh(root, p, mat, pos)


## A backplate: an unshaded textured quad facing the camera at `dist`, sized to cover the view in both axes (5 % margin)
## times `zoom` (1.6 = the mock: the content fills the background, the plate's top and bottom are cropped), its horizon
## row (fraction from the top) at the camera's eye height (+ `lift` m). On a landscape window `<name>_wide.jpg` is used
## when it exists, with `horizon_wide` and `zoom_wide` (default: the same). Fog applies (same air as the props); no
## light, no shadow. Returns null when plates are off or the file is missing, so a preset can keep its code-only version.
static func _plate(root: Node3D, file: String, dist := PLATE_DIST, zoom := PLATE_ZOOM, horizon := 0.5, lift := 0.0, horizon_wide := -1.0, zoom_wide := -1.0) -> MeshInstance3D:
	if not plates_on or plates_dir == "":
		return null
	var path := plates_dir.path_join(file)
	var img: Image = null
	if aspect > 1.0:
		var wide := plates_dir.path_join(file.get_basename() + "_wide." + file.get_extension())
		if FileAccess.file_exists(wide):
			img = Image.load_from_file(wide)
			if img != null and not img.is_empty():
				path = wide
				if horizon_wide >= 0.0:
					horizon = horizon_wide
				if zoom_wide > 0.0:
					zoom = zoom_wide
	if img == null or img.is_empty():
		img = Image.load_from_file(path)
	if img == null or img.is_empty():
		print("robot: no backplate ", path)
		return null
	img.generate_mipmaps()
	var tex := ImageTexture.create_from_image(img)
	var q := QuadMesh.new()
	var img_aspect := float(img.get_width()) / float(img.get_height())
	var view_h := 2.0 * (dist + cam_dist) * tan(deg_to_rad(vfov / 2.0)) * 1.05            # the frame at the plate
	var h := maxf(view_h, view_h * aspect / img_aspect) * zoom
	q.size = Vector2(h * img_aspect, h)
	var m := StandardMaterial3D.new()
	m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	m.albedo_texture = tex
	m.texture_filter = BaseMaterial3D.TEXTURE_FILTER_LINEAR_WITH_MIPMAPS_ANISOTROPIC
	var y := eye_y + lift - (horizon - 0.5) * h
	var mi := _mesh(root, q, m, Vector3(-dist * sin(cam_yaw), y, -dist * cos(cam_yaw)), Vector3(0, rad_to_deg(cam_yaw), 0))
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	mi.name = "backplate"
	return mi


## A panorama sky of random stars (seeded), used by the moon and the city.
static func _star_sky(env: Environment, n: int, seed_v: int, tint := Color(1, 1, 1)) -> void:
	var img := Image.create(1024, 512, false, Image.FORMAT_RGB8)
	img.fill(Color.BLACK)
	var rng := RandomNumberGenerator.new()
	rng.seed = seed_v
	for i in n:
		var x := rng.randi_range(0, 1023)
		var y := rng.randi_range(0, 300)                # upper part of the sky only
		var b := rng.randf_range(0.3, 1.0)
		img.set_pixel(x, y, tint * b)
		if b > 0.85:
			img.set_pixel((x + 1) % 1024, y, tint * b * 0.5)
	var tex := ImageTexture.create_from_image(img)
	var pm := PanoramaSkyMaterial.new()
	pm.panorama = tex
	env.sky.sky_material = pm
	env.background_mode = Environment.BG_SKY


# -- presets -------------------------------------------------------------------------------------------------------------
static func _studio(root: Node3D) -> Dictionary:
	_env(root, Color(0.063, 0.075, 0.11), Color(0.35, 0.45, 0.6), Color(0.7, 0.72, 0.78), Color(0.12, 0.12, 0.14))
	_sun(root, 1.6, Vector3(-38, 35, 0))
	_omni(root, Vector3(-1.2, 0.9, 1.4), 1.2)
	_omni(root, Vector3(0.8, 1.4, -1.2), 1.0, Color(0.7, 0.9, 1.0))
	_cyl(root, 1.2 if aspect <= 1.0 else 2.4, 0.02, _mat(Color(0.09, 0.1, 0.14), 0.35, 0.2), Vector3(0, -0.01, 0))   # the stage disc, wider on a wide window
	return {"kind": "studio"}


static func _moon(root: Node3D) -> Dictionary:
	var env := _env(root, Color.BLACK, Color.BLACK, Color(0.02, 0.02, 0.03), Color(0.25, 0.25, 0.25), 0.25, 0.5)
	_star_sky(env, 900, 7)
	_sun(root, 2.6, Vector3(-28, 60, 0), Color(1.0, 0.98, 0.95))
	_omni(root, Vector3(-1.5, 0.6, 1.5), 0.35, Color(0.6, 0.7, 1.0), 5.0)                      # earthshine
	var ground := _mat(Color(0.42, 0.42, 0.41), 0.95)
	_plane(root, Vector2(80, 80), ground, Vector3(0, -0.01, 0))
	var rim := _mat(Color(0.5, 0.5, 0.49), 0.95)
	var rng := RandomNumberGenerator.new()
	rng.seed = 3
	for i in 14:                                                                               # crater rims
		var a := rng.randf() * TAU
		var d := rng.randf_range(1.6, 9.0)
		var r := rng.randf_range(0.25, 1.4)
		var t := TorusMesh.new()
		t.inner_radius = r * 0.8
		t.outer_radius = r
		_mesh(root, t, rim, Vector3(d * sin(a), -0.02, d * cos(a)), Vector3.ZERO, Vector3(1, 0.25, 1))
	for i in 10:                                                                               # rocks
		var a := rng.randf() * TAU
		var d := rng.randf_range(1.3, 7.0)
		var r := rng.randf_range(0.05, 0.22)
		_sphere(root, r, _mat(Color(0.33, 0.33, 0.33), 0.9), Vector3(d * sin(a), r * 0.5, d * cos(a)),
				Vector3(1.0, rng.randf_range(0.5, 0.8), rng.randf_range(0.8, 1.3)))
	if _plate(root, "moon.jpg", PLATE_DIST, 1.3) == null:                                  # less zoom: the whole Earth stays in                                                      # the plate has its own Earth
		var earth := _mat(Color(0.25, 0.45, 0.85), 0.5, 0.0, Color(0.15, 0.3, 0.6), 0.6)
		_sphere(root, 2.2, earth, Vector3(-9.0, 5.0, -28.0))
		_sphere(root, 2.25, _mat(Color(1, 1, 1, 0.35), 0.6), Vector3(-9.0, 5.0, -28.0), Vector3(1.0, 1.0, 1.0)).material_override.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	return {"kind": "moon"}


static func _beach(root: Node3D) -> Dictionary:
	var env := _env(root, Color(0.55, 0.75, 0.95), Color(0.25, 0.5, 0.9), Color(0.85, 0.9, 0.95), Color(0.76, 0.7, 0.55), 0.9, 0.5)
	env.background_mode = Environment.BG_SKY
	var sun := _sun(root, 2.4, Vector3(-42, -30, 0), Color(1.0, 0.96, 0.88))
	sun.light_angular_distance = 1.0
	_omni(root, Vector3(1.5, 1.0, 1.5), 0.5, Color(1.0, 0.9, 0.8), 5.0)
	_plane(root, Vector2(60, 24), _mat(Color(0.86, 0.78, 0.58), 1.0), Vector3(0, -0.01, 4.0))              # sand
	var sea := ShaderMaterial.new()
	var sh := Shader.new()
	sh.code = """
shader_type spatial;
uniform vec3 deep : source_color = vec3(0.05, 0.3, 0.5);
uniform vec3 shallow : source_color = vec3(0.2, 0.65, 0.7);
void vertex() {
	float w = sin(VERTEX.x * 1.3 + TIME * 1.1) * 0.03 + sin(VERTEX.z * 2.1 - TIME * 0.8) * 0.025;
	VERTEX.y += w;
}
void fragment() {
	float f = clamp((VERTEX.z + 20.0) / 30.0, 0.0, 1.0);
	ALBEDO = mix(deep, shallow, f * f);
	METALLIC = 0.2;
	ROUGHNESS = 0.12;
	float foam = smoothstep(0.92, 1.0, f) * (0.5 + 0.5 * sin(VERTEX.x * 3.0 + TIME * 2.0));
	ALBEDO = mix(ALBEDO, vec3(0.95), foam * 0.8);
}
"""
	sea.shader = sh
	var sp := PlaneMesh.new()
	sp.size = Vector2(80, 60)
	sp.subdivide_width = 60
	sp.subdivide_depth = 40
	_mesh(root, sp, sea, Vector3(0, -0.03, -38.0))                                                         # sea behind
	_plate(root, "beach.jpg")
	var trunk := _mat(Color(0.45, 0.32, 0.2), 0.9)
	var frond := _mat(Color(0.2, 0.5, 0.2), 0.8)
	for p in [[Vector3(-2.6, 0, -3.0), 12.0], [Vector3(3.0, 0, -4.5), -9.0]]:
		var base: Vector3 = p[0]
		var lean: float = p[1]
		_cyl(root, 0.07, 2.4, trunk, base + Vector3(0, 1.2, 0), Vector3(0, 0, lean), 0.05)
		var top := base + Vector3(-sin(deg_to_rad(lean)) * 2.4, 2.4, 0)
		for k in 7:
			var a := k * TAU / 7.0
			_box(root, Vector3(1.4, 0.03, 0.3), frond, top + Vector3(0.6 * cos(a), 0.05, 0.6 * sin(a)), Vector3(0, -rad_to_deg(a), -25))
	_sphere(root, 0.12, _mat(Color(0.95, 0.92, 0.85), 0.8), Vector3(1.2, 0.08, 1.4), Vector3(1.0, 0.7, 1.0))   # a shell-ish stone
	return {"kind": "beach"}


static func _city(root: Node3D) -> Dictionary:
	var env := _env(root, Color(0.02, 0.02, 0.05), Color(0.02, 0.02, 0.06), Color(0.12, 0.08, 0.2), Color(0.03, 0.03, 0.05), 0.35, 1.0)
	_star_sky(env, 300, 11, Color(0.8, 0.85, 1.0))
	env.fog_enabled = true
	env.fog_light_color = Color(0.15, 0.1, 0.3)
	env.fog_density = 0.012
	env.ssr_enabled = true
	_sun(root, 0.35, Vector3(-50, 20, 0), Color(0.5, 0.6, 1.0), false)                              # moonlight
	_omni(root, Vector3(-1.4, 1.2, 1.2), 1.4, Color(1.0, 0.3, 0.7), 5.0)                             # neon pink
	_omni(root, Vector3(1.6, 1.0, 0.8), 1.2, Color(0.2, 0.8, 1.0), 5.0)                              # neon cyan
	_plane(root, Vector2(60, 60), _mat(Color(0.05, 0.05, 0.07), 0.12, 0.4), Vector3(0, -0.01, 0))     # wet street
	var win := Image.create(8, 64, false, Image.FORMAT_RGB8)
	win.fill(Color(0.06, 0.06, 0.08))
	var rng := RandomNumberGenerator.new()
	rng.seed = 5
	for y in 64:
		for x in 8:
			if y % 2 == 0 and x % 2 == 0 and rng.randf() < 0.55:
				win.set_pixel(x, y, Color(1.0, 0.9, 0.6) * rng.randf_range(0.6, 1.0))
	var wtex := ImageTexture.create_from_image(win)
	var plate := _plate(root, "city.jpg", PLATE_DIST, 2.0, 0.5, 0.0, 0.655, 1.0)  # portrait: zoomed on the skyline; wide: whole, its towers frame the edges
	for i in 26:                                                                                      # towers
		var a := rng.randf_range(-1.1, 1.1) + (PI if rng.randf() < 0.5 else 0.0)
		var d := rng.randf_range(5.0, 22.0)
		var h := rng.randf_range(3.0, 14.0)
		var w := rng.randf_range(1.2, 3.0)
		if plate != null:                                                                          # the plate's towers are the city (Brett: the code ones masked it)
			break
		var m := StandardMaterial3D.new()
		m.albedo_texture = wtex
		m.emission_enabled = true
		m.emission_texture = wtex
		m.emission_energy_multiplier = 1.6
		m.uv1_scale = Vector3(1.0, h / 4.0, 1.0)
		m.texture_filter = BaseMaterial3D.TEXTURE_FILTER_NEAREST
		_box(root, Vector3(w, h, w), m, Vector3(d * sin(a), h / 2.0, -abs(d * cos(a)) - 2.0))
	var neon_p := _mat(Color(1, 0.2, 0.6), 0.5, 0.0, Color(1, 0.2, 0.6), 4.0)
	var neon_c := _mat(Color(0.2, 0.9, 1.0), 0.5, 0.0, Color(0.2, 0.9, 1.0), 4.0)
	_box(root, Vector3(0.06, 1.6, 0.06), neon_p, Vector3(-2.2, 1.0, -2.6))
	_box(root, Vector3(1.2, 0.06, 0.06), neon_c, Vector3(2.4, 1.5, -3.2))
	_box(root, Vector3(0.06, 0.9, 0.06), neon_c, Vector3(2.4, 1.0, -3.2))
	return {"kind": "city"}


static func _office(root: Node3D) -> Dictionary:
	# Synth stands behind a desk (Brett): the desk is between him and the camera with its top at his belt, and the
	# back wall has one big window behind him with the Gemini glass picture in it (code-only: a pale emissive panel).
	var env := _env(root, Color(0.86, 0.87, 0.9), Color(0.6, 0.75, 0.95), Color(0.9, 0.92, 0.95), Color(0.5, 0.48, 0.45), 0.8, 0.4)
	env.background_mode = Environment.BG_COLOR
	_sun(root, 1.5, Vector3(-35, -50, 0), Color(1.0, 0.97, 0.9))                                     # daylight from the window
	_omni(root, Vector3(0.5, 0.9, 0.72), 0.9, Color(1.0, 0.85, 0.6), 2.5)                             # desk lamp
	_plane(root, Vector2(12, 12), _mat(Color(0.42, 0.44, 0.5), 0.95))                                  # carpet
	var wood := _mat(Color(0.55, 0.38, 0.24), 0.45, 0.0)
	var dark_wood := _mat(Color(0.35, 0.24, 0.15), 0.6)
	_box(root, Vector3(1.7, 0.04, 0.7), wood, Vector3(0, 0.42, 0.85))                                  # desk top, z 0.5..1.2
	_box(root, Vector3(1.7, 0.38, 0.03), dark_wood, Vector3(0, 0.21, 1.19))                             # modesty panel, camera side
	for x in [-0.82, 0.82]:
		_box(root, Vector3(0.04, 0.4, 0.66), dark_wood, Vector3(x, 0.2, 0.85))                           # desk sides
	var win_w := 1.8                                                                                   # the window: sill 0.3, head 1.55 (Brett: lower, the view higher)
	var win_h := 1.25
	var win_y := 0.925
	var wall := _mat(Color(0.88, 0.88, 0.86), 0.9)                                                     # back wall in four pieces around the opening
	for x in [-1.0, 1.0]:
		_box(root, Vector3(3.0 - win_w / 2, 3.0, 0.1), wall, Vector3(x * (1.5 + win_w / 4), 1.2, -0.8))
	_box(root, Vector3(win_w, 1.5 - (win_y + win_h / 2 - 1.2), 0.1), wall, Vector3(0, (2.7 + win_y + win_h / 2) / 2, -0.8))
	_box(root, Vector3(win_w, (win_y - win_h / 2) + 0.3, 0.1), wall, Vector3(0, (win_y - win_h / 2 - 0.3) / 2, -0.8))
	if _plate(root, "office_window.jpg", 8.0, 0.86, 0.57, 1.9) == null:                                # the view, 8 m out (7 m tall), skyline above Synth's head
		_box(root, Vector3(win_w, win_h, 0.04), _mat(Color(0.75, 0.85, 1.0), 0.3, 0.0, Color(0.7, 0.82, 1.0), 1.4), Vector3(0.0, win_y, -0.78))
	var frame := _mat(Color(0.95, 0.95, 0.95), 0.6)
	for x in [-win_w / 2 - 0.02, 0.0, win_w / 2 + 0.02]:                                              # jambs and the centre mullion
		_box(root, Vector3(0.04, win_h + 0.08, 0.05), frame, Vector3(x, win_y, -0.72))
	_box(root, Vector3(win_w + 0.08, 0.04, 0.05), frame, Vector3(0.0, win_y + win_h / 2 + 0.02, -0.72))   # head
	_box(root, Vector3(win_w + 0.16, 0.05, 0.14), frame, Vector3(0.0, win_y - win_h / 2 - 0.02, -0.67))   # sill
	var dark := _mat(Color(0.12, 0.12, 0.13), 0.5, 0.3)
	_box(root, Vector3(0.6, 0.36, 0.03), dark, Vector3(-0.6, 0.78, 0.75), Vector3(0, -25, 0))           # monitor, its back to the camera
	_box(root, Vector3(0.54, 0.3, 0.01), _mat(Color(0.1, 0.12, 0.18), 0.3, 0.0, Color(0.2, 0.35, 0.6), 1.3), Vector3(-0.61, 0.78, 0.73), Vector3(0, -25, 0))
	_cyl(root, 0.03, 0.16, dark, Vector3(-0.6, 0.52, 0.75))
	_cyl(root, 0.11, 0.015, dark, Vector3(-0.6, 0.45, 0.75))
	_box(root, Vector3(0.42, 0.02, 0.14), _mat(Color(0.2, 0.2, 0.22), 0.6), Vector3(-0.22, 0.45, 1.0), Vector3(0, 8, 0))   # keyboard
	_cyl(root, 0.045, 0.1, _mat(Color(0.95, 0.95, 0.95), 0.4), Vector3(0.3, 0.49, 1.05))                # mug
	var sage := _mat(Color(0.72, 0.8, 0.66), 0.35, 0.6)                                                 # anglepoise lamp (Brett's model, in primitives)
	var chrome := _mat(Color(0.8, 0.8, 0.82), 0.2, 0.9)
	_cyl(root, 0.08, 0.015, chrome, Vector3(0.65, 0.45, 0.7))                                           # base
	_cyl(root, 0.012, 0.3, sage, Vector3(0.7, 0.59, 0.7), Vector3(0, 0, -20))                           # lower arm, leaning out
	_sphere(root, 0.02, dark, Vector3(0.753, 0.732, 0.7))                                               # elbow
	_cyl(root, 0.012, 0.3, sage, Vector3(0.667, 0.855, 0.7), Vector3(0, 0, 35))                         # upper arm, back over the desk
	_cyl(root, 0.09, 0.12, _mat(Color(0.72, 0.8, 0.66), 0.35, 0.6, Color(1.0, 0.85, 0.6), 0.6), Vector3(0.55, 0.95, 0.7), Vector3(0, 0, -50), 0.03)   # bell shade
	_cyl(root, 0.14, 0.3, _mat(Color(0.6, 0.45, 0.35), 0.7), Vector3(1.25, 0.15, -0.45))                # a plant by the window
	for v in [Vector3(1.25, 0.5, -0.45), Vector3(1.1, 0.62, -0.4), Vector3(1.38, 0.6, -0.52), Vector3(1.22, 0.74, -0.5)]:
		_sphere(root, 0.16, _mat(Color(0.2, 0.45, 0.2), 0.8), v, Vector3(1.0, 1.25, 1.0))
	_box(root, Vector3(0.8, 1.9, 0.3), dark_wood, Vector3(-1.6, 0.95, -0.6))                             # a bookcase, left
	var rng := RandomNumberGenerator.new()
	rng.seed = 7
	for shelf in 4:
		var x := -1.93
		while x < -1.3:
			var w := rng.randf_range(0.03, 0.06)
			_box(root, Vector3(w, rng.randf_range(0.2, 0.3), 0.2), _mat(Color(rng.randf_range(0.2, 0.8), rng.randf_range(0.2, 0.6), rng.randf_range(0.2, 0.7), 1.0), 0.7), Vector3(x + w / 2, 0.2 + shelf * 0.45, -0.58))
			x += w + 0.005
	return {"kind": "office"}


static func _factory(root: Node3D) -> Dictionary:
	var env := _env(root, Color(0.06, 0.06, 0.06), Color(0.08, 0.08, 0.08), Color(0.2, 0.18, 0.15), Color(0.08, 0.08, 0.08), 0.45, 0.8)
	env.fog_enabled = true
	env.fog_light_color = Color(0.25, 0.22, 0.18)
	env.fog_density = 0.02
	_sun(root, 0.6, Vector3(-60, 30, 0), Color(0.9, 0.85, 0.75))
	_omni(root, Vector3(-1.5, 2.2, 0.5), 2.0, Color(1.0, 0.72, 0.4), 6.0)                               # sodium lamps
	_omni(root, Vector3(2.0, 2.2, -1.5), 1.6, Color(1.0, 0.72, 0.4), 6.0)
	_plane(root, Vector2(40, 40), _mat(Color(0.3, 0.3, 0.29), 0.85), Vector3(0, -0.01, 0))              # concrete
	_plate(root, "factory.jpg", 15.0, PLATE_ZOOM, 0.51, 0.0, 0.5)                                       # the far end of the hall
	var stripe := _mat(Color(0.9, 0.75, 0.1), 0.7)
	for i in 6:
		_box(root, Vector3(0.5, 0.003, 0.12), stripe, Vector3(-1.9 + i * 0.75, 0.0, 1.1), Vector3(0, 45, 0))
	var steel := _mat(Color(0.45, 0.47, 0.5), 0.5, 0.8)
	var pipe := _mat(Color(0.5, 0.35, 0.25), 0.6, 0.4)
	for i in 3:                                                                                        # pipes along the back
		_cyl(root, 0.1 + 0.04 * i, 12.0, pipe if i != 1 else steel, Vector3(0, 1.9 + 0.35 * i, -3.2 - 0.3 * i), Vector3(0, 0, 90))
	for x in [-3.5, 0.0, 3.5]:                                                                          # columns
		_box(root, Vector3(0.3, 4.0, 0.3), steel, Vector3(x, 2.0, -3.6))
	_box(root, Vector3(5.0, 0.12, 0.7), _mat(Color(0.15, 0.15, 0.16), 0.7, 0.3), Vector3(0.5, 0.45, -2.0))   # conveyor
	for i in 12:
		_cyl(root, 0.05, 0.7, steel, Vector3(-1.9 + i * 0.44, 0.52, -2.0), Vector3(90, 0, 0))
	for x in [-1.3, 0.6, 1.9]:
		_box(root, Vector3(0.35, 0.3, 0.35), _mat(Color(0.75, 0.55, 0.3), 0.8), Vector3(x, 0.72, -2.0))     # crates on the belt
	_box(root, Vector3(0.9, 1.3, 0.6), _mat(Color(0.2, 0.22, 0.24), 0.6, 0.5), Vector3(-2.8, 0.65, -1.8))    # a machine
	var bmat := _mat(Color(1.0, 0.3, 0.1), 0.3, 0.0, Color(1.0, 0.3, 0.1), 2.0)
	_sphere(root, 0.09, bmat, Vector3(-2.8, 1.4, -1.8))
	var beacon := _omni(root, Vector3(-2.8, 1.5, -1.6), 2.0, Color(1.0, 0.35, 0.1), 4.0)
	return {"kind": "factory", "beacon": beacon, "beacon_mat": bmat}


static func _disco(root: Node3D) -> Dictionary:
	var env := _env(root, Color(0.01, 0.0, 0.02), Color(0.01, 0.0, 0.02), Color(0.05, 0.02, 0.08), Color(0.02, 0.01, 0.03), 0.2, 1.2)
	_sun(root, 0.15, Vector3(-60, 0, 0), Color(0.6, 0.5, 1.0), false)
	var tiles: Array = []
	var cols := [Color(1, 0.2, 0.5), Color(0.2, 0.6, 1), Color(1, 0.8, 0.1), Color(0.3, 1, 0.5), Color(0.8, 0.3, 1)]
	for ix in range(-4, 5):
		for iz in range(-3, 5):
			var m := _mat(Color(0.05, 0.05, 0.06), 0.15, 0.3, cols[(ix * 3 + iz * 5 + 40) % cols.size()], 0.3)
			_box(root, Vector3(0.48, 0.02, 0.48), m, Vector3(ix * 0.5, -0.015, iz * 0.5))
			tiles.append(m)
	_box(root, Vector3(8, 4, 0.1), _mat(Color(0.05, 0.03, 0.08), 0.8), Vector3(0, 2.0, -3.0))            # back wall
	var ball := Node3D.new()
	ball.position = Vector3(0, 2.3, -0.6)
	root.add_child(ball)
	_sphere(ball, 0.22, _mat(Color(0.9, 0.9, 0.95), 0.05, 1.0), Vector3.ZERO)
	var facet := _mat(Color(1, 1, 1), 0.1, 1.0, Color(1, 1, 1), 1.5)
	var rng := RandomNumberGenerator.new()
	rng.seed = 9
	for i in 60:                                                                                       # sparkle facets
		var th := rng.randf() * TAU
		var ph := rng.randf_range(-1.2, 1.2)
		var p := Vector3(cos(ph) * sin(th), sin(ph), cos(ph) * cos(th)) * 0.225
		_box(ball, Vector3(0.03, 0.03, 0.005), facet, p, Vector3(-rad_to_deg(ph), rad_to_deg(th), 0))
	_cyl(root, 0.01, 0.8, _mat(Color(0.3, 0.3, 0.3), 0.5, 0.8), Vector3(0, 2.9, -0.6))
	var spots: Array = []
	for i in 4:
		var s := SpotLight3D.new()
		s.position = Vector3(-2.0 + 1.33 * i, 2.8, 1.2)
		s.light_color = cols[i]
		s.light_energy = 3.0
		s.spot_range = 6.0
		s.spot_angle = 14.0
		root.add_child(s)
		spots.append(s)
	for x in [-2.5, 2.5]:                                                                              # speaker stacks
		_box(root, Vector3(0.6, 1.2, 0.5), _mat(Color(0.08, 0.08, 0.08), 0.7), Vector3(x, 0.6, -2.2))
		_cyl(root, 0.2, 0.02, _mat(Color(0.2, 0.2, 0.2), 0.6), Vector3(x, 0.8, -1.94), Vector3(90, 0, 0))
		_cyl(root, 0.08, 0.02, _mat(Color(0.2, 0.2, 0.2), 0.6), Vector3(x, 0.35, -1.94), Vector3(90, 0, 0))
	return {"kind": "disco", "ball": ball, "spots": spots, "tiles": tiles}
