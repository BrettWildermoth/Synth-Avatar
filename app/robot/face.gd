## The screen face (D29): drawn every frame into the SubViewport that is the screen's emission texture.
## Coordinates: the viewport is the 330 x 273 mm screen at 2 px per mm (660 x 546). Eyes blink, glance and squash
## (happy); no brows: the mood is in the upper lids (a tilted black cut over each eye) and the eye size; the mouth is an
## equaliser of glowing bars driven by the voice's `mouth` level + shape, low on the screen.
extends Control

const PX := 2.0                                  # px per mm
const CX := 165.0                                # screen centre x, mm
const EYE_Y := 98.0                              # eye centre from the top, mm (upper third)
const EYE_DX := 58.0
const EYE_W := 40.0
const EYE_H := 60.0
const MOUTH_Y := 198.0                           # lower quarter
const BARS := 9
const SPAN := 135.0
const GLOW := Color(90 / 255.0, 225 / 255.0, 1.0)
const DIM := Color(90 / 255.0, 225 / 255.0, 1.0, 0.28)
const BLINK_S := 0.16
const SMOOTH_LEVEL := 0.04
const SMOOTH_SHAPE := 0.06

var rng := RandomNumberGenerator.new()
var next_blink := 0.0
var blink_start := -1.0
var gaze := Vector2.ZERO                         # mm, slow wander
var gaze_target := Vector2.ZERO
var next_glance := 0.0
var level_drawn := 0.0
var shape_drawn := 0.0
var bar_phase: Array[float] = []
var snap := {"state": "idle", "emotion": "neutral", "speaking": false, "level": 0.0, "shape": 0.0}
var now := 0.0
var last := -1.0
var mood_mix := {"happy": 0.0, "puzzled": 0.0, "concerned": 0.0, "thinking": 0.0}


func _ready() -> void:
	rng.seed = 7
	for i in BARS:
		bar_phase.append(rng.randf() * TAU)


## Per frame from main: the bus snapshot and the wall clock.
func update(s: Dictionary, t: float) -> void:
	snap = s
	now = t
	var dt := 0.0 if last < 0.0 else clampf(t - last, 0.0, 0.5)
	last = t
	var k := func(tau: float) -> float: return 1.0 - exp(-dt / tau) if dt > 0.0 else 1.0
	level_drawn += k.call(SMOOTH_LEVEL) * (float(s["level"]) - level_drawn)
	var sh: float = float(s["shape"]) if float(s["level"]) > 0.0 else 0.0
	shape_drawn += k.call(SMOOTH_SHAPE) * (sh - shape_drawn)
	# moods ramp in and out over 0.3 s
	var st: String = s["state"]
	var em: String = s["emotion"]
	var want := {"happy": em == "happy", "puzzled": em == "puzzled", "concerned": em == "concerned" or st == "error",
				 "thinking": (st == "thinking" or st == "working") and em == "neutral"}
	for m in mood_mix:
		var target := 1.0 if want[m] else 0.0
		mood_mix[m] = move_toward(mood_mix[m], target, dt / 0.3)
	# blinks every 3-5 s (not while sleeping: eyes stay shut)
	if next_blink == 0.0:
		next_blink = t + rng.randf_range(3.0, 5.0)
	if blink_start < 0.0 and t >= next_blink:
		blink_start = t
	if blink_start >= 0.0 and t - blink_start > BLINK_S:
		blink_start = -1.0
		next_blink = t + rng.randf_range(3.0, 5.0)
	# glances: a new small gaze target every 2-6 s while idle, up-aside while thinking, on you while listening
	if t >= next_glance:
		next_glance = t + rng.randf_range(2.0, 6.0)
		gaze_target = Vector2(rng.randf_range(-8.0, 8.0), rng.randf_range(-5.0, 5.0))
	var gt := gaze_target
	if st == "listening" or st == "speaking" or bool(s["speaking"]):
		gt = Vector2.ZERO
	elif st == "thinking":
		gt = Vector2(12.0, -14.0)
	elif st == "working":
		gt = Vector2(-6.0, 10.0)
	gaze = gaze.lerp(gt, clampf(dt / 0.25, 0.0, 1.0))
	queue_redraw()


func eye_open() -> float:
	if snap["state"] == "sleeping":
		return 0.06
	if blink_start >= 0.0:
		var u := (now - blink_start) / BLINK_S            # 0..1: close then open
		return maxf(0.06, 1.0 - sin(u * PI))
	return 1.0


func _draw() -> void:
	draw_rect(Rect2(Vector2.ZERO, size), Color.BLACK)
	var st: String = snap["state"]
	var dim := st == "sleeping"
	var col := DIM if dim else GLOW
	var open := eye_open()
	var happy: float = mood_mix["happy"]
	var puzzled: float = mood_mix["puzzled"]
	var concerned: float = mood_mix["concerned"]
	var thinking: float = mood_mix["thinking"]
	for sx: float in [-1.0, 1.0]:
		var cx := (CX + sx * EYE_DX + gaze.x) * PX
		var cy := (EYE_Y + gaze.y) * PX
		var w := EYE_W * PX
		var h := EYE_H * PX * open
		# puzzled: the left eye opens wide, the right narrows; concerned: both a little smaller
		if sx > 0.0:
			h *= 1.0 - 0.3 * puzzled
		else:
			h *= 1.0 + 0.1 * puzzled; w *= 1.0 + 0.08 * puzzled
		h *= 1.0 - 0.12 * concerned
		var r := minf(w, h) / 2.0
		var rect := Rect2(cx - w / 2.0, cy - h / 2.0, w, h)
		_rounded(rect, r, col)
		if happy > 0.0 and open > 0.5:                   # squash into a smile crescent: a dark bite from below
			var bite := Rect2(cx - w * 0.6, cy + h * (0.15 - 0.05 * happy), w * 1.2, h * 0.9)
			_rounded(bite, minf(bite.size.x, bite.size.y) / 2.0, Color(0, 0, 0, happy))
		# upper lid (EVE-style, no brows): a black cut over the top of the eye; how far it drops at the inner and
		# outer end (fractions of the eye height) carries the mood
		var drop_in := 0.0
		var drop_out := 0.0
		if thinking > 0.0:                                # hmmm: half-lidded, the eye on the hand side squints more
			drop_in += (0.22 + 0.14 * maxf(0.0, sx)) * thinking; drop_out += (0.26 + 0.1 * maxf(0.0, sx)) * thinking
		if puzzled > 0.0 and sx > 0.0:                    # the narrowed eye: lid slopes down towards the nose
			drop_in += 0.3 * puzzled; drop_out += 0.08 * puzzled
		if concerned > 0.0:                               # outer ends droop: worried
			drop_in += 0.04 * concerned; drop_out += 0.38 * concerned
		if open > 0.5 and (drop_in > 0.0 or drop_out > 0.0):
			var top := cy - h / 2.0
			var x_in := cx - sx * w * 0.7
			var x_out := cx + sx * w * 0.7
			var lid := PackedVector2Array([Vector2(x_in, top - h), Vector2(x_out, top - h),
										   Vector2(x_out, top + drop_out * h), Vector2(x_in, top + drop_in * h)])
			draw_colored_polygon(lid, Color.BLACK)
	_mouth(col, happy, concerned, thinking, dim)


func _mouth(col: Color, happy: float, concerned: float, thinking: float, dim: bool) -> void:
	var span := SPAN * (1.0 + 0.22 * shape_drawn) * (1.0 - 0.3 * thinking)   # oo narrows, ee widens; hmmm: short
	var lvl := level_drawn
	var curve := 12.0 * (1.0 + 1.2 * happy) * (1.0 - thinking) - 18.0 * concerned - 3.0 * thinking   # mm: + = smile
	var shift := 16.0 * thinking                        # hmmm: the mouth pulls towards the hand side
	for i in BARS:
		var t := float(i) / (BARS - 1) - 0.5
		var bx := CX + shift + t * span
		var by := MOUTH_Y + curve * (1.0 - 4.0 * t * t) - curve * 0.5
		var profile := 1.0 - absf(t) * 1.4                # centre bars tallest
		var rest := 6.0 + 10.0 * profile
		var dance := 0.7 + 0.3 * sin(now * (9.0 + i) + bar_phase[i])
		var h := rest + lvl * 70.0 * maxf(0.2, profile) * dance
		if dim:
			h = rest * 0.6
		var w := 11.0
		var rect := Rect2((bx - w / 2.0) * PX, (by - h / 2.0) * PX, w * PX, h * PX)
		var c := col
		if lvl > 0.0:
			c = Color(col.r, col.g, col.b, minf(1.0, col.a + 0.3 * lvl))
		_rounded(rect, w * PX / 2.0, c)


func _rounded(rect: Rect2, r: float, c: Color) -> void:
	var sb := StyleBoxFlat.new()
	sb.bg_color = c
	sb.set_corner_radius_all(int(r))
	draw_style_box(sb, rect)
