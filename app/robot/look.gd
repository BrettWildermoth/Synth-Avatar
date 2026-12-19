## The Look table (design spec 3.4) for the robot's status lights: state + emotion + time -> colour, gain, chase.
## Ported from the sprite window's look.py (D23); the ear rings and chest lamp replace the jacket piping (D29).
extends RefCounted

const CYAN := Color(80 / 255.0, 220 / 255.0, 1.0)
const AMBER := Color(1.0, 170 / 255.0, 60 / 255.0)
const RED := Color(1.0, 60 / 255.0, 60 / 255.0)
const MOOD := {"happy": Color(1.0, 190 / 255.0, 80 / 255.0), "puzzled": Color(190 / 255.0, 120 / 255.0, 1.0),
			   "concerned": Color(1.0, 140 / 255.0, 60 / 255.0)}


## -> {color, gain (0..1), chase (-1 = steady, else 0..1 phase)}
static func lights(snap: Dictionary, now: float) -> Dictionary:
	var st: String = snap.get("state", "idle")
	var em: String = snap.get("emotion", "neutral")
	var speaking: bool = snap.get("speaking", false)
	var color := CYAN
	var gain := 0.7
	var chase := -1.0
	if st == "error":
		color = RED
		gain = 0.75 + 0.25 * sin(now * TAU / 0.8)
	elif st == "sleeping":
		gain = 0.15
	elif MOOD.has(em):
		color = MOOD[em]
		gain = 0.9
	elif st == "listening":
		gain = 1.0
	elif st == "thinking" or st == "working":
		var period := 1.2 if st == "thinking" else 0.6
		if st == "working":
			color = AMBER
		gain = 0.9
		chase = fmod(now / period, 1.0)
	elif st == "speaking" or speaking:
		gain = 0.9
	elif snap.get("mode", "active") == "idle":
		gain = 0.4 + 0.08 * sin(now * TAU / 3.0)   # idle attention (D47): dim until a press or "Hey Synth"
	else:
		gain = 0.7 + 0.2 * sin(now * TAU / 3.0)
	return {"color": color, "gain": gain, "chase": chase}


## The antenna tip (Brett): flashes while thinking (3 Hz), faster while working, otherwise follows the rings dimly.
static func antenna(snap: Dictionary, l: Dictionary, now: float) -> float:
	var st: String = snap.get("state", "idle")
	if st == "thinking":
		return 1.5 + 7.0 * (1.0 if fmod(now * 3.0, 1.0) < 0.35 else 0.0)
	if st == "working":
		return 1.5 + 6.0 * (1.0 if fmod(now * 6.0, 1.0) < 0.3 else 0.0)
	if st == "listening":
		return 6.0
	return energy(l, 3.0)


## Emission energy for a ring or lamp from the lights; a chase becomes a brightness sweep on single-material rings.
static func energy(l: Dictionary, base: float = 6.0) -> float:
	var g: float = l["gain"]
	if l["chase"] >= 0.0:
		g *= 0.45 + 0.55 * (0.5 + 0.5 * sin(l["chase"] * TAU))
	return base * g
