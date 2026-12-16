## Gestures (R3, D34): clips as tables, evaluated in code and layered onto the rigid body's joint nodes.
##
## A clip is {"len": s, "loop"/"hold": bool, "tracks": {"joint/rot": keys, "joint/pos": keys}} with keys
## [[t, x, y, z], ...]: rot in degrees about the joint's local X, Y and Z, pos in mm. The body faces +Z (the camera).
## Checked from the side (--yaw=90): about X a hanging arm swings FORWARD for -, the head and torso tip forward / down
## for +; about Y a forward-pointing right arm (+X side) swings OUT for +, in for -; about Z + rolls the right arm out
## and tips the top of the head towards -X (the viewer's left). Elbow bend (forearm up and forward) is -X. Beware:
## once a limb points UP (arm raised by a roll), -X tips it backwards, like the head. Check new poses from the side.
## Keys ease in-out between each other; a "hold" clip keeps its last key, a "loop" clip wraps.
## Every clip is an OFFSET from the rest pose, so clips blend by weighted sum: the state clip (cross-faded on state
## change) + one one-shot (nod, bounce, wave, beat) + the procedural layers main.gd adds (breath, weight shift,
## look-at, micro-motion, mood). Sides: _R is +X (the viewer's right).
extends RefCounted

const FADE := 0.25                               # state clip cross-fade, s
const SHOT_FADE := 0.15                          # one-shot cancel fade, s

const JOINTS := ["pelvis", "torso", "neck_ball", "shoulder_L", "shoulder_R", "elbow_ball_L", "elbow_ball_R",
				 "wrist_ball_L", "wrist_ball_R", "hip_ball_L", "hip_ball_R", "knee_L", "knee_R", "ankle_ball_L",
				 "ankle_ball_R"]

# state -> held / looping clip
const STATE_CLIP := {"idle": "idle", "speaking": "idle", "listening": "listening", "thinking": "thinking",
					 "working": "working", "sleeping": "sleeping", "error": "concerned", "happy": "idle",
					 "puzzled": "idle", "concerned": "concerned"}


static func clips() -> Dictionary:
	return {
		"idle": {"len": 1.0, "hold": true, "tracks": {}},
		# lean towards the camera; small nods come from main as one-shots
		"listening": {"len": 0.4, "hold": true, "tracks": {
			"torso/rot": [[0, 0, 0, 0], [0.4, 6, 0, 0]],
			"neck_ball/rot": [[0, 0, 0, 0], [0.4, 2, 0, 0]],
			"shoulder_L/rot": [[0, 0, 0, 0], [0.4, -4, 0, 0]],
			"shoulder_R/rot": [[0, 0, 0, 0], [0.4, -4, 0, 0]]}},
		# hand on the face (Brett's sketch + side view: fingertips at the screen's lower-right corner, the hand lying up
		# and outwards along the bezel in front of the helmet's lower front, palm to the face, like a chin resting on a
		# hand; then "a little lower on the corner, 50 deg wrist"). Solved with tools/robot/pose_check.py `line` mode
		# against the helmet's rounded-box distance field: the front finger rests on the corner (1 mm), the palm 5 mm
		# off, torso clearance 2.8 mm; checked along the blend. Head rolled 6 deg towards the hand.
		"thinking": {"len": 0.6, "hold": true, "tracks": {
			"shoulder_R/rot": [[0, 0, 0, 0], [0.6, -31, -12, 6]],
			"elbow_ball_R/rot": [[0, 0, 0, 0], [0.6, -100, 6, 0]],
			"wrist_ball_R/rot": [[0, 0, 0, 0], [0.6, -16, 0, 51]],
			"shoulder_L/rot": [[0, 0, 0, 0], [0.6, 6, 0, -4]],
			"torso/rot": [[0, 0, 0, 0], [0.6, 0, -6, 0]],
			"neck_ball/rot": [[0, 0, 0, 0], [0.6, 0, 0, -6]]}},
		# restless feet: a small step in place (main plays one every 7-15 s while idle / listening / thinking); the
		# pelvis leans onto the standing leg. hip - / knee + / ankle - = the leg folds (as in bounce).
		"step_L": {"len": 0.8, "tracks": {
			"hip_ball_L/rot": [[0, 0, 0, 0], [0.35, -14, 0, 0], [0.8, 0, 0, 0]],
			"knee_L/rot": [[0, 0, 0, 0], [0.35, 28, 0, 0], [0.8, 0, 0, 0]],
			"ankle_ball_L/rot": [[0, 0, 0, 0], [0.35, -12, 0, 0], [0.8, 0, 0, 0]],
			"pelvis/pos": [[0, 0, 0, 0], [0.35, 6, -3, 0], [0.8, 0, 0, 0]]}},
		"step_R": {"len": 0.8, "tracks": {
			"hip_ball_R/rot": [[0, 0, 0, 0], [0.35, -14, 0, 0], [0.8, 0, 0, 0]],
			"knee_R/rot": [[0, 0, 0, 0], [0.35, 28, 0, 0], [0.8, 0, 0, 0]],
			"ankle_ball_R/rot": [[0, 0, 0, 0], [0.35, -12, 0, 0], [0.8, 0, 0, 0]],
			"pelvis/pos": [[0, 0, 0, 0], [0.35, -6, -3, 0], [0.8, 0, 0, 0]]}},
		# head down, hands forward, busy
		"working": {"len": 0.5, "hold": true, "tracks": {
			"neck_ball/rot": [[0, 0, 0, 0], [0.5, 9, 0, 0]],
			"torso/rot": [[0, 0, 0, 0], [0.5, 4, 0, 0]],
			"shoulder_L/rot": [[0, 0, 0, 0], [0.5, -30, 0, -6]],
			"shoulder_R/rot": [[0, 0, 0, 0], [0.5, -30, 0, 6]],
			"elbow_ball_L/rot": [[0, 0, 0, 0], [0.5, -45, 0, 0]],
			"elbow_ball_R/rot": [[0, 0, 0, 0], [0.5, -45, 0, 0]]}},
		"sleeping": {"len": 1.2, "hold": true, "tracks": {
			"neck_ball/rot": [[0, 0, 0, 0], [1.2, 12, 0, 3]],
			"torso/rot": [[0, 0, 0, 0], [1.2, 5, 0, 0]],
			"shoulder_L/rot": [[0, 0, 0, 0], [1.2, 3, 0, 0]],
			"shoulder_R/rot": [[0, 0, 0, 0], [1.2, 3, 0, 0]]}},
		"concerned": {"len": 0.4, "hold": true, "tracks": {
			"neck_ball/rot": [[0, 0, 0, 0], [0.4, 4, 0, 0]],
			"torso/rot": [[0, 0, 0, 0], [0.4, 2, 0, 0]]}},
		# one-shots
		"nod": {"len": 0.55, "tracks": {
			"neck_ball/rot": [[0, 0, 0, 0], [0.2, 9, 0, 0], [0.4, -2, 0, 0], [0.55, 0, 0, 0]]}},
		"nod_small": {"len": 0.4, "tracks": {
			"neck_ball/rot": [[0, 0, 0, 0], [0.15, 2.5, 0, 0], [0.4, 0, 0, 0]]}},
		"beat": {"len": 0.35, "tracks": {
			"elbow_ball_R/rot": [[0, 0, 0, 0], [0.12, -7, 0, 0], [0.35, 0, 0, 0]],
			"neck_ball/rot": [[0, 0, 0, 0], [0.12, 1.5, 0, 0], [0.35, 0, 0, 0]]}},
		# crouch (knees forward; the pelvis drops only what the bent legs give, 16 mm, so the feet stay on the floor),
		# hop with the arms out (feet leave the floor), land, settle
		"bounce": {"len": 0.8, "tracks": {
			"pelvis/pos": [[0, 0, 0, 0], [0.2, 0, -16, 0], [0.45, 0, 22, 0], [0.62, 0, -2, 0], [0.8, 0, 0, 0]],
			"hip_ball_L/rot": [[0, 0, 0, 0], [0.2, -22, 0, 0], [0.45, 2, 0, 0], [0.62, -6, 0, 0], [0.8, 0, 0, 0]],
			"hip_ball_R/rot": [[0, 0, 0, 0], [0.2, -22, 0, 0], [0.45, 2, 0, 0], [0.62, -6, 0, 0], [0.8, 0, 0, 0]],
			"knee_L/rot": [[0, 0, 0, 0], [0.2, 44, 0, 0], [0.45, -2, 0, 0], [0.62, 12, 0, 0], [0.8, 0, 0, 0]],
			"knee_R/rot": [[0, 0, 0, 0], [0.2, 44, 0, 0], [0.45, -2, 0, 0], [0.62, 12, 0, 0], [0.8, 0, 0, 0]],
			"ankle_ball_L/rot": [[0, 0, 0, 0], [0.2, -22, 0, 0], [0.45, 0, 0, 0], [0.62, -6, 0, 0], [0.8, 0, 0, 0]],
			"ankle_ball_R/rot": [[0, 0, 0, 0], [0.2, -22, 0, 0], [0.45, 0, 0, 0], [0.62, -6, 0, 0], [0.8, 0, 0, 0]],
			"shoulder_L/rot": [[0, 0, 0, 0], [0.2, 5, 0, 8], [0.45, -10, 0, -30], [0.8, 0, 0, 0]],
			"shoulder_R/rot": [[0, 0, 0, 0], [0.2, 5, 0, -8], [0.45, -10, 0, 30], [0.8, 0, 0, 0]],
			"neck_ball/rot": [[0, 0, 0, 0], [0.2, 6, 0, 0], [0.45, -6, 0, 0], [0.8, 0, 0, 0]]}},
		# wave (re-keyed from Brett's recordings): upper arm out and 30 deg above horizontal, the whole arm tipped
		# 30 deg forward so the hand stays in front of and outside the ear pod; the forearm folds from straight (hand
		# 60 deg out of vertical) to a 40 deg bend (hand 20 deg out, beside the head, never across the face), a wide
		# arc rather than a queen wave; the hand is spun 90 deg on the forearm so the PALM faces the camera with the
		# thumb inside, and flaps outward with the wag. Keyed elbow bends are the actual bends (the node's -20 rest
		# roll is cancelled by the forearm mesh tilt). The head rolls towards the hand.
		"wave": {"len": 1.7, "tracks": {
			"shoulder_R/rot": [[0, 0, 0, 0], [0.35, 30, 0, 120], [1.3, 30, 0, 120], [1.7, 0, 0, 0]],
			"elbow_ball_R/rot": [[0, 0, 0, 0], [0.35, 0, 0, 20], [0.5, 0, 0, 40], [0.67, 0, 0, 0], [0.83, 0, 0, 40],
								 [1.0, 0, 0, 0], [1.17, 0, 0, 40], [1.3, 0, 0, 20], [1.7, 0, 0, 0]],
			"wrist_ball_R/rot": [[0, 0, 0, 0], [0.35, 0, 90, 0], [0.5, 0, 90, -12], [0.67, 0, 90, 12], [0.83, 0, 90, -12],
								 [1.0, 0, 90, 12], [1.17, 0, 90, -12], [1.3, 0, 90, 0], [1.7, 0, 0, 0]],
			"neck_ball/rot": [[0, 0, 0, 0], [0.4, -2, 8, -6], [1.3, -2, 8, -6], [1.7, 0, 0, 0]],
			"torso/rot": [[0, 0, 0, 0], [0.4, 0, 0, -3], [1.3, 0, 0, -3], [1.7, 0, 0, 0]]}},
		# the dance (D35; Brett's "Funky Robot Dance" sample, ~136 BPM): 16 beats authored at 120 BPM, main scales the
		# clip to the live BPM and loops it. Bars 1-2 robot snaps (0.12 s move, hold): arm out with the forearm up
		# while the other forearm points forward from the hip, swap, both arms forward with a torso twist, forearms
		# swung out, crouch, half rest. Bar 3 shimmy: shoulders alternate, hips sway, torso twists. Bar 4 boogie
		# round: a full pelvis turn in four steps, arms out. Knee bounce on every beat is the groove layer in main.
		# Poses checked with pose_check.py against the helmet, ear pod and torso (>= 20 mm). Generated (see commit).
		"dance": {"len": 8.0, "loop": true, "tracks": {
			"shoulder_R/rot": [[0, 0, 0, 20], [0.12, 0, 0, 60], [0.5, 0, 0, 60], [0.62, 0, 0, 60], [1, 0, 0, 60], [1.12, 0, 0, 20], [1.5, 0, 0, 20], [1.62, 0, 0, 20], [2, 0, 0, 20], [2.12, -90, 0, 10], [2.5, -90, 0, 10], [2.62, -90, 0, 10], [3, -90, 0, 10], [3.12, 0, 0, 20], [3.5, 0, 0, 20], [3.62, 0, 0, 20], [4, -25, 0, 20], [4.5, 25, 0, 20], [5, -25, 0, 20], [5.5, 25, 0, 20], [6, 0, 0, 60], [6.5, 0, 0, 60], [7, 0, 0, 60], [7.5, 0, 0, 20], [8, 0, 0, 20]],
			"elbow_ball_R/rot": [[0, -45, 0, 0], [0.12, 0, 0, 90], [0.5, 0, 0, 90], [0.62, 0, 0, 60], [1, 0, 0, 60], [1.12, -90, 0, 0], [1.5, -90, 0, 0], [1.62, -60, 0, 0], [2, -60, 0, 0], [2.12, 0, 0, 0], [2.5, 0, 0, 0], [2.62, -90, 60, 0], [3, -90, 60, 0], [3.12, -90, 0, 0], [3.5, -90, 0, 0], [3.62, -45, 0, 0], [4, -90, 0, 0], [4.5, -90, 0, 0], [5, -90, 0, 0], [5.5, -90, 0, 0], [6, 0, 0, 90], [6.5, 0, 0, 90], [7, 0, 0, 90], [7.5, -45, 0, 0], [8, -45, 0, 0]],
			"shoulder_L/rot": [[0, 0, 0, -20], [0.12, 0, 0, -20], [0.5, 0, 0, -20], [0.62, 0, 0, -20], [1, 0, 0, -20], [1.12, 0, 0, -60], [1.5, 0, 0, -60], [1.62, 0, 0, -60], [2, 0, 0, -60], [2.12, -90, 0, -10], [2.5, -90, 0, -10], [2.62, -90, 0, -10], [3, -90, 0, -10], [3.12, 0, 0, -20], [3.5, 0, 0, -20], [3.62, 0, 0, -20], [4, 25, 0, -20], [4.5, -25, 0, -20], [5, 25, 0, -20], [5.5, -25, 0, -20], [6, 0, 0, -60], [6.5, 0, 0, -60], [7, 0, 0, -60], [7.5, 0, 0, -20], [8, 0, 0, -20]],
			"elbow_ball_L/rot": [[0, -45, 0, 0], [0.12, -90, 0, 0], [0.5, -90, 0, 0], [0.62, -60, 0, 0], [1, -60, 0, 0], [1.12, 0, 0, -90], [1.5, 0, 0, -90], [1.62, 0, 0, -60], [2, 0, 0, -60], [2.12, 0, 0, 0], [2.5, 0, 0, 0], [2.62, -90, -60, 0], [3, -90, -60, 0], [3.12, -90, 0, 0], [3.5, -90, 0, 0], [3.62, -45, 0, 0], [4, -90, 0, 0], [4.5, -90, 0, 0], [5, -90, 0, 0], [5.5, -90, 0, 0], [6, 0, 0, -90], [6.5, 0, 0, -90], [7, 0, 0, -90], [7.5, -45, 0, 0], [8, -45, 0, 0]],
			"neck_ball/rot": [[0, -5, 0, 0], [0.12, 0, 20, 0], [0.5, 0, 20, 0], [0.62, 0, 0, 0], [1, 0, 0, 0], [1.12, 0, -20, 0], [1.5, 0, -20, 0], [1.62, 0, 0, 0], [2, 0, 0, 0], [2.12, 8, 0, 0], [2.5, 8, 0, 0], [2.62, 0, 0, 0], [3, 0, 0, 0], [3.12, 0, 0, 0], [3.5, 0, 0, 0], [3.62, -5, 0, 0], [4, 0, 8, 0], [4.5, 0, -8, 0], [5, 0, 8, 0], [5.5, 0, -8, 0], [6, 0, 0, 0], [6.5, 0, 0, 0], [7, 0, 0, 0], [7.5, -5, 0, 0], [8, -5, 0, 0]],
			"torso/rot": [[0, 0, 0, 0], [0.12, 0, 0, -4], [0.5, 0, 0, -4], [0.62, 0, 0, -4], [1, 0, 0, -4], [1.12, 0, 0, 4], [1.5, 0, 0, 4], [1.62, 0, 0, 4], [2, 0, 0, 4], [2.12, 0, 12, 0], [2.5, 0, 12, 0], [2.62, 0, -12, 0], [3, 0, -12, 0], [3.12, 0, 0, 0], [3.5, 0, 0, 0], [3.62, 0, 0, 0], [4, 0, 8, 0], [4.5, 0, -8, 0], [5, 0, 8, 0], [5.5, 0, -8, 0], [6, 0, 0, 0], [6.5, 0, 0, 0], [7, 0, 0, 0], [7.5, 0, 0, 0], [8, 0, 0, 0]],
			"pelvis/pos": [[0, 0, 0, 0], [0.12, 0, 0, 0], [0.5, 0, 0, 0], [0.62, 0, 0, 0], [1, 0, 0, 0], [1.12, 0, 0, 0], [1.5, 0, 0, 0], [1.62, 0, 0, 0], [2, 0, 0, 0], [2.12, 0, 0, 0], [2.5, 0, 0, 0], [2.62, 0, 0, 0], [3, 0, 0, 0], [3.12, 0, -10, 0], [3.5, 0, -10, 0], [3.62, 0, 0, 0], [4, 12, 0, 0], [4.5, -12, 0, 0], [5, 12, 0, 0], [5.5, -12, 0, 0], [6, 0, 0, 0], [6.5, 0, 0, 0], [7, 0, 0, 0], [7.5, 0, 0, 0], [8, 0, 0, 0]],
			"pelvis/rot": [[0, 0, 0, 0], [0.12, 0, 0, 0], [0.5, 0, 0, 0], [0.62, 0, 0, 0], [1, 0, 0, 0], [1.12, 0, 0, 0], [1.5, 0, 0, 0], [1.62, 0, 0, 0], [2, 0, 0, 0], [2.12, 0, 0, 0], [2.5, 0, 0, 0], [2.62, 0, 0, 0], [3, 0, 0, 0], [3.12, 0, 0, 0], [3.5, 0, 0, 0], [3.62, 0, 0, 0], [4, 0, 0, 0], [4.5, 0, 0, 0], [5, 0, 0, 0], [5.5, 0, 0, 0], [6, 0, 90, 0], [6.5, 0, 180, 0], [7, 0, 270, 0], [7.5, 0, 360, 0], [8, 0, 360, 0]],
			"hip_ball_L/rot": [[0, 0, 0, 0], [0.12, 0, 0, 0], [0.5, 0, 0, 0], [0.62, 0, 0, 0], [1, 0, 0, 0], [1.12, 0, 0, 0], [1.5, 0, 0, 0], [1.62, 0, 0, 0], [2, 0, 0, 0], [2.12, 0, 0, 0], [2.5, 0, 0, 0], [2.62, 0, 0, 0], [3, 0, 0, 0], [3.12, -10, 0, 0], [3.5, -10, 0, 0], [3.62, 0, 0, 0], [4, 0, 0, 0], [4.5, 0, 0, 0], [5, 0, 0, 0], [5.5, 0, 0, 0], [6, 0, 0, 0], [6.5, 0, 0, 0], [7, 0, 0, 0], [7.5, 0, 0, 0], [8, 0, 0, 0]],
			"knee_L/rot": [[0, 0, 0, 0], [0.12, 0, 0, 0], [0.5, 0, 0, 0], [0.62, 0, 0, 0], [1, 0, 0, 0], [1.12, 0, 0, 0], [1.5, 0, 0, 0], [1.62, 0, 0, 0], [2, 0, 0, 0], [2.12, 0, 0, 0], [2.5, 0, 0, 0], [2.62, 0, 0, 0], [3, 0, 0, 0], [3.12, 20, 0, 0], [3.5, 20, 0, 0], [3.62, 0, 0, 0], [4, 0, 0, 0], [4.5, 0, 0, 0], [5, 0, 0, 0], [5.5, 0, 0, 0], [6, 0, 0, 0], [6.5, 0, 0, 0], [7, 0, 0, 0], [7.5, 0, 0, 0], [8, 0, 0, 0]],
			"ankle_ball_L/rot": [[0, 0, 0, 0], [0.12, 0, 0, 0], [0.5, 0, 0, 0], [0.62, 0, 0, 0], [1, 0, 0, 0], [1.12, 0, 0, 0], [1.5, 0, 0, 0], [1.62, 0, 0, 0], [2, 0, 0, 0], [2.12, 0, 0, 0], [2.5, 0, 0, 0], [2.62, 0, 0, 0], [3, 0, 0, 0], [3.12, -10, 0, 0], [3.5, -10, 0, 0], [3.62, 0, 0, 0], [4, 0, 0, 0], [4.5, 0, 0, 0], [5, 0, 0, 0], [5.5, 0, 0, 0], [6, 0, 0, 0], [6.5, 0, 0, 0], [7, 0, 0, 0], [7.5, 0, 0, 0], [8, 0, 0, 0]],
			"hip_ball_R/rot": [[0, 0, 0, 0], [0.12, 0, 0, 0], [0.5, 0, 0, 0], [0.62, 0, 0, 0], [1, 0, 0, 0], [1.12, 0, 0, 0], [1.5, 0, 0, 0], [1.62, 0, 0, 0], [2, 0, 0, 0], [2.12, 0, 0, 0], [2.5, 0, 0, 0], [2.62, 0, 0, 0], [3, 0, 0, 0], [3.12, -10, 0, 0], [3.5, -10, 0, 0], [3.62, 0, 0, 0], [4, 0, 0, 0], [4.5, 0, 0, 0], [5, 0, 0, 0], [5.5, 0, 0, 0], [6, 0, 0, 0], [6.5, 0, 0, 0], [7, 0, 0, 0], [7.5, 0, 0, 0], [8, 0, 0, 0]],
			"knee_R/rot": [[0, 0, 0, 0], [0.12, 0, 0, 0], [0.5, 0, 0, 0], [0.62, 0, 0, 0], [1, 0, 0, 0], [1.12, 0, 0, 0], [1.5, 0, 0, 0], [1.62, 0, 0, 0], [2, 0, 0, 0], [2.12, 0, 0, 0], [2.5, 0, 0, 0], [2.62, 0, 0, 0], [3, 0, 0, 0], [3.12, 20, 0, 0], [3.5, 20, 0, 0], [3.62, 0, 0, 0], [4, 0, 0, 0], [4.5, 0, 0, 0], [5, 0, 0, 0], [5.5, 0, 0, 0], [6, 0, 0, 0], [6.5, 0, 0, 0], [7, 0, 0, 0], [7.5, 0, 0, 0], [8, 0, 0, 0]],
			"ankle_ball_R/rot": [[0, 0, 0, 0], [0.12, 0, 0, 0], [0.5, 0, 0, 0], [0.62, 0, 0, 0], [1, 0, 0, 0], [1.12, 0, 0, 0], [1.5, 0, 0, 0], [1.62, 0, 0, 0], [2, 0, 0, 0], [2.12, 0, 0, 0], [2.5, 0, 0, 0], [2.62, 0, 0, 0], [3, 0, 0, 0], [3.12, -10, 0, 0], [3.5, -10, 0, 0], [3.62, 0, 0, 0], [4, 0, 0, 0], [4.5, 0, 0, 0], [5, 0, 0, 0], [5.5, 0, 0, 0], [6, 0, 0, 0], [6.5, 0, 0, 0], [7, 0, 0, 0], [7.5, 0, 0, 0], [8, 0, 0, 0]]}},
		# both arms out a little, forearms up, torso lifts, head tilts
		"shrug": {"len": 1.4, "tracks": {
			"shoulder_L/rot": [[0, 0, 0, 0], [0.35, -20, 0, -35], [1.0, -20, 0, -35], [1.4, 0, 0, 0]],
			"shoulder_R/rot": [[0, 0, 0, 0], [0.35, -20, 0, 35], [1.0, -20, 0, 35], [1.4, 0, 0, 0]],
			"elbow_ball_L/rot": [[0, 0, 0, 0], [0.35, -70, 0, -20], [1.0, -70, 0, -20], [1.4, 0, 0, 0]],
			"elbow_ball_R/rot": [[0, 0, 0, 0], [0.35, -70, 0, 20], [1.0, -70, 0, 20], [1.4, 0, 0, 0]],
			"torso/pos": [[0, 0, 0, 0], [0.35, 0, 8, 0], [1.0, 0, 8, 0], [1.4, 0, 0, 0]],
			"neck_ball/rot": [[0, 0, 0, 0], [0.35, -3, 0, 8], [1.0, -3, 0, 8], [1.4, 0, 0, 0]]}},
		# right arm straight forward at the camera, a little inward; the torso turns with it
		"point": {"len": 1.3, "tracks": {
			"shoulder_R/rot": [[0, 0, 0, 0], [0.3, -95, -10, 0], [0.95, -95, -10, 0], [1.3, 0, 0, 0]],
			"torso/rot": [[0, 0, 0, 0], [0.3, 0, -8, 0], [0.95, 0, -8, 0], [1.3, 0, 0, 0]],
			"neck_ball/rot": [[0, 0, 0, 0], [0.3, 2, 0, 0], [0.95, 2, 0, 0], [1.3, 0, 0, 0]]}},
	}


static func names() -> Array:
	return clips().keys()


## Clips retargeted from motion capture by tools/robot/retarget.py (D44): same format, read from a JSON file so
## the generated tables stay out of this script. Missing file = no mocap clips. Each carries `kind` (dance | idle |
## talk); a dance also `bpm` (the tempo it was captured at), `energy` and `auto` (false = only on request).
const MOCAP_CLIPS := "res://mocap_clips.json"


static func mocap_clips() -> Dictionary:
	if not FileAccess.file_exists(MOCAP_CLIPS):
		return {}
	var d = JSON.parse_string(FileAccess.get_file_as_string(MOCAP_CLIPS))
	return d if d is Dictionary else {}


# -- evaluation --------------------------------------------------------------------------------------------------------
var _clips := clips()


func _init() -> void:
	_clips.merge(mocap_clips())


func has(name: String) -> bool:
	return _clips.has(name)


func meta(name: String, key: String, default = null):
	return _clips[name].get(key, default) if _clips.has(name) else default


## Clip names of one kind ("idle", "talk", "dance").
func of_kind(kind: String) -> Array:
	var out := []
	for n in _clips:
		if _clips[n].get("kind", "") == kind:
			out.append(n)
	return out


## Half, normal or double time: whichever plays a dance closest to the tempo it was captured at (styles.py `mult`).
func mult(name: String, bpm: float) -> float:
	var native := float(meta(name, "bpm", 0.0))
	if native <= 0.0:
		return 1.0
	var best := 1.0
	var err := 1e9
	for m in [1.0, 0.5, 2.0]:
		var e: float = snappedf(absf(log(bpm * m / native)), 1e-6)
		if e < err:
			err = e
			best = m
	return best

var state_clip := "idle"
var state_t0 := 0.0
var state_rate := 1.0                 # clip seconds per wall second (the dance runs at the live BPM / 120)
var prev_clip := ""
var prev_t0 := 0.0
var fade_t0 := -1.0
var shot := ""
var shot_t0 := 0.0
var shot_cancel := -1.0


func set_state_clip(name: String, now: float) -> void:
	if name == state_clip or not _clips.has(name):
		return
	prev_clip = state_clip
	prev_t0 = state_t0
	fade_t0 = now
	state_clip = name
	state_t0 = now


func play(name: String, now: float) -> bool:
	if not _clips.has(name):
		return false
	shot = name
	shot_t0 = now
	shot_cancel = -1.0
	return true


func cancel(now: float) -> void:
	if shot != "" and shot_cancel < 0.0:
		shot_cancel = now


func busy(now: float) -> bool:
	return shot != "" and now - shot_t0 < float(_clips[shot]["len"])


## The blended offset pose: {joint: [rot_deg Vector3, pos_mm Vector3]}.
func pose(now: float) -> Dictionary:
	var p := {}
	var w_prev := 0.0
	if fade_t0 >= 0.0:
		w_prev = 1.0 - clampf((now - fade_t0) / FADE, 0.0, 1.0)
		if w_prev <= 0.0:
			fade_t0 = -1.0
			prev_clip = ""
	if w_prev > 0.0 and prev_clip != "":
		_accumulate(p, prev_clip, now - prev_t0, w_prev)
	_accumulate(p, state_clip, (now - state_t0) * state_rate, 1.0 - w_prev)
	if shot != "":
		var t := now - shot_t0
		var c: Dictionary = _clips[shot]
		var w := 1.0
		if shot_cancel >= 0.0:
			w = 1.0 - clampf((now - shot_cancel) / SHOT_FADE, 0.0, 1.0)
		if t >= float(c["len"]) or w <= 0.0:
			shot = ""
		else:
			_accumulate(p, shot, t, w)
	return p


func _accumulate(p: Dictionary, name: String, t: float, w: float) -> void:
	var c: Dictionary = _clips[name]
	var len_s: float = c["len"]
	if c.get("loop", false):
		t = fmod(t, len_s)
	elif c.get("hold", false):
		t = minf(t, len_s)
	for track in c["tracks"]:
		var parts: PackedStringArray = track.split("/")
		var v := _sample(c["tracks"][track], t) * w
		if not p.has(parts[0]):
			p[parts[0]] = [Vector3.ZERO, Vector3.ZERO]
		p[parts[0]][0 if parts[1] == "rot" else 1] += v


static func _sample(keys: Array, t: float) -> Vector3:
	var k0: Array = keys[0]
	if t <= float(k0[0]):
		return Vector3(k0[1], k0[2], k0[3])
	for i in range(1, keys.size()):
		var k1: Array = keys[i]
		if t <= float(k1[0]):
			var a: Array = keys[i - 1]
			var u := (t - float(a[0])) / maxf(1e-6, float(k1[0]) - float(a[0]))
			u = u * u * (3.0 - 2.0 * u)                   # smoothstep ease in-out
			return Vector3(a[1], a[2], a[3]).lerp(Vector3(k1[1], k1[2], k1[3]), u)
	var kl: Array = keys[-1]
	return Vector3(kl[1], kl[2], kl[3])
