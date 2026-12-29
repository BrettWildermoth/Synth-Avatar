## Bus client: keeps the display snapshot in step with ws://127.0.0.1:8765 (synth bus), reconnects every 2 s.
## Mirrors synth/events.py Snapshot.apply: `state`, `emotion` (+ttl), `mute`, `speech`, `caption`, `listen`; `mouth` levels are
## held for MOUTH_HOLD s; `say` / `summary` / `caption` become captions; `shutdown` sets quit (synth up, Esc elsewhere).
extends RefCounted

const MOUTH_HOLD := 0.3

var url: String
var ws := WebSocketPeer.new()
var connected := false
var quit := false
var _retry_at := 0.0
var _connecting_since := 0.0        # a handshake that never completes is retried after 5 s (v0.13.1)

var state := "idle"
var state_since := 0.0
var emotion := "neutral"
var emotion_until := -1.0
var muted := false
var speaking := ""          # utt_id while speech is in progress
var caption := ""
var caption_until := -1.0
var level := 0.0            # last mouth level 0..1
var shape := 0.0            # last mouth shape (-1 oo .. +1 ee)
var mouth_at := -1e9
var gestures: Array[String] = []   # `gesture` events + session start (wave), drained by main (R3)
var interrupted := false
var dance_until := -1.0            # `dance` event: dancing while now < dance_until (D35)
var dance_bpm := 120.0
var dance_t0 := 0.0                # wall time of a downbeat (the clip phase runs from here)
var dance_style := ""              # `style` of the music listener's dance events (D44); "" = the hand-made dance
var dance_asked := ""              # a style asked for (cli, MCP, voice): wins until the dance ends
var scene := ""                    # `scene` event: location preset wanted (O10)
var ears_open := true              # `listen` event: the ears are listening (D38); closed = dim ear rings
var mode := "idle"                 # attention (D47): active = every word is a prompt; idle = "Hey Synth" first, dim rings
var dance_cut := false             # the dance was stopped by Brett (a press, his name), not by a lapse of the music
var present := -1                  # the eyes (D48): 1 at the desk, 0 away, -1 unknown (no eyes / camera closed)
const WAVE_AFTER_S := 600.0        # back after this long away: the hello wave
var lines: Array[Dictionary] = []  # heard / transcript / model / interrupt / error events for the transcript window (D40)


func _init(bus_url: String) -> void:
	url = bus_url


static func say_ttl(text: String) -> float:
	return 2.0 + text.length() / 15.0


func poll(now: float) -> void:
	ws.poll()
	var st := ws.get_ready_state()
	if st == WebSocketPeer.STATE_OPEN:
		if not connected:
			connected = true
			print("robot: bus connected")
		while ws.get_available_packet_count() > 0:
			var raw := ws.get_packet().get_string_from_utf8()
			var ev = JSON.parse_string(raw)
			if typeof(ev) == TYPE_DICTIONARY:
				handle(ev, now)
	elif st == WebSocketPeer.STATE_CLOSED:
		if connected:
			print("robot: bus lost (close %d %s)" % [ws.get_close_code(), ws.get_close_reason()])
		connected = false
		if now >= _retry_at:
			_retry_at = now + 2.0
			_connecting_since = now
			ws = WebSocketPeer.new()
			ws.connect_to_url(url)
	elif st == WebSocketPeer.STATE_CONNECTING and now - _connecting_since > 5.0:
		print("robot: bus handshake timed out; retrying")
		_connecting_since = now
		ws = WebSocketPeer.new()
		ws.connect_to_url(url)


func handle(ev: Dictionary, now: float) -> void:
	var t: String = ev.get("type", "")
	if t == "heard" or t == "transcript" or t == "model" or t == "interrupt" or (t == "state" and ev.get("state") == "error"):
		lines.append(ev)
	match t:
		"shutdown":
			quit = true
		"snapshot":
			state = ev.get("state", "idle")
			state_since = now
			emotion = ev.get("emotion", "neutral")
			emotion_until = -1.0 if ev.get("emotion_until") == null else float(ev["emotion_until"])
			muted = bool(ev.get("muted", false))
			speaking = "" if ev.get("speaking") == null else str(ev["speaking"])
			caption = "" if ev.get("caption") == null else str(ev["caption"])
			caption_until = -1.0 if ev.get("caption_until") == null else float(ev["caption_until"])
			ears_open = bool(ev.get("ears_open", true))
			mode = str(ev.get("mode", "idle"))
			present = -1 if ev.get("present") == null else (1 if ev["present"] else 0)
		"presence":
			var was := present
			present = -1 if ev.get("present") == null else (1 if ev["present"] else 0)
			if present != was:
				lines.append(ev)
				if present == 1 and float(ev.get("away_s", 0.0)) >= WAVE_AFTER_S:
					gestures.append("wave")
		"mode":
			mode = str(ev.get("mode", mode))
		"listen":
			ears_open = bool(ev.get("open", true))
		"state":
			if ev.get("state", state) != state:
				state_since = now
			state = ev.get("state", state)
		"emotion":
			emotion = ev.get("emotion", "neutral")
			emotion_until = now + float(ev["ttl_ms"]) / 1000.0 if ev.get("ttl_ms") else -1.0
		"mute":
			muted = bool(ev.get("muted", false))
		"speech":
			speaking = str(ev.get("utt_id", "u")) if ev.get("phase") == "start" else ""
			if ev.get("phase") != "start":
				level = 0.0
		"mouth":
			level = clampf(float(ev.get("level", 0.0)), 0.0, 1.0)
			shape = clampf(float(ev.get("shape", 0.0)), -1.0, 1.0)
			mouth_at = now
		"say", "summary":
			caption = str(ev.get("text", ""))
			caption_until = now + say_ttl(caption)
		"caption":
			caption = str(ev.get("text", ""))
			var ttl = ev.get("ttl_ms")
			caption_until = now + (float(ttl) if ttl else 5000.0) / 1000.0
		"interrupt":
			level = 0.0
			speaking = ""
			interrupted = true
			if now < dance_until:
				dance_cut = true
			dance_until = -1.0
		"dance":
			var secs := float(ev.get("seconds", 16.0))
			if ev.has("bpm"):
				dance_bpm = clampf(float(ev["bpm"]), 40.0, 240.0)
			if secs <= 0.0:
				dance_until = -1.0
				dance_asked = ""
			else:
				if now >= dance_until:
					dance_t0 = now                      # a fresh dance starts on the beat
					dance_cut = false
					dance_asked = ""
					dance_style = ""
				dance_until = now + secs
				if ev.get("source", "") == "beat":
					dance_style = str(ev.get("style", dance_style))
				else:
					dance_asked = str(ev.get("style", ""))
		"scene":
			scene = str(ev.get("name", ""))
		"beat":                                   # live tempo + phase from a music listener (later)
			dance_bpm = clampf(float(ev.get("bpm", dance_bpm)), 40.0, 240.0)
			if ev.has("t0"):
				dance_t0 = float(ev["t0"])
		"gesture":
			gestures.append(str(ev.get("name", "")))
		"session":
			if ev.get("phase") == "start":
				gestures.append("wave")


## The snapshot a frame needs: expired emotion / caption cleared, mouth level held MOUTH_HOLD s while speaking.
func current(now: float) -> Dictionary:
	var em := emotion
	if emotion_until >= 0.0 and now >= emotion_until:
		em = "neutral"
	var cap := caption
	var cap_alpha := 1.0
	if caption_until >= 0.0:
		if now >= caption_until:
			cap = ""
		else:
			cap_alpha = clampf((caption_until - now) / 0.5, 0.0, 1.0)
	var is_speaking := state == "speaking" or speaking != ""
	var lvl := level if (is_speaking and now - mouth_at < MOUTH_HOLD) else 0.0
	return {"state": state, "emotion": em, "speaking": is_speaking, "level": lvl, "shape": shape,
			"caption": cap, "caption_alpha": cap_alpha, "muted": muted, "connected": connected,
			"dance": now < dance_until, "bpm": dance_bpm, "dance_t0": dance_t0, "ears_open": ears_open,
			"style": dance_asked if dance_asked != "" else dance_style,
			"dance_auto": dance_asked == "" and dance_style != "",   # the last dance came from the music listener
			"dance_cut": dance_cut, "mode": mode, "present": present}
