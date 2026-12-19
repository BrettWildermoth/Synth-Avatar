# Sample stills of Synth

Rendered by the real window (`synth robot --screenshot`, 480 x 800, 2 s in) so they show what the renderer draws, not
a mock. Four labelled sheets, one JPG per still in the folders.

| Sheet | Folder | What |
|---|---|---|
| `scenes.jpg` | `scenes/` | the seven locations (D37) with their Gemini backplates (D42); `<name>_no_backplate.jpg` for the five that have one |
| `fullscreen.jpg` | `fullscreen/` | the same at the fullscreen framing (1920 × 1080, D43): the 16:9 `*_wide.jpg` plates, zoomed to fill the background |
| `states.jpg` | `states/` | the ten bus states in the studio: idle, listening, thinking, working, speaking, happy, puzzled, concerned, error, sleeping |
| `moods.jpg` | `moods/` | the three emotions on idle: happy, puzzled, concerned |
| `gestures.jpg` | `gestures/` | the one-shot clips 0.5 s in: wave, nod, shrug, point, bounce, beat; dance 1.0 s in |

Remake them (the Godot exe in `tools/godot/`, the app venv's `synth`):

```
synth robot --screenshot scene_moon.png --scene moon                    # with its plate (the hello wave is 2 s in)
synth robot --screenshot scene_moon_plain.png --scene moon --no-backplates
synth robot --screenshot wide_moon.png --scene moon --size 1920x1080     # the fullscreen framing
synth robot --screenshot state_thinking.png --state thinking            # a posed still, no hello wave
synth robot --screenshot mood_happy.png --emotion happy
synth robot --screenshot gesture_wave.png --gesture wave --at 0.5
```

A still never shows a live caption or the "bus not connected" notice. Convert to JPG (quality 86) and paste into sheets
with Pillow; the script used on 2026-12-12 lived in the session scratchpad and is five lines of `Image.paste`.

## Dance camera (D46)

`dance_camera.jpg`: the twist at the disco seen by the dance camera, sixteen stills half a second apart across two 8-beat
phrases (an orbit, then a push-in). Each still: `Godot_v4.8-stable_win64_console.exe --path app/robot -- --glb=... --windowed
--no-top --scene=disco --state=idle --style=twist --dance-camera --dance=T --screenshot=t_T.png` for T = 0.25 .. 7.75.
