# 06 — Gemini backplates for the locations

Status: **built 2026-12-12 (D42)** from this brief (claude.ai planning chat, 21:45; images by Brett). What was built:
`_plate()` in `scenes.gd`, moon / beach / city at 30 m, factory at 15 m; the moon drops its 3D Earth; the city keeps
only its near framing towers in front of the plate. The office changed on Brett's direction while building: Synth
stands behind a desk with one big window behind him, and the view is `office_window.jpg` 8 m behind a hole in the
wall (the glass-texture idea below was dropped). P in the robot window toggles the plates; `synth robot
--no-backplates` for a code-only still. Open: Brett's judgement of each location with and without.

## What a backplate is

A painted picture far behind a location's code props (D37): the props stay 3D in front (sand and sea, wet street,
concrete and conveyor, moon ground), the backplate fills the far distance with detail primitives can't give. The camera
never moves, so a flat picture at distance reads as depth. Studio and disco have a near back wall: no backplate.

## Files (`assets/source/backplates/`, Gemini, 832 × 1248 portrait 2:3 unless noted)

| File | Location | Horizon row (from top) | Notes |
|---|---|---|---|
| `moon.jpg` | moon | 0.50 | Black starry sky, Earth upper left. **Keep one Earth**: either drop the 3D Earth sphere in `scenes.gd` or crop/paint out the backplate's. Photoreal-ish; Brett to judge against the stylised props. |
| `beach.jpg` | beach | 0.50 | Turquoise sea to the horizon, island left, palm headland right, clouds, warm light from the upper left (matches the code sun's warm colour). The code wave-shader sea sits in front. |
| `city.jpg` | city | 0.50 | Night skyline with pink/cyan neon edges, violet haze, faint stars, still water below the horizon (the code wet street covers the lower part). Fog will tint it, which helps. |
| `factory.jpg` | factory | ≈ 0.50–0.52 | Far end of a dim hall: trusses, high windows, catwalks, pipes, racks, sodium lamps. An interior, so its perspective lines converge near the centre: check the code props (conveyor, machine, columns) don't fight it; nudge the plane up/down by eye. |
| `office_window.jpg` | office window | n/a | 1024 × 810, the glass area only (Gemini drew its own frame; cropped out). `office_window_full.jpg` is the original. Goes on the window box in the office (currently an emissive pale-blue panel), as an emissive/unshaded texture. |

`assets/previews/backplates_mock.jpg` is a rough 480 × 800 mock (Gemini robot cut-out in front, yellow line = camera
horizon at ≈ 45 % from the top). Ignore the see-through screen in the mock: an artefact of cutting out the flat
background, not of the plates.

## How to place them (suggestion, confirm by eye)

- A large **unshaded** textured quad behind every prop, facing the camera, e.g. at D = 30 m. Vertical fov 42° →
  visible height at D = 2·D·tan 21° ≈ 23 m; width for the 3:5 window ≈ 13.8 m. Size the quad to the image's 2:3 at
  ≥ 23 m high (≈ 23 × 15.4 m) so a small fov or yaw change still fills the frame; grow it with `camera.fov` /
  `distance` from robot.json.
- **Horizon alignment**: put the image's horizon row at the camera's eye height (the camera is nearly level, so the
  horizon then lands where the props' ground meets the sky): quad centre y = cam_y + (0.5 − horizon_row) × quad_h.
  All four plates measured ≈ 0.50, so the centre sits at eye height to start with.
- Let fog apply (city, factory) so the plate sits in the same air as the props; keep it out of the lighting
  (unshaded, no shadows). Turn off or hide the sky panorama/stars where the plate covers the view.
- Flip a plate left-right if its light direction disagrees with the location's sun.
- Per-location switch: robot.json `backplates: true/false` (or per scene) so Brett can compare code-only vs plate.
- Diagram + `architecture-current.md` in the same commit (CLAUDE.md rule); the not-built row loses
  "Gemini backplates (optional)" once done.

## For Brett to judge

Each location live with and without its plate; whether the moon plate is too photoreal next to the stylised props;
the framing per location (a wider fov shows more plate).

## Fullscreen (16:9) plates — brief 2026-12-13 (claude.ai planning chat), **built the same day (D43)**

Built: F toggles fullscreen, `_plate()` picks `*_wide.jpg` by window aspect and sizes the quad from the frustum,
zoomed ×1.6 (×1.3 moon, city 2.0 / 1.0 wide) per Brett's mock so the content fills the background; the city's code
towers go when the plate is there; the office window is lower and bigger with the view lifted. No upscale yet.

Brett wants a **fullscreen version** of the robot window, so the plates must be landscape and much wider. The camera
keeps its vertical fov (42°), so on a 16:9 screen the horizontal fov opens to ≈ 68° and the robot stays the same size
on screen, centred, with the sides of each location now visible.

| File | 1344 × 756 (16:9) | Horizon row | Notes |
|---|---|---|---|
| `moon_wide.jpg` | moon | 0.50 | Earth at x ≈ 0.41, y ≈ 0.23 of the image: in the mock it sits just left of Synth's head and clears it; check live (flip the plate if it collides). |
| `beach_wide.jpg` | beach | 0.50 | Islands left, palm headland right, clouds along the horizon. |
| `city_wide.jpg` | city | **0.655** | Lower horizon than the portrait plate: more water, towers framing both sides. The wet street and the near framing towers cover the lower part. |
| `factory_wide.jpg` | factory | ≈ 0.50 eye level | Strong interior perspective: the floor / back-wall line is at 0.59, the vanishing point near 0.50. Tune by eye at the factory's 15 m. |

Office: the window hole stays the same size, so `office_window.jpg` stays. Studio and disco: no plate.
Mock: `assets/previews/backplates_mock_fullscreen.jpg` (1920 × 1080, horizon line at 45 %, the Gemini robot cut-out in
front; the plates there are zoomed to fill below the horizon, which the props do in the real scene).

Suggestions (confirm by eye, propose to Brett first):
- **Pick the set by aspect:** `*_wide.jpg` when the window is landscape (fullscreen), the portrait `*.jpg` otherwise,
  falling back to the other set if one is missing.
- **Size from the frustum:** `_plate()` already takes the width from the image. Make sure the quad covers the view:
  h ≥ 2·D·tan(vfov/2) and h·(16/9) ≥ 2·D·tan(hfov/2) with ~5 % margin (at D = 30 m: 23 m tall needs ≥ 40.5 m wide,
  so h = 24–25 m). 16:10 screens are narrower than 16:9, so the same plate covers them.
- **Sharpness:** 1344 px across a 1920–2560 px screen is a 1.4–1.9× stretch. If they look soft, a 2× Real-ESRGAN pass
  on the 4070 (offline, `*_wide@2x.jpg`) fixes it; fog and distance hide some of it anyway. Brett to judge.
- **Props:** the sides of every location come into view: widen the ground planes and near props where the edges show
  (sand, street, concrete, moon ground, the city's framing towers, the palms), and check the factory columns/conveyor
  against the plate's perspective.
- **Fullscreen mode** itself doesn't exist yet: e.g. a key (F11) and robot.json `fullscreen`, borderless on the
  current monitor, caption and status layout for 16:9, the transcript window still separate; keep the 480 × 800
  window as the default.
