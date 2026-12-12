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
