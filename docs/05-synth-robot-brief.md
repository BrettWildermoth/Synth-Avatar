# 05 — Synth as a robot: redesign brief

Status: **brief from the claude.ai planning chat, 2026-12-12 — not yet agreed as a plan.**
Read this, update `01-design-spec.md` and `03-decisions.md`, then propose a plan to Brett before building anything.

## Decision to record (proposed D28)

Synth stops being a human (female) character. It becomes a **genderless, friendly, retro-futurist robot**:
clearly a machine, warm and approachable, not a modern "creepy" humanoid and not modelled on any film robot.
This replaces the Gemini woman as the avatar: the LivePortrait face (phase 5, D27) and the sprite assets built from
her are retired from the default path (keep them in git history; `--sprite` / `synth face` can go once the robot works).

## Look

- Reference images: `assets/source/robot/` — `front.jpg` (master), `side.jpg`, `back.jpg`, `three_quarter.jpg`,
  `head_side.jpg` (Gemini, 12 Dec 2026, flat #10131C background).
- Parts spec with sizes, heights and pivot points: `docs/robot-reference-sheet.png` (scale: total height 1000 mm;
  front view sets heights and widths, side view sets depths; the AI views disagree by a few %).
- Key features: big rounded helmet head (pearl-white gloss, chrome bezel, bronze trim, screws and panel lines);
  the whole face is **one large near-flat screen** (330 × 273 mm on a 1000 mm robot), blank in the art; round ear
  pods with cyan rings; chest lamp (cyan ring); chibi proportions (head ≈ 40 % of height); round chrome ball joints
  at neck, shoulders, elbows, wrists, hips, knees, ankles; three fingers + thumb; boot feet.

## Face = code, drawn on the screen

- Nothing on the screen comes from image generation. The face is drawn by code into a texture on the screen mesh,
  every frame: **eyes** (blink, glance, squash for happy), **brows** (moods: happy, puzzled, concerned, thinking),
  **mouth as glowing bars / an equaliser** driven by the voice's existing `mouth` level and shape events.
- **Status lights** replace the jacket piping: ear-pod rings + chest lamp recoloured per state (cyan idle pulse,
  chase while thinking, amber working, red error, dim sleeping) — same Look table as design spec §3.4.

## Body = real-time 3D

- One rigid mesh per part, origin on its pivot (parts list on the reference sheet): head shell, screen, ear pods ×2,
  neck, torso (+ chest lamp), pelvis, upper arm / forearm / hand ×2, thigh / shin / foot ×2.
- Rig: root · pelvis · spine · neck · head · shoulder / upper_arm / forearm / hand ×2 · thigh / shin / foot ×2.
  Each part follows exactly one bone (no skin weights). Materials: pearl gloss, satin chrome, bronze, cyan emissive,
  black glass (screen, with the face texture as emissive). Export glTF `.glb`.
- Mesh source options (Brett to choose):
  - **C. Procedural build with Blender's Python module (`bpy`, own venv)** from the parts spec: primitives with bevels,
    scriptable, repeatable, previews rendered headless. Suggested first pass.
  - A. Hand-modelled by Brett (Blender, or SolidWorks parts → STL/OBJ → Blender for materials and rig).
  - B. AI image-to-3D (Hunyuan3D-2 multi-view, TRELLIS, or Meshy / Tripo): fast but one fused, soft mesh that would
    need cutting at the joints. Reference only.

## Life: gestures and idle

- Animation clips (authored in Blender or keyframed in code): idle breathe / bob, listening lean-in, nod, head tilt,
  thinking pose (hand to "chin", look up), wave, point, shrug, happy bounce, working (looking down, busy).
- Procedural layers on top: head turns towards the camera, small speech-timed head moves, weight shift, micro-motion,
  blinks on the screen, so it never freezes.

## Renderer

- Replaces `synth face` in the 480 × 800 portrait window. Candidates: **Godot 4** (glTF, animation blending, built-in
  WebSocket client for the bus) or **three.js** in a borderless webview. Must consume the existing bus events
  (`snapshot`, `state`, `emotion`, `speech`, `mouth`, `caption`, `notify`, `interrupt`, `shutdown`) and start from
  `synth up`. A robot this simple should render in about a millisecond on the RTX 4070 (vs 35 ms for LivePortrait),
  which also removes the GPU contention with Whisper and Kokoro.

## Voice

- `af_jessica` reads clearly female. For a genderless Synth: a less gendered Kokoro voice and/or a subtle retro
  machine treatment (band-limited "speaker grille" EQ, light ring modulation or vocoder). Keep it pleasant for long
  calls; A/B samples with Brett.

## Unchanged

Event bus, hooks, MCP server, voice process, ears, call mode, interrupt, transcript, `synth up`.

## Housekeeping

- Architecture diagram: banner headshot → the robot; phase 5 lane → the 3D renderer when built; update
  `architecture-current.md` in the same commit (CLAUDE.md rule).
- Design spec §3.3, §3.4 (look), §5 (assets) and §6 (phases) rewritten for the robot; decisions D28+.
