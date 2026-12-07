# Asset test scripts

Proof that the Gemini variants work as overlays on the base.

- `analyse.py` — measures each variant's offset from the base (phase correlation; all 0,0)
  and how much it differs inside vs outside the face box.
- `composite.py` — blends each variant's face onto the base with a feathered diff mask,
  writes a face contact sheet, and recolours the neon piping glow (`base - piping_off`).

Run from this folder: `python analyse.py`, `python composite.py` (needs numpy, scipy, Pillow).
Outputs land next to the scripts; the committed copies are in `assets/previews/`.
