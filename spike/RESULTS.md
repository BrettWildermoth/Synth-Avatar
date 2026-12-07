# Spike results

Fill in per `docs/02-spike-plan.md`.

## Environment
- GPU / driver / CUDA: RTX 4070 Laptop GPU, 8188 MiB, driver 617.14, CUDA UMD 13.4 (no toolkit; wheels bring their own runtime). Power limit not reported on this laptop — log power draw + SM clock instead.
- Idle VRAM (desktop only): ~1.4–1.7 GB
- Python: 3.11.18 (uv-managed), one venv per test; uv 0.13.13
- Network: AVG HTTPS scanning re-signs TLS → uv `--system-certs`; Python downloads need the Windows cert store
- Packages + versions: per test, dumped into each `results.json`

## Results
| Measure | Target | Result | Notes |
|---|---|---|---|
| LivePortrait fps at 480×800 (alone) | ≥ 25 fps | | |
| LivePortrait fps with STT+TTS loaded | ≥ 20 fps | | |
| Whisper end-of-speech → text | ≤ 0.5 s | | |
| Kokoro time to first audio | ≤ 0.3 s | | |
| Agent SDK time to first sentence | ≤ 1.5 s | | |
| End of user speech → avatar speaking | ≤ 2.5 s | | |
| Total VRAM, all loaded | ≤ 6 GB | | |
| LivePortrait fps, 5 min sustained | ≥ 20 fps | | |
| Agent SDK session start-up | report | | |
| Visual quality | Brett happy | | |
| Mouth sync | looks like talking | | |

## Observations

## Recommendation
