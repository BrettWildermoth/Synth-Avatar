"""Test 6 worker: faster-whisper small.en int8 + glossary (D18) behind a JSON-lines TCP socket.

  request  {"wav": "<path>"}            -> {"text": ..., "t_recv": wall, "t_done": wall, "ms": ...}
  request  {"ping": 1}                  -> {"pong": 1}
Prints READY on stdout once the model is loaded and warmed.  Run with spike/02_whisper/.venv.
"""
from __future__ import annotations

import json
import os
import socket
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
W = HERE.parent / "02_whisper"
sys.path.insert(0, str(W))
for d in (W / ".venv/Lib/site-packages/nvidia").glob("*/bin"):
    os.add_dll_directory(str(d))
    os.environ["PATH"] = str(d) + os.pathsep + os.environ["PATH"]

from faster_whisper import WhisperModel  # noqa: E402

from bench_whisper import GLOSSARY  # noqa: E402

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 5601


def serve():
    model = WhisperModel("small.en", device="cuda", compute_type="int8_float16")
    warm = sorted((W / "recordings").glob("u*.wav"))[0]
    list(model.transcribe(str(warm), language="en", beam_size=1, initial_prompt=GLOSSARY)[0])
    srv = socket.create_server(("127.0.0.1", PORT))
    print("READY", flush=True)
    conn, _ = srv.accept()
    f = conn.makefile("rwb", buffering=0)
    for line in f:
        req = json.loads(line)
        if "quit" in req:
            break
        if "ping" in req:
            resp = {"pong": 1}
        else:
            t0 = time.time()
            segs, _ = model.transcribe(req["wav"], language="en", beam_size=1, vad_filter=False,
                                       condition_on_previous_text=False, initial_prompt=GLOSSARY)
            text = " ".join(s.text.strip() for s in segs)
            t1 = time.time()
            resp = {"text": text, "t_recv": t0, "t_done": t1, "ms": (t1 - t0) * 1000}
        f.write((json.dumps(resp) + "\n").encode())


if __name__ == "__main__":
    serve()
