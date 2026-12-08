"""Test 6 worker: Kokoro-82M stock graph on CUDA, TF32 off, af_jessica (D16/D17) behind a JSON-lines TCP socket.

  request  {"text": "...", "out": "<wav path>"}  -> {"wav": out, "audio_s": ..., "t_recv": wall, "t_done": wall, "ms": ...}
  request  {"ping": 1}                            -> {"pong": 1}
Prints READY once loaded and warmed.  Run with spike/03_kokoro/.venv.
"""
from __future__ import annotations

import json
import socket
import sys
import time
from pathlib import Path

import onnxruntime as ort
import soundfile as sf

K = Path(__file__).resolve().parent.parent / "03_kokoro"
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 5602
VOICE = "af_jessica"


def serve():
    ort.preload_dlls()
    ort.set_default_logger_severity(3)
    from kokoro_onnx import Kokoro
    sess = ort.InferenceSession(str(K / "models/kokoro-v1.0.onnx"),
                                providers=[("CUDAExecutionProvider", {"cudnn_conv_algo_search": "DEFAULT", "use_tf32": "0"}),
                                           "CPUExecutionProvider"])
    assert sess.get_providers()[0] == "CUDAExecutionProvider"
    k = Kokoro.from_session(sess, str(K / "models/voices-v1.0.bin"))
    for s in ("Hi Brett, I'm here.", "Okay."):
        k.create(s, voice=VOICE, lang="en-us")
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
            audio, sr = k.create(req["text"], voice=VOICE, lang="en-us")
            sf.write(req["out"], audio, sr)
            t1 = time.time()
            resp = {"wav": req["out"], "audio_s": len(audio) / sr, "t_recv": t0, "t_done": t1, "ms": (t1 - t0) * 1000}
        f.write((json.dumps(resp) + "\n").encode())


if __name__ == "__main__":
    serve()
