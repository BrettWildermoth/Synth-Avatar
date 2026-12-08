"""Spike test 6: everything together on one GPU.

Starts the three workers (Whisper, Kokoro, avatar render loop) in their own venvs, waits for READY, records VRAM, then
runs real turns with the Agent SDK (Haiku, low effort, one persistent session, one warm-up turn first):

  t0 "key release"  -> STT (Brett's recording)        t_stt
                    -> SDK query, stream until the first sentence ends      t_sent
                    -> TTS sentence 1                                      t_tts
                    -> avatar {"speak": wav} -> first speaking frame rendered  t_speak
  remaining sentences are synthesised and queued while she speaks (realistic GPU load).

Reports per-stage and total (t_speak - t0) per turn, avatar fps idle / during the turn / while speaking, and VRAM.
  .venv/Scripts/python orchestrator.py [--turns 5]      (spike/04_agent_sdk/.venv)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPIKE = HERE.parent
sys.path.insert(0, str(SPIKE / "common"))
sys.path.insert(0, str(SPIKE / "04_agent_sdk"))

from bench import gpu_snapshot, save_results, stats  # noqa: E402
from bench_sdk import SENTENCE_END, SYSTEM  # noqa: E402
from claude_agent_sdk import ClaudeAgentOptions, ClaudeSDKClient, ResultMessage, StreamEvent  # noqa: E402

WORKERS = {
    "stt":    (SPIKE / "02_whisper/.venv/Scripts/python.exe", HERE / "worker_stt.py", 5601),
    "tts":    (SPIKE / "03_kokoro/.venv/Scripts/python.exe", HERE / "worker_tts.py", 5602),
    "avatar": (SPIKE / "01b_fasterlp/.venv/Scripts/python.exe", HERE / "worker_avatar.py", 5603),
}
TURN_WAVS = ["u01", "u03", "u06", "u09", "u10", "u05"]        # Brett's recordings, spike 2


class Link:
    """One JSON-lines socket; request/response plus an event list for unsolicited lines."""

    def __init__(self, port: int):
        self.s = socket.create_connection(("127.0.0.1", port))
        self.f = self.s.makefile("rwb", buffering=0)
        self.events, self.resp = [], []
        self.cv = threading.Condition()
        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self):
        try:
            for line in self.f:
                d = json.loads(line)
                with self.cv:
                    (self.events if "event" in d else self.resp).append(d)
                    self.cv.notify_all()
        except (OSError, ValueError):                 # worker quit / socket closed
            pass

    def call(self, req: dict, timeout=60.0) -> dict:
        self.f.write((json.dumps(req) + "\n").encode())
        with self.cv:
            self.cv.wait_for(lambda: self.resp, timeout)
            return self.resp.pop(0)

    def send(self, req: dict):
        self.f.write((json.dumps(req) + "\n").encode())

    def wait_event(self, pred, timeout=30.0):
        with self.cv:
            self.cv.wait_for(lambda: any(pred(e) for e in self.events), timeout)
            return next(e for e in self.events if pred(e))


def start_workers(log):
    procs, ready = {}, {}
    for name, (py, script, port) in WORKERS.items():
        p = subprocess.Popen([str(py), str(script), str(port)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding="utf-8", errors="replace", cwd=str(HERE))
        procs[name] = p
        ready[name] = threading.Event()

        def pump(name=name, p=p):
            for line in p.stdout:
                line = line.rstrip()
                if line == "READY":
                    ready[name].set()
                elif line and "Warning" not in line and "warn" not in line.lower():
                    try:
                        log.write(f"[{name}] {line}\n")
                    except ValueError:                # log already closed at shutdown
                        return
        threading.Thread(target=pump, daemon=True).start()
    t = time.time()
    for name in WORKERS:
        if not ready[name].wait(300):
            raise RuntimeError(f"{name} did not become ready")
        print(f"  {name} ready after {time.time() - t:.1f} s", flush=True)
    return procs


async def run(turns: int, out_dir: Path, tag: str = ""):
    log = open(out_dir / f"workers{tag}.log", "w", encoding="utf-8")
    vram0 = float(gpu_snapshot()["memory.used"])
    print(f"baseline VRAM {vram0:.0f} MiB", flush=True)
    procs = start_workers(log)
    links = {n: Link(WORKERS[n][2]) for n in WORKERS}
    time.sleep(2)
    vram_all = float(gpu_snapshot()["memory.used"])
    print(f"all loaded: VRAM {vram_all:.0f} MiB (+{vram_all - vram0:.0f})", flush=True)

    opts = ClaudeAgentOptions(system_prompt=SYSTEM, tools=[], setting_sources=[], include_partial_messages=True,
                              max_turns=1, cwd=str(HERE), model="haiku", effort="low")
    client = ClaudeSDKClient(options=opts)
    t = time.time()
    await client.connect()
    connect_s = time.time() - t
    results = []
    try:
        t_idle0 = time.time()
        time.sleep(5)                                                            # idle fps window
        idle = links["avatar"].call({"stats": [t_idle0, time.time()]})
        print(f"idle avatar: {idle['fps']:.1f} fps, render {idle['ms']['median']:.1f} ms median", flush=True)
        wavs = ["u05"] + TURN_WAVS[:turns]                                       # first = warm-up turn
        for k, u in enumerate(wavs):
            warm = k == 0
            wav = str(SPIKE / "02_whisper/recordings" / f"{u}.wav")
            t0 = time.time()
            stt = await asyncio.to_thread(links["stt"].call, {"wav": wav})
            t_stt = time.time()
            text, t_first_tok, t_sent, sent1, n_sent, tts1, sdk_res = "", None, None, None, 0, None, None
            await client.query(stt["text"])
            async for msg in client.receive_response():
                if isinstance(msg, StreamEvent):
                    ev = msg.event
                    if ev.get("type") == "content_block_delta" and ev["delta"].get("type") == "text_delta":
                        t_first_tok = t_first_tok or time.time()
                        text += ev["delta"]["text"]
                        if sent1 is None and SENTENCE_END.search(text):
                            m = SENTENCE_END.search(text)
                            sent1, t_sent = text[: m.end()].strip(), time.time()
                            tts1 = await asyncio.to_thread(links["tts"].call, {"text": sent1, "out": str(out_dir / f"turn{k}_s1.wav")})
                            links["avatar"].send({"speak": tts1["wav"]})
                            n_sent = 1
                elif isinstance(msg, ResultMessage):
                    sdk_res = msg
            t_end = time.time()
            if sent1 is None:                                                    # reply had no sentence end
                sent1, t_sent = text.strip(), t_end
                tts1 = await asyncio.to_thread(links["tts"].call, {"text": sent1, "out": str(out_dir / f"turn{k}_s1.wav")})
                links["avatar"].send({"speak": tts1["wav"]})
                n_sent = 1
            # rest of the reply, sentence by sentence, queued behind sentence 1
            rest = [s for s in re.split(r"(?<=[.!?])\s+", text[len(sent1):].strip()) if s]
            rest_tts, rest_audio = [], 0.0
            for j, s in enumerate(rest, 2):
                r = await asyncio.to_thread(links["tts"].call, {"text": s, "out": str(out_dir / f"turn{k}_s{j}.wav")})
                links["avatar"].send({"speak": r["wav"]})
                rest_tts.append(r["ms"])
                rest_audio += r["audio_s"]
                n_sent += 1
            ev = links["avatar"].wait_event(lambda e: e.get("event") == "first_frame" and e.get("wav") == tts1["wav"])
            t_speak = ev["t"]
            t_turn_end = t_speak + tts1["audio_s"] + 0.3                             # fps window: turn + sentence 1
            time.sleep(max(0.0, t_turn_end - time.time()))
            turn_fps = links["avatar"].call({"stats": [t0, time.time()]})
            time.sleep(max(0.0, (t_speak + tts1["audio_s"] + rest_audio + 0.5) - time.time()))  # finish the reply
            row = dict(turn=k, warmup=warm, wav=u, stt_text=stt["text"], reply=text.strip(), n_sentences=n_sent,
                       stt_ms=(t_stt - t0) * 1000, sdk_first_token_ms=((t_first_tok or t_sent) - t_stt) * 1000,
                       sdk_first_sentence_ms=(t_sent - t_stt) * 1000, tts1_ms=tts1["ms"], tts1_audio_s=tts1["audio_s"],
                       avatar_ms=(t_speak - tts1["t_done"]) * 1000, total_ms=(t_speak - t0) * 1000,
                       sdk_end_ms=(t_end - t_stt) * 1000, rest_tts_ms=rest_tts,
                       fps_turn=turn_fps["fps"], render_ms_turn=turn_fps["ms"],
                       sdk_api_ms=sdk_res.duration_api_ms if sdk_res else None)
            results.append(row)
            print(f"  turn {k}{' (warm-up)' if warm else ''}: stt {row['stt_ms']:4.0f} | sdk 1st sentence {row['sdk_first_sentence_ms']:5.0f} "
                  f"| tts {row['tts1_ms']:4.0f} | avatar {row['avatar_ms']:3.0f} | TOTAL {row['total_ms']:5.0f} ms "
                  f"| avatar {row['fps_turn']:.1f} fps during turn | {text.strip()[:70]!r}", flush=True)
        vram_peak = float(gpu_snapshot()["memory.used"])
    finally:
        await client.disconnect()
        for l in links.values():
            try:
                l.send({"quit": 1})
                l.s.close()
            except Exception:
                pass
        for p in procs.values():
            try:
                p.wait(5)
            except subprocess.TimeoutExpired:
                p.kill()
        log.close()
    meas = [r for r in results if not r["warmup"]]
    out = dict(vram_baseline_mib=vram0, vram_all_loaded_mib=vram_all, vram_delta_mib=vram_all - vram0,
               vram_end_mib=vram_peak, sdk_connect_s=connect_s, idle_fps=idle["fps"], idle_render_ms=idle["ms"],
               summary={k: stats([r[k] for r in meas]) for k in
                        ("stt_ms", "sdk_first_sentence_ms", "tts1_ms", "avatar_ms", "total_ms", "fps_turn")},
               turns=results)
    p = save_results(out_dir / f"together{tag}.json", out)
    s = out["summary"]
    print(f"\nTOTAL key release -> avatar speaking: median {s['total_ms']['median']:.0f} ms, p90 {s['total_ms']['p90']:.0f}, "
          f"max {s['total_ms']['max']:.0f} | VRAM all loaded +{vram_all - vram0:.0f} MiB ({vram_all:.0f} of 8188) | "
          f"avatar {idle['fps']:.1f} fps idle, {s['fps_turn']['median']:.1f} fps during turns -> {p.name}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--turns", type=int, default=5)
    ap.add_argument("--tag", default="", help="suffix for results/together<tag>.json (e.g. _smoke)")
    a = ap.parse_args()
    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    asyncio.run(run(a.turns, out_dir, a.tag))
