"""Agent SDK reply latency in call mode, one persistent session per config.

Per config: connect (spawn CLI, start-up) -> 10 short spoken-style prompts in one session.
Per turn: time to first text token (TTFT), to first complete sentence (TTFS), to end of turn.
No tools, no settings/CLAUDE.md loaded, partial messages on.

  .venv/Scripts/python bench_sdk.py [--configs haiku-low haiku-nothink ...] [--n 10]
"""
from __future__ import annotations

import argparse
import asyncio
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))

from bench import now, save_results, stats  # noqa: E402
from claude_agent_sdk import (  # noqa: E402
    AssistantMessage, ClaudeAgentOptions, ClaudeSDKClient, ResultMessage, StreamEvent, SystemMessage,
)

SYSTEM = (
    "You are Synth, Claude speaking aloud through an animated avatar on Brett's monitor, like a video call. "
    "Brett is a senior embedded engineer. Reply in one or two short spoken sentences. "
    "Plain conversational text only: no markdown, lists, code, file paths or emoji. "
    "If something needs detail, say you'll put it on screen."
)

PROMPTS = [
    "Hey Synth, can you hear me okay?",
    "How's your day going?",
    "What's a good name for a debug LED that blinks when the watchdog is about to bite?",
    "Quick one: is a CRC16 enough for 64 byte packets over USB?",
    "Remind me, what's the difference between COBS and SLIP framing?",
    "I'm thinking of using LVGL on the F469 discovery. Good idea?",
    "What should I have for lunch?",
    "Tell me something interesting about storms.",
    "Can you summarise what we've talked about so far?",
    "Okay, thanks Synth, that's all for now.",
]

CONFIGS = {
    "haiku-low":     dict(model="haiku", effort="low"),
    "haiku-nothink": dict(model="haiku", effort="low", thinking={"type": "disabled"}),
    "sonnet-low":    dict(model="sonnet", effort="low"),
    "sonnet-default": dict(model="sonnet"),
    "opus-low":      dict(model="opus", effort="low"),
    "opus-default":  dict(model="opus"),
}

SENTENCE_END = re.compile(r"[.!?](\s|$)")


async def run_config(name: str, n: int) -> dict:
    opts = ClaudeAgentOptions(
        system_prompt=SYSTEM, tools=[], setting_sources=[], include_partial_messages=True,
        max_turns=1, cwd=str(HERE), **CONFIGS[name],
    )
    client = ClaudeSDKClient(options=opts)
    t = now()
    await client.connect()
    connect_ms = (now() - t) * 1000
    turns, init = [], {}
    try:
        for i, prompt in enumerate(PROMPTS[:n]):
            text, t_first, t_sent, model = "", None, None, None
            t0 = now()
            await client.query(prompt)
            async for msg in client.receive_response():
                if isinstance(msg, SystemMessage) and msg.subtype == "init" and not init:
                    init = {k: msg.data.get(k) for k in ("model", "apiKeySource", "claude_code_version", "tools")}
                elif isinstance(msg, StreamEvent):
                    ev = msg.event
                    if ev.get("type") == "content_block_delta" and ev["delta"].get("type") == "text_delta":
                        if t_first is None:
                            t_first = now()
                        text += ev["delta"]["text"]
                        if t_sent is None and SENTENCE_END.search(text):
                            t_sent = now()
                elif isinstance(msg, AssistantMessage):
                    model = msg.model
                elif isinstance(msg, ResultMessage):
                    t_end = now()
                    res = msg
            ms = lambda x: None if x is None else (x - t0) * 1000  # noqa: E731
            turns.append(dict(prompt=prompt, reply=text.strip(), model=model, ttft_ms=ms(t_first),
                              ttfs_ms=ms(t_sent or t_end), end_ms=ms(t_end),
                              api_ms=res.duration_api_ms, out_tokens=(res.usage or {}).get("output_tokens"),
                              cost_usd=res.total_cost_usd, is_error=res.is_error))
            print(f"  [{name}] {i+1:2d} ttft {turns[-1]['ttft_ms'] or -1:6.0f}  ttfs {turns[-1]['ttfs_ms']:6.0f}  "
                  f"end {turns[-1]['end_ms']:6.0f} ms | {text.strip()[:90]!r}", flush=True)
    finally:
        await client.disconnect()
    pick = lambda k, sl=slice(None): stats([x[k] for x in turns[sl] if x[k] is not None])  # noqa: E731
    return dict(config=CONFIGS[name], init=init, connect_ms=connect_ms,
                ttft=pick("ttft_ms"), ttfs=pick("ttfs_ms"), end=pick("end_ms"),
                ttfs_after_first=pick("ttfs_ms", slice(1, None)),
                first_turn_ttfs_ms=turns[0]["ttfs_ms"] if turns else None, turns=turns)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS))
    ap.add_argument("--n", type=int, default=10)
    a = ap.parse_args()
    out = {}
    for c in a.configs:
        print(f"== {c}", flush=True)
        try:
            r = await run_config(c, a.n)
        except Exception as e:  # keep going: one config failing (e.g. unsupported thinking) shouldn't stop the rest
            print(f"  FAILED: {type(e).__name__}: {e}", flush=True)
            out[c] = {"error": f"{type(e).__name__}: {e}"}
            continue
        out[c] = r
        print(f"  connect {r['connect_ms']:.0f} ms | model {r['init'].get('model')} | auth {r['init'].get('apiKeySource')} | "
              f"TTFT med {r['ttft'].get('median', 0):.0f} | TTFS med {r['ttfs']['median']:.0f} p90 {r['ttfs']['p90']:.0f} | "
              f"1st turn TTFS {r['first_turn_ttfs_ms']:.0f}", flush=True)
    p = save_results(HERE / "results" / "bench_sdk.json", out)
    print("->", p)


if __name__ == "__main__":
    asyncio.run(main())
