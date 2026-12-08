"""One-turn probe: timestamp every message/stream event and show per-model usage."""
import asyncio, sys, time
from claude_agent_sdk import ClaudeAgentOptions, ClaudeSDKClient, ResultMessage, StreamEvent, SystemMessage
import bench_sdk as B

async def main(cfg):
    o = ClaudeAgentOptions(system_prompt=B.SYSTEM, tools=[], setting_sources=[], include_partial_messages=True,
                           max_turns=1, cwd=str(B.HERE), **B.CONFIGS[cfg])
    c = ClaudeSDKClient(options=o); await c.connect()
    for p in B.PROMPTS[:3]:
        t0 = time.perf_counter(); await c.query(p); seen = set()
        async for m in c.receive_response():
            dt = (time.perf_counter() - t0) * 1000
            if isinstance(m, StreamEvent):
                k = m.event.get("type") + ":" + str((m.event.get("delta") or m.event.get("content_block") or {}).get("type", ""))
                if k not in seen: seen.add(k); print(f"{dt:7.0f}  {k}")
            elif isinstance(m, ResultMessage):
                print(f"{dt:7.0f}  RESULT api_ms={m.duration_api_ms}", {k: (v.get('outputTokens') if isinstance(v, dict) else v) for k, v in (m.model_usage or {}).items()})
            else:
                print(f"{dt:7.0f}  {type(m).__name__} {getattr(m, 'subtype', '')}")
        print("--")
    await c.disconnect()
asyncio.run(main(sys.argv[1]))
