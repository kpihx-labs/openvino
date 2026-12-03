"""Probe the live server: print ordered SSE events (reasoning/content/tool) for a
multi-turn Lite conversation, and flag header leaks + content/reasoning duplication."""

import json
import sys

import httpx

SYSTEM = open("/home/kpihx/Labs/KpihX-Labs/.agents/agents/Lite/prompt.txt").read()

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "run a shell command",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    }
]

CASES = [
    [
        {"role": "user", "content": "où as il fait ses etudes secondaire ?"},
        {
            "role": "assistant",
            "content": "Les textes indiquent qu'il est né à Bafoussam. Les détails spécifiques sur son établissement secondaire ne sont pas inclus.",
        },
        {"role": "user", "content": "fait alors des recherches precises pour trouver cela"},
    ],
    [{"role": "user", "content": "qui est Arsene Tchema ?"}],
]


def run(messages, label):
    payload = {
        "model": "gemma-4-e4b-uncensored-int4-ov",
        "messages": [{"role": "system", "content": SYSTEM}, *messages],
        "tools": TOOLS,
        "stream": True,
        "max_tokens": 600,
    }
    reasoning = []
    content = []
    tool_calls = []
    order = []
    with httpx.stream(
        "POST", "http://127.0.0.1:11437/v1/chat/completions", json=payload, timeout=300.0
    ) as r:
        for line in r.iter_lines():
            if not line.startswith("data: "):
                continue
            raw = line[6:]
            if raw == "[DONE]":
                break
            chunk = json.loads(raw)
            for choice in chunk.get("choices", []):
                delta = choice.get("delta") or {}
                if delta.get("reasoning_content"):
                    reasoning.append(delta["reasoning_content"])
                    if not order or order[-1] != "R":
                        order.append("R")
                if delta.get("content"):
                    content.append(delta["content"])
                    if not order or order[-1] != "C":
                        order.append("C")
                for tc in delta.get("tool_calls") or []:
                    tool_calls.append(tc)
                    if not order or order[-1] != "T":
                        order.append("T")

    rs = "".join(reasoning)
    cs = "".join(content)
    print(f"\n===== {label} =====")
    print("EVENT ORDER:", "".join(order))
    print(f"reasoning_chars={len(rs)} content_chars={len(cs)} tool_calls={len(tool_calls)}")
    print("REASONING HEAD:", repr(rs[:120]))
    print("CONTENT HEAD:  ", repr(cs[:120]))
    print("HEADER_LEAK_REASONING:", bool(rs) and rs.lstrip().lower().startswith("thought"))
    print("HEADER_LEAK_CONTENT:  ", bool(cs) and cs.lstrip().lower().startswith("thought"))
    if rs and cs:
        dup = rs.strip() in cs or cs.strip() in rs
        print("DUPLICATED:", dup)


for i, case in enumerate(CASES, 1):
    run(case, f"case {i}")
    sys.stdout.flush()
