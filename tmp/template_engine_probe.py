"""Prove the diagnosis: minijinja (GenAI) rejects Python-style implicit string
concatenation inside the chat template, and joining those literals fixes it."""

import re
from pathlib import Path

import openvino_genai

IR = Path("/home/kpihx/.local/share/openvino/models/gemma-4-12b-it")
MSGS = [{"role": "user", "content": "Reply with exactly: PONG"}]

raw = (IR / "chat_template.jinja").read_text()
print("template length:", len(raw))

# 1. As shipped: what the server does today.
engine = openvino_genai.Tokenizer(str(IR))
try:
    out = engine.apply_chat_template(MSGS, add_generation_prompt=True)
    print("SHIPPED    : OK, len =", len(out))
except Exception as exc:
    print("SHIPPED    : FAILS ->", str(exc).splitlines()[0][:110])

# 2. Join adjacent string literals that are only separated by whitespace.
#    Jinja2 (transformers) concatenates them at Python level; minijinja does not.
JOIN = re.compile(r'"\s*\n\s*"')
joined = JOIN.sub("", raw)
print("occurrences joined:", len(JOIN.findall(raw)))

engine.set_chat_template(joined)
try:
    out = engine.apply_chat_template(MSGS, add_generation_prompt=True)
    print("JOINED     : OK, len =", len(out))
    print("tail       :", repr(out[-60:]))
except Exception as exc:
    print("JOINED     : STILL FAILS ->", str(exc).splitlines()[0][:110])

# 3. And with the tools path, which is where the joined literal actually lives.
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "ping",
            "description": "ping",
            "parameters": {"type": "object", "properties": {}},
        },
    }
]
try:
    out = engine.apply_chat_template(MSGS, add_generation_prompt=True, tools=TOOLS)
    print("JOINED+TOOL: OK, len =", len(out))
except Exception as exc:
    print("JOINED+TOOL: FAILS ->", str(exc).splitlines()[0][:110])
