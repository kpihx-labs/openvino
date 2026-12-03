# openvino — Sovereign Local LLM (OpenVINO GenAI)

OpenAI-compatible server + Ollama-like CLI for Qwen3 and other text models exported to OpenVINO IR. Intel Arc iGPU (Vulkan) ready, 100% `uv`, `typer` + `rich`, no `sh` wrappers.

## Stack

- Python 3.12, `uv`, `openvino-genai==2026.3.1`, `fastapi` + `uvicorn`, `huggingface_hub`, `httpx`, `typer`, `rich`, `python-dotenv`
- `src/openvino/config.py` — plain frozen dataclass (no YAML)
- `CONTRACT.md` — source of truth

### Runtime vs export toolchain: two environments, on purpose

The runtime declares **no** export tool. Exporting a checkpoint to IR is a build step whose
`transformers` window is declared **per architecture** by `optimum-intel`, and those windows are
mutually exclusive: measured on this stack, `qwen3_vl` caps at `transformers 5.0` while
`gemma4_unified` requires `5.10`. Sharing one environment makes one model exportable and the next
impossible, and the failure only surfaces after the multi-gigabyte checkpoint download.

So `optimum-intel`, `transformers` and `torch` live in dedicated, `uv`-cached environments built at
export time by `src/k_openvino/export_env.py`, which derives the version window from the bounds the
export tool itself declares for the target architecture. The pins for those tools live in
`config.py` (`export_tool_versions`), never in `pyproject.toml`. Every export writes
`export.provenance.json` next to the IR, recording the architecture, task, weight format, the
derived version window and the versions actually resolved.

`openvino pull` prints the whole resolution before downloading anything, and `--transformers/-T`
forces a window on purpose.

## Install

```bash
# From project root
uv sync --python 3.12
make uv-link   # or: uv tool install --editable . --force
openvino --help
```

Or directly:

```bash
uv tool install --editable . --force
```

## Usage

```bash
openvino ls                          # list local IR models
openvino ps                          # show loaded model
openvino pull qwen3:1.7b            # HF Qwen/Qwen3-1.7B → IR
openvino pull Qwen/Qwen3-4B         # HF id direct
openvino rm qwen3:1.7b
openvino search qwen3
openvino show qwen3:1.7b
openvino run qwen3:1.7b "Bonjour"

# Server (systemd)
systemctl --user enable --now openvino.service
curl -s http://127.0.0.1:11437/health | jq
curl -s http://127.0.0.1:11437/v1/models | jq

# Env
OPENVINO_HOME=~/.local/share/openvino  # models root
OPENVINO_URL=http://127.0.0.1:11437
OPENVINO_HOST=127.0.0.1:11437   # or just :11437 (Ollama-style, host optional)
OPENVINO_DEVICE=GPU             # default device for every model
```

## Per-model overrides

Every model directory may carry a `server.overrides.json` file. It travels with
the model, and any key it defines wins over the global `config.py` defaults, so
one model can be tuned without touching the others:

```
~/.local/share/openvino/models/gemma-4-12b-it/server.overrides.json
```

```jsonc
{
  // Generation behaviour
  "enable_thinking": false,        // drop the verbose reasoning block (example: gemma)
  "max_context": 16384,            // effective prompt ceiling for THIS model
  "default_output_tokens": 4096,   // advertised response ceiling

  // Execution
  "device": "GPU",                 // GPU | CPU | AUTO
  "performance_hint": "LATENCY",
  "num_streams": 1,
  "kv_cache_precision": "u8",      // shrinks the KV cache when supported

  // Anything else passed straight to compile_model
  "extra_properties": { "DYNAMIC_QUANTIZATION_GROUP_SIZE": 0 }
}
```

Resolution order, strongest first: **request body** (`enable_thinking`,
`max_tokens`) > **model override** > **`config.py`**. An override may lower the
context but never exceed what the model itself declares. A missing, malformed, or
non-object file is ignored with a warning instead of breaking discovery.

The effective limits are published per model, so a client always sees the truth:

```bash
curl -s http://127.0.0.1:11437/v1/model/info | jq
# max_input_tokens / max_output_tokens / device per model
```

A request whose prompt reaches the effective `max_context` is rejected with HTTP
413 `context_length_exceeded` (with `prompt_tokens`, `context_limit`, and an
action telling the caller to compact), and `max_tokens` is clamped so the prompt
plus the response always fits.

## Response metrics

Both streaming and non-streaming responses carry an execution `metrics` block, so
a silent GPU to CPU fallback or a slow prefill is visible instead of guessed:

```jsonc
"metrics": {
  "device": "GPU",        // device that really served the request
  "prefill_ms": 1443,     // generate() start -> first token (excludes model load)
  "total_ms": 1758,
  "completion_tokens": 4,
  "tokens_per_s": 12.73   // decode rate
}
```

While a streaming request waits for its first token (model load and prompt
prefill), the server emits a `: keepalive` SSE comment every
`heartbeat_seconds` (default 10), so a slow start is never mistaken for a hang.
If the worker process dies mid-request, the client receives an explicit
`WorkerDied` error and a `[DONE]` terminator instead of an endless wait.

## One owner for the model

The model lives in exactly ONE place: the worker subprocess. Both the streaming
and the non-streaming response are driven by the same worker run, so the server
process never builds a pipeline of its own.

```
POST /v1/chat/completions
   -> _start_worker_run()          acquires _gen_lock, spawns/reuses the worker
        -> worker subprocess       the ONLY process holding the model
             -> _bridge_worker_events()   relays events into a queue
                  |-- stream=true  -> forwarded as SSE chunks
                  +-- stream=false -> drained, then answered as one JSON body
```

That is why the resident memory is one copy and not two, and why
`POST /v1/unload` simply shuts the worker down (the next request respawns it
lazily).

## One-shot with context files

`openvino run` reads files directly. Text files become ONE system message, media are attached in
order and numbered so the prompt can point at them by position:

```bash
# text files as system context (repeatable)
openvino run gemma-4-12b-it -p "What is the codename?" -t /tmp/ctx.md -t /tmp/more.md

# media attached and numbered, 1-based over the -m list
openvino run gemma-4-12b-it -p "Describe image 1 in one sentence." -m /tmp/photo.png

# inspect the assembled request without calling the model
openvino run gemma-4-12b-it -p "..." -t /tmp/ctx.md -m /tmp/photo.png --show-prompt
```

`-t/--text` and `-m/--media` are separate on purpose: the media numbering stays unambiguous, and the
CLI prints the mapping before answering. `--max-tokens` and `--temperature` are **omitted unless you
pass them**, so the server's defaults and the model's overrides decide and the CLI behaves exactly
like any other client.

## Modalities and refusals

What a model can accept is published on both model endpoints (`pipeline_kind`, `supported_media`,
`text_extensions`, `media_extensions`), and anything else is **refused with an explicit error**
rather than stripped: a part that is silently dropped would give you an answer computed without what
you sent. Measured before that rule, a video and an audio part were both discarded and the model
replied that it had received nothing.

```
pipeline kind   text   image   video   audio
vlm              yes     yes      no      no
llm              yes      no      no      no
```

The CLI refuses an unsupported file locally, before the round trip, and the server refuses it too if
a client sends it anyway:

```jsonc
// HTTP 400
{"error": {"type": "unsupported_modality",
           "message": "model 'gemma-4-12b-it' cannot accept: video_url. ...",
           "unsupported_parts": ["video_url"], "supported_media": ["image"],
           "action": "send text plus only the supported media, ..."}}
```

A generation that stops making progress is also never waited on silently: after
`worker_stall_seconds` with no token, the request fails with an explicit `WorkerStalled` error, the
generation lock is released and the worker is recycled. That is a progress watchdog, not a
generation timeout: every emitted token resets the clock.

## Development

```bash
make check   # ruff + pyright + pytest
make help
```
