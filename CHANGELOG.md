# CHANGELOG

## 0.9.5 - 2026-11-07

- serve: **thinking markers are a situation, not a model.** The protocol already tags a block as reasoning or answer with its own channel tokens, so a model that ALSO writes `thought`, `thought\nThinking Process:` or `Thinking Process:` in prose is repeating information the client already has — and small fine-tunes do it constantly. `config.thinking_header_forms` declares the marker shapes (lowercase, longest first) and a single `_strip_leading_thinking_header(buf)` consumes them in ONE place used by both parsers. No model name appears anywhere: any model emitting those markers is covered, and adding a new shape is a one-line config change
- **FIX the marker no longer leaks, even when it is split across tokens.** The old stripper flushed as soon as it saw a newline, so `thought\n` was consumed and `Thinking` was emitted, then ` Process:` followed as ordinary reasoning (the exact `thought` / `Thinking Process` noise visible at the top of the thinking block). The new stripper is prefix-safe: while the accumulated text could still grow into a declared marker it reports `decided=False` and the caller keeps buffering, and it reports `decided=True` only when the form is unambiguous
- **FIX the thinking no longer comes back as the final answer.** A turn where the model thought and then stopped left `content` empty, and the server replayed the whole reasoning into `content` "so the turn stays visible". The client therefore received the same text twice: once as reasoning, once as the answer. Content now stays a non-null empty string — enough for OpenCode to create its text part and not retry the turn (upstream #37073), while the reasoning stays exclusively in `reasoning_content`. Applied to the streaming delta and to the non-streaming message alike
- serve: a bare `thought` block (`bare_thought`) now consumes its marker on entry, streams its reasoning incrementally instead of buffering it to the very end, and keeps only a possible `call:` / `<tool_call>` tail buffered so a tool call split across chunks is still detected. A stream that ends while the marker is still ambiguous drops it (it was a marker and nothing else)
- config: pre-existing drift fixed — `pyproject.toml` still said `0.9.3` while the changelog already carried `0.9.4`
- tests: 78 (was 75). New coverage for the marker forms, the prefix-safe buffering (no chunk of a split marker may be emitted early), the bare-block marker consumption, and the new no-duplication contract

## 0.9.4 - 2026-11-07

- serve: universal multi-grammar streaming parser (`_StreamParser` + `_parse_call_payload`). Replaced model-specific tag logic with general structural grammar recognizing:
  - Standard reasoning tags (`<think>...</think>`), structured thought channels (`<|channel>thought...<channel|>`), and unbracketed thought streams (`thought\nThinking Process:`).
  - Both standard JSON tool call blocks (`<tool_call>{"name": ..., "arguments": ...}</tool_call>`) and functional call signatures (`<|tool_call>call:func{...}<tool_call|>`, bare `call:func{...}`).
  - Resolves OpenCode hangs with Gemma 4 and any model using channel/functional tool-calling grammar by ensuring reasoning routes to `delta.reasoning_content` and function calls route to `delta.tool_calls` with `finish_reason="tool_calls"`. Tests 75.

## 0.9.3 - 2026-10-18

- export: add `datasets` to `export_extra_packages` — optimum-intel int4 calibration (`OVCalibrationDatasetBuilder.load_dataset`) requires it; without it `openvino pull Qwen/Qwen3-VL-4B-Instruct --weight-format int4` failed after a full weight load with `DATASETS_IMPORT_ERROR`

## 0.9.2 - 2026-10-18

- serve: publish `architecture.input_modalities` / `output_modalities` on `/v1/models` and `/v1/model/info`, derived from `supported_media` (VLM → text+image). Enables OpenCode vision discovery without hardcoding models in `opencode.jsonc`
- cli: `pull` detects Hub repos that already ship OpenVINO IR (`openvino_*.xml`, no PyTorch/safetensors) and installs them via `snapshot_download` instead of `optimum-cli export` (fixes `OpenVINO/Qwen3-VL-*-Instruct-int4-ov` failing with missing `pytorch_model.bin`)

## 0.9.1 - 2026-09-17

- serve: FIX chat templates that minijinja cannot parse. Gemma builds one long error string with Python-style implicit string concatenation split over several lines inside `raise_exception(...)`, which is valid Jinja2 (what `transformers` used) and a parse error for minijinja (what `openvino_genai` uses): `Expected closing parenthesis in call args`. A template that fails to parse makes the WHOLE model unusable, so every gemma request failed with HTTP 500, including plain text prompts that never reach the offending branch. New `chat_template.normalize_for_engine` merges adjacent string literals, which is semantically identity in Jinja and leaves backslash contents untouched. It runs in both places that meet a template: `cli.py` writes the normalized `chat_template.jinja` to disk after a successful export, and `serve.py` normalizes again at tokenizer load (logged when it changes anything), so a model brought in before this rule existed keeps working. Proven on gemma: unusable before (measured), renders after, with and without `tools=`. Tests 74 (was 67)

## 0.9.0 - 2026-09-17

- **FIX the export toolchain no longer shares an environment with the runtime.** Measured failure: `openvino pull Qwen/Qwen3-VL-2B-Instruct` downloaded 4.26 GB of weights and then died with `ValueError: The current version of Transformers does not allow for the export of the model. Maximum required is 5.0, got: 5.10.4`. The cause was architectural, not a misconfiguration: `optimum-intel` declares a min and a max `transformers` version **per architecture**, and the windows are mutually exclusive. `Qwen2VLOpenVINOConfig` (inherited by Qwen3-VL) caps at `5.0`, while `Gemma4UnifiedTextOpenVINOConfig` requires `5.10`. One environment therefore cannot export both, and the `transformers>=5.10` override that made Gemma exportable is exactly what made every Qwen-VL export impossible
- **new `export_env.py`**: the transformers window is now **derived at export time** from the bounds the export tool itself declares for the target architecture. It probes `TasksManager._SUPPORTED_MODEL_TYPE[model_type]["openvino"][task]`, reads `MIN_/MAX_TRANSFORMERS_VERSION` off the config class (inheritance walk included), builds an inclusive window, and hands it to `uv`, which does the version selection and caches the environment. Verified live: Qwen3-VL derives `>=4.57,<=5.0`, which resolves to `transformers==5.0.0` and exports successfully. No version matrix is hardcoded anywhere, so a new architecture cannot collide with a stale pin
- **runtime is now free of the export toolchain.** `serve.py` built its prompts with `transformers.AutoTokenizer`; it now uses the engine's own `openvino_genai.Tokenizer`, read from the IR directory, which resolves one less problem: the IR already ships the tokenizer **and** the chat template, so the runtime needs no Hugging Face library at all. `transformers`, `optimum-intel` and `torch` are gone from `pyproject.toml` and from the installed tool environment (verified absent), and the global `override-dependencies = ["transformers>=5.10,<5.11"]` is deleted
- **FIX token counting, the 413 guard's foundation.** `openvino_genai.Tokenizer.encode()` returns `TokenizedInputs` whose `input_ids` is an OpenVINO tensor. `numpy.asarray()` on the tensor object itself yields a 0-d object array of size 1, so a naive port would have reported **1 token for every prompt** and silently disabled `413 context_length_exceeded` while looking healthy. The count now reads `input_ids.data`. Equivalence proven against the previous implementation on the same IR and the same string: `openvino_genai` 15, `transformers` 15, MATCH
- the `enable_thinking` template variable is only passed to a template that actually references it (`extra_context`), decided by reading the model's own chat template text and never a list of model names. Passing it blind is how a Gemma turn would break on a Qwen-only kwarg
- **weight format is now explicit for EVERY pipeline kind, and recorded.** Measured on this machine: two text models pulled a day apart came out in two different precisions (`qwen3-0.6b` bf16 with no compression, `qwen3-1.7b` int8 with f16 scales) purely because only multimodal models had a format decided, so text models inherited the export tool's own default as it drifted. `weight_format_default` (`int4`) now applies to every kind, `--weight-format` accepts `fp32/fp16/int8/int4` and is validated locally (a typo previously surfaced as an opaque tool error), and `OPENVINO_WEIGHT_FORMAT` remains the env override
- **new provenance file.** Every export writes `export.provenance.json` next to the IR: architecture, model type, export config class, task, weight format, the derived version window and its source, the tool versions, and the **versions actually resolved** in that environment. An IR can now be explained afterwards instead of guessed at, and two installed models can finally be compared
- **cli: the hardcoded optimum-cli resolution is gone.** `pull` used to search a list of absolute paths with the project dev venv first and the `PATH` candidate appended **last**, so the dev venv always won and the installed tool's venv was decorative. That is what contradicted the project's own no-hardcoding rule, and it is what made a pyproject pin invisible to the person changing it. `pull` now builds a plan and runs the export inside a dedicated `uv run --isolated` environment
- cli: new `--transformers/-T` to force the window on purpose, e.g. `-T "==5.0.0"`; the resolution is printed before anything is downloaded (`model_type`, `arch`, `task`, format, config class, declared window, spec and its source), and an unregistered architecture is reported as such and attempted with an unconstrained window rather than pre-emptively refused
- config: bind address is no longer a compile-time constant. `bind_host` / `bind_port` honour `OPENVINO_BIND_HOST` / `OPENVINO_BIND_PORT`, so a second instance can run on the same machine. That is what made it possible to verify this whole change against the running service without touching it, and `OPENVINO_HOST` stays a CLI client override so binding needed its own names
- Makefile: the `/tmp/openvino-uv-overrides.txt` plumbing is gone from `install` and `link`; there is no override left to pass
- docs: `README.md` stack section corrected (`transformers` is not a runtime dependency, export tool pins live in `config.py`), `TODO.md` refreshed
- tests: 49 (was 30). New `tests/test_export_env.py` covers the resolver (bounds to window, override precedence, unconstrained case, and the two measured families producing disjoint windows) plus the rules that keep the fix durable: no export tool in runtime dependencies, no `override-dependencies`, `serve.py` importing neither an export tool nor the export module, and only `cli.py` importing it

## 0.8.0 - 2026-09-16

- serve: images are DOWNSCALED before reaching the pipeline, with `image_max_side` (global default 1024) and a per-model override (gemma declares 640). Measured cause: on an iGPU the vision encoder allocates from memory shared with the system, and the demand follows the number of visual patches, so a 1576x952 screenshot (1.50 MP) failed INTERMITTENTLY with `CL_OUT_OF_RESOURCES` and `clWaitForEvents -14` while a 256x256 test image always worked. At a 640 max side the same screenshots become 640x387 (0.25 MP, six times fewer pixels) and one, two and three images all pass. Images are never upscaled and every resize is logged with both dimensions
- serve: FIX a refused-but-unreported image no longer corrupts the prompt. The chat template emits one `<|image|>` marker per image part and GenAI binds those markers to tensors by position, so an image that failed to load used to be dropped while its marker stayed, shifting the binding of every image after it. The request is now refused with `400 unloadable_image` naming the failing path and the reason
- serve: FIX an empty completion is no longer returned as a successful empty answer. Measured repeatedly: some requests finish with zero tokens after a ~2s prefill (the model closes its turn immediately). That is a failure and now returns `502 empty_completion` with the prefill time, the prompt size and a retry action, so a caller is never left concluding the model is broken
- config: add `image_max_side`
- tests: 30 (was 28): empty completion reported as an error, unloadable image refused with its reason

## 0.7.0 - 2026-09-16

- serve: FIX unsupported modalities are REFUSED with HTTP 400 `unsupported_modality`, never stripped. Measured before this rule: a video part and an audio part were each discarded, the prompt carried only the text (20 and 22 tokens) and the model replied that it had received nothing, so the caller got an answer computed without what it sent and had no way to know. The error names the offending parts, their families, and the families the model supports
- serve: FIX a worker ALIVE but stuck in the device call no longer holds the generation lock forever. The bridge used to spin on an empty queue: the server went mute (even a tiny control request expired instead of answering 429) and every later request was starved. It now declares a stall after `worker_stall_seconds` with no progress, returns an explicit `WorkerStalled` error, releases the lock and recycles the worker. This is a progress watchdog, not a generation timeout: every emitted token resets the clock
- serve: a worker-reported error is now logged (previously only a dead worker was logged, so an error raised inside the worker left no trace in the journal)
- serve: publish capabilities on `/v1/models` and `/v1/model/info`: `pipeline_kind`, `supported_media`, `text_extensions`, `media_extensions`, so a client can refuse an unsupported file locally while the server stays the single source of truth
- config: add `worker_stall_seconds`, `text_extensions`, `media_extensions` (families: image, video, audio) and `supported_media_by_kind`
- cli: `run` accepts file paths. `-p/--prompt` for the prompt, `-t/--text` (repeatable) reads text files and concatenates them into ONE system message headed by `### FILE: <path>`, `-m/--media` (repeatable) attaches media in order and numbers them so the prompt can reference a media by its 1-based position, `--show-prompt` prints the assembled request without calling the model
- cli: the hardcoded `max_tokens: 256` is gone. `--max-tokens` and `--temperature` are omitted unless passed, so the server defaults and the model overrides decide and the CLI behaves exactly like any other client
- cli: a file whose extension is in neither family list, or whose family the model cannot read, is refused locally with the reason and the supported list. If the capabilities cannot be read, the CLI does NOT guess and refuse: it sends and lets the server decide, because a false local refusal would be as wrong as a silent drop
- cli: a server refusal is printed in full, including its `type`, `message` and `action`
- tests: 28 (was 25): unsupported-modality refusal, image refusal on a text-only model, and stall release with the lock asserted free afterwards

## 0.6.0 - 2026-09-16

- serve: FIX sampling cut, the real cause of agent turns appearing to hang. OpenVINO's GenerationConfig defaults to `top_p=1.0` and an effectively unlimited `top_k` (18446744073709551615), so as soon as a client sends a non-zero temperature the server sampled the FULL distribution and a Gemma-class model degenerated into thousands of random multilingual tokens, running until it hit the token limit. Measured: `opencode run --agent Lite` against `gemma-4-12b-it` produced no answer for 2m20s of pure noise; with the cut the same request answers in 1.78s. The CLI `openvino run` was unaffected only because it sends `temperature=0` (greedy)
- config: add `default_top_p` (0.95) and `default_top_k` (64), resolved request body > per-model override > global default, so `top_p`/`top_k` live in `server.overrides.json` like every other model-specific knob
- serve: log the incoming request shape (`model`, `stream`, `prompt_tokens`, `max_tokens`, `images`, `tools`, `enable_thinking`) and a per-stream summary (content/reasoning char counts, tool calls, finish reason, timing). Without these an empty screen was unattributable
- serve: cache the device compilation (`CACHE_DIR`), with a per-model `cache_dir` override. Measured: first load compiles and writes 7.4 GB in 63.0s, a later load of the same model drops to 23.2s instead of 42.1s per spawn

## 0.5.0 - 2026-09-16

- serve: SINGLE owner for the model. The streaming and the non-streaming path are now driven by the SAME worker subprocess, so the parent process never builds a pipeline. Resident memory drops from two copies to one: measured peak 26.2G -> 19.5G (load transient), steady state 12.5G, and parent RSS ~0.4G instead of ~10G. Repeating the exact sequence that used to add a second copy (non-streaming then streaming on the same model) now reports an unchanged peak and reuses the same worker PID
- serve: remove `_load` and `_current`, dead once the parent stopped owning a model. `_loaded_model_name` now reports the model held by the live worker, and `/v1/unload` shuts the worker down under the worker lock (no race with a concurrent spawn)
- serve: extract `_bridge_worker_events`, `_start_worker_run` and `_metrics_from_result` so both response shapes share ONE code path; the inline duplicate bridge is gone
- serve: a worker failure on the non-streaming path now answers HTTP 502 with a typed `{error: {type, message}}` body instead of an empty completion
- serve: the bridge always sets `done` in its `finally`, so a waiter can never hang even if the bridge thread itself fails
- serve: drop `_result_text` (dead once the parent stopped reading pipeline results; the text always comes from the worker streamer)
- tests: 22 (was 21), adding a guard that `_build_pipeline` is never called inside the parent process

## 0.4.0 - 2026-09-16

- serve: per-model overrides via `<model_dir>/server.overrides.json`: any key wins over the global default, so a model carries its own tuning wherever it is copied. Resolution order: request body > model override > `config.py`. Supported keys: `enable_thinking`, `max_context`, `default_output_tokens`, `device`, `performance_hint`, `num_streams`, `kv_cache_precision`, `extra_properties`. An override may lower the context but never exceed what the model itself declares
- serve: FIX context limit is now ENFORCED, not merely advertised. A prompt at or above the effective `max_context` is rejected with HTTP 413 `context_length_exceeded` (prompt_tokens, context_limit, and a compact/shorten action), and `max_tokens` is clamped so prompt plus response always fits
- serve: FIX stream worker death no longer hangs the client forever. The bridge now detects `not process.is_alive()`, reports a `WorkerDied` error through the stream, releases the generation lock, and finishes with `[DONE]`. Previously a worker killed without sending a result left the bridge spinning in `except queue.Empty`, holding the lock and starving every later request with a permanent 429
- serve: SSE keepalive (`: keepalive`) every `heartbeat_seconds` (default 10) while a request waits for its first token, so a slow model load is no longer indistinguishable from a hang
- serve: `metrics` block on both streaming and non-streaming responses: `device` (real execution device, so a silent GPU to CPU fallback is visible), `prefill_ms`, `total_ms`, `completion_tokens`, `tokens_per_s` (decode rate, computed from first-token time rather than end-to-end)
- serve: `device` exposed on `/v1/models` and `/v1/model/info`; pipeline build logs the resolved device and properties at INFO, and the CPU fallback logs at ERROR
- serve: shutdown-time worker death logged as WARNING (SIGTERM is orderly) instead of ERROR; SIGKILL still logs at ERROR
- config: add `heartbeat_seconds` and `override_filename`
- systemd: `MemoryHigh=18G`, `MemoryMax=20G`, `OOMPolicy=stop`: contains the service so an overrun stops THIS unit instead of letting the kernel OOM killer choose across the whole user session (it previously killed Edge, browser-proxy, Bitwarden, tmux panes and user@1000)
- tests: 21 (was 13): per-model override resolution, override cannot inflate declared context, malformed override tolerance, 413 guard, dead-worker error path, metrics block

## 0.3.0 — 2026-09-15

- cli: purge baked-in model-family whitelists — `OPENVINO_COMPATIBLE_TYPES` is optional restrict-only (unset = any architecture); multimodal export task chosen from HF config STRUCTURE (`vision_config` / architecture markers / processor siblings), never from a name list
- cli: `pull --task` / `--weight-format` overrides; multimodal defaults to `image-text-to-text` + `OPENVINO_WEIGHT_FORMAT` (default `int4`); IR detection covers both `openvino_model.xml` and `openvino_language_model.xml`
- cli: architecture-agnostic `ACTIVATIONS_SCALE_FACTOR` 8.0→`OPENVINO_ACTIVATIONS_SCALE` (default 64.0) post-export patch when present
- serve: FIX — VLMPipeline text-only/image generate uses `generation_config=` kwarg (positional GenerationConfig raises TypeError on openvino_genai 2026.3.1)
- cli: FIX — stop wiping `~/.cache/hf-export` after pull (kept a 23.9G re-download after failed export); set disk-backed `TMPDIR=~/.cache/openvino-export-tmp` so INT4 FP16 intermediates do not ENOSPC on `/tmp` tmpfs (`basic_ios::clear: iostream error` / optimum-intel#1707)
- serve: general VLM path — IR layout selects `VLMPipeline` vs `LLMPipeline`; OpenAI `image_url` parts (data URI / local path) → tensors; LLM models unchanged
- deps: `transformers>=5.10,<5.11` via uv override (optimum-intel 2.1.0 still declares `<5.6`); add `pillow` + `numpy`; Makefile install/link pass `--overrides`
- serve: FIX VLM image path: `_template_messages` preserves multimodal parts for chat template (tag inside user turn, not before bos); `DYNAMIC_QUANTIZATION_GROUP_SIZE=0` moved from VLM to LLM only (breaks Gemma4 VLM image: 0 tokens, empty output)

## 0.2.0 — 2026-08-29

- serve: async-safe tool-calling + reasoning protocol (`tools=`/`enable_thinking` wiring into `apply_chat_template`, `_StreamParser` shared `<think>`/`<tool_call>` grammar for streaming+non-streaming, `reasoning_content` field, anti-loop fallback when a turn would otherwise end empty)
- serve: dedicated per-model subprocess for streaming generation — real client-disconnect cancellation (graceful `cancel_event` then forced terminate/kill), global OpenAI-style JSON exception handler
- serve: dynamic capability discovery via `GET /v1/models` + `GET /v1/model/info` (litellm format, `context_length` from `config.json`) for OpenCode auto-discovery
- serve: real `usage.prompt_tokens`/`completion_tokens` (was always `0`)
- serve: GPU default port `11437` (was `11436`, conflicted with the `ollama6` DxO tunnel) + flexible `LATENCY`/`NUM_STREAMS` GPU config with CPU fallback on any machine
- serve: single binary `openvino` (removed `KNOWN`), `POST /v1/unload`, non-blocking server startup
- cli: `_hf_accurate_size()` replaces unreliable `safetensors.total` (real sibling-file sizes, `transformers` checkpoint convention) in both `pull` and `search`
- cli: `HF_HOME` override no longer hides `HF_TOKEN` (now propagates + copies token to the custom cache)
- cli: every `--option` gained a short form (`-H`/`-m`/`-s`/`-P`)
- config: `max_context`/`default_output_tokens`/`default_enable_thinking` caps, stream worker spawn/cancel-grace/shutdown timeouts (`stream_worker_spawn_method` now `Literal["spawn","fork","forkserver"]`)
- tests: `tests/test_serve.py` (13 tests — streaming, tool-calls, reasoning fallback, disconnect handling)
- fix: `_StreamWorkerState` fields properly typed (`BaseProcess`/`MPQueue`/`MPEvent` instead of bare `object`) — 0 pyright errors
- docs: fixed stale port `11436` → `11437` in `README.md`

## 0.1.0 — 2026-08-27

- Initial release — `uv init --package openvino` + k-project template (Makefile, CONTRACT, AGENTS.md, config.py)
- OpenVINO GenAI server (`serve.py`, FastAPI, dynamic model discovery, `OPENVINO_HOME`, GPU→CPU fallback)
- Ollama-like CLI (`cli.py`, Typer + Rich: `ls/ps/pull/rm/search/show/run`, `OPENVINO_URL`/`HOST`)
- `pyproject.toml` 100% `uv` (`uv_build`, no hatch, `typer` + `rich` + `openvino-genai` etc.)
- `uv tool install --editable .` ready, no `sh` wrapper
