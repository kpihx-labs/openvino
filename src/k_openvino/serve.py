"""OpenVINO GenAI — OpenAI-compatible chat server (local sovereign LLM backend)."""

from __future__ import annotations

import asyncio
import base64
import gc
import json
import logging
import multiprocessing as mp
import os
import queue
import re
import threading
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from multiprocessing.process import BaseProcess
from multiprocessing.queues import Queue as MPQueue
from multiprocessing.synchronize import Event as MPEvent
from pathlib import Path
from typing import SupportsInt

import numpy as np
import openvino as ov
import openvino_genai
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from PIL import Image

from k_openvino.chat_template import normalize_for_engine
from k_openvino.config import CONFIG

MODELS_DIR = CONFIG.models_dir

logging.basicConfig(level=CONFIG.log_level)
logger = logging.getLogger("k_openvino")

app = FastAPI(title="openvino-serve")
_tokenizers: dict[str, object] = {}
# Device actually used per model once the pipeline is built. The GPU -> CPU
# fallback is otherwise silent, which made "is this running on the iGPU or
# crawling on the CPU?" unanswerable from a client.
_pipeline_devices: dict[str, str] = {}
_gen_lock = threading.Lock()
_stream_worker_lock = threading.Lock()


@dataclass
class _StreamWorkerState:
    model: str
    process: BaseProcess
    cmd_q: MPQueue[dict]
    event_q: MPQueue[dict]
    cancel_event: MPEvent


_stream_worker: _StreamWorkerState | None = None


@dataclass
class _WorkerRun:
    """One in-flight generation driven through the worker subprocess.

    Both response shapes are built from the SAME run: the streamer consumes
    `events` incrementally, the non-streaming handler waits on `done` and reads
    `result`. That is what keeps the model loaded exactly once, in the worker.

    Attributes:
        state: Worker holding the model for this run.
        events: Parsed events (content / reasoning / tool_call), None terminated.
        done: Set once `result` is final. Always set by the bridge.
        result: Terminal payload: completion, finish_reason, cancelled, error,
            prefill_ms, total_ms, completion_tokens, tokens_per_s.
    """

    state: _StreamWorkerState
    events: queue.Queue
    done: threading.Event
    result: dict


def _bridge_worker_events(
    run: _WorkerRun, model: str, on_event: queue.Queue | None = None
) -> None:
    """Relay worker messages into a `_WorkerRun` from a background thread.

    Runs until the worker sends `done`/`error`, is found dead, or stops making
    progress. Both silent failure modes are covered: a worker that DIES without a
    terminal message (previously an infinite spin with `_gen_lock` held, starving
    every later request with a permanent 429) and a worker that is ALIVE but
    stuck in the device call and will never return (previously the same infinite
    spin, with the server gone mute). Either way the waiter is released and told
    what happened instead of hanging.
    """
    state = run.state
    result = run.result
    done = run.done
    sink = on_event or run.events
    last_progress = time.monotonic()
    try:
        while True:
            try:
                msg = state.event_q.get(timeout=0.1)
            except queue.Empty:
                if done.is_set():
                    break
                if not state.process.is_alive():
                    # None while the process is still being reaped; a negative
                    # value means it was killed by a signal (-15 = SIGTERM).
                    exitcode = getattr(state.process, "exitcode", None)
                    if state.cancel_event.is_set():
                        result["cancelled"] = True
                        logger.info(
                            "Stream worker exited after cancel: model=%s", model
                        )
                    else:
                        result["error"] = {
                            "message": (
                                "stream worker process exited unexpectedly without "
                                "sending a result (likely out of memory or a hard "
                                "crash); no partial output is available"
                            ),
                            "code": "WorkerDied",
                        }
                        # SIGTERM is what systemd sends on an orderly stop, so it is
                        # expected noise; SIGKILL is the OOM killer or a forced
                        # teardown and must stay loud.
                        if exitcode == -15:
                            logger.warning(
                                "Stream worker stopped on SIGTERM (orderly "
                                "shutdown): model=%s",
                                model,
                            )
                        else:
                            logger.error(
                                "Stream worker died without result: model=%s exitcode=%s",
                                model,
                                exitcode,
                            )
                    done.set()
                    break
                stalled_for = time.monotonic() - last_progress
                if stalled_for >= CONFIG.worker_stall_seconds:
                    result["error"] = {
                        "message": (
                            f"no progress from the model for {stalled_for:.0f}s "
                            "(it produced no token at all). The generation is "
                            "considered stalled rather than slow: the worker is "
                            "recycled and the request is closed. This usually means "
                            "the prompt is beyond what this model can handle on this "
                            "device; check the model's max_context."
                        ),
                        "code": "WorkerStalled",
                    }
                    logger.error(
                        "Stream worker stalled: model=%s no progress for %.0fs "
                        "(prompt likely beyond what this model handles here)",
                        model,
                        stalled_for,
                    )
                    done.set()
                    # Recycle the worker: leaving a stuck process in place would
                    # make every following request stall in turn.
                    _force_terminate_stream_worker_if_same(state)
                    break
                continue
            last_progress = time.monotonic()
            kind = msg.get("kind")
            if kind == "event":
                sink.put(msg["event"])
                continue
            if kind == "error":
                result["error"] = msg
                logger.error(
                    "Worker reported an error: model=%s code=%s message=%s",
                    model,
                    msg.get("code"),
                    msg.get("message"),
                )
                done.set()
                break
            if kind == "done":
                result.update(msg)
                done.set()
                break
    finally:
        if not done.is_set():
            # The bridge itself failed: never leave a waiter with nothing.
            result["error"] = result.get("error") or {
                "message": "internal error while relaying the worker stream",
                "code": "BridgeFailure",
            }
        done.set()
        sink.put(None)
        try:
            _gen_lock.release()
        except RuntimeError:
            pass


async def _start_worker_run(
    req: Request,
    *,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    images: list | None,
) -> _WorkerRun | None:
    """Acquire the generation lock and start one worker generation.

    Returns None when another generation already holds the lock, so the caller
    can answer 429. The parent process NEVER builds a pipeline itself: the worker
    owns the model, so only one copy exists in RAM.

    Args:
        req: Incoming request, watched for client disconnects.
        model: Model name to serve.
        prompt: Fully rendered chat prompt.
        max_tokens: Response token budget.
        temperature: Sampling temperature (0 disables sampling).
        images: NHWC uint8 arrays to attach, or None for text-only.

    Returns:
        A live `_WorkerRun`, or None if the server is already generating.

    Examples:
        >>> run = await _start_worker_run(req, model="qwen3-0.6b", prompt="hi",
        ...                               max_tokens=16, temperature=0.0, images=None)
        >>> run.result["finish_reason"]          # once run.done is set
        'stop'
    """
    if not _gen_lock.acquire(blocking=False):
        return None
    state = await asyncio.to_thread(_ensure_stream_worker, model)
    state.cancel_event.clear()
    run = _WorkerRun(
        state=state,
        events=queue.Queue(),
        done=threading.Event(),
        result={
            "completion": "",
            "finish_reason": "stop",
            "cancelled": False,
            "error": None,
        },
    )
    state.cmd_q.put(
        {
            "kind": "generate",
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            # Picklable numpy arrays (reconstructed as ov.Tensor in the worker)
            "images": images,
        }
    )
    threading.Thread(
        target=_bridge_worker_events, args=(run, model), daemon=True
    ).start()
    asyncio.create_task(_watch_disconnect(req, state, run.done))
    return run


def _metrics_from_result(result: dict, model: str) -> dict:
    """Build the `metrics` block shared by both response shapes.

    Args:
        result: Terminal payload from the worker (or the bridge).
        model: Model name, used to report the device it runs on.

    Returns:
        `device`, `prefill_ms`, `total_ms`, `completion_tokens`, `tokens_per_s`.

    Examples:
        >>> _metrics_from_result({"prefill_ms": 12, "tokens_per_s": 8.0}, "m")["prefill_ms"]
        12

        >>> _metrics_from_result({}, "m")["device"] in ("GPU", "CPU", "AUTO")
        True
    """
    return {
        "device": _effective_device(model),
        "prefill_ms": result.get("prefill_ms"),
        "total_ms": result.get("total_ms"),
        "completion_tokens": result.get("completion_tokens"),
        "tokens_per_s": result.get("tokens_per_s"),
    }


@app.exception_handler(Exception)
async def _unhandled_exception_handler(request: Request, exc: Exception):
    """100% API transparency — never let FastAPI's default plain-text 500 through.

    Without this, an uncaught exception returns a non-JSON body that OpenCode's
    AI SDK (APICallError) cannot render — the client stays silently stuck instead
    of showing the error in red like every other provider. Always return the
    OpenAI-compatible {"error": {...}} shape so the SDK parses and displays it.
    """
    logger.error(
        "Unhandled exception on %s %s: %s",
        request.method,
        request.url.path,
        exc,
        exc_info=exc,
    )
    return JSONResponse(
        status_code=500,
        content={
            "error": {
                "message": str(exc),
                "type": "server_error",
                "code": type(exc).__name__,
            }
        },
    )


def _token_count(tokenizer: object, text: str) -> int:
    """Count tokens with the model's own tokenizer, falling back conservatively.

    `openvino_genai.Tokenizer.encode()` returns `TokenizedInputs` whose
    `input_ids` is an OpenVINO tensor, so the count has to be read from `.data`.
    Calling `numpy.asarray()` on the tensor object itself yields a 0-d object
    array of size 1, which would have reported "1 token" for every prompt and
    silently disabled the 413 context guard while looking healthy. Measured
    against `openvino-genai==2026.3.1`.
    """
    try:
        encoded = tokenizer.encode(text)  # type: ignore[attr-defined]
        return int(np.asarray(encoded.input_ids.data).size)
    except Exception:  # noqa: BLE001
        return len(text) // 4


def _normalize_content(content: object) -> str:
    """Extract plain text from an OpenAI message `content` field.

    `content` is either a plain string or a multimodal parts array
    (`{"type": "text", ...}` / `image_url` / `input_audio` / `file`, see the
    OpenAI chat completions spec). Text parts are joined; non-text parts are
    ignored here (images are collected separately via `_extract_images`).
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            p.get("text", "")
            for p in content
            if isinstance(p, dict) and p.get("type") == "text"
        ]
        return "\n".join(parts)
    return "" if content is None else str(content)


def _normalize_messages(messages: list[dict]) -> list[dict]:
    """Normalize every message's `content` to a plain string for the chat template."""
    out = []
    for m in messages:
        m2 = dict(m)
        if "content" in m2:
            m2["content"] = _normalize_content(m2["content"])
        out.append(m2)
    return out


def _template_messages(messages: list[dict]) -> list[dict]:
    """Build messages for ``apply_chat_template``, preserving multimodal image parts.

    ``_normalize_messages`` strips everything but text (good for token counting,
    fatal for prompt building: the Gemma4 jinja only emits ``<|image|>`` when it
    sees a ``{"type": "image_url"}`` / ``{"type": "image"}`` part in ``content``).
    This keeps ``text`` + ``image``/``image_url`` parts in order and drops only the
    modalities we have no tensors for (audio/video/file), so the template puts
    the tag inside the user turn instead of us prepending it before ``<bos>``.

    Args:
        messages: OpenAI-format message list.  Each ``content`` may be a plain
            string or a list of multimodal parts (``text``, ``image``,
            ``image_url``, ``audio``, ``video``, ``file``).

    Returns:
        New list with the same structure, but ``audio``/``video``/``file`` parts
        stripped (no tensor backing) while ``text``+``image`` parts preserved.

    Examples:
        >>> _template_messages([{"role": "user", "content": "hi"}])
        [{"role": "user", "content": "hi"}]

        >>> _template_messages([{"role": "user", "content": [
        ...     {"type": "text", "text": "Describe"},
        ...     {"type": "image_url", "image_url": {"url": "file:///a.png"}}
        ... ]}])[0]["content"]
        [{"type": "text", "text": "Describe"}, {"type": "image_url", ...}]
    """
    out: list[dict] = []
    for m in messages:
        m2 = dict(m)
        content = m2.get("content")
        if isinstance(content, list):
            parts: list[dict] = []
            for p in content:
                if not isinstance(p, dict):
                    continue
                t = p.get("type")
                if t == "text":
                    parts.append({"type": "text", "text": p.get("text", "")})
                elif t in ("image", "image_url"):
                    parts.append(p)
            m2["content"] = parts if parts else _normalize_content(content)
        out.append(m2)
    return out


def _image_to_array(pic: Image.Image, max_side: int) -> np.ndarray:
    """Convert a PIL image to the NHWC u8 array the VLMPipeline expects, downscaled.

    Downscaling is not cosmetic. On an iGPU the vision encoder allocates from
    memory shared with the system, and the demand grows with the number of visual
    patches, so an oversized image is what makes an inference allocation fail:
    measured here, 256x256 always worked while a 1576x952 screenshot failed
    intermittently with CL_OUT_OF_RESOURCES and two of them failed every time.
    Images are never upscaled, and every resize is logged with both dimensions.

    Args:
        pic: Source image, any mode (converted to RGB).
        max_side: Longest side allowed, in pixels; ``<= 0`` disables downscaling.

    Returns:
        ``uint8`` array shaped ``[1, H, W, 3]``.

    Examples:
        >>> _image_to_array(Image.new("RGB", (2000, 1000)), 1024).shape
        (1, 512, 1024, 3)

        >>> _image_to_array(Image.new("RGB", (640, 480)), 1024).shape
        (1, 480, 640, 3)
    """
    rgb = pic.convert("RGB")
    if max_side > 0 and max(rgb.width, rgb.height) > max_side:
        scale = max_side / float(max(rgb.width, rgb.height))
        new_size = (max(1, round(rgb.width * scale)), max(1, round(rgb.height * scale)))
        resized = rgb.resize(new_size, Image.Resampling.LANCZOS)
        logger.info(
            "Image downscaled in the request: %dx%d -> %dx%d (max side %d)",
            rgb.width,
            rgb.height,
            resized.width,
            resized.height,
            max_side,
        )
        rgb = resized
    # Official GenAI samples force uint8 NHWC [1,H,W,3] — dtype drift breaks vision.
    return np.asarray(rgb, dtype=np.uint8)[None]


def _load_image_url(url: object, max_side: int) -> tuple[np.ndarray | None, str]:
    """Load an OpenAI `image_url` value (data URI or local path) into an NHWC array.

    Remote http(s) URLs are intentionally unsupported here (sovereign local-only);
    pass a data URI or an absolute filesystem path instead. The image is passed
    through :func:`_image_to_array`, so it is downscaled to ``max_side``.

    Returns the failure REASON alongside the result: the caller turns it into an
    explicit error, because an image that vanishes without a word leaves its
    ``<|image|>`` marker in the prompt and shifts the binding of the others.

    Args:
        url: ``data:`` URI, ``file://`` URL, or plain filesystem path.
        max_side: Longest side allowed, in pixels.

    Returns:
        ``(array, "")`` on success, ``(None, reason)`` on failure.

    Examples:
        >>> _load_image_url(None, 1024)
        (None, 'image part has no url')

        >>> _load_image_url("file:///nope.png", 1024)[0] is None
        True
    """
    if not url or not isinstance(url, str):
        return None, "image part has no url"
    raw = url.strip()
    if raw.startswith("data:"):
        # data:[<mediatype>][;base64],<data>
        m = re.match(r"^data:[^;]*;base64,(.+)$", raw, flags=re.DOTALL)
        if not m:
            return None, "malformed data URI"
        try:
            blob = base64.b64decode(m.group(1))
        except Exception as e:  # noqa: BLE001
            return None, f"undecodable base64 ({e})"
        from io import BytesIO

        try:
            return _image_to_array(Image.open(BytesIO(blob)), max_side), ""
        except Exception as e:  # noqa: BLE001
            return None, f"undecodable image ({e})"
    # file:///abs/path or plain filesystem path
    raw = raw.removeprefix("file://")
    path = Path(raw)
    if path.is_file():
        try:
            return _image_to_array(Image.open(path), max_side), ""
        except Exception as e:  # noqa: BLE001
            return None, f"{path} could not be opened ({e})"
    return None, f"no such file: {path}"


def _ensure_image_tags(prompt: str, n_images: int) -> str:
    """Ensure the prompt references each image (GenAI / gemma4 need an image tag).

    Without a tag, GenAI prepends the vision block before bos and vision binding
    is scrambled.  Prefer native ``<|image|>`` when missing; also accept GenAI's
    universal ``<ov_genai_image_i>`` if already present.  Fallback insertion
    places the tag *inside* the user turn (after ``<|turn>user\\n``), never
    before ``<bos>``.

    Args:
        prompt: Rendered chat prompt string (from ``apply_chat_template``).
        n_images: Number of image tensors that will be passed to ``generate()``.

    Returns:
        Prompt with image tags injected if needed; unchanged if tags already
        present or ``n_images <= 0``.

    Examples:
        >>> _ensure_image_tags("<bos>hello", 0)
        '<bos>hello'

        >>> _ensure_image_tags("<bos><|turn>user\\nHi<turn|>", 1)
        '<bos><|turn>user\\n<|image|>Hi<turn|>'
    """
    if n_images <= 0:
        return prompt
    if (
        "<|image|>" in prompt
        or "<ov_genai_image_" in prompt
        or "<start_of_image>" in prompt
    ):
        return prompt
    tags = "".join("<|image|>" for _ in range(n_images))
    # Fallback placement MUST stay inside the user turn — prepending before
    # `<bos>` scrambles vision binding (same as having no tag at all). The
    # native template path (`_template_messages`) already puts the tag
    # correctly; this only rescues hand-built prompts that missed it.
    marker = "<|turn>user\n"
    idx = prompt.find(marker)
    if idx != -1:
        insert_at = idx + len(marker)
        return prompt[:insert_at] + tags + prompt[insert_at:]
    return f"{tags}{prompt}"


def _unsupported_parts(messages: list[dict], kind: str) -> list[tuple[str, str]]:
    """List the message parts this server cannot honour for the given pipeline kind.

    Silently dropping a part is the one behaviour we refuse: the client would get
    an answer computed without what it sent and would have no way to know. Every
    offending part is therefore reported so the request can be rejected with an
    explicit, actionable error.

    Args:
        messages: OpenAI-format message list.
        kind: Pipeline kind of the requested model, ``"vlm"`` or ``"llm"``.

    Returns:
        One ``(role, part_type)`` entry per offending part. An image part is
        offending on a text-only model, and every audio/video/file part is
        offending on any model, because the exported IR carries no encoder for
        those families.

    Examples:
        >>> _unsupported_parts([{"role": "user", "content": "hi"}], "llm")
        []

        >>> _unsupported_parts([{"role": "user", "content": [
        ...     {"type": "input_audio", "input_audio": {"data": "..."}}]}], "vlm")
        [('user', 'input_audio')]

        >>> _unsupported_parts([{"role": "user", "content": [
        ...     {"type": "image_url", "image_url": {"url": "file:///a.png"}}]}], "llm")
        [('user', 'image_url')]
    """
    supported = tuple(CONFIG.supported_media_by_kind.get(kind, ()))
    bad: list[tuple[str, str]] = []
    for m in messages:
        content = m.get("content")
        if not isinstance(content, list):
            continue
        role = str(m.get("role", "?"))
        for part in content:
            if not isinstance(part, dict):
                continue
            ptype = str(part.get("type", ""))
            if ptype == "text":
                continue
            if ptype in ("image", "image_url"):
                if "image" not in supported:
                    bad.append((role, ptype))
                continue
            bad.append((role, ptype))
    return bad


def _media_family_of(ptype: str) -> str | None:
    """Map an OpenAI part type to the media family it belongs to, if any.

    Args:
        ptype: Part type such as ``"image_url"``, ``"input_audio"``, ``"video_url"``.

    Returns:
        ``"image"``, ``"video"``, ``"audio"``, or None when the type is unknown.

    Examples:
        >>> _media_family_of("image_url")
        'image'

        >>> _media_family_of("input_audio")
        'audio'

        >>> _media_family_of("nonsense")
    """
    if ptype in ("image", "image_url"):
        return "image"
    if "video" in ptype:
        return "video"
    if "audio" in ptype:
        return "audio"
    return None


def _extract_images(
    messages: list[dict], max_side: int
) -> tuple[list[np.ndarray], list[str]]:
    """Collect images from OpenAI multimodal message parts (architecture-agnostic).

    Iterates over all messages, finds ``image_url`` parts, and loads each URL
    (``file://`` path or plain filesystem path) into an NHWC ``uint8`` ndarray
    suitable for ``openvino.Tensor``, downscaled to ``max_side``.

    Failures are RETURNED, never swallowed. That matters more than it looks: the
    chat template emits one ``<|image|>`` marker per image part, and GenAI binds
    those markers to the tensors by position, so an image that is silently dropped
    leaves an ORPHAN marker and shifts the binding of every image after it. The
    caller must therefore refuse the request rather than generate on a mismatched
    prompt.

    Args:
        messages: OpenAI-format message list with optional ``content`` arrays
            containing ``{"type": "image_url", "image_url": {"url": ...}}`` parts.
        max_side: Longest side allowed per image, in pixels.

    Returns:
        ``(images, failures)`` where ``images`` is a list of NHWC ``uint8``
        arrays in message order and ``failures`` is a list of human-readable
        reasons, one per image part that could not be loaded.

    Examples:
        >>> _extract_images([{"role": "user", "content": "hi"}], 1024)
        ([], [])

        >>> imgs, bad = _extract_images([{"role": "user", "content": [
        ...     {"type": "image_url", "image_url": {"url": "file:///nope.png"}}
        ... ]}], 1024)
        >>> (len(imgs), len(bad))
        (0, 1)
    """
    images: list[np.ndarray] = []
    failures: list[str] = []
    for m in messages:
        content = m.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") not in ("image", "image_url"):
                continue
            image_url = part.get("image_url") or part.get("image")
            url = image_url.get("url") if isinstance(image_url, dict) else image_url
            arr, why = _load_image_url(url, max_side)
            if arr is not None:
                images.append(arr)
            else:
                failures.append(why)
    return images, failures


def _ir_kind(model_dir: Path) -> str:
    """Detect pipeline kind from IR layout on disk (no model-name hardcoding).

    VLM exports write `openvino_language_model.xml` (+ vision embeddings);
    plain CausalLM exports write `openvino_model.xml`.
    """
    if (model_dir / "openvino_language_model.xml").exists():
        return "vlm"
    if (model_dir / "openvino_model.xml").exists():
        return "llm"
    return "unknown"


def _parse_call_payload(raw: str) -> tuple[str, dict]:
    """Parse a serialized function call payload into (name, dict_arguments).

    Handles both standard JSON:
      {"name": "...", "arguments": {...}}
    and functional / HCL / relaxed syntax:
      call:func_name{key: val, ...}
    """
    raw = raw.strip()
    if not raw:
        return "", {}

    # Case 1: Standard JSON object with name & arguments
    if raw.startswith("{") and raw.endswith("}"):
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict) and "name" in obj:
                args = obj.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {"raw": args}
                return obj["name"], args if isinstance(args, dict) else {"value": args}
        except json.JSONDecodeError:
            pass

    # Case 2: Functional syntax 'call:name{...}' or 'name{...}'
    m = re.match(r"^(?:call:)?([a-zA-Z0-9_\-]+)\s*\{(.*)\}\s*$", raw, re.DOTALL)
    if m:
        name, inner = m.group(1), m.group(2).strip()
        if not inner:
            return name, {}
        try:
            # Match key : value pairs where value can be quoted string or unquoted text until next key: or end
            pairs = re.findall(
                r'([a-zA-Z_][a-zA-Z0-9_]*)\s*:\s*("(?:[^"\\]|\\.)*"|.+?)(?=(?:,\s*[a-zA-Z_][a-zA-Z0-9_]*\s*:|$))',
                inner,
                re.DOTALL,
            )
            if pairs:
                args = {}
                for km, vm in pairs:
                    vm = vm.strip().rstrip(",")
                    if vm.startswith('"') and vm.endswith('"'):
                        try:
                            args[km] = json.loads(vm)
                        except json.JSONDecodeError:
                            args[km] = vm[1:-1]
                    elif vm in ("true", "false"):
                        args[km] = vm == "true"
                    elif vm.isdigit():
                        args[km] = int(vm)
                    else:
                        args[km] = vm
                return name, args
        except Exception:  # noqa: BLE001 - malformed tool-call syntax falls back to no call
            return "", {}

    return "", {}

    return "", {}


def _strip_leading_thinking_header(buf: str) -> tuple[str, bool]:
    """Consume a model-emitted thinking header sitting at the start of a block.

    Small models routinely prefix a block with a textual marker that carries no
    information once the protocol has already tagged the block (reasoning vs
    answer): `thought`, `thought\\nThinking Process:`, `Thinking Process:`. The
    marker is dropped; the text that follows never is.

    The decision is made on the accumulated block prefix, never on a single
    chunk, because the marker is spread over several tokens and a premature
    flush is exactly what used to leak `Thinking` then ` Process:` into the
    reasoning stream.

    Returns `(remaining, decided)`:
      - `decided=False` — the text is still a strict prefix of a known marker,
        so the caller must keep buffering and ask again on the next chunk.
      - `decided=True`  — `remaining` is the text to emit, with the longest
        matching marker removed (possibly empty).
    """
    lowered = buf.lower()
    stripped = lowered.lstrip()
    lead = len(lowered) - len(stripped)
    for form in CONFIG.thinking_header_forms:
        if len(stripped) < len(form) and form.startswith(stripped):
            return "", False
    for form in sorted(CONFIG.thinking_header_forms, key=len, reverse=True):
        if stripped.startswith(form):
            return buf[lead + len(form) :], True
    return buf, True


class _StreamParser:
    """Universal grammar-agnostic stream parser for model reasoning & function calls.

    Categorizes generation into 3 semantic phases:
      - `content`: Plain conversational text returned to the client.
      - `reasoning`: Chain-of-thought blocks delimited by standard XML tags
        (` thinking...</think>`), structured channels (`<|channel>thought...<channel|>`),
        or natural thought headers (`thought\\nThinking Process:`), whose prose
        marker is consumed by `_strip_leading_thinking_header`.
      - `tool_call`: Structured tool calls enclosed in tags (`<tool_call>...`,
        `<|tool_call>...`) or functional signatures (`call:name{...}`).
    """

    _THINK_OPENINGS = (
        ("<think>", "</think>"),
        ("<|channel>thought", "<channel|>"),
    )
    _TOOL_OPENINGS = (
        ("<tool_call>", "</tool_call>"),
        ("<|tool_call>", "<tool_call|>"),
    )
    _ALL_PREFIX_TAGS = (
        "<think>",
        "<tool_call>",
        "<|channel>thought",
        "<|tool_call>",
        "call:",
        "thought",
    )

    def __init__(self) -> None:
        self.buffer = ""
        self.state = "scan"  # scan | reasoning | bare_thought | tool_call | bare_call
        self.active_close_tag = ""
        # A bare `thought` header opens an unterminated thinking block: its
        # marker is consumed once, as soon as the accumulated prefix is long
        # enough to tell which marker form it is.
        self.header_decided = False

    @staticmethod
    def _longest_tag_prefix(s: str, tags: tuple[str, ...]) -> int:
        """Length of the longest suffix of `s` that is a strict prefix of one of
        `tags` (not a full match) — that suffix must stay buffered in case the
        tag is split across chunks. Scoped to only the tags relevant to the
        CURRENT state, so a fully-formed tag from a DIFFERENT phase (e.g. a
        closing `</tool_call>` while scanning for an opening tag) is never
        mistaken for "might still be growing into something."""
        max_len = 0
        for tag in tags:
            for k in range(min(len(s), len(tag) - 1), 0, -1):
                if s.endswith(tag[:k]):
                    max_len = max(max_len, k)
                    break
        return max_len

    def feed(self, subword: str) -> list[dict]:
        self.buffer += subword
        events: list[dict] = []
        progress = True

        while progress:
            progress = False
            if self.state == "scan":
                candidates = []
                for open_tag, close_tag in self._THINK_OPENINGS:
                    pos = self.buffer.find(open_tag)
                    if pos != -1:
                        candidates.append((pos, "reasoning", open_tag, close_tag))

                for open_tag, close_tag in self._TOOL_OPENINGS:
                    pos = self.buffer.find(open_tag)
                    if pos != -1:
                        candidates.append((pos, "tool_call", open_tag, close_tag))

                m_bare_thought = re.search(
                    r"(?:^|\n)(thought(?:\s*\n\s*Thinking Process:)?)", self.buffer
                )
                if m_bare_thought and re.match(
                    r"thought(?:\s*\n\s*Thinking Process:)?", self.buffer.strip()
                ):
                    candidates.append((m_bare_thought.start(1), "bare_thought", "", ""))

                pos_call = self.buffer.find("call:")
                if pos_call != -1:
                    candidates.append((pos_call, "bare_call", "call:", ""))

                if candidates:
                    candidates.sort(key=lambda x: x[0])
                    pos, kind, open_tag, close_tag = candidates[0]
                    prefix = self.buffer[:pos]
                    if pos > 0 and not (kind == "bare_thought" and not prefix.strip()):
                        # Whitespace before a bare thought marker is the model's
                        # own line break, not answer text: emitting it would
                        # create a text part whose only content is "\n".
                        events.append({"type": "content", "text": prefix})
                    self.buffer = self.buffer[pos:]

                    if kind in ("reasoning", "tool_call"):
                        self.buffer = self.buffer[len(open_tag) :]
                        self.state = kind
                        self.active_close_tag = close_tag
                        progress = True
                    elif kind == "bare_thought":
                        self.state = "bare_thought"
                        progress = True
                    elif kind == "bare_call":
                        if re.match(r"^call:[a-zA-Z0-9_\-]+\s*\{", self.buffer):
                            self.state = "bare_call"
                            progress = True
                        elif re.match(r"^call:[a-zA-Z0-9_\-]*$", self.buffer):
                            break
                        else:
                            events.append({"type": "content", "text": "call:"})
                            self.buffer = self.buffer[5:]
                            progress = True
                else:
                    safe_len = len(self.buffer) - self._longest_tag_prefix(
                        self.buffer, self._ALL_PREFIX_TAGS
                    )
                    if safe_len > 0:
                        events.append(
                            {"type": "content", "text": self.buffer[:safe_len]}
                        )
                        self.buffer = self.buffer[safe_len:]
                        progress = True

            elif self.state == "reasoning":
                idx = self.buffer.find(self.active_close_tag)
                if idx != -1:
                    if idx > 0:
                        events.append({"type": "reasoning", "text": self.buffer[:idx]})
                    self.buffer = self.buffer[idx + len(self.active_close_tag) :]
                    self.state = "scan"
                    self.active_close_tag = ""
                    progress = True
                else:
                    safe_len = len(self.buffer) - self._longest_tag_prefix(
                        self.buffer, (self.active_close_tag,)
                    )
                    if safe_len > 0:
                        events.append(
                            {"type": "reasoning", "text": self.buffer[:safe_len]}
                        )
                        self.buffer = self.buffer[safe_len:]
                        progress = True

            elif self.state == "bare_thought":
                # A thinking block opened without the protocol's own channel
                # tokens: it ends when a tool call starts (the only boundary a
                # model without closers gives us reliably). Everything between
                # is reasoning, streamed incrementally so the client does not
                # wait for the whole block.
                if not self.header_decided:
                    remaining, decided = _strip_leading_thinking_header(self.buffer)
                    if not decided:
                        break
                    self.header_decided = True
                    self.buffer = remaining
                    if not self.buffer:
                        break
                m_call = re.search(
                    r"(<\|tool_call>|<tool_call>|call:[a-zA-Z0-9_\-]+\s*\{)",
                    self.buffer,
                )
                if m_call:
                    idx = m_call.start()
                    if idx > 0:
                        events.append({"type": "reasoning", "text": self.buffer[:idx]})
                    self.buffer = self.buffer[idx:]
                    self.state = "scan"
                    progress = True
                else:
                    safe_len = len(self.buffer) - self._longest_tag_prefix(
                        self.buffer, ("<tool_call>", "<|tool_call>", "call:")
                    )
                    m_partial_call = re.search(r"call:[a-zA-Z0-9_\-]*$", self.buffer)
                    if m_partial_call:
                        safe_len = min(safe_len, m_partial_call.start())
                    if safe_len > 0:
                        events.append(
                            {"type": "reasoning", "text": self.buffer[:safe_len]}
                        )
                        self.buffer = self.buffer[safe_len:]
                        progress = True
                    else:
                        break

            elif self.state == "tool_call":
                idx = self.buffer.find(self.active_close_tag)
                if idx != -1:
                    raw = self.buffer[:idx].strip()
                    self.buffer = self.buffer[idx + len(self.active_close_tag) :]
                    self.state = "scan"
                    self.active_close_tag = ""
                    name, args = _parse_call_payload(raw)
                    if name:
                        events.append(
                            {"type": "tool_call", "name": name, "arguments": args}
                        )
                    else:
                        logger.warning("Unparseable tool call payload: %r", raw)
                    progress = True

            elif self.state == "bare_call":
                brace_start = self.buffer.find("{")
                if brace_start != -1:
                    depth = 0
                    in_str = False
                    esc = False
                    found_end = -1
                    for i in range(brace_start, len(self.buffer)):
                        c = self.buffer[i]
                        if esc:
                            esc = False
                            continue
                        if c == "\\":
                            esc = True
                            continue
                        if c == '"':
                            in_str = not in_str
                            continue
                        if not in_str:
                            if c == "{":
                                depth += 1
                            elif c == "}":
                                depth -= 1
                                if depth == 0:
                                    found_end = i
                                    break
                    if found_end != -1:
                        raw = self.buffer[: found_end + 1]
                        self.buffer = self.buffer[found_end + 1 :]
                        self.state = "scan"
                        name, args = _parse_call_payload(raw)
                        if name:
                            events.append(
                                {"type": "tool_call", "name": name, "arguments": args}
                            )
                        else:
                            logger.warning("Unparseable bare call payload: %r", raw)
                        progress = True

        return events

    def finalize(self) -> list[dict]:
        events: list[dict] = []
        if self.buffer:
            if self.state in ("reasoning", "bare_thought"):
                text = self.buffer
                if self.state == "bare_thought" and not self.header_decided:
                    # A stream that ends while the marker is still ambiguous is
                    # a bare marker and nothing else: drop it, keep nothing.
                    text, _ = _strip_leading_thinking_header(text)
                if text:
                    events.append({"type": "reasoning", "text": text})
            elif self.state in ("tool_call", "bare_call"):
                name, args = _parse_call_payload(self.buffer)
                if name:
                    events.append(
                        {"type": "tool_call", "name": name, "arguments": args}
                    )
                else:
                    events.append({"type": "content", "text": self.buffer})
            elif self.state == "scan":
                events.append({"type": "content", "text": self.buffer})
        self.buffer = ""
        self.state = "scan"
        self.active_close_tag = ""
        self.header_decided = False
        return events


def _parse_full(text: str) -> dict:
    """Parse a complete (non-streaming) generation through `_StreamParser`."""
    parser = _StreamParser()
    events = parser.feed(text) + parser.finalize()
    reasoning = "".join(e["text"] for e in events if e["type"] == "reasoning")
    content = "".join(e["text"] for e in events if e["type"] == "content")
    tool_calls = [
        {
            "id": f"call_{uuid.uuid4().hex[:24]}",
            "type": "function",
            "function": {"name": e["name"], "arguments": json.dumps(e["arguments"])},
        }
        for e in events
        if e["type"] == "tool_call"
    ]
    return {
        "reasoning_content": reasoning.strip(),
        "content": content.strip(),
        "tool_calls": tool_calls,
    }


def _model_ir(name: str):
    discovered = _discover_models()
    if name not in discovered:
        raise RuntimeError(
            f"Model not found: {name} (available: {list(discovered.keys())})"
        )
    return discovered[name]["ir"]


def _generate(
    pipe,
    prompt: str,
    config,
    *,
    images: list | None = None,
    streamer=None,
):
    """Call generate() on LLMPipeline or VLMPipeline with the right signature.

    VLMPipeline rejects a positional GenerationConfig (text-only overload is
    ``generate(prompt, **kwargs)``). LLMPipeline keeps the historical
    positional ``generate(prompt, config, streamer=...)`` form.
    """
    is_vlm = isinstance(pipe, openvino_genai.VLMPipeline)
    if is_vlm:
        n_img = len(images) if images else 0
        prompt = _ensure_image_tags(prompt, n_img)
        kwargs: dict = {"generation_config": config}
        if streamer is not None:
            kwargs["streamer"] = streamer
        if images:
            kwargs["images"] = [
                ov.Tensor(arr) if not isinstance(arr, ov.Tensor) else arr
                for arr in images
            ]
        return pipe.generate(prompt, **kwargs)
    if streamer is not None:
        return pipe.generate(prompt, config, streamer=streamer)
    return pipe.generate(prompt, config)


def _build_pipeline(name: str, ir):
    """Construct the GenAI pipeline for one model, honouring per-model overrides.

    Resolution order for the device and every compile property, strongest first:
      1. ``<model_dir>/server.overrides.json``
      2. environment (``OPENVINO_DEVICE``, ``OPENVINO_DQ_GROUP_SIZE``)
      3. built-in defaults (GPU, LATENCY, one stream)

    The device actually used is recorded in ``_pipeline_devices`` so responses can
    report it instead of the caller having to guess whether the silent CPU
    fallback fired.

    Args:
        name: Model name as exposed by ``/v1/models``.
        ir: Path to the model directory holding the IR.

    Returns:
        A ready ``LLMPipeline`` or ``VLMPipeline``.

    Examples:
        >>> _build_pipeline("qwen3-0.6b", "/models/qwen3-0.6b").__class__.__name__
        'LLMPipeline'

        >>> _pipeline_devices["gemma-4-12b-it"]
        'GPU'
    """
    model_dir = Path(ir)
    overrides = _read_model_overrides(model_dir)
    device = str(overrides.get("device") or os.environ.get("OPENVINO_DEVICE", "GPU"))
    # GPU Arc OOM even for 0.6B (5.4G peak + 3G swap) -> LATENCY + 1 stream to cut VRAM
    cfg: dict = {}
    if device == "GPU":
        cfg = {"PERFORMANCE_HINT": "LATENCY", "NUM_STREAMS": "1"}
    # Per-model compile properties (override file wins over the GPU defaults above).
    if "performance_hint" in overrides:
        cfg["PERFORMANCE_HINT"] = str(overrides["performance_hint"])
    if "num_streams" in overrides:
        cfg["NUM_STREAMS"] = overrides["num_streams"]
    if "kv_cache_precision" in overrides:
        cfg["KV_CACHE_PRECISION"] = str(overrides["kv_cache_precision"])
    extra = overrides.get("extra_properties")
    if isinstance(extra, dict):
        cfg.update(extra)
    # Reuse the device compilation cache. This is the difference between a ~40s
    # recompile on every worker spawn and a few seconds reusing the blob, which
    # is what lets an agent turn finish inside a 60s client budget.
    cache_dir = str(overrides.get("cache_dir") or CONFIG.compiled_cache_dir)
    if cache_dir:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        cfg["CACHE_DIR"] = cache_dir
    kind = _ir_kind(model_dir)
    # VLM INT4 on Arc: disable dynamic quantization (group size 0) -> community-
    # validated for vision path; override via OPENVINO_DQ_GROUP_SIZE.
    # NOTE (2026-09-16): DYNAMIC_QUANTIZATION_GROUP_SIZE=0 breaks Gemma4 VLM image
    # path (0 completion tokens, empty output). Validated by A/B on GPU:
    #   no props -> image works, DQ=0 -> empty. Only apply for LLM, not VLM.
    if kind == "llm" and "DYNAMIC_QUANTIZATION_GROUP_SIZE" not in cfg:
        dq = os.environ.get("OPENVINO_DQ_GROUP_SIZE", "0")
        try:
            cfg["DYNAMIC_QUANTIZATION_GROUP_SIZE"] = int(dq)
        except ValueError:
            cfg["DYNAMIC_QUANTIZATION_GROUP_SIZE"] = 0
    pipe_cls = (
        openvino_genai.VLMPipeline if kind == "vlm" else openvino_genai.LLMPipeline
    )

    def _try(dev: str):
        # GenAI constructors take properties as **kwargs, never a positional dict.
        if cfg:
            try:
                return pipe_cls(str(ir), dev, **cfg)
            except TypeError:
                return pipe_cls(str(ir), dev)
        return pipe_cls(str(ir), dev)

    try:
        pipe = _try(device)
        _pipeline_devices[name] = device
        logger.info(
            "Pipeline ready: model=%s kind=%s device=%s properties=%s",
            name,
            kind,
            device,
            cfg,
        )
        return pipe
    except Exception as e:  # noqa: BLE001
        logger.error(
            "Load failed for %s on device=%s (kind=%s): %s -- falling back to CPU",
            name,
            device,
            kind,
            e,
        )
        pipe = _try("CPU")
        _pipeline_devices[name] = "CPU"
        logger.warning(
            "Pipeline fell back to CPU: model=%s requested_device=%s", name, device
        )
        return pipe


def _get_tokenizer(name: str):
    """Return the model's tokenizer, built from its own IR directory.

    Why the IR directory and not Hugging Face: the export copies the tokenizer
    files *and* the chat template next to the weights, and `openvino_genai`
    reads that template from four documented sources in order
    (`tokenizer_config.json`, `processor_config.json`, `chat_template.json`,
    then the graph's `rt_info` section).

    This is also what keeps the runtime free of the export toolchain. A
    `transformers` import here forced the two environments into one, and the
    `transformers` window is declared *per architecture* by the export tool, so
    no single version serves every model. The runtime only ever needs to turn
    text into tokens and messages into a prompt, and the engine's own tokenizer
    does both.

    The template is normalised before use because the engine renders it with
    minijinja, which rejects the Python-style implicit string concatenation that
    real Hugging Face templates use. A template that fails to parse makes the
    WHOLE model unusable, including plain text prompts that never reach the
    offending branch. Normalising here means a model brought in before this rule
    existed still works, and the fix is reported rather than silent.
    """
    tok = _tokenizers.get(name)
    if tok is not None:
        return tok
    ir = _model_ir(name)
    tok = openvino_genai.Tokenizer(str(ir))

    # Normalize the EFFECTIVE template, the one the engine will render. The
    # engine resolves it from tokenizer_config.json / processor_config.json /
    # chat_template.json / rt_info, never from the chat_template.jinja file on
    # disk, so normalizing only the file leaves an IR written before the
    # export-time rule failing at request time. Fall back to the file when the
    # engine resolved nothing.
    source = getattr(tok, "chat_template", "") or ""
    if not source:
        template_file = Path(ir) / "chat_template.jinja"
        if template_file.exists():
            source = template_file.read_text()
    template, joins = normalize_for_engine(source)
    if joins:
        tok.set_chat_template(template)
        logger.warning(
            "Chat template normalised for %s: merged %d implicitly concatenated "
            "string literal(s) that minijinja cannot parse. Without this the model "
            "would fail every request with an opaque 500.",
            name,
            joins,
        )
    logger.info(
        "Tokenizer ready: model=%s chat_template=%d chars engine=ok",
        name,
        len(template),
    )
    _tokenizers[name] = tok
    return tok


def _stream_worker_main(model_name: str, model_dir: str, cmd_q, event_q, cancel_event):
    """Dedicated per-model generation worker.

    Why a subprocess at all?
    - Level 1: the parent can request graceful cancellation on client disconnect
      by setting `cancel_event`, which the stream callback converts to
      `StreamingStatus.CANCEL` on the next chunk.
    - Level 2: if disconnect happens during prefill (before any callback/chunk),
      Python's high-level LLMPipeline.generate() offers no out-of-band cancel API.
      The parent can then kill THIS subprocess without taking down the whole
      FastAPI server, solving the last "model busy after interrupted" residue.
    """
    pipe = _build_pipeline(model_name, model_dir)
    tok = pipe.get_tokenizer()
    vocab = tok.get_vocab()
    special_id_to_token = {
        vid: tok_b.decode("utf-8", errors="replace")
        for tok_b, vid in vocab.items()
        if tok_b.startswith(b"<") and tok_b.endswith(b">")
    }

    while True:
        cmd = cmd_q.get()
        if cmd is None or cmd.get("kind") == "shutdown":
            return
        if cmd.get("kind") != "generate":
            continue
        cancel_event.clear()
        parser = _StreamParser()
        completion_parts: list[str] = []
        tool_call_seen = False
        timing: dict[str, float] = {"started_at": 0.0, "first_token_at": 0.0}
        config = openvino_genai.GenerationConfig()
        config.max_new_tokens = int(cmd["max_tokens"])
        temperature = float(cmd["temperature"])
        config.do_sample = temperature > 0
        if config.do_sample:
            config.temperature = temperature
            config.top_p = float(cmd["top_p"])
            config.top_k = int(cmd["top_k"])

        class UnifiedStreamer(openvino_genai.StreamerBase):
            def __init__(
                self, timing=timing, completion_parts=completion_parts, parser=parser
            ):
                super().__init__()
                self._timing = timing
                self._completion_parts = completion_parts
                self._parser = parser
                self.first_token_seen = False
                self.channel_state = None  # None | "reasoning" | "tool_call"
                self.thought_prefix_pending = True
                self.thought_header_buf = ""

            def write(self, token: SupportsInt | Sequence[SupportsInt]):
                nonlocal tool_call_seen
                token_ids = (
                    [int(t) for t in token]
                    if isinstance(token, Sequence)
                    else [int(token)]
                )
                if not self.first_token_seen:
                    self.first_token_seen = True
                    self._timing["first_token_at"] = time.monotonic()
                if cancel_event.is_set():
                    return openvino_genai.StreamingStatus.CANCEL

                for tid in token_ids:
                    spec = special_id_to_token.get(tid)
                    if spec in ("<|channel>", "<|think|>"):
                        self.channel_state = "reasoning"
                        self.thought_prefix_pending = True
                        self.thought_header_buf = ""
                        continue
                    elif spec == "<channel|>":
                        self.channel_state = None
                        continue
                    elif spec == "<|tool_call>":
                        self.channel_state = "tool_call"
                        continue
                    elif spec == "<tool_call|>":
                        self.channel_state = None
                        continue
                    elif spec in ("<|turn>", "<turn|>", "<bos>", "<eos>"):
                        continue

                    subword = tok.decode([tid])
                    if not subword:
                        continue
                    self._completion_parts.append(subword)

                    if self.channel_state == "reasoning":
                        # The channel already tags this block as reasoning, so a
                        # leading prose marker ("thought", "Thinking Process:")
                        # is pure redundancy. Consume it once, prefix-safe.
                        if self.thought_prefix_pending:
                            self.thought_header_buf += subword
                            remaining, decided = _strip_leading_thinking_header(
                                self.thought_header_buf
                            )
                            if not decided:
                                continue
                            self.thought_prefix_pending = False
                            self.thought_header_buf = ""
                            if remaining:
                                event_q.put(
                                    {
                                        "kind": "event",
                                        "event": {
                                            "type": "reasoning",
                                            "text": remaining,
                                        },
                                    }
                                )
                        else:
                            event_q.put(
                                {
                                    "kind": "event",
                                    "event": {"type": "reasoning", "text": subword},
                                }
                            )
                    elif self.channel_state == "tool_call":
                        for event in self._parser.feed(subword):
                            event_q.put({"kind": "event", "event": event})
                            if event["type"] == "tool_call":
                                tool_call_seen = True
                                return openvino_genai.StreamingStatus.TOOL_CALL_STOP
                    else:
                        for event in self._parser.feed(subword):
                            event_q.put({"kind": "event", "event": event})
                            if event["type"] == "tool_call":
                                tool_call_seen = True
                                return openvino_genai.StreamingStatus.TOOL_CALL_STOP

                if cancel_event.is_set():
                    return openvino_genai.StreamingStatus.CANCEL
                return openvino_genai.StreamingStatus.RUNNING

            def end(self):
                if self.thought_header_buf:
                    # A block that ended while the marker was still ambiguous is
                    # a marker and nothing else: drop it instead of leaking it.
                    remaining, _ = _strip_leading_thinking_header(
                        self.thought_header_buf
                    )
                    self.thought_header_buf = ""
                    if remaining:
                        event_q.put(
                            {
                                "kind": "event",
                                "event": {"type": "reasoning", "text": remaining},
                            }
                        )

        try:
            # Images travel as picklable numpy arrays across the subprocess boundary
            timing["started_at"] = time.monotonic()
            _generate(
                pipe,
                cmd["prompt"],
                config,
                images=cmd.get("images") or None,
                streamer=UnifiedStreamer(),
            )
        except Exception as e:  # noqa: BLE001
            event_q.put(
                {
                    "kind": "error",
                    "message": str(e),
                    "code": type(e).__name__,
                }
            )
        finally:
            for event in parser.finalize():
                event_q.put({"kind": "event", "event": event})
            finished_at = time.monotonic()
            started_at = timing["started_at"] or finished_at
            first_token_at = timing["first_token_at"] or finished_at
            decode_seconds = max(finished_at - first_token_at, 1e-6)
            event_q.put(
                {
                    "kind": "done",
                    "completion": "".join(completion_parts),
                    "finish_reason": "tool_calls" if tool_call_seen else "stop",
                    "prefill_ms": round((first_token_at - started_at) * 1000),
                    "total_ms": round((finished_at - started_at) * 1000),
                    "completion_tokens": len(completion_parts),
                    "tokens_per_s": round(len(completion_parts) / decode_seconds, 2),
                    "cancelled": cancel_event.is_set(),
                }
            )
            cancel_event.clear()


def _shutdown_stream_worker_locked() -> None:
    global _stream_worker
    state = _stream_worker
    if state is None:
        return
    try:
        state.cancel_event.set()
    except Exception as e:  # noqa: BLE001
        logger.warning("Failed to set worker cancel_event during shutdown: %s", e)
    try:
        state.cmd_q.put({"kind": "shutdown"})
    except Exception as e:  # noqa: BLE001
        logger.warning("Failed to send worker shutdown command: %s", e)
    proc = state.process
    try:
        proc.join(timeout=CONFIG.stream_worker_shutdown_timeout_seconds)
    except Exception as e:  # noqa: BLE001
        logger.warning("Worker join raised during shutdown: %s", e)
    if proc.is_alive():
        proc.terminate()
        proc.join(timeout=CONFIG.stream_worker_shutdown_timeout_seconds)
    if proc.is_alive():
        proc.kill()
        proc.join(timeout=CONFIG.stream_worker_shutdown_timeout_seconds)
    _stream_worker = None


def _force_terminate_stream_worker_if_same(state: _StreamWorkerState) -> None:
    global _stream_worker
    with _stream_worker_lock:
        current = _stream_worker
        if current is None or current.process is not state.process:
            return
        current.cancel_event.set()
        proc = current.process
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=CONFIG.stream_worker_shutdown_timeout_seconds)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=CONFIG.stream_worker_shutdown_timeout_seconds)
        _stream_worker = None


def _ensure_stream_worker(name: str) -> _StreamWorkerState:
    global _stream_worker
    with _stream_worker_lock:
        state = _stream_worker
        if state is not None and state.model == name and state.process.is_alive():
            return state
        if state is not None:
            _shutdown_stream_worker_locked()
        ctx = mp.get_context(CONFIG.stream_worker_spawn_method)
        cmd_q = ctx.Queue()
        event_q = ctx.Queue()
        cancel_event = ctx.Event()
        # typeshed types `get_context(method: str)` generically as `BaseContext`,
        # which doesn't declare `Process` (only the spawn/fork/forkserver context
        # subclasses do) — runtime always resolves it correctly for any of the
        # three supported methods.
        proc = ctx.Process(  # type: ignore[attr-defined]
            target=_stream_worker_main,
            args=(name, str(_model_ir(name)), cmd_q, event_q, cancel_event),
            daemon=True,
        )
        proc.start()
        _stream_worker = _StreamWorkerState(
            model=name,
            process=proc,
            cmd_q=cmd_q,
            event_q=event_q,
            cancel_event=cancel_event,
        )
        return _stream_worker


def _loaded_model_name() -> str | None:
    """Name of the model currently resident in the worker, or None.

    The worker subprocess is the ONLY owner of a model, so this is the single
    place that can answer "what is loaded right now". Before, a second copy could
    live in the parent process, which made the answer ambiguous and doubled the
    memory footprint.

    Returns:
        The model name held by a live worker, else None.

    Examples:
        >>> _loaded_model_name()          # nothing generated yet
        None

        >>> _loaded_model_name()          # after a gemma request
        'gemma-4-12b-it'
    """
    with _stream_worker_lock:
        state = _stream_worker
        if state is not None and state.process.is_alive():
            return state.model
        return None


def _shutdown_stream_worker() -> None:
    """Shut the worker subprocess down, taking the worker lock first.

    `_shutdown_stream_worker_locked` requires the lock to be held; this wrapper
    is the entry point for callers outside the worker-management code, so an
    explicit unload cannot race with a concurrent worker spawn.
    """
    with _stream_worker_lock:
        _shutdown_stream_worker_locked()


async def _watch_disconnect(
    req: Request, state: _StreamWorkerState, worker_done: threading.Event
) -> None:
    while not worker_done.is_set():
        if await req.is_disconnected():
            state.cancel_event.set()
            deadline = time.monotonic() + CONFIG.stream_cancel_grace_seconds
            while not worker_done.is_set() and time.monotonic() < deadline:
                await asyncio.sleep(0.05)
            if not worker_done.is_set():
                await asyncio.to_thread(_force_terminate_stream_worker_if_same, state)
            return
        await asyncio.sleep(0.05)


def _read_model_overrides(model_dir: Path) -> dict:
    """Read per-model overrides from ``<model_dir>/server.overrides.json``.

    The file lives inside the model directory so a model carries its own tuning
    wherever it is copied. Every key is optional; a missing or unreadable file
    simply means "use the global defaults".

    Args:
        model_dir: Directory holding the exported OpenVINO IR for one model.

    Returns:
        Parsed override mapping, or an empty dict when absent, unreadable,
        malformed JSON, or not a JSON object.

    Examples:
        >>> _read_model_overrides(Path("/models/gemma-4-12b-it"))
        {"enable_thinking": False, "max_context": 16384}

        >>> _read_model_overrides(Path("/models/qwen3-0.6b"))
        {}
    """
    path = model_dir / CONFIG.override_filename
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as e:
        logger.warning(
            "Ignoring %s for %s: %s", CONFIG.override_filename, model_dir.name, e
        )
        return {}
    if not isinstance(data, dict):
        logger.warning(
            "Ignoring %s for %s: root is %s, expected object",
            CONFIG.override_filename,
            model_dir.name,
            type(data).__name__,
        )
        return {}
    return data


def _discover_models() -> dict[str, dict]:
    models: dict[str, dict] = {}
    if not MODELS_DIR.exists():
        return models
    for p in MODELS_DIR.iterdir():
        if not p.is_dir():
            continue
        kind = _ir_kind(p)
        has_bin = (p / "openvino_model.bin").exists() or (
            p / "openvino_language_model.bin"
        ).exists()
        if kind in ("llm", "vlm") and has_bin:
            # Read context_length and max_output_tokens from config.json
            context_length = CONFIG.max_context
            max_output_tokens = CONFIG.default_output_tokens
            cfg = p / "config.json"
            if cfg.exists():
                try:
                    j = json.loads(cfg.read_text())
                    for key in (
                        "max_position_embeddings",
                        "max_position",
                        "model_max_length",
                        "seq_length",
                    ):
                        if key in j and isinstance(j[key], int):
                            context_length = int(j[key])
                            break
                    text_cfg = j.get("text_config")
                    if isinstance(text_cfg, dict):
                        for key in (
                            "max_position_embeddings",
                            "max_position",
                            "model_max_length",
                            "seq_length",
                        ):
                            if key in text_cfg and isinstance(text_cfg[key], int):
                                context_length = int(text_cfg[key])
                                break
                    for out_key in ("max_output_tokens", "max_new_tokens"):
                        if out_key in j and isinstance(j[out_key], int):
                            max_output_tokens = int(j[out_key])
                            break
                except Exception:  # noqa: BLE001, S110
                    pass
            # `context_length` above is what the model itself declares (Gemma4
            # declares 262144). Resolution order, strongest first:
            #   1. per-model override (`server.overrides.json`)
            #   2. global default (`CONFIG.max_context`)
            # The model's own declaration stays a hard ceiling — advertising more
            # context than the model supports is never useful.
            overrides = _read_model_overrides(p)
            declared_ctx = context_length
            ov_ctx = overrides.get("max_context")
            if isinstance(ov_ctx, int) and ov_ctx > 0:
                context_length = min(ov_ctx, declared_ctx)
            else:
                context_length = min(declared_ctx, CONFIG.max_context)
            # Never a ratio of context_length — a flat absolute default, capped only
            # as a safety net for a hypothetical future model with a smaller context
            # than the default. A per-model override replaces both flat defaults.
            ov_out = overrides.get("default_output_tokens")
            if isinstance(ov_out, int) and ov_out > 0:
                max_output_tokens = min(ov_out, context_length)
            else:
                max_output_tokens = min(
                    max_output_tokens, CONFIG.default_output_tokens, context_length
                )
            models[p.name] = {
                "ir": p,
                "kind": kind,
                "context_length": context_length,
                "max_output_tokens": max_output_tokens,
                "overrides": overrides,
            }
    return models


def _effective_device(name: str) -> str:
    """Report the device a model is loaded on, or would load on if untouched.

    Prefers the recorded runtime value (``_pipeline_devices``) so a silent
    GPU -> CPU fallback is visible to clients, and falls back to the configured
    value before the first load.

    Args:
        name: Model name as exposed by ``/v1/models``.

    Returns:
        ``"GPU"``, ``"CPU"``, or any other OpenVINO device string.

    Examples:
        >>> _effective_device("gemma-4-12b-it")   # after a GPU load
        'GPU'

        >>> _effective_device("qwen3-0.6b")       # never loaded yet
        'GPU'
    """
    if name in _pipeline_devices:
        return _pipeline_devices[name]
    found = _discover_models().get(name)
    if found:
        overrides = found.get("overrides") or {}
        return str(overrides.get("device") or os.environ.get("OPENVINO_DEVICE", "GPU"))
    return os.environ.get("OPENVINO_DEVICE", "GPU")


@app.get("/health")
def health():
    models = _discover_models()
    return {
        "status": "ok",
        "loaded": _loaded_model_name(),
        "models": sorted(models.keys()),
    }


def _architecture_modalities(kind: object) -> dict[str, list[str]]:
    """OpenAI-/bifrost-shaped modalities block derived from pipeline kind.

    Always includes text. Extra input families come from
    ``CONFIG.supported_media_by_kind`` (VLM → image, LLM → none). Consumed by
    clients that read ``architecture.input_modalities`` (bifrost enricher) and
    kept in sync with ``supported_media`` for litellm-aware patches.
    """
    media = list(CONFIG.supported_media_by_kind.get(str(kind), ()))
    return {
        "input_modalities": ["text", *media],
        "output_modalities": ["text"],
    }


@app.get("/v1/models")
def list_models():
    models = _discover_models()
    data = [
        {
            "id": m,
            "object": "model",
            "owned_by": "openvino",
            "context_length": info["context_length"],
            # modelsDiscovery needs BOTH context + output limits to show (Y%)
            "max_output_tokens": info.get(
                "max_output_tokens", CONFIG.default_output_tokens
            ),
            # Real execution device — makes a silent GPU -> CPU fallback visible.
            "device": _effective_device(m),
            # Capabilities, so a client never has to guess what it may send. A
            # client that reads these can refuse an unsupported file BEFORE the
            # round trip instead of discovering it after.
            "pipeline_kind": info.get("kind"),
            "supported_media": list(
                CONFIG.supported_media_by_kind.get(str(info.get("kind")), ())
            ),
            # Bifrost-compatible shape (also mirrors supported_media for VLM).
            "architecture": _architecture_modalities(info.get("kind")),
            "text_extensions": list(CONFIG.text_extensions),
            "media_extensions": {
                family: list(exts) for family, exts in CONFIG.media_extensions.items()
            },
        }
        for m, info in sorted(models.items())
    ]
    return {"object": "list", "data": data}


@app.get("/v1/model/info")
def model_info():
    """LiteLLM-shaped model info endpoint — consumed by the `opencode-models-
    discovery` plugin (`modelInfoFormat: "litellm"`) to auto-populate OpenCode's
    `reasoning` capability flag for every model, dynamically, from this server's
    own state. NEVER hand-list models in opencode.jsonc: this endpoint is the
    single source of truth — every Qwen3 IR served here supports reasoning, so
    every discovered model reports `supports_reasoning: true` unconditionally,
    with zero per-model config anywhere outside this function.
    """
    models = _discover_models()
    data = []
    for m, info in sorted(models.items()):
        media = list(CONFIG.supported_media_by_kind.get(str(info.get("kind")), ()))
        data.append(
            {
                "model_name": m,
                "model_info": {
                    "key": m,
                    "mode": "chat",
                    "max_input_tokens": info["context_length"],
                    "max_output_tokens": info.get(
                        "max_output_tokens", CONFIG.default_output_tokens
                    ),
                    "supports_reasoning": True,
                    "supports_function_calling": True,
                    "supports_vision": "image" in media,
                    # Native modalities block consumed directly by opencode-models-discovery >= 2.x
                    # (no runtime patch needed) alongside supported_media / architecture.
                    "modalities": {
                        "input": ["text", *media],
                        "output": ["text"],
                    },
                    # Reported so a caller can see which device actually serves it.
                    "device": _effective_device(m),
                    # Same capability block as /v1/models: the CLI reads it to accept
                    # or refuse a file locally instead of finding out at call time.
                    "pipeline_kind": info.get("kind"),
                    "supported_media": media,
                    # Same modalities block as /v1/models — bifrost-compatible mirror.
                    "architecture": _architecture_modalities(info.get("kind")),
                    "text_extensions": list(CONFIG.text_extensions),
                    "media_extensions": {
                        family: list(exts)
                        for family, exts in CONFIG.media_extensions.items()
                    },
                },
            }
        )
    return {"data": data}


@app.get("/v1/models/{model_id}")
def get_model(model_id: str):
    models = _discover_models()
    # Handle both with and without colon normalization
    candidates = [model_id, model_id.replace(":", "-"), model_id.replace("-", ":")]
    for cand in candidates:
        if cand in models:
            info = models[cand]
            return {
                "id": cand,
                "object": "model",
                "owned_by": "openvino",
                "context_length": info["context_length"],
                "max_output_tokens": info.get(
                    "max_output_tokens", CONFIG.default_output_tokens
                ),
            }
    norm = model_id.replace(":", "-").lower()
    for k, info in models.items():
        if k.lower() == norm or k.replace(":", "-").lower() == norm:
            return {
                "id": k,
                "object": "model",
                "owned_by": "openvino",
                "context_length": info["context_length"],
                "max_output_tokens": info.get(
                    "max_output_tokens", CONFIG.default_output_tokens
                ),
            }
    return JSONResponse(
        status_code=404, content={"error": f"model {model_id} not found"}
    )


@app.post("/v1/unload")
async def unload(req: Request):
    """Unload the currently loaded model (free VRAM)."""
    try:
        body = await req.json()
    except Exception:  # noqa: BLE001
        body = {}
    if not isinstance(body, dict):
        body = {}
    requested = body.get("model")
    loaded = _loaded_model_name()
    if loaded is None:
        return {"status": "ok", "unloaded": None, "message": "no model loaded"}
    # If a specific model was requested and it doesn't match the loaded one, 404
    if (
        requested
        and requested != loaded
        and requested.replace(":", "-") != loaded  # type: ignore[attr-defined]
        and loaded.replace(":", "-") != requested  # type: ignore[attr-defined]
    ):
        return JSONResponse(
            status_code=404,
            content={"error": f"model {requested} not loaded, currently {loaded}"},
        )
    unloaded = loaded
    # The worker is the only owner of a model, so unloading means shutting the
    # worker down (the next request lazily respawns it).
    await asyncio.to_thread(_shutdown_stream_worker)
    await asyncio.to_thread(gc.collect)
    return {"status": "ok", "unloaded": unloaded}


@app.post("/v1/chat/completions")
async def chat(req: Request):
    body = await req.json()
    # Every call below can block for a while (disk I/O, GPU pipeline construction,
    # tokenizing a large context) — none of it may run directly on the event loop
    # inside this `async def`, or it freezes ALL routes (including /health) for its
    # entire duration. Offload everything via asyncio.to_thread.
    discovered = await asyncio.to_thread(_discover_models)
    default_model = min(discovered.keys()) if discovered else ""
    model = body.get("model", default_model)
    if model not in discovered:
        return JSONResponse(
            status_code=404,
            content={
                "error": f"unknown model {model}",
                "available": sorted(discovered.keys()),
            },
        )
    messages = body.get("messages", [])
    tools = body.get("tools") or None
    stream = body.get("stream", False)
    info = discovered[model]
    overrides = info.get("overrides") or {}
    # REFUSE what we cannot deliver, loudly. Dropping a part silently would hand the
    # caller an answer computed without what it sent: measured, a video and an audio
    # part were both discarded, the prompt carried only the text (20 and 22 tokens)
    # and the model replied that it had received nothing. An explicit 400 costs the
    # caller one round trip and saves it a wrong conclusion.
    bad_parts = _unsupported_parts(messages, str(info.get("kind", "llm")))
    if bad_parts:
        found = sorted({p for _, p in bad_parts})
        families = sorted({f for f in (_media_family_of(p) for p in found) if f})
        supported = list(CONFIG.supported_media_by_kind.get(str(info.get("kind")), ()))
        logger.warning(
            "Rejecting %s: unsupported part type(s) %s (kind=%s, supported media=%s)",
            model,
            found,
            info.get("kind"),
            supported or "none",
        )
        return JSONResponse(
            status_code=400,
            content={
                "error": {
                    "type": "unsupported_modality",
                    "message": (
                        f"model '{model}' cannot accept: {', '.join(found)}. "
                        f"This pipeline kind ({info.get('kind')}) supports media "
                        f"{supported or 'none'} in addition to text. The request was "
                        "refused rather than silently stripped, so nothing is "
                        "answered on content the model never received."
                    ),
                    "model": model,
                    "pipeline_kind": info.get("kind"),
                    "unsupported_parts": found,
                    "unsupported_families": families,
                    "supported_media": supported,
                    "action": (
                        "send text plus only the supported media, or pick a model "
                        "whose pipeline can read that family"
                    ),
                }
            },
        )
    # Defensive lookup: the discovery mapping is an internal contract, but a
    # missing key must never turn a request into a 500.
    context_limit = int(info.get("context_length") or CONFIG.max_context)
    # Resolution order for the model-specific knobs, strongest first:
    #   1. request body   2. <model_dir>/server.overrides.json   3. config.py
    max_tokens = int(body.get("max_tokens", 1024))
    temperature = float(body.get("temperature", 0.7))
    # Sampling cut: request body > per-model override > global default. Resolved
    # here so every response path (stream and non-stream) uses the same values.
    top_p = float(body.get("top_p", overrides.get("top_p", CONFIG.default_top_p)))
    top_k = int(body.get("top_k", overrides.get("top_k", CONFIG.default_top_k)))
    enable_thinking = bool(
        body.get(
            "enable_thinking",
            overrides.get("enable_thinking", CONFIG.default_enable_thinking),
        )
    )
    # Downscale images to the model's budget before they ever reach the pipeline:
    # an iGPU allocates the vision activations from system-shared memory, and an
    # oversized image is what makes that allocation fail intermittently.
    image_max_side = int(overrides.get("image_max_side", CONFIG.image_max_side) or 0)
    images, image_failures = await asyncio.to_thread(
        _extract_images, messages, image_max_side
    )
    if image_failures:
        # Refuse rather than generate on a prompt whose <|image|> markers no longer
        # match the tensors: an orphan marker shifts the binding of every image
        # after it, and that is exactly how a request ends up describing images it
        # was never given, or answering nothing at all.
        logger.warning(
            "Rejecting %s: unloadable image part(s): %s", model, image_failures
        )
        return JSONResponse(
            status_code=400,
            content={
                "error": {
                    "type": "unloadable_image",
                    "message": (
                        "one or more image parts could not be loaded, so the request "
                        "was refused instead of being generated with the images "
                        "misaligned: " + "; ".join(image_failures)
                    ),
                    "model": model,
                    "failures": image_failures,
                    "action": (
                        "check the paths or the data URIs, and remember that only "
                        "local files and data URIs are accepted"
                    ),
                }
            },
        )
    tok = await asyncio.to_thread(_get_tokenizer, model)
    # `tools=` is what actually teaches the model tool-calling exists and how to
    # format it (Qwen's template injects the <tools>/<tool_call> instructions
    # ONLY when this is passed) — omitting it silently produces a model that
    # narrates actions in plain text instead of ever emitting a real tool call.
    # `enable_thinking=False` skips Qwen3's verbose chain-of-thought — a fast
    # agent (Lite) should act, not ruminate for hundreds of tokens first. The
    # engine takes it as a template variable (`extra_context`), so it is only
    # passed to a template that actually references it. The check reads the
    # model's own template text rather than a list of model names, so a new
    # thinking-capable model needs no code change and a template that knows
    # nothing about the kwarg is never handed one.
    template_kwargs: dict = {}
    if "enable_thinking" in (getattr(tok, "chat_template", "") or ""):
        template_kwargs["extra_context"] = {"enable_thinking": enable_thinking}
    prompt = await asyncio.to_thread(
        tok.apply_chat_template,  # type: ignore[attr-defined]
        _template_messages(messages),
        add_generation_prompt=True,
        tools=tools,
        **template_kwargs,
    )
    # Enforce the advertised context limit. Until now `max_input_tokens` was only
    # published in /v1/model/info and never checked, so an oversized prompt went
    # straight to prefill and could exhaust memory before failing.
    prompt_tokens = await asyncio.to_thread(_token_count, tok, prompt)
    if prompt_tokens >= context_limit:
        logger.warning(
            "Rejecting %s: prompt=%d tokens >= context_limit=%d",
            model,
            prompt_tokens,
            context_limit,
        )
        return JSONResponse(
            status_code=413,
            content={
                "error": {
                    "type": "context_length_exceeded",
                    "message": (
                        f"prompt is {prompt_tokens} tokens but model '{model}' "
                        f"accepts at most {context_limit}"
                    ),
                    "model": model,
                    "prompt_tokens": prompt_tokens,
                    "context_limit": context_limit,
                    "action": (
                        "compact or shorten the conversation, drop unused "
                        "attachments, or raise max_context in the model's "
                        "server.overrides.json"
                    ),
                }
            },
        )
    # Leave room for the response instead of letting the engine truncate silently.
    max_tokens = max(1, min(max_tokens, context_limit - prompt_tokens))
    # tools_chars lets the prompt be split into "what the agent prompt costs" vs
    # "what the tool schemas cost" using the same tokenizer, instead of guessing.
    tools_chars = len(json.dumps(tools)) if tools else 0
    logger.info(
        "REQUEST model=%s stream=%s prompt_tokens=%d max_tokens=%d images=%d "
        "tools=%d tools_chars=%d enable_thinking=%s top_p=%s top_k=%s",
        model,
        stream,
        prompt_tokens,
        max_tokens,
        len(images),
        len(tools) if tools else 0,
        tools_chars,
        enable_thinking,
        top_p,
        top_k,
    )
    # The worker builds its own GenerationConfig from (max_tokens, temperature).
    # ONE owner for the model: the streaming and the non-streaming response are
    # both driven by the same worker run, so the parent never holds a pipeline.
    run = await _start_worker_run(
        req,
        model=model,
        prompt=prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        images=images or None,
    )
    if run is None:
        return JSONResponse(
            status_code=429,
            content={"error": "model busy — try again momentarily", "model": model},
        )
    if not stream:
        # Same worker run as the streaming path, drained instead of forwarded.
        # `done` is always set by the bridge (or by the disconnect watcher), so
        # this cannot wait forever on a worker that died.
        await asyncio.to_thread(run.done.wait)
        if run.result["error"]:
            raw = run.result["error"]
            detail = raw if isinstance(raw, dict) else {"message": str(raw)}
            return JSONResponse(
                status_code=502,
                content={
                    "error": {
                        "type": detail.get("code", "generation_error"),
                        "message": detail.get("message", "generation failed"),
                        "model": model,
                    }
                },
            )
        text = str(run.result["completion"])
        # An empty completion is a FAILURE, not an answer. Measured repeatedly on
        # this setup: some requests return zero tokens and finish immediately
        # (prefill around 2s, tokens 0). Returning that as a successful empty
        # answer is exactly the silence this server refuses, and it is what makes
        # a caller conclude the model is broken rather than told what happened.
        if not text.strip() and not run.result.get("completion_tokens"):
            logger.error(
                "Empty completion from %s: 0 tokens after a %.0fms prefill "
                "(the model closed the turn immediately); nothing was generated",
                model,
                float(run.result.get("prefill_ms") or 0),
            )
            return JSONResponse(
                status_code=502,
                content={
                    "error": {
                        "type": "empty_completion",
                        "message": (
                            "the model generated nothing for this request: it closed "
                            "its turn immediately instead of answering. This is a "
                            "model-side failure, not an empty result, and the same "
                            "request often succeeds when retried."
                        ),
                        "model": model,
                        "prefill_ms": run.result.get("prefill_ms"),
                        "prompt_tokens": prompt_tokens,
                        "action": "retry the request, or simplify the prompt",
                    }
                },
            )
        parsed = await asyncio.to_thread(_parse_full, text)
        # Real usage for opencode's 490.9K (47%) · $59.11 display — was 0 (vide)
        prompt_tokens = await asyncio.to_thread(_token_count, tok, prompt)
        completion_tokens = await asyncio.to_thread(_token_count, tok, text)
        message: dict = {"role": "assistant"}
        if parsed["reasoning_content"]:
            # Standard `@ai-sdk/openai-compatible` interleaved-reasoning field —
            # same convention already handled for DeepSeek's thinking mode.
            message["reasoning_content"] = parsed["reasoning_content"]
        if parsed["tool_calls"]:
            message["content"] = parsed["content"] or None
            message["tool_calls"] = parsed["tool_calls"]
            finish_reason = "tool_calls"
        else:
            # A turn that put everything in reasoning_content and produced no
            # answer has nothing to answer with: copying the reasoning here is
            # what made the thinking reappear verbatim as the final answer. The
            # reasoning stays in its own field and content stays a non-null
            # empty string, which is what keeps the turn visible in the TUI
            # (OpenCode creates a text part on non-null content; with no part
            # at all the turn vanishes and gets retried forever, upstream
            # issue #37073).
            message["content"] = parsed["content"]
            finish_reason = "stop"
        return {
            "id": "chatcmpl-openvino",
            "object": "chat.completion",
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            # Execution facts instead of guesswork: which device really served the
            # request, the prompt prefill time (generate start -> first token), and
            # the decode rate. Model LOAD time is not in here: the worker reports it
            # separately. A silent GPU -> CPU fallback shows up here.
            "metrics": _metrics_from_result(run.result, model),
        }
    # Streaming reuses the run started above (same worker, same lock): client
    # disconnect sets a shared cancel event so the worker returns
    # `StreamingStatus.CANCEL` on the next chunk and releases the lock quickly.
    # If disconnect happens during prefill (before the first chunk, when no
    # streamer callback can run yet), the parent kills the worker subprocess after
    # a short grace period and lazily respawns it on the next request.
    q = run.events
    response_id = "chatcmpl-openvino"
    created = int(time.time())

    def gen():
        tool_call_seen = False
        content_seen = False
        reasoning_parts: list[str] = []
        tool_call_index = 0
        last_keepalive = time.monotonic()
        while True:
            # Bounded wait instead of a blocking get(): while the worker loads the
            # model and prefills a long prompt, no token exists yet, and a silent
            # connection is indistinguishable from a hang in the client UI. Emit a
            # standard SSE comment (`: keepalive`) so the client knows it is alive.
            try:
                event = q.get(timeout=1.0)
            except queue.Empty:
                if time.monotonic() - last_keepalive >= CONFIG.heartbeat_seconds:
                    last_keepalive = time.monotonic()
                    yield ": keepalive\n\n"
                continue
            if event is None:
                break
            if event["type"] == "content":
                content_seen = True
                delta = {"content": event["text"]}
            elif event["type"] == "reasoning":
                # Standard `@ai-sdk/openai-compatible` interleaved-reasoning
                # field — same convention already handled for DeepSeek.
                reasoning_parts.append(event["text"])
                delta = {"reasoning_content": event["text"]}
            else:  # tool_call — buffered whole, emitted as one complete delta
                tool_call_seen = True
                delta = {
                    "tool_calls": [
                        {
                            "index": tool_call_index,
                            "id": f"call_{uuid.uuid4().hex[:24]}",
                            "type": "function",
                            "function": {
                                "name": event["name"],
                                "arguments": json.dumps(event["arguments"]),
                            },
                        }
                    ]
                }
                tool_call_index += 1
            yield (
                "data: "
                + json.dumps(
                    {
                        "id": response_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [
                            {"index": 0, "delta": delta, "finish_reason": None}
                        ],
                    }
                )
                + "\n\n"
            )
        if not content_seen and not tool_call_seen and reasoning_parts:
            # A turn that put everything in reasoning_content and emitted no
            # real content has NOTHING to answer: the model thought and stopped.
            # Re-emitting the reasoning here is what used to make the thinking
            # reappear verbatim as the final answer, so it is deliberately not
            # done. What is still needed is a non-null content delta: OpenCode
            # only creates a visible text part on one (`text-start` fires on
            # non-null content), and a turn with no text part at all vanishes
            # in the TUI and gets retried forever (upstream issue #37073).
            # An empty delta satisfies both: the turn stays visible, no
            # information is duplicated, the reasoning remains in its channel.
            yield (
                "data: "
                + json.dumps(
                    {
                        "id": response_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": ""},
                                "finish_reason": None,
                            }
                        ],
                    }
                )
                + "\n\n"
            )
        if run.result["error"] and not content_seen and not tool_call_seen:
            err = run.result["error"]
            yield (
                "data: "
                + json.dumps(
                    {
                        "id": response_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "content": (
                                        f"⚠️ {err['code']}: {err['message']}"
                                        if isinstance(err, dict)
                                        else "⚠️ generation error"
                                    )
                                },
                                "finish_reason": None,
                            }
                        ],
                    }
                )
                + "\n\n"
            )
            content_seen = True
        completion = str(run.result["completion"])
        logger.info(
            "STREAM summary model=%s content_chars=%d reasoning_chars=%d tool_calls=%d "
            "finish=%s completion_tokens=%s prefill_ms=%s total_ms=%s",
            model,
            len(completion),
            sum(len(p) for p in reasoning_parts),
            tool_call_index,
            run.result["finish_reason"],
            run.result.get("completion_tokens"),
            run.result.get("prefill_ms"),
            run.result.get("total_ms"),
        )
        logger.info("STREAM content head=%r", completion[:300])
        prompt_tokens = _token_count(tok, prompt)
        completion_tokens = _token_count(tok, completion)
        final_finish_reason = str(
            run.result["finish_reason"] or ("tool_calls" if tool_call_seen else "stop")
        )
        yield (
            "data: "
            + json.dumps(
                {
                    "id": response_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {},
                            "finish_reason": final_finish_reason,
                        }
                    ],
                }
            )
            + "\n\n"
        )
        # OpenAI-compatible streaming usage: a final empty-choices chunk.
        # OpenCode consumes this event to render the live context indicator (xK (y%) · $…).
        yield (
            "data: "
            + json.dumps(
                {
                    "id": response_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                    },
                    # Same execution facts as the non-streaming path: real device,
                    # prompt prefill versus decode, and the decode rate. Model load
                    # is not counted here — this request's keepalives cover it.
                    "metrics": {
                        "device": _effective_device(model),
                        "prefill_ms": run.result.get("prefill_ms"),
                        "total_ms": run.result.get("total_ms"),
                        "completion_tokens": run.result.get("completion_tokens"),
                        "tokens_per_s": run.result.get("tokens_per_s"),
                    },
                }
            )
            + "\n\n"
        )
        yield "data: [DONE]\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


def main() -> None:
    import uvicorn

    # Bind address resolved per process (OPENVINO_BIND_HOST / OPENVINO_BIND_PORT)
    # so a second instance can run on the same machine. That is what lets a change
    # be verified without touching the installed systemd service.
    logger.info(
        "Binding %s:%s (OPENVINO_BIND_HOST / OPENVINO_BIND_PORT override)",
        CONFIG.bind_host,
        CONFIG.bind_port,
    )
    uvicorn.run(
        app,
        host=CONFIG.bind_host,
        port=CONFIG.bind_port,
        log_level=CONFIG.log_level.lower(),
    )


if __name__ == "__main__":
    main()
