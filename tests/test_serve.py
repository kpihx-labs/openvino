import json
import queue
import threading
from dataclasses import replace

import httpx
import pytest

from k_openvino import serve


class FakeTensor:
    """Minimal stand-in for an OpenVINO tensor: serve reads ``.data``."""

    def __init__(self, data):
        self.data = data


class FakeTokenizedInputs:
    """`openvino_genai.TokenizedInputs` exposes ``input_ids`` as a tensor.

    ``serve._token_count`` must read ``input_ids.data``: on the real engine,
    ``numpy.asarray()`` on the tensor object itself yields a 0-d object array of
    size 1, which would disable the 413 guard while looking healthy.
    """

    def __init__(self, ids):
        self.input_ids = FakeTensor(ids)


class FakeTokenizer:
    # The real `openvino_genai.Tokenizer` exposes its chat template as a string
    # property, and serve reads it to decide whether the template understands
    # `enable_thinking`. A fake without it would silently test the wrong branch.
    chat_template = "{% if enable_thinking %}...{% endif %}"

    def apply_chat_template(
        self,
        messages,
        *,
        add_generation_prompt,
        tools=None,
        extra_context=None,
    ):
        assert messages == [{"role": "user", "content": "Hi"}]
        assert tools is None
        assert add_generation_prompt
        assert extra_context == {"enable_thinking": True}
        return "prompt"

    def encode(self, text):
        return FakeTokenizedInputs(list(range(len(text))))


class FakeAliveProcess:
    def __init__(self, *, alive=True, exitcode=None):
        self._alive = alive
        self.exitcode = exitcode

    def is_alive(self):
        return self._alive


class FakeWorkerCommandQueue:
    def __init__(self, event_q, messages):
        self.event_q = event_q
        self.messages = messages

    def put(self, payload):
        if payload.get("kind") != "generate":
            return
        for msg in self.messages:
            self.event_q.put(msg)


def make_fake_stream_worker(messages, *, alive=True):
    event_q = queue.Queue()
    # Fakes duck-type the real multiprocessing Process/Queue/Event interface —
    # same typeshed-vs-runtime gap as serve.py's own `ctx.Process` comment.
    return serve._StreamWorkerState(
        model="qwen3-4b",
        process=FakeAliveProcess(alive=alive, exitcode=None if alive else -9),  # type: ignore[arg-type]
        cmd_q=FakeWorkerCommandQueue(event_q, messages),  # type: ignore[arg-type]
        event_q=event_q,  # type: ignore[arg-type]
        cancel_event=threading.Event(),  # type: ignore[arg-type]
    )


@pytest.mark.asyncio
async def test_stream_includes_final_usage(monkeypatch):
    tokenizer = FakeTokenizer()
    monkeypatch.setattr(
        serve, "_discover_models", lambda: {"qwen3-4b": {"ir": "unused"}}
    )
    monkeypatch.setattr(serve, "_get_tokenizer", lambda model: tokenizer)
    monkeypatch.setattr(
        serve,
        "_ensure_stream_worker",
        lambda model: make_fake_stream_worker(
            [
                {"kind": "event", "event": {"type": "content", "text": "hello"}},
                {"kind": "event", "event": {"type": "content", "text": " world"}},
                {
                    "kind": "done",
                    "completion": "hello world",
                    "finish_reason": "stop",
                    "cancelled": False,
                },
            ]
        ),
    )

    transport = httpx.ASGITransport(app=serve.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/v1/chat/completions",
            json={
                "model": "qwen3-4b",
                "messages": [{"role": "user", "content": "Hi"}],
                "stream": True,
            },
        )

    events = [
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    assert response.status_code == 200
    assert events[-1]["choices"] == []
    assert events[-1]["usage"] == {
        "prompt_tokens": 6,
        "completion_tokens": 11,
        "total_tokens": 17,
    }


def test_parse_full_plain_content():
    parsed = serve._parse_full("Hello, world!")
    assert parsed == {
        "reasoning_content": "",
        "content": "Hello, world!",
        "tool_calls": [],
    }


def test_parse_full_reasoning_then_content():
    parsed = serve._parse_full("<think>I should just say hi.</think>\n\nHi there!")
    assert parsed["reasoning_content"] == "I should just say hi."
    assert parsed["content"] == "Hi there!"
    assert parsed["tool_calls"] == []


def test_parse_full_tool_call():
    text = '<think>Need to list files.</think>\n<tool_call>\n{"name": "bash", "arguments": {"command": "ls /tmp"}}\n</tool_call>'
    parsed = serve._parse_full(text)
    assert parsed["reasoning_content"] == "Need to list files."
    assert parsed["content"] == ""
    assert len(parsed["tool_calls"]) == 1
    call = parsed["tool_calls"][0]
    assert call["type"] == "function"
    assert call["function"]["name"] == "bash"
    assert json.loads(call["function"]["arguments"]) == {"command": "ls /tmp"}
    assert call["id"].startswith("call_")


def test_parse_full_multiple_tool_calls():
    text = (
        '<tool_call>{"name": "a", "arguments": {}}</tool_call>'
        '<tool_call>{"name": "b", "arguments": {"x": 1}}</tool_call>'
    )
    parsed = serve._parse_full(text)
    assert [c["function"]["name"] for c in parsed["tool_calls"]] == ["a", "b"]


def test_parse_full_malformed_tool_call_dropped():
    text = "<tool_call>{not valid json}</tool_call>trailing text"
    parsed = serve._parse_full(text)
    assert parsed["tool_calls"] == []
    assert parsed["content"] == "trailing text"


def test_stream_parser_handles_tag_split_across_feeds():
    """A tag split mid-token across streamer callbacks must still be detected —
    this is the exact scenario the buffering/lookback logic exists to handle."""
    parser = serve._StreamParser()
    events = []
    for chunk in ["<thi", "nk>Reasoning", " here</th", "ink>Answer"]:
        events.extend(parser.feed(chunk))
    events.extend(parser.finalize())
    reasoning = "".join(e["text"] for e in events if e["type"] == "reasoning")
    content = "".join(e["text"] for e in events if e["type"] == "content")
    assert reasoning == "Reasoning here"
    assert content == "Answer"


def test_stream_parser_tool_call_split_across_feeds():
    parser = serve._StreamParser()
    events = []
    for chunk in [
        "<tool_call>",
        '{"name": "bash",',
        ' "arguments": {}}',
        "</tool_call>",
    ]:
        events.extend(parser.feed(chunk))
    events.extend(parser.finalize())
    tool_events = [e for e in events if e["type"] == "tool_call"]
    assert len(tool_events) == 1
    assert tool_events[0]["name"] == "bash"


def test_stream_parser_gemma_call_and_thinking():
    """Verify Gemma 4 syntax: thought channel and call:name{args} are properly parsed."""
    parser = serve._StreamParser()
    chunks = [
        "thought\nThinking Process:\n",
        "1. Need to call tool.\n",
        "8. Final Action: call:exa{",
        'command: "exa answer \\"Arsène Tchema\\""',
        "}",
    ]
    events = []
    for chunk in chunks:
        events.extend(parser.feed(chunk))
    events.extend(parser.finalize())
    reasoning = [e for e in events if e["type"] == "reasoning"]
    tool_calls = [e for e in events if e["type"] == "tool_call"]
    assert len(reasoning) >= 1
    assert len(tool_calls) == 1
    assert tool_calls[0]["name"] == "exa"
    assert tool_calls[0]["arguments"] == {"command": 'exa answer "Arsène Tchema"'}
    joined = "".join(e["text"] for e in reasoning)
    assert "thinking process" not in joined.lower()
    assert joined.startswith("1. Need to call tool.")


def test_thinking_header_stripper_is_prefix_safe():
    """The marker is spread over several tokens: no prefix of it may be reported
    as emittable before we know which marker form it is (the old eager flush
    leaked `Thinking` then ` Process:` into the reasoning)."""
    emitted = ""
    buf = ""
    for ch in "thought\nThinking Process:\n\n1. Analyze":
        buf += ch
        remaining, decided = serve._strip_leading_thinking_header(buf)
        if decided:
            emitted += remaining
            buf = ""
    assert emitted == "1. Analyze"
    assert serve._strip_leading_thinking_header("thought") == ("", False)
    assert serve._strip_leading_thinking_header("thought\nThinking") == ("", False)


def test_thinking_header_stripper_forms():
    cases = {
        "thought\nThinking Process:\n\n1. x": "1. x",
        "thought\nThinking Process:\n1. x": "1. x",
        "thought\nHere we go": "Here we go",
        "Thinking Process:\nthe rest": "the rest",
    }
    for given, expected in cases.items():
        assert serve._strip_leading_thinking_header(given) == (expected, True)
    # Ambiguous prefixes stay buffered: "thought\n" could still become
    # "thought\nThinking Process:", so it must never be emitted yet.
    assert serve._strip_leading_thinking_header("thought") == ("", False)
    assert serve._strip_leading_thinking_header("thought\n") == ("", False)
    assert serve._strip_leading_thinking_header("hello") == ("hello", True)


def test_bare_thought_header_is_consumed_not_emitted():
    """A bare `thought` marker opening a block must disappear from the
    reasoning, and the block must stream before the stream ends."""
    parser = serve._StreamParser()
    events = []
    for chunk in ["thought", "\n", "Thinking", " Process", ":\n", "real reasoning"]:
        events.extend(parser.feed(chunk))
    events.extend(parser.finalize())
    reasoning = "".join(e["text"] for e in events if e["type"] == "reasoning")
    assert reasoning == "real reasoning"


@pytest.mark.asyncio
async def test_reasoning_only_response_does_not_duplicate_into_content(monkeypatch):
    """A turn that thinks and never answers must NOT replay its reasoning as
    the final answer: `content` stays empty (non-null), reasoning stays in
    `reasoning_content`. Replaying it is what made the thinking show up twice,
    the second time as the answer, in OpenCode.

    The non-streaming path now consumes the SAME worker run as the streaming
    path, so the worker (not a parent-side pipeline) is what gets faked.
    """
    tokenizer = FakeTokenizer()
    monkeypatch.setattr(
        serve, "_discover_models", lambda: {"qwen3-4b": {"ir": "unused"}}
    )
    monkeypatch.setattr(serve, "_get_tokenizer", lambda model: tokenizer)
    monkeypatch.setattr(
        serve,
        "_ensure_stream_worker",
        lambda model: make_fake_stream_worker(
            [
                {
                    "kind": "done",
                    "completion": (
                        "<think>I thought about it but never concluded "
                        "anything concrete.</think>"
                    ),
                    "finish_reason": "stop",
                    "cancelled": False,
                },
            ]
        ),
    )

    transport = httpx.ASGITransport(app=serve.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/v1/chat/completions",
            json={
                "model": "qwen3-4b",
                "messages": [{"role": "user", "content": "Hi"}],
                "stream": False,
            },
        )

    body = response.json()
    message = body["choices"][0]["message"]
    assert message["reasoning_content"] == (
        "I thought about it but never concluded anything concrete."
    )
    assert message["content"] == ""
    assert message["content"] != message["reasoning_content"]


@pytest.mark.asyncio
async def test_stream_tool_call_stops_generation_early(monkeypatch):
    tokenizer = FakeTokenizer()
    monkeypatch.setattr(
        serve, "_discover_models", lambda: {"qwen3-4b": {"ir": "unused"}}
    )
    monkeypatch.setattr(serve, "_get_tokenizer", lambda model: tokenizer)
    monkeypatch.setattr(
        serve,
        "_ensure_stream_worker",
        lambda model: make_fake_stream_worker(
            [
                {
                    "kind": "event",
                    "event": {
                        "type": "tool_call",
                        "name": "read",
                        "arguments": {"filePath": "/tmp/x"},
                    },
                },
                {
                    "kind": "done",
                    "completion": "",
                    "finish_reason": "tool_calls",
                    "cancelled": False,
                },
            ]
        ),
    )

    transport = httpx.ASGITransport(app=serve.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/v1/chat/completions",
            json={
                "model": "qwen3-4b",
                "messages": [{"role": "user", "content": "Hi"}],
                "stream": True,
            },
        )

    events = [
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    tool_call_events = [
        e
        for e in events
        if e.get("choices") and e["choices"][0]["delta"].get("tool_calls")
    ]
    content_events = [
        e
        for e in events
        if e.get("choices") and e["choices"][0]["delta"].get("content")
    ]
    assert len(tool_call_events) == 1
    assert content_events == []
    assert (
        tool_call_events[0]["choices"][0]["delta"]["tool_calls"][0]["function"]["name"]
        == "read"
    )
    assert events[-2]["choices"][0]["finish_reason"] == "tool_calls"


class FakeDisconnectRequest:
    async def is_disconnected(self):
        return True


@pytest.mark.asyncio
async def test_watch_disconnect_cancels_then_terminates_worker(monkeypatch):
    state = make_fake_stream_worker([])
    calls = []
    monkeypatch.setattr(
        serve,
        "CONFIG",
        replace(serve.CONFIG, stream_cancel_grace_seconds=0.0),
    )
    monkeypatch.setattr(
        serve,
        "_force_terminate_stream_worker_if_same",
        lambda current: calls.append(current),
    )
    await serve._watch_disconnect(
        FakeDisconnectRequest(),  # type: ignore[arg-type]
        state,
        threading.Event(),
    )
    assert state.cancel_event.is_set()
    assert calls == [state]


# ---------------------------------------------------------------------------
# Per-model overrides (`server.overrides.json` living inside the model dir)
# ---------------------------------------------------------------------------


def test_read_model_overrides_reads_json_object(tmp_path):
    (tmp_path / serve.CONFIG.override_filename).write_text(
        '{"enable_thinking": false, "max_context": 4096}'
    )
    assert serve._read_model_overrides(tmp_path) == {
        "enable_thinking": False,
        "max_context": 4096,
    }


def test_read_model_overrides_tolerates_missing_and_malformed(tmp_path):
    """A bad override file must never break model discovery — just be ignored."""
    # Absent file -> defaults
    assert serve._read_model_overrides(tmp_path) == {}
    # Malformed JSON -> defaults
    override = tmp_path / serve.CONFIG.override_filename
    override.write_text("{not: valid json")
    assert serve._read_model_overrides(tmp_path) == {}
    # Valid JSON but not an object -> defaults
    override.write_text('["not", "an", "object"]')
    assert serve._read_model_overrides(tmp_path) == {}


def _write_fake_model(root, name, *, declared_ctx=131072, override=None):
    """Create a minimal LLM-layout model dir that _discover_models will accept."""
    model_dir = root / name
    model_dir.mkdir(parents=True)
    (model_dir / "openvino_model.xml").write_text("<net/>")
    (model_dir / "openvino_model.bin").write_text("weights")
    (model_dir / "config.json").write_text(
        json.dumps({"max_position_embeddings": declared_ctx})
    )
    if override is not None:
        (model_dir / serve.CONFIG.override_filename).write_text(json.dumps(override))
    return model_dir


def test_discover_models_applies_per_model_override(monkeypatch, tmp_path):
    """The override file wins over the global defaults, per model only."""
    _write_fake_model(
        tmp_path,
        "overridden",
        declared_ctx=131072,
        override={
            "enable_thinking": False,
            "max_context": 4096,
            "default_output_tokens": 512,
        },
    )
    _write_fake_model(tmp_path, "untouched", declared_ctx=131072)
    monkeypatch.setattr(serve, "MODELS_DIR", tmp_path)

    models = serve._discover_models()

    # Overridden model: the file's values win over every global default.
    assert models["overridden"]["context_length"] == 4096
    assert models["overridden"]["max_output_tokens"] == 512
    assert models["overridden"]["overrides"]["enable_thinking"] is False

    # Untouched model: global defaults still apply (min of declared and cap).
    assert models["untouched"]["context_length"] == serve.CONFIG.max_context
    assert (
        models["untouched"]["max_output_tokens"] == serve.CONFIG.default_output_tokens
    )
    assert models["untouched"]["overrides"] == {}


def test_override_cannot_exceed_what_the_model_declares(monkeypatch, tmp_path):
    """An override may lower the context, never inflate it past the model's own."""
    _write_fake_model(
        tmp_path, "small", declared_ctx=2048, override={"max_context": 999999}
    )
    monkeypatch.setattr(serve, "MODELS_DIR", tmp_path)
    assert serve._discover_models()["small"]["context_length"] == 2048


def test_effective_device_prefers_recorded_runtime_value(monkeypatch):
    """A silent GPU -> CPU fallback must be reportable to clients."""
    monkeypatch.setitem(serve._pipeline_devices, "qwen3-4b", "CPU")
    assert serve._effective_device("qwen3-4b") == "CPU"


# ---------------------------------------------------------------------------
# Context-length guard (413) and dead-worker detection
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_oversized_prompt_is_rejected_with_413(monkeypatch):
    """Advertised max_input_tokens is now enforced, not just published."""
    tokenizer = FakeTokenizer()  # encode() -> one token per character ("prompt") = 6
    monkeypatch.setattr(
        serve,
        "_discover_models",
        lambda: {"qwen3-4b": {"ir": "unused", "context_length": 3}},
    )
    monkeypatch.setattr(serve, "_get_tokenizer", lambda model: tokenizer)

    transport = httpx.ASGITransport(app=serve.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/v1/chat/completions",
            json={
                "model": "qwen3-4b",
                "messages": [{"role": "user", "content": "Hi"}],
            },
        )

    assert response.status_code == 413
    error = response.json()["error"]
    assert error["type"] == "context_length_exceeded"
    assert error["prompt_tokens"] == 6
    assert error["context_limit"] == 3
    assert "compact" in error["action"]


@pytest.mark.asyncio
async def test_dead_worker_surfaces_error_instead_of_hanging(monkeypatch):
    """Regression guard for the silent infinite wait: a worker that dies without
    sending `done`/`error` must produce a visible error, not an eternal stream."""
    tokenizer = FakeTokenizer()
    monkeypatch.setattr(
        serve, "_discover_models", lambda: {"qwen3-4b": {"ir": "unused"}}
    )
    monkeypatch.setattr(serve, "_get_tokenizer", lambda model: tokenizer)
    monkeypatch.setattr(
        serve,
        "_ensure_stream_worker",
        lambda model: make_fake_stream_worker([], alive=False),
    )

    transport = httpx.ASGITransport(app=serve.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/v1/chat/completions",
            json={
                "model": "qwen3-4b",
                "messages": [{"role": "user", "content": "Hi"}],
                "stream": True,
            },
        )

    assert response.status_code == 200
    assert "WorkerDied" in response.text
    # The stream must terminate cleanly rather than being cut mid-flight.
    assert response.text.rstrip().endswith("data: [DONE]")


@pytest.mark.asyncio
async def test_non_streaming_never_builds_a_pipeline_in_the_parent(monkeypatch):
    """Single-owner guard: the model lives ONLY in the worker subprocess.

    Both response shapes are driven by the same worker run, so `_build_pipeline`
    must never execute inside the server process. Previously the non-streaming
    path called `_load` and built a second pipeline in the parent, which doubled
    the resident memory (a 26G peak for a ~10G model on a 30G machine).
    """
    tokenizer = FakeTokenizer()
    monkeypatch.setattr(
        serve, "_discover_models", lambda: {"qwen3-4b": {"ir": "unused"}}
    )
    monkeypatch.setattr(serve, "_get_tokenizer", lambda model: tokenizer)
    monkeypatch.setattr(
        serve,
        "_ensure_stream_worker",
        lambda model: make_fake_stream_worker(
            [
                {
                    "kind": "done",
                    "completion": "hello",
                    "finish_reason": "stop",
                    "cancelled": False,
                    "prefill_ms": 11,
                    "total_ms": 22,
                    "completion_tokens": 2,
                    "tokens_per_s": 3.5,
                },
            ]
        ),
    )

    def _forbidden(*args, **kwargs):
        raise AssertionError("the parent process must never build a pipeline")

    monkeypatch.setattr(serve, "_build_pipeline", _forbidden)

    transport = httpx.ASGITransport(app=serve.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/v1/chat/completions",
            json={
                "model": "qwen3-4b",
                "messages": [{"role": "user", "content": "Hi"}],
                "stream": False,
            },
        )

    body = response.json()
    assert response.status_code == 200
    assert body["choices"][0]["message"]["content"] == "hello"
    # Metrics come from the worker now, not from parent-side timing probes.
    assert body["metrics"]["prefill_ms"] == 11
    assert body["metrics"]["tokens_per_s"] == 3.5


@pytest.mark.asyncio
async def test_unsupported_modality_is_refused_not_dropped(monkeypatch):
    """A part we cannot deliver must produce an explicit 400, never a silent drop.

    Measured live before this rule: a video and an audio part were discarded, the
    prompt carried only the text (20 and 22 tokens) and the model answered that it
    had received nothing, so the caller had no way to know.
    """
    tokenizer = FakeTokenizer()
    monkeypatch.setattr(
        serve,
        "_discover_models",
        lambda: {"qwen3-4b": {"ir": "unused", "kind": "llm"}},
    )
    monkeypatch.setattr(serve, "_get_tokenizer", lambda model: tokenizer)

    transport = httpx.ASGITransport(app=serve.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/v1/chat/completions",
            json={
                "model": "qwen3-4b",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "what is this?"},
                            {
                                "type": "video_url",
                                "video_url": {"url": "file:///a.mp4"},
                            },
                        ],
                    }
                ],
            },
        )

    assert response.status_code == 400
    error = response.json()["error"]
    assert error["type"] == "unsupported_modality"
    assert error["unsupported_parts"] == ["video_url"]
    assert error["unsupported_families"] == ["video"]
    assert error["supported_media"] == []
    assert "refused rather than silently stripped" in error["message"]


@pytest.mark.asyncio
async def test_image_on_a_text_only_model_is_refused(monkeypatch):
    tokenizer = FakeTokenizer()
    monkeypatch.setattr(
        serve,
        "_discover_models",
        lambda: {"qwen3-4b": {"ir": "unused", "kind": "llm"}},
    )
    monkeypatch.setattr(serve, "_get_tokenizer", lambda model: tokenizer)

    transport = httpx.ASGITransport(app=serve.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/v1/chat/completions",
            json={
                "model": "qwen3-4b",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "describe"},
                            {
                                "type": "image_url",
                                "image_url": {"url": "file:///a.png"},
                            },
                        ],
                    }
                ],
            },
        )

    assert response.status_code == 400
    assert response.json()["error"]["unsupported_parts"] == ["image_url"]


@pytest.mark.asyncio
async def test_stalled_worker_is_released_and_reported(monkeypatch):
    """A worker ALIVE but stuck must not hold the generation lock forever.

    Live symptom before this rule: the worker never returned from the device call,
    the bridge spun on an empty queue, the lock stayed held, and the server went
    mute (even a tiny control request expired instead of answering 429).
    """
    dataclasses_import = __import__("dataclasses")
    fast = dataclasses_import.replace(serve.CONFIG, worker_stall_seconds=0.3)
    monkeypatch.setattr(serve, "CONFIG", fast)

    tokenizer = FakeTokenizer()
    monkeypatch.setattr(
        serve, "_discover_models", lambda: {"qwen3-4b": {"ir": "unused"}}
    )
    monkeypatch.setattr(serve, "_get_tokenizer", lambda model: tokenizer)
    # alive=True and no messages: alive, silent, never terminal.
    monkeypatch.setattr(
        serve,
        "_ensure_stream_worker",
        lambda model: make_fake_stream_worker([], alive=True),
    )

    transport = httpx.ASGITransport(app=serve.app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://test", timeout=30
    ) as client:
        response = await client.post(
            "/v1/chat/completions",
            json={
                "model": "qwen3-4b",
                "messages": [{"role": "user", "content": "Hi"}],
                "stream": False,
            },
        )

    assert response.status_code == 502
    error = response.json()["error"]
    assert error["type"] == "WorkerStalled"
    assert "no progress" in error["message"]
    # The decisive part: the lock must be free again, not held by the stalled run.
    assert serve._gen_lock.acquire(blocking=False) is True
    serve._gen_lock.release()


@pytest.mark.asyncio
async def test_empty_completion_is_an_error_not_an_empty_answer(monkeypatch):
    """A 0-token completion must be reported, never returned as a success.

    Measured on this setup: some requests finish with zero tokens after a ~2s
    prefill, and returning that silently is what makes a caller conclude the
    model is broken instead of being told what happened.
    """
    tokenizer = FakeTokenizer()
    monkeypatch.setattr(
        serve, "_discover_models", lambda: {"qwen3-4b": {"ir": "unused"}}
    )
    monkeypatch.setattr(serve, "_get_tokenizer", lambda model: tokenizer)
    monkeypatch.setattr(
        serve,
        "_ensure_stream_worker",
        lambda model: make_fake_stream_worker(
            [
                {
                    "kind": "done",
                    "completion": "",
                    "finish_reason": "stop",
                    "cancelled": False,
                    "completion_tokens": 0,
                    "prefill_ms": 2000,
                }
            ]
        ),
    )

    transport = httpx.ASGITransport(app=serve.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/v1/chat/completions",
            json={
                "model": "qwen3-4b",
                "messages": [{"role": "user", "content": "Hi"}],
                "stream": False,
            },
        )

    assert response.status_code == 502
    error = response.json()["error"]
    assert error["type"] == "empty_completion"
    assert "generated nothing" in error["message"]


@pytest.mark.asyncio
async def test_unloadable_image_is_refused(monkeypatch):
    """An image that cannot be loaded must fail loudly.

    The chat template emits one `<|image|>` marker per image part and GenAI binds
    those markers to tensors by position, so silently dropping an image leaves an
    orphan marker and shifts the binding of every image after it.
    """
    tokenizer = FakeTokenizer()
    monkeypatch.setattr(
        serve,
        "_discover_models",
        lambda: {"gemma-x": {"ir": "unused", "kind": "vlm"}},
    )
    monkeypatch.setattr(serve, "_get_tokenizer", lambda model: tokenizer)

    transport = httpx.ASGITransport(app=serve.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/v1/chat/completions",
            json={
                "model": "gemma-x",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "describe"},
                            {
                                "type": "image_url",
                                "image_url": {"url": "file:///no/such/image.png"},
                            },
                        ],
                    }
                ],
            },
        )

    assert response.status_code == 400
    error = response.json()["error"]
    assert error["type"] == "unloadable_image"
    assert error["failures"] and "no such file" in error["failures"][0]
    assert "misaligned" in error["message"]


@pytest.mark.asyncio
async def test_stream_emits_metrics_block(monkeypatch):
    """Device and timing facts travel with the stream so a client is never blind."""
    tokenizer = FakeTokenizer()
    monkeypatch.setattr(
        serve, "_discover_models", lambda: {"qwen3-4b": {"ir": "unused"}}
    )
    monkeypatch.setattr(serve, "_get_tokenizer", lambda model: tokenizer)
    monkeypatch.setattr(
        serve,
        "_ensure_stream_worker",
        lambda model: make_fake_stream_worker(
            [
                {"kind": "event", "event": {"type": "content", "text": "hi"}},
                {
                    "kind": "done",
                    "completion": "hi",
                    "finish_reason": "stop",
                    "cancelled": False,
                    "prefill_ms": 123,
                    "total_ms": 456,
                    "completion_tokens": 1,
                    "tokens_per_s": 12.5,
                },
            ]
        ),
    )

    transport = httpx.ASGITransport(app=serve.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/v1/chat/completions",
            json={
                "model": "qwen3-4b",
                "messages": [{"role": "user", "content": "Hi"}],
                "stream": True,
            },
        )

    events = [
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    metrics = events[-1]["metrics"]
    assert metrics["device"] == "GPU"
    assert metrics["prefill_ms"] == 123
    assert metrics["tokens_per_s"] == 12.5


# ---------------------------------------------------------------------------
# /v1/unload now pilots the worker (it owns the only model copy)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_unload_shuts_the_worker_down(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(serve, "_loaded_model_name", lambda: "qwen3-4b")
    monkeypatch.setattr(
        serve, "_shutdown_stream_worker", lambda: calls.append("shutdown")
    )

    transport = httpx.ASGITransport(app=serve.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/v1/unload", json={})

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "unloaded": "qwen3-4b"}
    assert calls == ["shutdown"]


@pytest.mark.asyncio
async def test_unload_rejects_a_model_that_is_not_loaded(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(serve, "_loaded_model_name", lambda: "qwen3-4b")
    monkeypatch.setattr(
        serve, "_shutdown_stream_worker", lambda: calls.append("shutdown")
    )

    transport = httpx.ASGITransport(app=serve.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/v1/unload", json={"model": "gemma-4-12b-it"})

    assert response.status_code == 404
    # A mismatch must never tear anything down.
    assert calls == []


@pytest.mark.asyncio
async def test_unload_is_a_noop_when_nothing_is_loaded(monkeypatch):
    monkeypatch.setattr(serve, "_loaded_model_name", lambda: None)

    transport = httpx.ASGITransport(app=serve.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/v1/unload", json={})

    assert response.status_code == 200
    assert response.json()["unloaded"] is None
