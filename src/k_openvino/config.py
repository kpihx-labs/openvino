"""
config.py — Canonical KpihX configuration for openvino
=============================================================
Minimal, dependency-light config. No YAML loader, no ConfigManager
singleton — runtime values are plain constants or a frozen dataclass
declared directly here.

Secrets in .env (none required for local openvino), metadata in pyproject.toml.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv  # python-dotenv

# ---------------------------------------------------------------------------
# Secrets — .env for local dev, process env for prod (none required here)
# ---------------------------------------------------------------------------
_PKG_DIR = Path(__file__).parent
_DOT_ENV = _PKG_DIR / ".env"
load_dotenv(_DOT_ENV, override=False)

REQUIRED_SECRETS: list[str] = []


class SecretsUnavailableError(RuntimeError):
    """Raised when a required secret cannot be resolved."""


def get_secret(name: str, *, required: bool = True) -> str:
    value = os.environ.get(name)
    if value:
        return value
    if required:
        raise SecretsUnavailableError(
            f"Secret '{name}' not available. Set it in {_DOT_ENV}."
        )
    return ""


# ---------------------------------------------------------------------------
# Runtime config — plain frozen dataclass
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Config:
    host: str = "127.0.0.1"
    port: int = 11437
    log_level: str = "INFO"
    debug: bool = False
    max_context: int = 32768  # Central cap — IR on Intel Arc GPU unreliable above this
    # Absolute default (industry range 4K-16K) — never a ratio of max_context: real
    # providers (GPT-4o, Gemini, DeepSeek) use a flat cap independent of context size.
    default_output_tokens: int = 8192
    # Qwen3's chat template defaults to a verbose <think> chain-of-thought that
    # can burn hundreds of tokens before ever emitting a tool call — great for
    # hard reasoning, bad for a fast agent (Lite). Per-request `enable_thinking`
    # in the request body overrides this; this is only the server default.
    default_enable_thinking: bool = True
    # Sampling cut. Left at the UNRESTRICTED OpenVINO defaults on purpose: those
    # are `top_p = 1.0` and `top_k = 2^64 - 1`, i.e. no cut at all, so the engine
    # samples over the whole vocabulary exactly as it did before this was
    # configurable. A model that needs a nucleus/truncation cut declares it in its
    # own server.overrides.json (`top_p` / `top_k`), never here.
    # Measured reference for whoever re-enables a cut: with temperature > 0 and no
    # cut, gemma-4-12b-it degenerates into thousands of random multilingual tokens
    # and only stops at the token limit (2m20s observed for a single turn), while
    # `top_p = 0.95` / `top_k = 64` yields a clean answer in 1.78s.
    default_top_p: float = 1.0
    default_top_k: int = 18446744073709551615
    # Streaming requests run in a dedicated subprocess so a client disconnect can
    # kill a still-prefilling generation that Python's high-level
    # LLMPipeline.generate() API cannot otherwise interrupt.
    stream_worker_spawn_method: Literal["spawn", "fork", "forkserver"] = "spawn"
    # After a client disconnect, first ask the worker to cancel gracefully via
    # StreamingStatus.CANCEL; if it still hasn't stopped after this grace period,
    # kill the worker subprocess (covers the prefill-before-first-token case).
    stream_cancel_grace_seconds: float = 0.75
    stream_worker_shutdown_timeout_seconds: float = 2.0
    # SSE keepalive cadence: while a streaming request is waiting for its first
    # token (model load + prefill can take tens of seconds), emit a `: keepalive`
    # SSE comment every N seconds so the client knows the server is alive.
    # Without it a slow prefill is indistinguishable from a hang in the TUI.
    heartbeat_seconds: float = 10.0
    # Stall detector. A worker that never returns from the device call produces no
    # token and no terminal message, so the bridge used to wait forever while
    # holding the generation lock: the server went mute, every later request got an
    # opaque 429 or an endless wait, and every measurement after it was polluted.
    # When NO progress is seen for this long the generation is declared stalled, the
    # client gets an explicit error, the lock is released and the worker is
    # recycled. This is not a generation timeout: a legitimately long generation
    # keeps emitting tokens, and every emitted token resets the clock. Sized well
    # above the worst legitimate prefill (a 3K-token prompt costs about 21s here).
    worker_stall_seconds: float = 180.0
    # Images are downscaled so their longest side never exceeds this. On an iGPU
    # the vision encoder's activations are allocated from memory shared with the
    # SYSTEM, and a large image is enough to make an allocation fail: measured on
    # this machine, a 256x256 test image always worked while a 1576x952 screenshot
    # failed INTERMITTENTLY with CL_OUT_OF_RESOURCES / clWaitForEvents -14, and two
    # such screenshots failed every time. The upstream reports describe the same
    # failure and the same linkage to input size (openvino issues 36151, 36260).
    # A model whose processor expects a specific resolution overrides this with
    # `image_max_side` in its own server.overrides.json. Images are never upscaled,
    # and every resize is logged with both dimensions so nothing happens silently.
    image_max_side: int = 1024
    # Textual thinking markers a model may prepend to a block, compared
    # case-insensitively on the block's first characters and stripped once. The
    # chat protocol already tags reasoning through its own channel tokens, so a
    # model that ALSO writes "thought" / "Thinking Process:" in prose is
    # repeating information the client already has — and small fine-tunes do it
    # constantly. Longest form first so "thought\nThinking Process:\n" wins over
    # its own "thought\n" prefix. Never a model name: this is the shape of the
    # situation, so any model that emits these markers is covered.
    thinking_header_forms: tuple[str, ...] = (
        "thought\nthinking process:\n\n",
        "thought\nthinking process:\n",
        "thought\n",
        "thinking process:\n\n",
        "thinking process:\n",
    )
    # Per-model override file, looked up inside each model directory. Any key it
    # defines wins over the global defaults below (request body still wins over
    # both). Keeps model-specific tuning next to the model it belongs to.
    override_filename: str = "server.overrides.json"
    # Text extensions the CLI reads and concatenates into the prompt. Anything that
    # is neither text nor declared media below is REFUSED with a clear message
    # rather than ignored.
    text_extensions: tuple[str, ...] = (
        ".md",
        ".markdown",
        ".txt",
        ".rst",
        ".log",
        ".json",
        ".jsonc",
        ".yaml",
        ".yml",
        ".toml",
        ".ini",
        ".cfg",
        ".conf",
        ".csv",
        ".tsv",
        ".xml",
        ".html",
        ".css",
        ".jinja",
        ".tmpl",
        ".py",
        ".js",
        ".mjs",
        ".ts",
        ".tsx",
        ".sh",
        ".zsh",
        ".bash",
        ".c",
        ".h",
        ".cpp",
        ".hpp",
        ".java",
        ".go",
        ".rs",
        ".rb",
        ".php",
        ".sql",
        ".patch",
        ".diff",
        ".tex",
    )
    # Media extensions by family. Declared as families, not as one flat list, so
    # the code can answer two different questions: is this file media at all, and
    # does THIS model support that family. A family the model cannot see is
    # refused explicitly, never dropped silently.
    media_extensions: dict[str, tuple[str, ...]] = field(
        default_factory=lambda: {
            "image": (
                ".png",
                ".jpg",
                ".jpeg",
                ".webp",
                ".bmp",
                ".gif",
                ".tif",
                ".tiff",
            ),
            "video": (".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v"),
            "audio": (".wav", ".mp3", ".flac", ".ogg", ".oga", ".m4a", ".opus", ".aac"),
        }
    )
    # Media families a pipeline kind can actually consume. Our exported IR ships
    # tokenizer, detokenizer, text-embeddings, vision-embeddings and language-model,
    # so a VLM sees images and NOTHING else; a text-only LLM sees no media at all.
    supported_media_by_kind: dict[str, tuple[str, ...]] = field(
        default_factory=lambda: {
            "vlm": ("image",),
            "llm": (),
        }
    )

    # ---------------------------------------------------------------------
    # Weight format — explicit for EVERY pipeline kind, never inherited
    # ---------------------------------------------------------------------
    # Measured on this machine: two text models pulled one day apart ended up in
    # two different precisions (qwen3-0.6b came out bf16 with no compression,
    # qwen3-1.7b came out int8 with f16 scales) purely because the export tool's
    # own default drifted between the two runs while the CLI only ever decided a
    # format for MULTIMODAL models. An export must be reproducible and readable
    # after the fact, so the format is declared here for every kind, recorded in
    # the provenance file, and overridable per pull.
    weight_format_default: str = "int4"
    # Formats the export tool accepts. Validated before the tool is invoked so a
    # typo fails here, with a usable message, and never as an opaque tool error.
    weight_formats: tuple[str, ...] = ("fp32", "fp16", "int8", "int4")
    # Environment override for the format, same meaning as the CLI flag.
    weight_format_env: str = "OPENVINO_WEIGHT_FORMAT"

    # ---------------------------------------------------------------------
    # Export toolchain — deliberately OUTSIDE the runtime dependency set
    # ---------------------------------------------------------------------
    # Exporting a checkpoint to IR is a BUILD step whose constraints depend on
    # the architecture: optimum-intel declares a minimum and a maximum
    # `transformers` version PER ARCHITECTURE, and those windows are mutually
    # exclusive across families. Measured on this stack: `qwen3_vl` caps at
    # transformers 5.0 while `gemma4_unified` requires 5.10, so no single
    # environment can export both. Serving is a RUNTIME step and must stay
    # stable, so the two jobs live in two environments: the runtime imports no
    # `transformers` at all, and every export runs in a dedicated uv
    # environment whose pin is DERIVED from the bounds the export tool itself
    # declares for the target architecture. See `export_env.py`.
    #
    # Tool versions are pinned here rather than in `pyproject.toml` on purpose:
    # they are build inputs, not runtime dependencies, so the runtime lock must
    # not constrain them and they must not constrain the runtime lock.
    export_tool_versions: dict[str, str] = field(
        default_factory=lambda: {"optimum-intel": "2.1.0", "openvino": "2026.3.1"}
    )
    # Extra packages the export environment needs: `torch` runs the tracing
    # pass, `pillow` feeds the image processor for multimodal exports,
    # `datasets` is required by optimum-intel int4 calibration
    # (OVCalibrationDatasetBuilder.load_dataset) — without it Qwen3-VL int4
    # export fails after a full weight load with DATASETS_IMPORT_ERROR.
    export_extra_packages: tuple[str, ...] = ("torch", "pillow", "datasets")
    # Additional package indexes for the export environment, passed through as
    # `--index`. Empty by default and on purpose: measured on this machine, the
    # PyPI `torch` wheel is already in the shared uv cache, so the export pays
    # nothing to get it and the tracing pass runs on the CPU regardless. Add an
    # index here only when a specific build is genuinely required.
    export_extra_indexes: tuple[str, ...] = ()
    # Escape hatch: force the transformers spec instead of deriving it from the
    # architecture. Empty means "derive". Useful to pin on purpose or to widen a
    # window when a newer patch is known to work.
    export_transformers_spec: str = ""
    # Environment override for the spec above, so an operator can react to a new
    # architecture without editing this file.
    export_transformers_spec_env: str = "OPENVINO_EXPORT_TRANSFORMERS_SPEC"
    # Provenance written next to every exported IR. Records the architecture,
    # task, weight format, tool versions and the derived version window that
    # produced the model, so any IR can be explained later instead of guessed at.
    provenance_filename: str = "export.provenance.json"

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def bind_host(self) -> str:
        """Address the server binds to, overridable per process.

        `OPENVINO_HOST` deliberately belongs to the CLI as a *client* override
        (it may be a URL), so binding uses its own names. Without this the bind
        address was a compile-time constant, which made a second instance on the
        same machine impossible and therefore made verifying a change without
        touching the installed service impossible too.
        """
        return os.environ.get("OPENVINO_BIND_HOST", self.host).strip() or self.host

    @property
    def bind_port(self) -> int:
        """Port the server binds to, overridable per process (`OPENVINO_BIND_PORT`).

        Raises:
            ValueError: When the override is not a valid port number, so a typo
                fails here instead of binding something unexpected.
        """
        raw = os.environ.get("OPENVINO_BIND_PORT", "").strip()
        if not raw:
            return self.port
        try:
            port = int(raw)
        except ValueError as exc:
            raise ValueError(
                f"OPENVINO_BIND_PORT must be an integer, got {raw!r}"
            ) from exc
        if not 1 <= port <= 65535:
            raise ValueError(f"OPENVINO_BIND_PORT out of range: {port}")
        return port

    @property
    def home(self) -> Path:
        # Respects OPENVINO_HOME like the server, fallback to default
        return Path(
            os.environ.get("OPENVINO_HOME", str(Path.home() / ".local/share/openvino"))
        )

    @property
    def models_dir(self) -> Path:
        return self.home / "models"

    @property
    def compiled_cache_dir(self) -> Path:
        """Device compilation cache for the OpenVINO plugins.

        Without it every worker spawn recompiles the model for the target
        device. Measured on this machine: a 12B VLM on the Intel Arc iGPU costs
        about 40s per spawn, and a spawn happens on every cold request AND after
        every cancelled generation, so a chat that cancels once pays it again.
        With the cache only the first load pays the compile cost, which is what
        makes a sub-60s agent turn possible. Override per model with the
        `cache_dir` key in `server.overrides.json`.
        """
        return self.home / "cache"


CONFIG = Config()
