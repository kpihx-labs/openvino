"""
Model Source Strategy — Unified abstraction for how a model is acquired.

Clean separation: EXPORT_LOCAL (optimum-cli), PREEXPORTED_HUB (full IR on Hub),
PREEXPORTED_HUB_PARTIAL (IR + annex weights like audio_tokenizer).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path


class ModelSourceType(Enum):
    """How the model artifacts are obtained."""

    EXPORT_LOCAL = "export_local"  # optimum-cli export from PyTorch weights
    PREEXPORTED_HUB = "preexported_hub"  # Complete IR on Hub (OpenVINO/*-ov style)
    PREEXPORTED_HUB_PARTIAL = "preexported_hub_partial"  # IR + annex weights (audio_tokenizer, tokenizer, etc.)


@dataclass(frozen=True)
class ModelSource:
    """Resolved source descriptor for one model pull."""

    type: ModelSourceType
    hf_id: str
    local_name: str
    dest: Path
    # For PREEXPORTED_HUB_PARTIAL: glob patterns to accept (e.g. openvino_*, chat_template*, tokenizer*, config.json)
    allow_patterns: tuple[str, ...] | None = None
    # For EXPORT_LOCAL: export parameters
    task: str | None = None
    weight_format: str | None = None
    trust_remote_code: bool = False
    transformers_spec: str = ""


# Patterns that are NOT main model weights (allowed in PREEXPORTED_HUB_PARTIAL)
_ANNEX_PATTERNS = (
    "audio_tokenizer/**",
    "tokenizer*",
    "preprocessor*",
    "feature_extractor*",
    "image_processor*",
    "video_processor*",
    "processor*",
    "chat_template*",
    "generation_config*",
    "config.json",
    "openvino_config.json",
    "openvino_*.xml",
    "openvino_*.bin",
    "*.jinja",
    "*.json",
    "*.txt",
    "*.md",
)


def detect_source_type(siblings: list[str]) -> ModelSourceType:
    """Infer source type from Hub repo file listing."""
    has_openvino_ir = any(
        s.startswith("openvino_") and s.endswith((".xml", ".bin")) for s in siblings
    )
    # Main PyTorch weights (not annex)
    has_pytorch_weights = any(
        s.endswith(".safetensors")
        and not s.startswith("audio_tokenizer/")
        and not s.startswith("tokenizer")
        and not s.startswith("preprocessor")
        and not s.startswith("feature_extractor")
        and not s.startswith("image_processor")
        and not s.startswith("video_processor")
        and not s.startswith("processor")
        for s in siblings
    )
    # Annex weights that are OK for PREEXPORTED_HUB_PARTIAL
    has_annex_weights = any(
        s.startswith("audio_tokenizer/")
        or s.startswith("tokenizer")
        and s.endswith(".safetensors")
        for s in siblings
    )

    if has_openvino_ir and not has_pytorch_weights and not has_annex_weights:
        return ModelSourceType.PREEXPORTED_HUB
    if has_openvino_ir and not has_pytorch_weights and has_annex_weights:
        return ModelSourceType.PREEXPORTED_HUB_PARTIAL
    return ModelSourceType.EXPORT_LOCAL


def resolve_source(
    *,
    hf_id: str,
    local_name: str,
    dest: Path,
    force: bool,
    source_arg: str,  # "auto" | "export" | "preexported" | "preexported-partial"
    siblings: list[str],
    # Export params
    task: str | None = None,
    weight_format: str | None = None,
    trust_remote_code: bool = False,
    transformers_spec: str = "",
    # Preexported params
    allow_patterns: str | None = None,
) -> ModelSource:
    """Resolve the ModelSource from CLI args + Hub metadata."""
    # Explicit source overrides auto-detection
    if source_arg != "auto":
        type_map = {
            "export": ModelSourceType.EXPORT_LOCAL,
            "preexported": ModelSourceType.PREEXPORTED_HUB,
            "preexported-partial": ModelSourceType.PREEXPORTED_HUB_PARTIAL,
        }
        if source_arg not in type_map:
            raise ValueError(
                f"Invalid --source: {source_arg}. Use: auto, export, preexported, preexported-partial"
            )
        source_type = type_map[source_arg]
    else:
        source_type = detect_source_type(siblings)

    # Build allow_patterns for partial
    patterns: tuple[str, ...] | None = None
    if source_type == ModelSourceType.PREEXPORTED_HUB_PARTIAL:
        if allow_patterns:
            patterns = tuple(p.strip() for p in allow_patterns.split(","))
        else:
            patterns = _ANNEX_PATTERNS

    return ModelSource(
        type=source_type,
        hf_id=hf_id,
        local_name=local_name,
        dest=dest,
        allow_patterns=patterns,
        task=task,
        weight_format=weight_format,
        trust_remote_code=trust_remote_code,
        transformers_spec=transformers_spec,
    )
