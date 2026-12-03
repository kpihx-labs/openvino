"""
Source Executors — Strategy implementations for each ModelSourceType.

Each executor is self-contained, testable, and writes unified provenance.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from pathlib import Path
from typing import ClassVar

from huggingface_hub import snapshot_download

from .config import CONFIG
from .export_env import (
    build_plan,
)
from .model_source import ModelSource, ModelSourceType


class SourceExecutor(ABC):
    """Abstract executor for a model source strategy."""

    def __init__(self, source: ModelSource):
        self.source = source

    @abstractmethod
    def execute(self) -> None:
        """Acquire the model artifacts."""

    def _write_provenance(self, export_info: dict | None = None) -> None:
        """Write unified provenance file."""
        payload = {
            "schema": "k-openvino.source.v1",
            "acquired_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "source_type": self.source.type.value,
            "hf_id": self.source.hf_id,
            "local_name": self.source.local_name,
            "allow_patterns": list(self.source.allow_patterns)
            if self.source.allow_patterns
            else None,
            "export": export_info,
        }
        prov_path = self.source.dest / CONFIG.provenance_filename
        prov_path.write_text(json.dumps(payload, indent=2))


class LocalExportExecutor(SourceExecutor):
    """Export from PyTorch weights using optimum-cli (original flow)."""

    def execute(self) -> None:
        if self.source.task is None or self.source.weight_format is None:
            raise ValueError("EXPORT_LOCAL requires task and weight_format")

        plan = build_plan(
            hf_id=self.source.hf_id,
            local_name=self.source.local_name,
            dest=self.source.dest,
            task=self.source.task,
            weight_format=self.source.weight_format,
            spec_override=self.source.transformers_spec,
            trust_remote_code=self.source.trust_remote_code,
        )

        # Ensure dest exists
        self.source.dest.mkdir(parents=True, exist_ok=True)

        # Run export (same logic as original cli.py)
        import os

        env = os.environ.copy()
        hf_cache = Path.home() / ".cache/hf-export"
        hf_cache.mkdir(parents=True, exist_ok=True)
        env["HF_HOME"] = str(hf_cache)
        export_tmp = Path.home() / ".cache/openvino-export-tmp"
        export_tmp.mkdir(parents=True, exist_ok=True)
        env["TMPDIR"] = str(export_tmp)
        env["TMP"] = str(export_tmp)
        env["TEMP"] = str(export_tmp)
        # Ensure HF_TOKEN is available
        if not env.get("HF_TOKEN"):
            token_path = Path.home() / ".cache/huggingface/token"
            if token_path.exists():
                try:
                    env["HF_TOKEN"] = token_path.read_text().strip()
                except OSError:
                    env.pop("HF_TOKEN", None)
            for src_name in ("token", "stored_tokens"):
                src = Path.home() / ".cache/huggingface" / src_name
                dst = hf_cache / src_name
                try:
                    if src.exists() and not dst.exists():
                        shutil.copy(src, dst)
                except OSError:
                    continue

        cmd = list(plan.uv_command)
        subprocess.run(cmd, check=True, env=env)

        # Write provenance
        from .export_env import resolved_versions

        resolved = resolved_versions(plan.transformers_spec)
        self._write_provenance(
            {
                "task": plan.task,
                "weight_format": plan.weight_format,
                "transformers_spec": plan.transformers_spec,
                "transformers_spec_source": plan.spec_source,
                "trust_remote_code": plan.trust_remote_code,
                "declared_transformers_bounds": {
                    "min": plan.bounds_min,
                    "max": plan.bounds_max,
                },
                "command": list(plan.uv_command),
                "versions_resolved": resolved,
            }
        )


class PreExportedHubExecutor(SourceExecutor):
    """Download complete pre-exported IR from Hub (OpenVINO/*-ov style)."""

    def execute(self) -> None:
        self.source.dest.mkdir(parents=True, exist_ok=True)

        # snapshot_download with no pattern filter = everything
        snapshot_download(
            repo_id=self.source.hf_id,
            local_dir=self.source.dest,
        )

        self._write_provenance()


class PreExportedHubPartialExecutor(SourceExecutor):
    """Download IR + annex weights (audio_tokenizer, tokenizer, etc.) via allow_patterns."""

    def execute(self) -> None:
        if not self.source.allow_patterns:
            raise ValueError("PREEXPORTED_HUB_PARTIAL requires allow_patterns")

        self.source.dest.mkdir(parents=True, exist_ok=True)

        snapshot_download(
            repo_id=self.source.hf_id,
            local_dir=self.source.dest,
            allow_patterns=list(self.source.allow_patterns),
        )

        self._write_provenance()


class SourceExecutorFactory:
    """Factory creating the correct executor for a ModelSource."""

    _EXECUTORS: ClassVar[dict[ModelSourceType, type[SourceExecutor]]] = {
        ModelSourceType.EXPORT_LOCAL: LocalExportExecutor,
        ModelSourceType.PREEXPORTED_HUB: PreExportedHubExecutor,
        ModelSourceType.PREEXPORTED_HUB_PARTIAL: PreExportedHubPartialExecutor,
    }

    @classmethod
    def create(cls, source: ModelSource) -> SourceExecutor:
        executor_cls = cls._EXECUTORS.get(source.type)
        if executor_cls is None:
            raise ValueError(f"No executor for source type: {source.type}")
        return executor_cls(source)
