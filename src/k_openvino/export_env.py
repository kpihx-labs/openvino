"""Export-time toolchain resolution, kept deliberately apart from the runtime.

Why this module exists
----------------------
Exporting a checkpoint to OpenVINO IR is a **build** step. Its dependency
constraints depend on the model architecture, because `optimum-intel` declares a
minimum and a maximum `transformers` version *per architecture*, and those
windows are mutually exclusive across families.

Measured on this stack (optimum-intel 2.1.0), two of the architectures this
project uses cannot coexist in one environment::

    Qwen2VLOpenVINOConfig          MAX_TRANSFORMERS_VERSION = "5.0"
      └── inherited by Qwen3VLOpenVINOConfig

    Gemma4UnifiedTextOpenVINOConfig MIN_TRANSFORMERS_VERSION = "5.10"
                                    MAX_TRANSFORMERS_VERSION = "5.10.99"

Serving is a **runtime** step and must stay stable. Putting the two in one
environment is what produced the original failure: a single hard-won
`transformers>=5.10` override made Gemma exportable and made every Qwen-VL
export impossible, with a `ValueError` raised *after* the multi-gigabyte
checkpoint had already been downloaded.

The rule this module enforces
-----------------------------
    The runtime imports no export tool at all.
    The build environment is derived, per architecture, from the bounds the
    export tool itself declares.

Nothing here is pinned to a model name or to a family. The bounds are read at
export time from the installed `optimum-intel`, a compatible version window is
handed to `uv` (which does the version selection and caches the environment),
and the outcome is written next to the IR as provenance so any model can be
explained after the fact instead of guessed at.

Examples:
    Derive the window for an architecture that caps at 5.0::

        >>> derive_spec((None, "5.0"), "")
        ('<=5.0', 'derived')

    An operator's explicit spec always wins::

        >>> derive_spec((None, "5.0"), "==5.0.0")
        ('==5.0.0', 'config')
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

from k_openvino.config import CONFIG

# ---------------------------------------------------------------------------
# The bounds probe
# ---------------------------------------------------------------------------
# Runs inside a throwaway export environment, never in the runtime. It asks
# `optimum-intel` what it declares for one architecture, so this module never
# carries a version matrix that can rot: a new optimum-intel release changes the
# answer automatically.
#
# `TasksManager._SUPPORTED_MODEL_TYPE[model_type]["openvino"][task]` is a
# `functools.partial` wrapping the export config class, and `getattr` on that
# class walks the MRO, so inherited bounds are reported correctly.
_BOUNDS_PROBE = """
import json, sys

import optimum.exporters.openvino  # noqa: F401  (registers the OpenVINO configs)
from optimum.exporters.tasks import TasksManager

model_type, task = sys.argv[1], sys.argv[2]
entry = TasksManager._SUPPORTED_MODEL_TYPE.get(model_type)
if not entry:
    print(json.dumps({"registered": False}))
    raise SystemExit(0)

by_backend = entry.get("openvino") or {}
partial = by_backend.get(task) or next(iter(by_backend.values()), None)
if partial is None:
    print(json.dumps({"registered": True, "task_registered": False}))
    raise SystemExit(0)

cls = partial.func
print(json.dumps({
    "registered": True,
    "task_registered": True,
    "export_config_class": cls.__name__,
    "min_transformers": getattr(cls, "MIN_TRANSFORMERS_VERSION", None),
    "max_transformers": getattr(cls, "MAX_TRANSFORMERS_VERSION", None),
}))
"""

# Reported after a successful export, in the very environment that ran it. This
# is what makes the provenance authoritative rather than declarative.
_VERSIONS_PROBE = """
import json, importlib.metadata as md
out = {}
for name in ("transformers", "optimum", "optimum-intel", "openvino", "torch"):
    try:
        out[name] = md.version(name)
    except Exception:
        out[name] = None
print(json.dumps(out))
"""


@dataclass(frozen=True)
class ExportPlan:
    """Everything one export needs, resolved before anything is downloaded."""

    hf_id: str
    local_name: str
    dest: Path
    model_type: str | None
    architectures: tuple[str, ...]
    task: str
    weight_format: str | None
    bounds_min: str | None
    bounds_max: str | None
    export_config_class: str | None
    transformers_spec: str
    spec_source: str
    trust_remote_code: bool
    uv_command: tuple[str, ...]
    tool_command: tuple[str, ...]

    @property
    def bounds(self) -> tuple[str | None, str | None]:
        return (self.bounds_min, self.bounds_max)

    def summary(self) -> list[str]:
        """Human-readable resolution report, one line per fact.

        Every line states a decision and where it came from, so a reader never
        has to guess whether a version was derived, inherited or forced.
        """
        window = f">={self.bounds_min}" if self.bounds_min else ""
        window += f",<={self.bounds_max}" if self.bounds_max else ""
        return [
            (
                f"model_type={self.model_type or 'unknown'}"
                f" arch={','.join(self.architectures) or 'n/a'}"
            ),
            f"task={self.task} weight_format={self.weight_format}",
            f"export config class={self.export_config_class or 'unregistered'}",
            f"declared transformers window={window or 'none'}",
            (
                f"transformers spec={self.transformers_spec or 'unconstrained'}"
                f" (source: {self.spec_source})"
            ),
        ]


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested without touching the network or the export tool)
# ---------------------------------------------------------------------------
def validate_weight_format(value: str) -> str:
    """Return a validated weight format, or raise with the accepted set.

    A typo must fail here, with a usable message, instead of surfacing later as
    an opaque error from the export tool.

    Args:
        value: Requested weight format.

    Returns:
        The same value when it is accepted.

    Raises:
        ValueError: When the format is not one the export tool accepts.

    Examples:
        >>> validate_weight_format("int4")
        'int4'

    A value the tool would reject is refused here instead, with the accepted set
    in the message (`bf16` is not a weight format the export tool knows, which is
    exactly how two text models once ended up in two different precisions).
    """
    fmt = (value or "").strip().lower()
    if fmt not in CONFIG.weight_formats:
        raise ValueError(
            f"unsupported weight format {fmt!r} "
            f"(accepted: {', '.join(CONFIG.weight_formats)})"
        )
    return fmt


def derive_spec(
    bounds: tuple[str | None, str | None], override: str
) -> tuple[str, str]:
    """Turn declared bounds (plus an optional override) into a uv version spec.

    The window is expressed with inclusive bounds and handed to uv, which does
    the actual version selection inside it. That keeps this module free of any
    patched-version matrix: `<=5.0` resolves to 5.0.0 today and to whatever the
    highest 5.0-compatible release is tomorrow.

    Args:
        bounds: `(min, max)` as declared by the export tool, either may be None.
        override: Operator spec. Non-empty wins outright.

    Returns:
        A tuple `(spec, source)` where source is `config`, `derived` or
        `unconstrained`.

    Examples:
        >>> derive_spec(("5.10", "5.10.99"), "")
        ('>=5.10,<=5.10.99', 'derived')

        >>> derive_spec((None, None), "")
        ('', 'unconstrained')

        >>> derive_spec((None, "5.0"), ">=5.0,<5.11")
        ('>=5.0,<5.11', 'config')
    """
    forced = (override or "").strip()
    if forced:
        return forced, "config"
    low, high = bounds
    clauses = []
    if low:
        clauses.append(f">={low}")
    if high:
        clauses.append(f"<={high}")
    if not clauses:
        return "", "unconstrained"
    return ",".join(clauses), "derived"


def tool_pins() -> list[str]:
    """`--with name==version` requirements for the export environment."""
    return [
        f"{name}=={version}"
        for name, version in sorted(CONFIG.export_tool_versions.items())
    ]


def _uv_prefix(spec: str) -> list[str]:
    """Build the `uv run --isolated` prefix for one export environment.

    `--isolated` matters: it ignores any surrounding project, so an export can
    never be pulled back into the runtime environment's constraints, which is
    the whole point of this module.
    """
    cmd = ["uv", "run", "--isolated"]
    for index in CONFIG.export_extra_indexes:
        cmd += ["--index", index]
    for requirement in tool_pins():
        cmd += ["--with", requirement]
    if spec:
        cmd += ["--with", f"transformers{spec}"]
    for package in CONFIG.export_extra_packages:
        cmd += ["--with", package]
    return cmd


# ---------------------------------------------------------------------------
# Resolution (reads the Hub, then asks the export tool)
# ---------------------------------------------------------------------------
def read_architectures(hf_id: str) -> tuple[str | None, tuple[str, ...]]:
    """Fetch only `config.json` and report `(model_type, architectures)`.

    Deliberately tiny: a few kilobytes from the Hub, so the version window is
    known *before* any multi-gigabyte checkpoint is pulled. Failing to read it is
    never fatal, it only downgrades the export to an unconstrained window.
    """
    try:
        path = hf_hub_download(repo_id=hf_id, filename="config.json")
        payload = json.loads(Path(path).read_text())
    except Exception:  # noqa: BLE001  (gated repo, offline, malformed: all recoverable)
        return None, ()
    model_type = payload.get("model_type")
    raw = payload.get("architectures") or []
    return (model_type if isinstance(model_type, str) else None, tuple(raw))


def declared_bounds(model_type: str, task: str) -> dict[str, Any]:
    """Ask the export tool what transformers window it declares for an architecture.

    Returns a dict with `registered`, `export_config_class`, `min_transformers`
    and `max_transformers`. An unregistered architecture yields
    `registered: False` and no bounds, which is a valid outcome: the export is
    then attempted with an unconstrained window and any failure comes from the
    tool, with its own message, instead of from us.
    """
    probe = _uv_prefix("") + ["python", "-c", _BOUNDS_PROBE, model_type, task]
    try:
        done = subprocess.run(probe, capture_output=True, text=True, check=True)
        return json.loads(done.stdout.strip().splitlines()[-1])
    except Exception as exc:  # noqa: BLE001
        return {
            "registered": None,
            "task_registered": None,
            "export_config_class": None,
            "min_transformers": None,
            "max_transformers": None,
            "probe_error": f"{type(exc).__name__}: {exc}",
        }


def build_plan(
    *,
    hf_id: str,
    local_name: str,
    dest: Path,
    task: str,
    weight_format: str,
    spec_override: str = "",
    trust_remote_code: bool = False,
) -> ExportPlan:
    """Resolve a complete export plan without downloading the checkpoint.

    Args:
        hf_id: Hugging Face repository id.
        local_name: Directory name used under the models directory.
        dest: Absolute destination directory for the IR.
        task: Export task (`image-text-to-text`, `text-generation-with-past`, ...).
        weight_format: Validated weight format.
        spec_override: Operator-supplied transformers spec, empty to derive.

    Returns:
        A frozen `ExportPlan`. Nothing is downloaded and nothing is executed.
    """
    model_type, architectures = read_architectures(hf_id)
    bounds: dict[str, Any] = {}
    if model_type:
        bounds = declared_bounds(model_type, task)

    spec, source = derive_spec(
        (bounds.get("min_transformers"), bounds.get("max_transformers")),
        spec_override or os.environ.get(CONFIG.export_transformers_spec_env, ""),
    )
    prefix = _uv_prefix(spec)
    tool_command = (
        "optimum-cli",
        "export",
        "openvino",
        "--model",
        hf_id,
        "--task",
        task,
        "--weight-format",
        weight_format,
        *(("--trust-remote-code",) if trust_remote_code else ()),
        str(dest),
    )
    return ExportPlan(
        hf_id=hf_id,
        local_name=local_name,
        dest=dest,
        model_type=model_type,
        architectures=architectures,
        task=task,
        weight_format=weight_format,
        bounds_min=bounds.get("min_transformers"),
        bounds_max=bounds.get("max_transformers"),
        export_config_class=bounds.get("export_config_class"),
        transformers_spec=spec,
        spec_source=source,
        trust_remote_code=trust_remote_code,
        uv_command=tuple(prefix + list(tool_command)),
        tool_command=tool_command,
    )


# ---------------------------------------------------------------------------
# Execution + provenance
# ---------------------------------------------------------------------------
def resolved_versions(spec: str) -> dict[str, str | None]:
    """Report the versions actually installed in the export environment.

    Run *after* a successful export, in the same environment, so the provenance
    records what really happened rather than what was requested.
    """
    probe = _uv_prefix(spec) + ["python", "-c", _VERSIONS_PROBE]
    try:
        done = subprocess.run(probe, capture_output=True, text=True, check=True)
        return json.loads(done.stdout.strip().splitlines()[-1])
    except Exception as exc:  # noqa: BLE001
        return {"probe_error": f"{type(exc).__name__}: {exc}"}


def write_provenance(plan: ExportPlan, resolved: dict[str, str | None]) -> Path:
    """Persist the export recipe next to the IR it produced.

    An IR without provenance is a black box: you cannot tell which version
    window, which weight format or which export config produced it. This file is
    the answer, and it is what makes the three installed models comparable.
    """
    payload = {
        "schema": "k-openvino.export.provenance.v1",
        "exported_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "hf_id": plan.hf_id,
        "local_name": plan.local_name,
        "architecture": {
            "model_type": plan.model_type,
            "architectures": list(plan.architectures),
            "export_config_class": plan.export_config_class,
        },
        "export": {
            "task": plan.task,
            "weight_format": plan.weight_format,
            "transformers_spec": plan.transformers_spec,
            "transformers_spec_source": plan.spec_source,
            "trust_remote_code": plan.trust_remote_code,
            "declared_transformers_bounds": {
                "min": plan.bounds_min,
                "max": plan.bounds_max,
            },
        },
        "tool_versions_requested": dict(CONFIG.export_tool_versions),
        "versions_resolved": resolved,
        "command": list(plan.uv_command),
    }
    path = plan.dest / CONFIG.provenance_filename
    path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n")
    return path
