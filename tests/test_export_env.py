"""Export-resolution tests: pure logic plus the rules that keep the fix durable.

Nothing here touches the network, the Hub, or the export tool. The point is to
pin the *decisions* (which version window, which weight format, which
environment) so a future edit cannot quietly restore the coupling that made
gemma exportable and Qwen-VL impossible in the same environment.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

from k_openvino.config import CONFIG
from k_openvino.export_env import (
    ExportPlan,
    derive_spec,
    tool_pins,
    validate_weight_format,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestValidateWeightFormat:
    def test_accepts_every_declared_format(self):
        for fmt in CONFIG.weight_formats:
            assert validate_weight_format(fmt) == fmt

    def test_normalises_case_and_surrounding_space(self):
        assert validate_weight_format("  INT4 ") == "int4"

    def test_rejects_unknown_format_and_names_the_accepted_set(self):
        with pytest.raises(ValueError) as exc:
            validate_weight_format("bf16")
        message = str(exc.value)
        assert "bf16" in message
        for fmt in CONFIG.weight_formats:
            assert fmt in message


class TestDeriveSpec:
    def test_both_bounds_become_an_inclusive_window(self):
        # The gemma4_unified shape.
        assert derive_spec(("5.10", "5.10.99"), "") == (
            ">=5.10,<=5.10.99",
            "derived",
        )

    def test_cap_only_is_the_qwen_vl_shape(self):
        # The measured wall: Qwen2VLOpenVINOConfig, inherited by Qwen3VL.
        assert derive_spec((None, "5.0"), "") == ("<=5.0", "derived")

    def test_floor_only(self):
        assert derive_spec(("5.0", None), "") == (">=5.0", "derived")

    def test_no_bounds_is_reported_as_unconstrained_not_guessed(self):
        assert derive_spec((None, None), "") == ("", "unconstrained")

    def test_operator_override_wins_outright(self):
        assert derive_spec((None, "5.0"), ">=5.0,<5.11") == (">=5.0,<5.11", "config")

    def test_the_two_measured_families_produce_disjoint_windows(self):
        """The original failure, asserted as a property of the resolver.

        If both families could ever resolve to one window, a single environment
        would serve both, and the module would be unnecessary. They cannot, which
        is exactly why the export tool lives outside the runtime.
        """
        qwen_vl = derive_spec((None, "5.0"), "")[0]
        gemma_unified = derive_spec(("5.10", "5.10.99"), "")[0]
        assert qwen_vl != gemma_unified
        assert qwen_vl.startswith("<=5.0")
        assert gemma_unified.startswith(">=5.10")


class TestToolPins:
    def test_every_pin_is_anchored_to_an_exact_version(self):
        """Floating build tools would make an export unreproducible."""
        for pin in tool_pins():
            assert "==" in pin

    def test_pins_come_from_config_not_from_code(self):
        names = {pin.split("==")[0] for pin in tool_pins()}
        assert names == set(CONFIG.export_tool_versions)


def _plan(**overrides) -> ExportPlan:
    base = {
        "hf_id": "Qwen/Qwen3-VL-2B-Instruct",
        "local_name": "qwen3-vl-2b-instruct",
        "dest": Path("/tmp/ir"),
        "model_type": "qwen3_vl",
        "architectures": ("Qwen3VLForConditionalGeneration",),
        "task": "image-text-to-text",
        "weight_format": "int4",
        "bounds_min": None,
        "bounds_max": "5.0",
        "export_config_class": "Qwen3VLOpenVINOConfig",
        "transformers_spec": "<=5.0",
        "spec_source": "derived",
        "uv_command": ("uv", "run", "--isolated"),
        "tool_command": ("optimum-cli", "export", "openvino"),
        "trust_remote_code": False,
    }
    return ExportPlan(**{**base, **overrides})


class TestExportPlanSummary:
    def test_summary_names_the_window_and_where_it_came_from(self):
        text = "\n".join(_plan().summary())
        assert "qwen3_vl" in text
        assert "<=5.0" in text
        assert "derived" in text
        assert "Qwen3VLOpenVINOConfig" in text

    def test_absent_bounds_read_as_none_rather_than_being_hidden(self):
        text = "\n".join(_plan(bounds_max=None, transformers_spec="").summary())
        assert "none" in text
        assert "unconstrained" in text

    def test_bounds_property_mirrors_min_and_max(self):
        assert _plan().bounds == (None, "5.0")


class TestRuntimeStaysFreeOfTheExportToolchain:
    """The durable part of the fix, asserted so it cannot regress.

    Export tools declare their `transformers` window *per architecture*, and the
    windows are mutually exclusive, so sharing one environment between building
    and serving necessarily breaks one of the two. These tests fail the moment
    an export tool is declared as a runtime dependency again, or imported by a
    module the server loads.
    """

    def test_pyproject_declares_no_export_tool_at_runtime(self):
        data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
        runtime = " ".join(data["project"]["dependencies"]).lower()
        for banned in ("transformers", "optimum", "torch"):
            assert banned not in runtime, (
                f"{banned!r} must not be a runtime dependency: its version window "
                "is declared per architecture and cannot be shared with the server"
            )

    def test_no_override_dependencies_left_behind(self):
        """The old fix forced transformers 5.10 globally, which broke Qwen-VL."""
        data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
        uv_table = data.get("tool", {}).get("uv", {})
        assert "override-dependencies" not in uv_table

    def test_serve_module_imports_no_export_tool(self):
        """The serving path is the process that must stay independent.

        `export_env.py` legitimately lives in this package: the CLI imports it
        for the build step. What must never happen is the *server* importing
        either an export tool or the build module itself, because that is what
        would drag the per-architecture version window back into the runtime.
        """
        source = (REPO_ROOT / "src" / "k_openvino" / "serve.py").read_text()
        banned = re.compile(
            r"^\s*(?:import|from)\s+"
            r"(?:transformers|optimum|torch|k_openvino\.export_env)\b",
            re.MULTILINE,
        )
        assert not banned.search(source), (
            "serve.py must build prompts with the engine's own tokenizer and share "
            "nothing with the export toolchain"
        )

    def test_export_module_is_not_reachable_from_the_server(self):
        """A transitive import would defeat the isolation just as well."""
        source = (REPO_ROOT / "src" / "k_openvino" / "serve.py").read_text()
        assert "export_env" not in source

    def test_only_the_cli_imports_the_export_module(self):
        package = REPO_ROOT / "src" / "k_openvino"
        consumers = sorted(
            module.name
            for module in package.glob("*.py")
            if "from k_openvino.export_env import" in module.read_text()
            or "import k_openvino.export_env" in module.read_text()
        )
        assert consumers == ["cli.py"]
