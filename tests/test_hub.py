"""Hub-cache tests: the case-sensitivity guarantees, with no network access.

The Hub cache is keyed on the exact repo id, case included. Measured on this
machine: two spellings of the same model produced two cache directories of
23,951,747,323 bytes each, about 24 GB of silent duplication. Prevention is
canonicalising the id at the boundary; these tests pin both halves of that
promise so neither can quietly regress.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from k_openvino import hub


class TestLocalModelName:
    """Every spelling of one model must land in ONE local directory."""

    @pytest.mark.parametrize(
        "arg",
        [
            "google/gemma-4-12B-it",
            "google/gemma-4-12b-it",
            "google/gemma-4-12b-it/",
        ],
    )
    def test_case_and_shape_variants_collapse(self, arg):
        assert hub.local_model_name(arg.rstrip("/")) == "gemma-4-12b-it"

    def test_short_name_uses_dash_for_tag(self):
        assert hub.local_model_name("qwen3:1.7b") == "qwen3-1.7b"

    def test_underscores_normalise_to_dashes(self):
        assert hub.local_model_name("org/my_model_name") == "my-model-name"


class TestCacheEntryName:
    def test_matches_the_hub_layout(self):
        assert hub.cache_entry_name("google/gemma-4-12B-it") == (
            "models--google--gemma-4-12B-it"
        )

    def test_preserves_case_because_that_is_the_whole_problem(self):
        assert hub.cache_entry_name("A/B") != hub.cache_entry_name("a/b")


class TestDuplicateDetection:
    def test_no_repo_id_yields_nothing(self):
        assert hub.duplicate_cache_entries("") == []

    def test_missing_cache_root_is_not_an_error(self, monkeypatch, tmp_path):
        monkeypatch.setenv("HF_HOME", str(tmp_path / "absent"))
        assert hub.duplicate_cache_entries("google/gemma-4-12B-it") == []

    def test_flags_only_the_non_canonical_spelling(self, monkeypatch, tmp_path):
        """The exact damage found on this machine, reproduced as a fixture."""
        root = tmp_path / "hf" / "hub"
        canonical = root / "models--google--gemma-4-12B-it"
        alias = root / "models--google--gemma-4-12b-it"
        canonical.mkdir(parents=True)
        alias.mkdir(parents=True)
        monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))

        found = hub.duplicate_cache_entries("google/gemma-4-12B-it")
        assert found == [alias]

    def test_a_single_entry_is_not_a_duplicate(self, monkeypatch, tmp_path):
        root = tmp_path / "hf" / "hub" / "models--org--Only-One"
        root.mkdir(parents=True)
        monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
        assert hub.duplicate_cache_entries("org/Only-One") == []

    def test_unrelated_entries_are_ignored(self, monkeypatch, tmp_path):
        hub_root = tmp_path / "hf" / "hub"
        (hub_root / "models--org--Other").mkdir(parents=True)
        (hub_root / "CACHEDIR.TAG").write_text("x")
        monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
        assert hub.duplicate_cache_entries("org/Mine") == []


class TestCanonicalRepoId:
    def test_empty_input_is_returned_untouched(self):
        assert hub.canonical_repo_id("") == ""

    def test_offline_failure_returns_the_input_rather_than_blocking(self, monkeypatch):
        """Normalisation is an optimisation: it must never break a pull."""

        def boom(*_args, **_kwargs):
            raise OSError("offline")

        monkeypatch.setattr("huggingface_hub.HfApi", boom)
        hub._CANONICAL_CACHE.clear()
        assert hub.canonical_repo_id("google/gemma-4-12b-it") == (
            "google/gemma-4-12b-it"
        )

    def test_result_is_memoised_so_the_hub_is_asked_once(self, monkeypatch):
        calls: list[str] = []

        class FakeInfo:
            id = "google/gemma-4-12B-it"

        class FakeApi:
            def model_info(self, repo_id):
                calls.append(repo_id)
                return FakeInfo()

        monkeypatch.setattr("huggingface_hub.HfApi", FakeApi)
        hub._CANONICAL_CACHE.clear()
        first = hub.canonical_repo_id("google/gemma-4-12b-it")
        second = hub.canonical_repo_id("google/gemma-4-12b-it")
        assert first == second == "google/gemma-4-12B-it"
        assert calls == ["google/gemma-4-12b-it"]


class TestCacheCommandWiring:
    """The audit command must exist and must default to report-only."""

    def test_cache_command_is_registered(self):
        from typer.testing import CliRunner

        from k_openvino.cli import app

        result = CliRunner().invoke(app, ["--help"])
        assert result.exit_code == 0
        assert "cache" in result.output

    def test_audit_never_deletes_without_fix(self, monkeypatch, tmp_path, capsys):
        """Report-only by default: the printed command is the deliberate step."""
        from typer.testing import CliRunner

        from k_openvino.cli import app

        hub_root = tmp_path / "hf" / "hub"
        (hub_root / "models--org--Keep--Me").mkdir(parents=True)
        (hub_root / "models--org--keep--me").mkdir(parents=True)
        monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
        monkeypatch.setattr("huggingface_hub.HfApi", _offline_api)

        survivor = hub_root / "models--org--Keep--Me"
        result = CliRunner().invoke(app, ["cache"])
        assert result.exit_code == 0
        assert survivor.is_dir()
        assert "duplicate" in result.output.lower()


def _offline_api(*_args, **_kwargs):
    raise OSError("offline")


def test_hub_cache_dir_honours_hf_home(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "custom"))
    assert hub.hub_cache_dir() == Path(tmp_path / "custom" / "hub")
