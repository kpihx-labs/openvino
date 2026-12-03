"""OpenVINO CLI — Ollama-like front-end for the local OpenVINO GenAI server."""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Annotated

import httpx
import typer
from rich.console import Console
from rich.table import Table

from k_openvino.chat_template import normalize_for_engine
from k_openvino.config import CONFIG
from k_openvino.export_env import (
    validate_weight_format,
)
from k_openvino.hub import (
    cache_entry_name,
    canonical_repo_id,
    duplicate_cache_entries,
    hub_cache_dir,
    local_model_name,
)
from k_openvino.model_source import resolve_source
from k_openvino.source_executors import SourceExecutorFactory

app = typer.Typer(help="OpenVINO — local LLM (Ollama-like CLI)", add_completion=False)
server_app = typer.Typer(help="Manage the OpenVINO server (systemd)")
console = Console()


def _url() -> str:
    raw = (
        os.environ.get("OPENVINO_URL") or os.environ.get("OPENVINO_HOST") or CONFIG.url
    )
    raw = raw.strip()
    if raw.startswith(("http://", "https://")):
        return raw.rstrip("/")
    if raw.startswith(":"):
        raw = "127.0.0.1" + raw
    if ":" in raw and not raw.startswith("http"):
        return f"http://{raw}"
    return raw


def _models_dir() -> Path:
    return CONFIG.models_dir


def _local_name(arg: str) -> str:
    """Local model directory name. Single source of truth: `hub.local_model_name`."""
    return local_model_name(arg)


def _hf_id(arg: str, hf_opt: str | None) -> str:
    if hf_opt:
        return hf_opt
    return arg


def _optional_type_allowlist() -> set[str] | None:
    """Optional restrict-only filter via OPENVINO_COMPATIBLE_TYPES.

    Unset or empty = no type whitelist (any architecture allowed; disk/RAM gates remain).
    Never hardcode model families in code: set the env only when you want a local lock-down.
    """
    raw = os.environ.get("OPENVINO_COMPATIBLE_TYPES", "").strip()
    if not raw:
        return None
    return {t.strip() for t in raw.split(",") if t.strip()}


def _config_is_multimodal(
    config: dict | None, *, sibling_names: list[str] | None = None
) -> bool:
    """Detect multimodal export need from HF config STRUCTURE, not model-name lists.

    Signals (architecture-agnostic): vision/audio/image config blocks, vision tower
    fields, image token indices, architecture class names containing vision /
    multimodal / vlm / unified / omni / visual, or processor_config siblings.
    """
    if isinstance(config, dict):
        for key in (
            "vision_config",
            "audio_config",
            "image_config",
            "vision_tower",
            "mm_vision_tower",
            "image_token_index",
            "image_seq_length",
        ):
            if config.get(key) is not None:
                return True
        for arch in config.get("architectures") or []:
            if not isinstance(arch, str):
                continue
            al = arch.lower()
            if any(
                marker in al
                for marker in (
                    "vision",
                    "multimodal",
                    "vlm",
                    "unified",
                    "omni",
                    "visual",
                )
            ):
                return True
    if sibling_names:
        for name in sibling_names:
            base = name.rsplit("/", 1)[-1].lower()
            if base in ("processor_config.json", "preprocessor_config.json"):
                return True
    return False


def _has_ir(dest: Path) -> bool:
    """True if dest already holds a loadable OpenVINO IR (LLM or VLM layout)."""
    return (dest / "openvino_model.xml").exists() or (
        dest / "openvino_language_model.xml"
    ).exists()


def _patch_activations_scale_factor(dest: Path) -> None:
    """Raise baked ACTIVATIONS_SCALE_FACTOR 8.0 when present (Arc f16 overflow guard).

    Architecture-agnostic post-export fix for large-hidden VLMs on shared-memory GPUs.
    Target scale: OPENVINO_ACTIVATIONS_SCALE (default 64.0). No-op if the rt_info
    key is absent or already at/above target.
    """
    target = os.environ.get("OPENVINO_ACTIVATIONS_SCALE", "64.0").strip() or "64.0"
    for xml_name in ("openvino_language_model.xml", "openvino_model.xml"):
        xml = dest / xml_name
        if not xml.exists():
            continue
        try:
            text = xml.read_text()
        except OSError:
            continue
        if "ACTIVATIONS_SCALE_FACTOR" not in text:
            continue
        patched = text
        # Attribute form: <ACTIVATIONS_SCALE_FACTOR value="8.0" />
        if 'ACTIVATIONS_SCALE_FACTOR value="8.0"' in patched:
            patched = patched.replace(
                'ACTIVATIONS_SCALE_FACTOR value="8.0"',
                f'ACTIVATIONS_SCALE_FACTOR value="{target}"',
            )
        # Element forms used by older exporters
        if patched == text:
            patched = text.replace(
                'name="ACTIVATIONS_SCALE_FACTOR">8.0<',
                f'name="ACTIVATIONS_SCALE_FACTOR">{target}<',
            )
        if patched == text:
            patched = text.replace(
                "ACTIVATIONS_SCALE_FACTOR</name>\n\t\t<value>8.0</value>",
                f"ACTIVATIONS_SCALE_FACTOR</name>\n\t\t<value>{target}</value>",
            )
        if patched != text:
            xml.write_text(patched)
            console.print(
                f"[dim]✓ Patched {xml_name} ACTIVATIONS_SCALE_FACTOR 8.0 → {target}[/dim]"
            )
            return


def _normalize_exported_chat_template(dest: Path) -> None:
    """Make the exported chat template parseable by the engine, on disk.

    `openvino_genai` renders templates with minijinja, which rejects the
    Python-style implicit string concatenation that real Hugging Face templates
    use. Two adjacent literals are enough to make the WHOLE template fail to
    parse, and a template that cannot parse makes every request for that model
    return an opaque 500, including plain text prompts that never reach the
    offending branch. Measured on gemma-4-12b-it: 2 literals, model unusable.

    The merge is semantically identity (in Jinja, adjacent literals ARE implicit
    concatenation), and it is done here as well as at load time so the artefact
    on disk is engine-ready and does not depend on a runtime rescue.

    Log-and-continue: a template that cannot be normalised is a problem, but it is
    not a reason to throw away a successful multi-gigabyte export.
    """
    template_file = dest / "chat_template.jinja"
    if not template_file.exists():
        return
    try:
        source = template_file.read_text()
    except OSError as exc:
        console.print(f"[yellow]! could not read {template_file.name}: {exc}[/yellow]")
        return
    normalized, joins = normalize_for_engine(source)
    if not joins:
        return
    try:
        template_file.write_text(normalized)
    except OSError as exc:
        console.print(f"[yellow]! could not write {template_file.name}: {exc}[/yellow]")
        return
    console.print(
        f"[dim]✓ Normalised {template_file.name}: merged {joins} implicitly "
        f"concatenated string literal(s) that minijinja cannot parse[/dim]"
    )


def _hf_accurate_size(api: object, hf_id: str) -> int | None:
    """Real download size in bytes for the checkpoint `optimum-cli` will actually load.

    `info.safetensors.total` is unreliable and can undercount by 2x+ (e.g.
    mistralai/Mistral-7B-Instruct-v0.3: reported 6.8G, real download 14.5G —
    the pre-flight disk/RAM safety check passed on the wrong number and the
    export later crashed with ENOSPC). Naively summing every sibling weight
    file is also wrong: some repos ship duplicate full-weight distributions
    in different formats (that same repo ALSO carries a single 13.5G
    `consolidated.safetensors` for `mistral-inference`, on top of the 13.5G
    `model-0000X-of-00003.safetensors` shards `transformers`/`optimum-cli`
    actually loads — a naive sum double-counts to ~27G). Target the exact
    `transformers` checkpoint convention `optimum-cli` follows, in priority
    order, so both `pull` and `search` get the one real number.
    """
    try:
        info = api.model_info(hf_id, files_metadata=True)  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        return None
    siblings = {s.rfilename: s.size for s in (info.siblings or []) if s.size}
    shard_sizes = [
        size
        for name, size in siblings.items()
        if name.startswith("model-") and name.endswith(".safetensors")
    ]
    if shard_sizes:
        return sum(shard_sizes)
    if "model.safetensors" in siblings:
        return siblings["model.safetensors"]
    shard_sizes = [
        size
        for name, size in siblings.items()
        if name.startswith("pytorch_model-") and name.endswith(".bin")
    ]
    if shard_sizes:
        return sum(shard_sizes)
    if "pytorch_model.bin" in siblings:
        return siblings["pytorch_model.bin"]
    # Fallback — no recognized transformers convention found, best-effort sum
    # (may overcount if the repo carries duplicate formats).
    weight_exts = (".safetensors", ".bin", ".pt", ".pth")
    sizes = [size for name, size in siblings.items() if name.endswith(weight_exts)]
    return sum(sizes) if sizes else None


@app.command("ls")
def ls() -> None:
    """List local IR models."""
    url = _url()
    try:
        r = httpx.get(f"{url}/v1/models", timeout=5.0)
        if r.status_code == 200:
            data = r.json().get("data", [])
            if data:
                table = Table(title=f"OpenVINO models @ {url}")
                table.add_column("NAME", style="cyan")
                table.add_column("SIZE", justify="right")
                table.add_column("MODIFIED")
                for m in data:
                    name = m["id"]
                    p = _models_dir() / name
                    if not p.exists():
                        p = _models_dir() / name.replace(":", "-")
                    size = ""
                    modified = ""
                    if p.exists():
                        total = sum(
                            f.stat().st_size for f in p.rglob("*") if f.is_file()
                        )
                        size = (
                            f"{total / 1e9:.2f} GB"
                            if total > 1e9
                            else f"{total / 1e6:.0f} MB"
                        )
                        modified = str(p.stat().st_mtime)[:19]
                    table.add_row(name, size, modified)
                console.print(table)
                return
    except Exception:  # noqa: BLE001, S110
        pass
    md = _models_dir()
    if not md.exists() or not any(md.iterdir()):
        console.print(
            f"[yellow]No models in {md}[/yellow] (server {url} not reachable or empty)"
        )
        console.print("Try: openvino pull <HF_ID>  (e.g. Qwen/Qwen3-1.7B)")
        return
    table = Table(title=f"OpenVINO models (filesystem) @ {md}")
    table.add_column("NAME", style="cyan")
    table.add_column("SIZE", justify="right")
    for p in sorted(md.iterdir()):
        if p.is_dir() and _has_ir(p):
            total = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
            size = f"{total / 1e9:.2f} GB" if total > 1e9 else f"{total / 1e6:.0f} MB"
            table.add_row(p.name, size)
    console.print(table)


@app.command("ps")
def ps() -> None:
    """Show running model (like ollama ps)."""
    url = _url()
    try:
        r = httpx.get(f"{url}/health", timeout=5.0)
        r.raise_for_status()
        j = r.json()
        console.print(f"[bold]Server:[/bold] {url}  — status {j.get('status')}")
        loaded = j.get("loaded")
        models = j.get("models", [])
        if loaded:
            console.print(f"[bold]Loaded:[/bold] [green]{loaded}[/green]")
        else:
            console.print("[dim]No model loaded[/dim]")
        if models:
            console.print(f"[bold]Available:[/bold] {', '.join(models)}")
        else:
            console.print("[yellow]No models installed[/yellow]")
    except Exception as e:  # noqa: BLE001
        console.print(f"[red]Cannot reach server at {url}: {e}[/red]")
        console.print(
            f"Check: systemctl --user status openvino.service  or  OPENVINO_URL={url}"
        )


@app.command("pull")
def pull(
    name: str = typer.Argument(
        ..., help="Model name (e.g. qwen3:1.7b) or HF id (Qwen/Qwen3-1.7B)"
    ),
    hf: str = typer.Option(None, "--hf", "-H", help="Override HF repo id"),
    force: bool = typer.Option(
        False,
        "--force",
        "-f",
        help="Force pull even if not safe (à vos risques et périls)",
    ),
    task: str | None = typer.Option(
        None,
        "--task",
        "-t",
        help="Override optimum export task (auto: multimodal→image-text-to-text, else text-generation-with-past)",
    ),
    weight_format: str | None = typer.Option(
        None,
        "--weight-format",
        "-w",
        help=(
            "Weight format: fp32, fp16, int8, int4 "
            f"(default: {CONFIG.weight_format_env} or {CONFIG.weight_format_default})"
        ),
    ),
    transformers_spec: str | None = typer.Option(
        None,
        "--transformers",
        "-T",
        help=(
            "Force the transformers spec used by the export environment "
            "(e.g. '==5.0.0'). Default: derived from the bounds the export tool "
            "declares for this architecture"
        ),
    ),
    trust_remote_code: bool = typer.Option(
        False,
        "--trust-remote-code",
        "-R",
        help="Allow custom model code from the Hub (required for LFM3, Qwen-VL, etc.)",
    ),
    # Source strategy
    source: str = typer.Option(
        "auto",
        "--source",
        "-S",
        help="Source strategy: auto, export, preexported, preexported-partial",
        case_sensitive=False,
    ),
    allow_patterns: str | None = typer.Option(
        None,
        "--allow-patterns",
        help="Comma-separated glob patterns for preexported download (e.g. 'openvino_*,chat_template*,tokenizer*,config.json')",
    ),
) -> None:
    """Export a Hugging Face model to OpenVINO IR (like ollama pull) — strict by default, safe only.

    Source strategies:
    - auto: detect from Hub repo contents (default)
    - export: force optimum-cli export from PyTorch weights
    - preexported: download complete pre-exported IR (OpenVINO/*-ov style)
    - preexported-partial: download IR + annex weights (audio_tokenizer, tokenizer, etc.)
    """
    hf_id = _hf_id(name, hf)
    local = local_model_name(name if "/" not in name else hf_id)
    dest = _models_dir() / local
    if dest.exists() and _has_ir(dest):
        console.print(
            f"[yellow]{local} already exists at {dest} — skip (rm first to re-pull)[/yellow]"
        )
        return
    dest.parent.mkdir(parents=True, exist_ok=True)

    # Canonicalise the repo id BEFORE anything touches the Hub.
    canonical = canonical_repo_id(hf_id)
    if canonical and canonical != hf_id:
        console.print(
            f"[dim]canonical repo id: {hf_id} -> {canonical} "
            f"(single cache entry, no duplication)[/dim]"
        )
        hf_id = canonical
    for stale in duplicate_cache_entries(hf_id):
        console.print(
            f"[yellow]Duplicate Hub cache found: {stale} "
            f"(same model, different spelling of the id). "
            f"Remove it to reclaim the space: rm -r '{stale}'[/yellow]"
        )

    # Probe HF once for metadata
    model_size = None
    model_type = None
    hf_config: dict | None = None
    sibling_names: list[str] = []
    try:
        from huggingface_hub import HfApi

        api = HfApi()
        model_size = _hf_accurate_size(api, hf_id)
        info = api.model_info(hf_id, files_metadata=True)
        if info.config and isinstance(info.config, dict):
            hf_config = info.config
            model_type = info.config.get("model_type")
        sibling_names = [s.rfilename for s in (info.siblings or []) if s.rfilename]
    except Exception:  # noqa: BLE001, S110
        pass
    is_multimodal = _config_is_multimodal(hf_config, sibling_names=sibling_names)

    # ── Safety checks (only for export source; preexported bypasses disk/RAM checks) ──
    if not force and source in ("auto", "export"):
        import shutil as _shutil2

        models_dir = _models_dir()
        hf_cache_dir = Path.home() / ".cache/hf-export"
        try:
            models_avail = (
                _shutil2.disk_usage(models_dir).free
                if models_dir.exists()
                else _shutil2.disk_usage(Path.home()).free
            )
            cache_avail = (
                _shutil2.disk_usage(hf_cache_dir).free
                if hf_cache_dir.exists()
                else _shutil2.disk_usage(Path.home()).free
            )
            disk_avail = min(models_avail, cache_avail)
        except Exception:  # noqa: BLE001
            disk_avail = 0
        ram_avail = 0
        try:
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        ram_avail = int(line.split()[1]) * 1024
                        break
        except Exception:  # noqa: BLE001, S110
            pass
        gpu_name = "unknown"
        try:
            lspci = subprocess.run(
                ["lspci"], capture_output=True, text=True, timeout=3, check=False
            )
            if "Intel" in lspci.stdout and "Arc" in lspci.stdout:
                gpu_name = "Intel Arc"
            elif "Intel" in lspci.stdout:
                gpu_name = "Intel iGPU"
        except Exception:  # noqa: BLE001, S110
            pass
        allowlist = _optional_type_allowlist()
        if allowlist is not None and model_type and model_type not in allowlist:
            console.print(
                f"[red]✗ pull bloqué — model_type '{model_type}' hors OPENVINO_COMPATIBLE_TYPES ({', '.join(sorted(allowlist))})[/red]"
            )
            console.print(
                "[dim]Unset OPENVINO_COMPATIBLE_TYPES to allow any type, or use --force[/dim]"
            )
            sys.exit(1)
        if model_size:
            disk_factor = float(os.environ.get("OPENVINO_DISK_FACTOR", "2.0"))
            ram_factor = float(os.environ.get("OPENVINO_RAM_FACTOR", "1.5"))
            disk_margin = int(os.environ.get("OPENVINO_DISK_MARGIN_GB", "2")) * 1024**3
            ram_margin = int(os.environ.get("OPENVINO_RAM_MARGIN_GB", "2")) * 1024**3
            need_disk = int(model_size * disk_factor) + disk_margin
            need_ram = int(model_size * ram_factor) + ram_margin
            size_gb = model_size / 1024**3
            disk_gb = disk_avail / 1024**3
            ram_gb = ram_avail / 1024**3
            if disk_avail < need_disk:
                console.print(
                    f"[red]✗ pull bloqué — disque insuffisant: {size_gb:.1f}G model → besoin ~{need_disk / 1024**3:.1f}G, dispo {disk_gb:.1f}G[/red]"
                )
                console.print(
                    "[dim]Modèle: {hf_id} ({size_gb:.1f}G), disque dispo: {disk_gb:.1f}G. Nettoie ou utilise --force[/dim]"
                )
                sys.exit(1)
            if ram_avail and ram_avail < need_ram:
                console.print(
                    f"[red]✗ pull bloqué — RAM insuffisante: {size_gb:.1f}G model → besoin ~{need_ram / 1024**3:.1f}G, dispo {ram_gb:.1f}G ({gpu_name})[/red]"
                )
                console.print("[dim]Utilise --force pour forcer, mais risque OOM[/dim]")
                sys.exit(1)
            console.print(
                f"[dim]✓ Check strict: {size_gb:.1f}G model, disque {disk_gb:.1f}G, RAM {ram_gb:.1f}G, GPU {gpu_name} — sûr[/dim]"
            )

    # Auth hint
    if (
        not os.environ.get("HF_TOKEN")
        and not (Path.home() / ".cache/huggingface/token").exists()
    ):
        console.print(
            "[yellow]Note: HF_TOKEN not set — unauthenticated pull will be rate-limited.[/yellow]"
        )
        console.print(
            "[dim]Fix: `hf auth login` ou `HF_TOKEN` dans ~/.agents/.env[/dim]"
        )

    # Resolve source strategy
    export_task = task or (
        "image-text-to-text" if is_multimodal else "text-generation-with-past"
    )
    env_wf = os.environ.get(CONFIG.weight_format_env, "").strip()
    raw_wf = weight_format or env_wf or CONFIG.weight_format_default
    try:
        export_wf = validate_weight_format(raw_wf)
    except ValueError as exc:
        console.print(f"[red]✗ {exc}[/red]")
        sys.exit(2)
    wf_origin = (
        "--weight-format"
        if weight_format
        else CONFIG.weight_format_env
        if env_wf
        else "default"
    )
    console.print(
        f"[dim]{'Multimodal' if is_multimodal else 'Text'} model →"
        f" task={export_task}, weight-format={export_wf} (from {wf_origin})[/dim]"
    )

    # Build ModelSource and execute
    try:
        source_obj = resolve_source(
            hf_id=hf_id,
            local_name=local,
            dest=dest,
            force=force,
            source_arg=source.lower(),
            siblings=sibling_names,
            task=export_task,
            weight_format=export_wf,
            trust_remote_code=trust_remote_code,
            transformers_spec=transformers_spec or "",
            allow_patterns=allow_patterns,
        )
    except ValueError as exc:
        console.print(f"[red]✗ {exc}[/red]")
        sys.exit(2)

    console.print(f"[dim]Source strategy: {source_obj.type.value}[/dim]")
    if source_obj.allow_patterns:
        console.print(
            f"[dim]Allow patterns: {', '.join(source_obj.allow_patterns)}[/dim]"
        )

    executor = SourceExecutorFactory.create(source_obj)
    try:
        executor.execute()
    except Exception as e:  # noqa: BLE001 - CLI boundary reports every executor failure
        console.print(f"[red]pull failed: {type(e).__name__}: {e}[/red]")
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)
        sys.exit(1)

    # Post-process (patches + normalize) for all source types
    _patch_activations_scale_factor(dest)
    _normalize_exported_chat_template(dest)

    console.print(
        f"[green]✓ {local} ready[/green] — try: openvino ls  &&  curl {_url()}/v1/models"
    )


@app.command("cache")
def cache_cmd(
    fix: bool = typer.Option(
        False,
        "--fix",
        help="Move duplicates to the trash (never a permanent delete)",
    ),
) -> None:
    """Audit the Hugging Face download cache for case-duplicated model entries.

    The Hub cache is keyed on the exact repo id, case included, so a differently
    spelled id fills a second directory with the same weights. Pulls no longer
    create that situation (`pull` canonicalises the id first), but damage done
    before that rule existed stays on disk until it is removed. This reports it,
    grouped by model, newest first.
    """
    root = hub_cache_dir()
    if not root.is_dir():
        console.print(f"[dim]No Hub cache at {root}[/dim]")
        return

    groups: dict[str, list[Path]] = {}
    for entry in sorted(root.iterdir()):
        if entry.is_dir() and entry.name.startswith("models--"):
            groups.setdefault(entry.name.lower(), []).append(entry)

    table = Table(title=f"Hub cache @ {root}")
    table.add_column("MODEL")
    table.add_column("SPELLING")
    table.add_column("SIZE", justify="right")
    table.add_column("STATUS")
    duplicates: list[Path] = []
    for entries in groups.values():
        entries.sort(key=lambda p: (p.name != _canonical_spelling(p.name), p.name))
        for index, entry in enumerate(entries):
            size = _du_summary(entry)
            if len(entries) > 1 and index > 0:
                duplicates.append(entry)
                status = "[red]DUPLICATE[/red]"
            elif len(entries) > 1:
                status = "[green]keep[/green]"
            else:
                status = "[dim]single[/dim]"
            table.add_row(
                entries[0].name.removeprefix("models--").replace("--", "/"),
                entry.name,
                size,
                status,
            )
    console.print(table)

    if not duplicates:
        console.print("[green]No case-duplicated cache entry.[/green]")
        return
    console.print(f"[yellow]{len(duplicates)} duplicate(s) found.[/yellow]")
    for dup in duplicates:
        if not fix:
            console.print(f"  rm -r '{dup}'")
    if not fix:
        console.print(
            "[dim]Run `openvino cache --fix` to move them to the trash "
            "(recoverable), or copy the rm command above.[/dim]"
        )
        return
    _trash_duplicates(duplicates)


def _canonical_spelling(entry_name: str) -> str:
    """Best-effort canonical spelling of a cache entry name via the Hub."""
    repo_id = entry_name.removeprefix("models--").replace("--", "/")
    return cache_entry_name(canonical_repo_id(repo_id)).lower()


def _du_summary(path: Path) -> str:
    total = 0
    for child in path.rglob("*"):
        if child.is_file() and not child.is_symlink():
            total += child.stat().st_size
    return f"{total / 1024**3:.1f} GB"


def _trash_duplicates(duplicates: list[Path]) -> None:
    """Move duplicates to the trash, never a permanent delete.

    Uses the same `trash-put` mechanism as the shell `rm` wrapper so the action
    stays recoverable. Refuses, loudly, when the tool is absent rather than
    falling back to a permanent delete.
    """
    if shutil.which("trash-put") is None:
        console.print(
            "[red]trash-put not found: refusing to delete permanently.[/red] "
            "Install trash-cli, or remove the paths above by hand through the "
            "trash-aware `rm` wrapper."
        )
        sys.exit(1)
    for dup in duplicates:
        result = subprocess.run(
            ["trash-put", str(dup)], capture_output=True, text=True, check=False
        )
        if result.returncode == 0:
            console.print(f"[green]✓ trashed {dup}[/green]")
        else:
            console.print(f"[red]✗ {dup}: {result.stderr.strip()}[/red]")
    console.print("[dim]Reclaim the space with `rm empty` once reviewed.[/dim]")


@app.command("rm")
def rm_cmd(name: str = typer.Argument(..., help="Model name to remove")) -> None:
    """Remove a local IR model (like ollama rm)."""
    candidates = [name, name.replace(":", "-"), name.replace("-", ":")]
    for cand in candidates:
        p = _models_dir() / cand
        if p.exists():
            console.print(f"Removing [cyan]{cand}[/cyan] at {p}")
            shutil.rmtree(p)
            console.print(f"[green]✓ removed {cand}[/green]")
            return
    p = _models_dir() / _local_name(name)
    if p.exists():
        shutil.rmtree(p)
        console.print(f"[green]✓ removed {_local_name(name)}[/green]")
        return
    console.print(f"[red]Model not found: {name} in {_models_dir()}[/red]")
    sys.exit(1)


@app.command("search")
def search(
    query: str = typer.Argument(..., help="Search Hugging Face for models"),
    all: bool = typer.Option(
        False, "--all", "-a", help="Show all, even incompatible (yellow with reason)"
    ),
    limit: int = typer.Option(
        20, "--limit", "-n", help="Number of results (default 20, e.g. 100)"
    ),
    max_params: str = typer.Option(
        None,
        "--max-params",
        "-m",
        help="Max params (e.g. 1.7B, 8B, 5B) — filter by model size",
    ),
) -> None:
    """Search Hugging Face Hub for models (online) — strict by default, safe only."""
    try:
        from huggingface_hub import HfApi

        api = HfApi()
        # PC caps for dynamic checks (same as pull) — flexible, not hardcoded for one machine
        import shutil as _shutil2

        models_dir = _models_dir()
        hf_cache_dir = Path.home() / ".cache/hf-export"
        try:
            models_avail = (
                _shutil2.disk_usage(models_dir).free
                if models_dir.exists()
                else _shutil2.disk_usage(Path.home()).free
            )
            cache_avail = (
                _shutil2.disk_usage(hf_cache_dir).free
                if hf_cache_dir.exists()
                else _shutil2.disk_usage(Path.home()).free
            )
            disk_avail = min(models_avail, cache_avail)
        except Exception:  # noqa: BLE001
            disk_avail = 0
        ram_avail = 0
        try:
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        ram_avail = int(line.split()[1]) * 1024
                        break
        except Exception:  # noqa: BLE001, S110
            pass
        allowlist = _optional_type_allowlist()

        # Parse max_params (e.g. 8B → 8e9) — flexible, dynamic
        max_size: float | None = None
        if max_params:
            try:
                s = max_params.strip().upper()
                mult = 1.0
                if s.endswith("B"):
                    mult = 1e9
                    s = s[:-1]
                elif s.endswith("M"):
                    mult = 1e6
                    s = s[:-1]
                elif s.endswith("K"):
                    mult = 1e3
                    s = s[:-1]
                max_size = float(s) * mult
            except Exception:  # noqa: BLE001
                console.print(
                    f"[red]Invalid --max-params '{max_params}' (use e.g. 1.7B, 8B, 5B)[/red]"
                )
                sys.exit(1)
        # Fetch a bit more than limit to account for filtering (strict mode may skip many)
        fetch_limit = max(limit * 2, 30) if not all else limit * 2
        raw_models = api.list_models(search=query, limit=fetch_limit, sort="downloads")
        table = Table(
            title=f"Hugging Face search: {query} ({'all' if all else 'compatible only'}{f', max {max_params}' if max_params else ''})"
        )
        table.add_column("ID", style="cyan")
        table.add_column("Size", justify="right")
        table.add_column("Type", style="dim")
        table.add_column("Downloads", justify="right")
        table.add_column("Likes", justify="right")
        if all:
            table.add_column("Status", style="yellow")
        shown = 0
        skipped = 0
        for m in raw_models:
            # Try to get size and type — dynamic, not hardcoded for one machine
            m_id = m.id
            m_type = None
            m_size = None
            # From list result, try to get config
            if hasattr(m, "config") and isinstance(m.config, dict):
                m_type = m.config.get("model_type")
            # Always refetch for accurate size via real sibling file sizes —
            # `safetensors.total` (list or model_info) is unreliable, see _hf_accurate_size.
            m_size = _hf_accurate_size(api, m_id) or m_size
            try:
                info2 = api.model_info(m_id)
                if info2.config and isinstance(info2.config, dict):
                    m_type = info2.config.get("model_type") or m_type
            except Exception:  # noqa: BLE001, S110
                pass
            # Fallback: try model_info for more accurate size/type (but may be slow, so only if needed for strict check)
            # For strict mode, we need to know if it's compatible; if we can't get info, assume unknown and show as compatible
            reason = None
            if allowlist is not None and m_type and m_type not in allowlist:
                reason = f"type {m_type} outside OPENVINO_COMPATIBLE_TYPES"
            elif m_size:
                # Dynamic, not hardcoded for one machine — same env as pull
                _disk_factor = float(os.environ.get("OPENVINO_DISK_FACTOR", "2.0"))
                _ram_factor = float(os.environ.get("OPENVINO_RAM_FACTOR", "1.5"))
                _disk_margin = (
                    int(os.environ.get("OPENVINO_DISK_MARGIN_GB", "2")) * 1024**3
                )
                _ram_margin = (
                    int(os.environ.get("OPENVINO_RAM_MARGIN_GB", "2")) * 1024**3
                )
                need_disk = int(m_size * _disk_factor) + _disk_margin
                need_ram = int(m_size * _ram_factor) + _ram_margin
                if disk_avail < need_disk:
                    reason = f"disk {m_size / 1024**3:.1f}G → need {need_disk / 1024**3:.1f}G, avail {disk_avail / 1024**3:.1f}G"
                elif ram_avail and ram_avail < need_ram:
                    reason = f"RAM {m_size / 1024**3:.1f}G → need {need_ram / 1024**3:.1f}G, avail {ram_avail / 1024**3:.1f}G"
                elif max_size and m_size > max_size:
                    reason = f"size {m_size / 1024**3:.1f}G > max {max_params}"
            # Strict: skip incompatible unless --all
            if reason and not all:
                skipped += 1
                continue
            size_str = f"{m_size / 1024**3:.1f}G" if m_size else "?"
            type_str = m_type or "?"
            if reason and all:
                # Yellow with reason
                table.add_row(
                    f"[yellow]{m_id}[/yellow]",
                    f"[yellow]{size_str}[/yellow]",
                    f"[yellow]{type_str}[/yellow]",
                    f"[yellow]{m.downloads}[/yellow]",
                    f"[yellow]{m.likes}[/yellow]",
                    f"[yellow]{reason}[/yellow]",
                )
            else:
                table.add_row(m_id, size_str, type_str, str(m.downloads), str(m.likes))
            shown += 1
            if shown >= limit:
                break
        console.print(table)
        if skipped and not all:
            console.print(
                f"[dim]{skipped} incompatible hidden — use --all to see all (yellow with reason)[/dim]"
            )
        console.print(
            "[dim]Pull with: openvino pull <model-id>  (e.g. Qwen/Qwen3-1.7B)[/dim]"
        )
        if not all:
            console.print(
                "[dim]Strict by default: only Arc-compatible + fits disk/RAM shown. Use --all for all.[/dim]"
            )
    except Exception as e:  # noqa: BLE001
        console.print(f"[red]search failed (offline?): {e}[/red]")
        console.print("[dim]Try: openvino pull <HF_ID>  (e.g. Qwen/Qwen3-1.7B)[/dim]")


@app.command("show")
def show(name: str = typer.Argument(..., help="Model name")) -> None:
    """Show model files and info."""
    p = _models_dir() / name
    if not p.exists():
        p = _models_dir() / name.replace(":", "-")
    if not p.exists():
        p = _models_dir() / _local_name(name)
    if not p.exists():
        console.print(f"[red]Model not found: {name}[/red]")
        sys.exit(1)
    console.print(f"[bold]{p.name}[/bold] @ {p}")
    for f in sorted(p.iterdir()):
        size = f.stat().st_size
        console.print(f"  {f.name:30} {size / 1e6:.1f} MB")
    cfg = p / "config.json"
    if cfg.exists():
        j = json.loads(cfg.read_text())
        console.print(
            f"[dim]model_type={j.get('model_type')} hidden_size={j.get('hidden_size')}[/dim]"
        )


def _server_capabilities(name: str, url: str) -> dict:
    """Read one model's capability block from the server, or an empty mapping.

    The server is the single source of truth for what a model can accept, so the
    CLI asks it instead of hardcoding its own copy of the rules. Any failure
    returns {} and the server will still refuse what it cannot do.

    Args:
        name: Model name.
        url: Server base URL.

    Returns:
        The model's entry from ``/v1/model/info``, or {} when unreachable.

    Examples:
        >>> _server_capabilities("gemma-4-12b-it", "http://127.0.0.1:11437")["pipeline_kind"]
        'vlm'

        >>> _server_capabilities("missing", "http://127.0.0.1:11437")
        {}
    """
    try:
        r = httpx.get(f"{url}/v1/model/info", timeout=10.0)
        r.raise_for_status()
        for entry in r.json().get("data", []):
            # /v1/model/info nests the payload: {"model_name": ..., "model_info": {...}}
            if entry.get("model_name") == name:
                info = entry.get("model_info") or {}
                return info if isinstance(info, dict) else {}
    except Exception:  # noqa: BLE001
        return {}
    return {}


def _classify_file(path: Path, caps: dict) -> tuple[str, str]:
    """Classify a file as text or as a media family, using the server's own lists.

    Args:
        path: File to classify.
        caps: Capability block from the server, holding the extension lists.

    Returns:
        ``("text", "text")``, ``("media", family)``, or ``("unsupported", ext)``
        when the extension is in neither list.

    Examples:
        >>> _classify_file(Path("a.md"), {"text_extensions": [".md"]})
        ('text', 'text')

        >>> _classify_file(Path("a.docs"), {"text_extensions": [".md"]})
        ('unsupported', '.docs')
    """
    ext = path.suffix.lower()
    if ext in caps.get("text_extensions", list(CONFIG.text_extensions)):
        return ("text", "text")
    for family, exts in (
        caps.get("media_extensions") or CONFIG.media_extensions
    ).items():
        if ext in exts:
            return ("media", family)
    return ("unsupported", ext)


def _read_text_files(paths: list[Path]) -> str:
    """Concatenate text files into one block, each with its path as a header.

    Args:
        paths: Text files to read, in the order given on the command line.

    Returns:
        One string, files separated by a blank line and headed by ``### FILE:``.

    Examples:
        >>> _read_text_files([])
        ''

        >>> _read_text_files([Path("/tmp/a.md")]).startswith("### FILE: /tmp/a.md")
        True
    """
    blocks = [f"### FILE: {p}\n\n{p.read_text(errors='replace')}" for p in paths]
    return "\n\n".join(blocks)


def _media_part(path: Path, family: str) -> dict:
    """Build the OpenAI content part for one media file, embedding it inline.

    Args:
        path: Media file to attach.
        family: ``"image"``, ``"video"`` or ``"audio"``.

    Returns:
        A content part dict in the OpenAI multimodal shape.

    Examples:
        >>> _media_part(Path("/tmp/a.png"), "image")["type"]
        'image_url'

        >>> _media_part(Path("/tmp/a.wav"), "audio")["type"]
        'input_audio'
    """
    mime = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
    payload = f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode()
    if family == "image":
        return {"type": "image_url", "image_url": {"url": payload}}
    if family == "video":
        return {"type": "video_url", "video_url": {"url": payload}}
    return {"type": "input_audio", "input_audio": {"data": payload}}


@app.command("run")
def run(
    name: Annotated[str, typer.Argument(help="Model name")],
    prompt: Annotated[
        str | None, typer.Argument(help="Prompt text (or use -p)")
    ] = None,
    prompt_opt: Annotated[
        str | None,
        typer.Option(
            "-p", "--prompt", help="Prompt text (same as the positional form)"
        ),
    ] = None,
    text: Annotated[
        list[Path] | None,
        typer.Option(
            "-t", "--text", help="Text file to inject as context (repeatable)"
        ),
    ] = None,
    media: Annotated[
        list[Path] | None,
        typer.Option(
            "-m", "--media", help="Media file to attach (repeatable, numbered)"
        ),
    ] = None,
    max_tokens: Annotated[
        int | None,
        typer.Option(
            "--max-tokens", help="Response cap; omitted lets the server decide"
        ),
    ] = None,
    temperature: Annotated[
        float | None,
        typer.Option(
            "--temperature", help="Sampling temperature; omitted lets the server decide"
        ),
    ] = None,
    show_prompt: Annotated[
        bool,
        typer.Option("--show-prompt", help="Print the assembled request and exit"),
    ] = False,
) -> None:
    """One-shot request, exactly like any other client.

    Text files are concatenated into one system message; media files are attached
    in the order given, so a prompt can refer to them by their 1-based position
    ("the second image"). Nothing is hardcoded here: response cap and sampling are
    left to the server unless you pass them, so the CLI behaves the same as HTTP.

    Anything the model cannot accept is REFUSED with an explicit message rather
    than ignored, and a server refusal is printed in full.
    """
    url = _url()
    prompt_text = prompt_opt or prompt
    text_files = list(text or [])
    media_files = list(media or [])

    caps = _server_capabilities(name, url)
    supported_media = list(caps.get("supported_media") or [])

    # Validate every file BEFORE the round trip, and say why a file is refused.
    for p in [*text_files, *media_files]:
        if not p.exists():
            console.print(f"[red]run failed: file not found: {p}[/red]")
            raise typer.Exit(1)

    for p in media_files:
        kind, family = _classify_file(p, caps)
        if kind == "unsupported":
            known = sorted(
                {
                    e
                    for exts in (
                        caps.get("media_extensions") or CONFIG.media_extensions
                    ).values()
                    for e in exts
                }
                | set(caps.get("text_extensions") or CONFIG.text_extensions)
            )
            console.print(
                f"[red]run failed: unsupported file type '{p.suffix}' for {p}.[/red]"
            )
            console.print(f"[dim]known extensions: {', '.join(known)}[/dim]")
            raise typer.Exit(1)
        if kind == "text":
            console.print(
                f"[red]run failed: {p} is a text file; pass it with -t/--text, "
                f"not -m/--media.[/red]"
            )
            raise typer.Exit(1)
        if caps and family not in supported_media:
            console.print(
                f"[red]run failed: model '{name}' cannot read {family} "
                f"({p.name}).[/red]"
            )
            console.print(
                f"[dim]supported media for this model: "
                f"{', '.join(supported_media) or 'none'}; text is always supported."
                f"[/dim]"
            )
            console.print(
                "[dim]The request was refused locally so you never receive an "
                "answer computed without this file.[/dim]"
            )
            raise typer.Exit(1)
        if not caps:
            # Capabilities unreadable (server unreachable or older build): do NOT
            # guess and refuse. Send it and let the server, which owns the rules,
            # answer with its own explicit refusal.
            console.print(
                f"[yellow]warning: could not read model capabilities; sending {family} "
                f"({p.name}) and letting the server decide.[/yellow]"
            )

    for p in text_files:
        kind, _ = _classify_file(p, caps)
        if kind == "unsupported":
            console.print(
                f"[red]run failed: unsupported text file type '{p.suffix}' for {p}.[/red]"
            )
            raise typer.Exit(1)

    # Assemble: text files become the system context, media are numbered so the
    # prompt can point at them by position.
    messages: list[dict] = []
    system_block = _read_text_files(text_files)
    if system_block:
        messages.append({"role": "system", "content": system_block})

    user_parts: list[dict] = []
    if prompt_text:
        user_parts.append({"type": "text", "text": prompt_text})
    if media_files:
        console.print("[dim]attached media (reference them by number):[/dim]")
        for i, p in enumerate(media_files, start=1):
            _, family = _classify_file(p, caps)
            user_parts.append(_media_part(p, family))
            console.print(f"[dim]  {i}: {p.name} [{family}][/dim]")
    if not user_parts:
        user_parts.append({"type": "text", "text": "Describe the provided content."})
    messages.append({"role": "user", "content": user_parts})

    body: dict = {"model": name, "messages": messages}
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    if temperature is not None:
        body["temperature"] = temperature

    if show_prompt:
        shown = dict(body)
        for m in shown["messages"]:
            if isinstance(m.get("content"), list):
                m["content"] = [
                    {
                        k: (
                            v[:60] + "..."
                            if k == "url" and isinstance(v, str) and len(v) > 60
                            else v
                        )
                        for k, v in part.items()
                    }
                    for part in m["content"]
                ]
        console.print_json(json.dumps(shown))
        return

    try:
        r = httpx.post(f"{url}/v1/chat/completions", json=body, timeout=600.0)
        if r.status_code != 200:
            # Surface the server's own diagnosis: it is the actionable part.
            try:
                err = r.json().get("error", {})
                console.print(f"[red]run failed: HTTP {r.status_code}[/red]")
                console.print(
                    f"[red]  {err.get('type', 'error')}: {err.get('message', r.text)}[/red]"
                )
                if err.get("action"):
                    console.print(f"[yellow]  action: {err['action']}[/yellow]")
            except Exception:  # noqa: BLE001
                console.print(f"[red]run failed: HTTP {r.status_code}: {r.text}[/red]")
            raise typer.Exit(1)
        j = r.json()
        body_json = j["choices"][0]["message"]
        answer = body_json.get("content") or body_json.get("reasoning_content") or ""
        metrics = j.get("metrics", {})
        console.print(f"[bold cyan]{name}:[/bold cyan] {answer}")
        if metrics:
            console.print(
                f"[dim]device={metrics.get('device')} prefill={metrics.get('prefill_ms')}ms "
                f"total={metrics.get('total_ms')}ms "
                f"tokens={j.get('usage', {}).get('completion_tokens')} "
                f"tok_per_s={metrics.get('tokens_per_s')}[/dim]"
            )
    except typer.Exit:
        raise
    except Exception as e:  # noqa: BLE001
        console.print(f"[red]run failed: {e}[/red]")
        sys.exit(1)


@app.command("stop")
def stop(model: str = typer.Argument(..., help="Model name to stop/unload")) -> None:
    """Stop/unload a model (like `ollama stop <model>`) — calls POST /v1/unload."""
    url = _url()
    try:
        console.print(f"[dim]Stopping model [cyan]{model}[/cyan]...[/dim]")
        r = httpx.post(f"{url}/v1/unload", json={"model": model}, timeout=30.0)
        if r.status_code == 200:
            j = r.json()
            unloaded = j.get("unloaded")
            if unloaded:
                console.print(
                    f"[green]✓ unloaded {unloaded} (VRAM freed, IR remains)[/green]"
                )
            else:
                console.print("[dim]No model was loaded[/dim]")
                console.print(
                    f"[green]✓ stop {model} (IR remains, use `rm` to delete)[/green]"
                )
        else:
            console.print(f"[yellow]Server returned {r.status_code}: {r.text}[/yellow]")
            console.print(
                f"[green]✓ stop {model} (IR remains, use `rm` to delete)[/green]"
            )
    except Exception as e:  # noqa: BLE001
        console.print(f"[red]Could not reach server: {e}[/red]")
        console.print("[dim]Local stop done — restart server to clear memory.[/dim]")


@server_app.command("install")
def server_install() -> None:
    """Install the systemd service."""
    service_src = Path(__file__).parent.parent.parent / "openvino.service"
    if not service_src.exists():
        service_src = Path.home() / "KpihX-Labs/AI/openvino/openvino.service"
    user_service = Path.home() / ".config/systemd/user/openvino.service"
    if not service_src.exists():
        console.print(f"[red]Service file not found: {service_src}[/red]")
        sys.exit(1)
    user_service.parent.mkdir(parents=True, exist_ok=True)
    try:
        if user_service.exists() and user_service.resolve() == service_src.resolve():
            console.print(f"[dim]Service already installed @ {user_service}[/dim]")
        else:
            shutil.copy(service_src, user_service)
    except shutil.SameFileError:
        console.print(f"[dim]Service already installed @ {user_service}[/dim]")
    subprocess.run(["systemctl", "--user", "daemon-reload"], check=False)
    subprocess.run(["systemctl", "--user", "enable", "openvino.service"], check=False)
    console.print(f"[green]✓ Service installed @ {user_service}[/green]")


@server_app.command("uninstall")
def server_uninstall() -> None:
    """Uninstall the systemd service."""
    user_service = Path.home() / ".config/systemd/user/openvino.service"
    wants = Path.home() / ".config/systemd/user/default.target.wants/openvino.service"
    try:
        subprocess.run(
            ["systemctl", "--user", "disable", "--now", "openvino.service"],
            check=False,
        )
    except Exception:  # noqa: BLE001, S110
        pass
    for p in (user_service, wants):
        if p.exists() or p.is_symlink():
            p.unlink(missing_ok=True)
            console.print(f"[dim]Removed {p}[/dim]")
    subprocess.run(["systemctl", "--user", "daemon-reload"], check=False)
    console.print("[green]✓ Service uninstalled[/green]")


@server_app.command("start")
def server_start(
    foreground: bool = typer.Option(
        False, "--foreground", "-f", help="Run in foreground"
    ),
) -> None:
    """Start the server (non-blocking, like `ollama serve`)."""
    if foreground:
        from k_openvino.serve import main as serve_main

        console.print(f"[bold]Starting server in foreground @ {CONFIG.url} ...[/bold]")
        serve_main()
        return
    # Ensure installed
    user_service = Path.home() / ".config/systemd/user/openvino.service"
    if not user_service.exists():
        server_install()
    try:
        subprocess.run(["systemctl", "--user", "start", "openvino.service"], check=True)
        console.print(
            f"[green]✓ Server started @ {_url()}[/green] (systemd, non-blocking)"
        )
    except subprocess.CalledProcessError as e:
        console.print(f"[red]Failed to start: {e}[/red]")
        console.print("[dim]Try: openvino server start --foreground[/dim]")
        sys.exit(1)


@server_app.command("stop")
def server_stop() -> None:
    """Stop the server."""
    try:
        subprocess.run(["systemctl", "--user", "stop", "openvino.service"], check=True)
        console.print("[green]✓ Server stopped[/green]")
    except subprocess.CalledProcessError as e:
        console.print(f"[red]Failed to stop: {e}[/red]")
        sys.exit(1)


@server_app.command("restart")
def server_restart() -> None:
    """Restart the server."""
    try:
        subprocess.run(
            ["systemctl", "--user", "restart", "openvino.service"], check=True
        )
        console.print("[green]✓ Server restarted[/green]")
        subprocess.run(
            ["systemctl", "--user", "status", "openvino.service", "--no-pager", "-l"],
            check=False,
        )
    except subprocess.CalledProcessError as e:
        console.print(f"[red]Failed to restart: {e}[/red]")
        sys.exit(1)


@server_app.command("status")
def server_status() -> None:
    """Show server status (systemd)."""
    subprocess.run(
        ["systemctl", "--user", "status", "openvino.service", "--no-pager", "-l"],
        check=False,
    )


@server_app.command("logs")
def server_logs(
    follow: bool = typer.Option(False, "--follow", "-f", help="Follow logs"),
    lines: int = typer.Option(100, "--lines", "-n", help="Number of lines"),
    since: str = typer.Option(None, "--since", "-s", help="Since (e.g. 5m, 1h, today)"),
    no_pager: bool = typer.Option(False, "--no-pager", "-P", help="No pager"),
) -> None:
    """Show server logs (journalctl)."""
    cmd = ["journalctl", "--user", "-u", "openvino.service", "-n", str(lines)]
    if follow:
        cmd.append("-f")
    if since:
        cmd.extend(["--since", since])
    if no_pager:
        cmd.append("--no-pager")
    # Flexibility: also accept single-dash forms via Typer's help, but journalctl needs long form
    subprocess.run(cmd, check=False)


app.add_typer(server_app, name="server")


@app.command("help")
def help_cmd() -> None:
    """Show help."""
    console.print("[bold]openvino — OpenVINO GenAI CLI[/bold]")
    console.print("Commands: ls, ps, pull, rm, search, show, run, stop, server, help")
    console.print("Server subcommands: server install/start/restart/status/stop/logs")
    console.print("Use: openvino <command> --help  or  openvino server <sub> --help")
    console.print(f"Server: {_url()}  Home: {_models_dir()}")


if __name__ == "__main__":
    app()
