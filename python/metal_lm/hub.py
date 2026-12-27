"""HuggingFace Hub model pulling, compatibility checking, and local model discovery."""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .native import MetalLMError

SUPPORTED_MODEL_TYPES = frozenset(
    {
        "qwen2",
        "qwen3",
        "qwen3_moe",
        "llama",
        "mistral",
        "ministral3",
        "mixtral",
        "gemma",
        "gemma2",
        "gemma3",
        "gemma3_text",
        "phi3",
        "inkling2_loop",
    }
)

PULL_ALLOW_PATTERNS = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "processor_config.json",
    "chat_template.jinja",
    "decision.json",
    "decision_template.jinja",
    "*.safetensors",
    "*.safetensors.index.json",
]


@dataclass(frozen=True)
class PullResult:
    repo_id: str
    local_dir: Path
    model_type: str
    architecture: str
    precision: str
    total_bytes: int
    compatible: bool
    compatibility_note: str
    is_causal: bool = True

    @property
    def total_mb(self) -> float:
        return self.total_bytes / (1024.0 * 1024.0)


@dataclass(frozen=True)
class LocalModelInfo:
    name: str
    path: Path
    model_type: str
    architecture: str
    precision: str
    total_bytes: int
    compatible: bool
    is_causal: bool = True

    @property
    def total_mb(self) -> float:
        return self.total_bytes / (1024.0 * 1024.0)


def format_precision_from_config(cfg: dict[str, Any]) -> str:
    text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
    base_raw = str(
        text_cfg.get("torch_dtype")
        or cfg.get("torch_dtype")
        or text_cfg.get("dtype")
        or cfg.get("dtype")
        or "bfloat16"
    ).lower()
    if "float16" in base_raw and "bfloat" not in base_raw:
        base = "F16"
    elif "float32" in base_raw:
        base = "F32"
    else:
        base = "BF16"

    q = cfg.get("quantization") or cfg.get("quantization_config")
    if isinstance(q, dict) and "bits" in q and "group_size" in q:
        return f"Q{q['bits']}_G{q['group_size']} ({base})"
    if cfg.get("metal_lm_inkling2_format"):
        fmt = str(cfg["metal_lm_inkling2_format"]).upper().replace("-", "/")
        return f"{fmt} ({base})"
    if isinstance(q, dict) and q.get("quant_algo"):
        return f"{str(q['quant_algo']).upper()} ({base})"
    return base


def check_config_compatibility(cfg: dict[str, Any]) -> tuple[bool, str]:
    text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
    model_type = str(cfg.get("model_type") or text_cfg.get("model_type") or "").lower()
    archs = cfg.get("architectures") or []
    arch = str(archs[0]) if isinstance(archs, list) and archs else ""

    if model_type not in SUPPORTED_MODEL_TYPES:
        supported = ", ".join(sorted(SUPPORTED_MODEL_TYPES))
        return (
            False,
            f"Unsupported model_type '{model_type or 'unknown'}' (architecture: '{arch or 'unknown'}'). "
            f"metal-lm currently supports: {supported}.",
        )

    q = cfg.get("quantization") or cfg.get("quantization_config")
    if isinstance(q, dict):
        bits = q.get("bits")
        gs = q.get("group_size")
        if bits is not None and bits not in (4, 8):
            return False, f"Unsupported quantization bits={bits} (metal-lm supports 4 or 8)."
        if gs is not None and gs not in (32, 64, 128):
            return False, f"Unsupported quantization group_size={gs} (metal-lm supports 32, 64, or 128)."

    mode_notes: list[str] = []
    if cfg.get("is_causal") is False or text_cfg.get("is_causal") is False:
        mode_notes.append("bidirectional")
    n_exp = (
        text_cfg.get("n_routed_experts")
        or text_cfg.get("num_experts")
        or cfg.get("n_routed_experts")
        or cfg.get("num_experts")
        or cfg.get("num_local_experts")
    )
    k_exp = text_cfg.get("num_experts_per_tok") or cfg.get("num_experts_per_tok")
    if n_exp and k_exp:
        mode_notes.append(f"MoE {n_exp}x top-{k_exp}")
    loop_cfg = text_cfg.get("loop_config") or cfg.get("loop_config")
    num_layers = text_cfg.get("num_hidden_layers") or cfg.get("num_hidden_layers")
    if isinstance(loop_cfg, dict) and isinstance(num_layers, int):
        core_start = loop_cfg.get("core_start")
        core_end = loop_cfg.get("core_end")
        num_passes = loop_cfg.get("num_passes")
        if (
            isinstance(core_start, int)
            and isinstance(core_end, int)
            and isinstance(num_passes, int)
            and core_end > core_start
            and num_passes > 1
        ):
            logical_layers = num_layers + (num_passes - 1) * (core_end - core_start)
            mode_notes.append(f"looped {num_layers}->{logical_layers}")
    suffix = (", " + ", ".join(mode_notes)) if mode_notes else ""
    return True, f"Compatible ({model_type}{suffix}, {format_precision_from_config(cfg)})"


def _dir_safetensors_bytes(model_dir: Path) -> int:
    return sum(p.stat().st_size for p in model_dir.glob("*.safetensors") if p.is_file())


def get_models_dir() -> Path:
    """Return the default `$HOME`-based model store (`~/.metal-lm/models`).

    Respects `METAL_LM_MODELS_DIR` (exact directory) and `METAL_LM_HOME` (`<home>/models`).
    """
    explicit = os.environ.get("METAL_LM_MODELS_DIR")
    if explicit and explicit.strip():
        return Path(explicit).expanduser()
    home_override = os.environ.get("METAL_LM_HOME")
    if home_override and home_override.strip():
        return Path(home_override).expanduser() / "models"
    return Path.home() / ".metal-lm" / "models"


def _validate_store_name(name: str, *, label: str = "model name") -> str:
    ref = name.strip()
    if not ref or "\x00" in ref or "/" in ref or "\\" in ref or ref in (".", ".."):
        raise MetalLMError(
            f"Invalid {label} '{name}'. Pass a plain name with no path separators."
        )
    return ref


def _validate_repo_id(repo_id: str) -> str:
    ref = repo_id.strip()
    if not ref or "\x00" in ref or "\\" in ref or ref.startswith("/") or ref.endswith("/"):
        raise MetalLMError(f"Invalid HuggingFace repo ID '{repo_id}'.")
    parts = ref.split("/")
    if len(parts) > 2 or any(not p or p in (".", "..") for p in parts):
        raise MetalLMError(f"Invalid HuggingFace repo ID '{repo_id}'.")
    return ref


def default_model_dir(repo_id: str, base_dir: Path | None = None) -> Path:
    clean_repo = _validate_repo_id(repo_id)
    root = (base_dir if base_dir is not None else get_models_dir()).resolve()
    short_name = _validate_store_name(clean_repo.split("/")[-1], label="repo model name")
    target = (root / short_name).resolve()
    if target.parent != root:
        raise MetalLMError(f"Resolved model directory escapes model store: {target}")
    return (base_dir if base_dir is not None else get_models_dir()) / short_name


def resolve_model_path(model_ref: str | Path, models_dir: Path | None = None) -> Path:
    """Resolve a model directory from either an explicit filesystem path or a short name
    stored under `~/.metal-lm/models` (or `./models` as a local fallback).
    """
    ref_str = str(model_ref).strip()
    if not ref_str or "\x00" in ref_str:
        raise MetalLMError(f"Invalid model reference: '{model_ref}'.")
    raw = Path(ref_str).expanduser()
    if raw.exists():
        return raw

    store = models_dir if models_dir is not None else get_models_dir()
    short_name = ref_str.strip("/").split("/")[-1] if "/" in ref_str else ref_str

    search_roots = [store]
    local_models = Path.cwd() / "models"
    if local_models.resolve() != store.resolve():
        search_roots.append(local_models)

    for root in search_roots:
        resolved_root = root.resolve()
        for name in (ref_str, short_name):
            if not name or "\\" in name or name in (".", ".."):
                continue
            cand = root / name
            try:
                if cand.resolve().is_relative_to(resolved_root) and cand.exists():
                    return cand
            except OSError:
                continue

    raise MetalLMError(
        f"Model not found: '{model_ref}'.\n"
        f"Checked path '{raw}' and model store '{store}'.\n"
        f"Run 'metal-lm models' to list installed models or 'metal-lm pull <repo>' to download one."
    )


def resolve_output_model_path(out_ref: str | Path, models_dir: Path | None = None) -> Path:
    """Resolve a destination directory for `quantize` / `pull`: bare names go into
    `~/.metal-lm/models/<name>`, while paths containing separators or starting with `.`/`~`
    are used verbatim.
    """
    ref_str = str(out_ref).strip()
    if not ref_str or "\x00" in ref_str or "\\" in ref_str:
        raise MetalLMError(f"Invalid output model path: '{out_ref}'.")
    if "/" not in ref_str and not ref_str.startswith((".", "~")):
        name = _validate_store_name(ref_str, label="output model name")
        store = models_dir if models_dir is not None else get_models_dir()
        return store / name
    return Path(ref_str).expanduser()


def inspect_remote_config(
    repo_id: str,
    revision: str | None = None,
    token: str | None = None,
) -> dict[str, Any]:
    from huggingface_hub import hf_hub_download

    clean_repo = _validate_repo_id(repo_id)
    resolved_token = token or os.environ.get("HF_TOKEN")
    try:
        cfg_path = hf_hub_download(
            repo_id=clean_repo,
            filename="config.json",
            revision=revision,
            token=resolved_token,
        )
    except Exception as exc:
        raise MetalLMError(f"Failed to fetch config.json for '{clean_repo}': {exc}") from exc

    try:
        parsed = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    except Exception as exc:
        raise MetalLMError(f"Failed to parse remote config.json for '{clean_repo}': {exc}") from exc
    if not isinstance(parsed, dict):
        raise MetalLMError(f"Remote config.json for '{clean_repo}' must be a JSON object.")
    return parsed


def pull_model(
    repo_id: str,
    out_dir: Path | None = None,
    revision: str | None = None,
    token: str | None = None,
    force: bool = False,
) -> PullResult:
    """Download a HuggingFace model directory into `~/.metal-lm/models/<name>` (or `out_dir`).

    Pre-checks remote `config.json` before downloading multi-GB weights and aborts
    on unsupported architectures unless `force=True`.
    """
    from huggingface_hub import snapshot_download

    clean_repo = _validate_repo_id(repo_id)
    cfg = inspect_remote_config(clean_repo, revision=revision, token=token)
    compatible, note = check_config_compatibility(cfg)
    if not compatible and not force:
        raise MetalLMError(f"{note}\nPass --force to download anyway.")

    target_dir = out_dir if out_dir is not None else default_model_dir(clean_repo)
    created_target = not target_dir.exists()
    target_dir.mkdir(parents=True, exist_ok=True)

    resolved_token = token or os.environ.get("HF_TOKEN")
    try:
        snapshot_download(
            repo_id=clean_repo,
            local_dir=str(target_dir),
            revision=revision,
            token=resolved_token,
            allow_patterns=PULL_ALLOW_PATTERNS,
        )
    except Exception as exc:
        if created_target and target_dir.exists():
            # Clean up empty directory or incomplete download created by this call.
            try:
                if not any(target_dir.iterdir()):
                    target_dir.rmdir()
                elif _dir_safetensors_bytes(target_dir) == 0:
                    shutil.rmtree(target_dir)
            except OSError:
                pass
        raise MetalLMError(f"Failed to download '{clean_repo}': {exc}") from exc

    archs = cfg.get("architectures") or []
    arch = str(archs[0]) if isinstance(archs, list) and archs else ""
    return PullResult(
        repo_id=repo_id,
        local_dir=target_dir,
        model_type=str(cfg.get("model_type") or "unknown"),
        architecture=arch,
        precision=format_precision_from_config(cfg),
        total_bytes=_dir_safetensors_bytes(target_dir),
        compatible=compatible,
        compatibility_note=note,
        is_causal=cfg.get("is_causal") is not False,
    )


def list_local_models(models_dir: Path | None = None) -> list[LocalModelInfo]:
    root = models_dir if models_dir is not None else get_models_dir()
    try:
        if not root.exists() or not root.is_dir():
            return []
        entries = sorted(root.iterdir())
    except OSError:
        return []

    found: list[LocalModelInfo] = []

    for entry in entries:
        try:
            if not entry.is_dir():
                continue
            cfg_path = entry / "config.json"
            if not cfg_path.exists():
                continue
            sf_bytes = _dir_safetensors_bytes(entry)
            if sf_bytes == 0:
                continue
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            if not isinstance(cfg, dict):
                continue
        except Exception:
            continue

        archs = cfg.get("architectures") or []
        arch = str(archs[0]) if isinstance(archs, list) and archs else ""
        compat, _ = check_config_compatibility(cfg)
        found.append(
            LocalModelInfo(
                name=entry.name,
                path=entry,
                model_type=str(cfg.get("model_type") or "unknown"),
                architecture=arch,
                precision=format_precision_from_config(cfg),
                total_bytes=sf_bytes,
                compatible=compat,
                is_causal=cfg.get("is_causal") is not False,
            )
        )
    return found


def _dir_total_bytes(path: Path) -> int:
    if path.is_symlink() or not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for p in path.rglob("*"):
        if p.is_file() and not p.is_symlink():
            total += p.stat().st_size
    return total


def remove_local_model(
    model_name: str,
    models_dir: Path | None = None,
) -> tuple[Path, int]:
    """Safely remove a model directory (or symlink) from `~/.metal-lm/models`.

    Refuses paths that escape the model store directory. Returns `(removed_path, freed_bytes)`.
    """
    ref = _validate_store_name(model_name, label="model name")

    store = (models_dir if models_dir is not None else get_models_dir()).resolve()
    target = store / ref
    if not target.exists() and not target.is_symlink():
        raise MetalLMError(
            f"Model '{model_name}' not found in '{store}'. Run 'metal-lm models' to list installed models."
        )

    if target.parent.resolve() != store:
        raise MetalLMError(f"Refusing to remove path outside model store: {target}")

    freed = _dir_total_bytes(target)
    if target.is_symlink() or target.is_file():
        target.unlink()
    else:
        shutil.rmtree(target)
    return target, freed
