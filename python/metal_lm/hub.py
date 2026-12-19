"""HuggingFace Hub model pulling, compatibility checking, and local model discovery."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .native import MetalLMError

SUPPORTED_MODEL_TYPES = frozenset({"qwen2", "llama", "mistral", "ministral3"})

PULL_ALLOW_PATTERNS = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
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
    base_raw = str(cfg.get("torch_dtype") or cfg.get("dtype") or "bfloat16").lower()
    if "float16" in base_raw and "bfloat" not in base_raw:
        base = "F16"
    elif "float32" in base_raw:
        base = "F32"
    else:
        base = "BF16"

    q = cfg.get("quantization") or cfg.get("quantization_config")
    if isinstance(q, dict) and "bits" in q and "group_size" in q:
        return f"Q{q['bits']}_G{q['group_size']} ({base})"
    return base


def check_config_compatibility(cfg: dict[str, Any]) -> tuple[bool, str]:
    model_type = str(cfg.get("model_type") or "").lower()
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

    mode_note = ", bidirectional" if cfg.get("is_causal") is False else ""
    return True, f"Compatible ({model_type}{mode_note}, {format_precision_from_config(cfg)})"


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


def default_model_dir(repo_id: str, base_dir: Path | None = None) -> Path:
    root = base_dir if base_dir is not None else get_models_dir()
    short_name = repo_id.strip("/").split("/")[-1]
    return root / short_name


def resolve_model_path(model_ref: str | Path, models_dir: Path | None = None) -> Path:
    """Resolve a model directory from either an explicit filesystem path or a short name
    stored under `~/.metal-lm/models` (or `./models` as a local fallback).
    """
    ref_str = str(model_ref).strip()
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
        for name in (ref_str, short_name):
            cand = root / name
            if cand.exists():
                return cand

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
    if "/" not in ref_str and not ref_str.startswith((".", "~")):
        store = models_dir if models_dir is not None else get_models_dir()
        return store / ref_str
    return Path(ref_str).expanduser()


def inspect_remote_config(
    repo_id: str,
    revision: str | None = None,
    token: str | None = None,
) -> dict[str, Any]:
    from huggingface_hub import hf_hub_download

    resolved_token = token or os.environ.get("HF_TOKEN")
    try:
        cfg_path = hf_hub_download(
            repo_id=repo_id,
            filename="config.json",
            revision=revision,
            token=resolved_token,
        )
    except Exception as exc:
        raise MetalLMError(f"Failed to fetch config.json for '{repo_id}': {exc}") from exc

    try:
        return json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    except Exception as exc:
        raise MetalLMError(f"Failed to parse remote config.json for '{repo_id}': {exc}") from exc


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

    cfg = inspect_remote_config(repo_id, revision=revision, token=token)
    compatible, note = check_config_compatibility(cfg)
    if not compatible and not force:
        raise MetalLMError(f"{note}\nPass --force to download anyway.")

    target_dir = out_dir if out_dir is not None else default_model_dir(repo_id)
    target_dir.mkdir(parents=True, exist_ok=True)

    resolved_token = token or os.environ.get("HF_TOKEN")
    try:
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(target_dir),
            revision=revision,
            token=resolved_token,
            allow_patterns=PULL_ALLOW_PATTERNS,
        )
    except Exception as exc:
        raise MetalLMError(f"Failed to download '{repo_id}': {exc}") from exc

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
    if not root.exists() or not root.is_dir():
        return []

    found: list[LocalModelInfo] = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir():
            continue
        cfg_path = entry / "config.json"
        if not cfg_path.exists():
            continue
        sf_bytes = _dir_safetensors_bytes(entry)
        if sf_bytes == 0:
            continue
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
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
