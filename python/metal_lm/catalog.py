"""Hardware-aware compatible model catalog & memory-fit recommender for Apple Silicon."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .hub import (
    SUPPORTED_MODEL_TYPES,
    check_config_compatibility,
    default_model_dir,
    format_precision_from_config,
    list_local_models,
)
from .native import DeviceInfo, MetalLMError, get_device_info


@dataclass(frozen=True)
class CatalogModel:
    """Curated model entry compatible with metal-lm."""

    repo_id: str
    name: str
    model_type: str
    params_b: float
    precision: str
    weight_gb: float
    num_layers: int
    num_kv_heads: int
    head_dim: int
    max_ctx: int
    tasks: tuple[str, ...]
    summary: str
    pull_extra_args: str = ""
    requires_bf16: bool = True
    is_causal: bool = True
    is_moe: bool = False

    def kv_gb_for_ctx(self, ctx: int) -> float:
        """Estimate GPU-private KV cache footprint (GiB) at `ctx` tokens (2 bytes/elem)."""
        clamped_ctx = max(0, int(ctx))
        if not self.is_causal:
            # Bidirectional models only hold the single-pass input length (short scratch KV)
            effective_ctx = min(clamped_ctx, 4096)
        else:
            effective_ctx = min(clamped_ctx, self.max_ctx)
        kv_bytes = 2 * self.num_layers * self.num_kv_heads * self.head_dim * 2 * effective_ctx
        return kv_bytes / (1024.0**3)

    def pull_command(self) -> str:
        extra = f" {self.pull_extra_args}" if self.pull_extra_args else ""
        return f"metal-lm pull {self.repo_id}{extra}"


@dataclass(frozen=True)
class HardwareProfile:
    """Detected or overridden Apple Silicon hardware limits."""

    device_name: str
    working_set_gb: float
    supports_bfloat16: bool
    supports_apple9: bool
    is_override: bool = False


@dataclass(frozen=True)
class ModelRecommendation:
    """Evaluated compatibility & memory-fit assessment for a model on target hardware."""

    model: CatalogModel
    fit: str  # "optimal" | "fits" | "tight" | "too_large" | "unsupported_gpu"
    compatible: bool
    kv_gb: float
    overhead_gb: float
    total_gb: float
    budget_utilization_pct: float
    recommended_max_ctx: int
    installed: bool
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo_id": self.model.repo_id,
            "name": self.model.name,
            "model_type": self.model.model_type,
            "params_b": self.model.params_b,
            "precision": self.model.precision,
            "tasks": list(self.model.tasks),
            "summary": self.model.summary,
            "is_causal": self.model.is_causal,
            "is_moe": self.model.is_moe,
            "fit": self.fit,
            "compatible": self.compatible,
            "weight_gb": round(self.model.weight_gb, 2),
            "kv_gb": round(self.kv_gb, 2),
            "overhead_gb": round(self.overhead_gb, 2),
            "total_gb": round(self.total_gb, 2),
            "budget_utilization_pct": round(self.budget_utilization_pct, 1),
            "recommended_max_ctx": self.recommended_max_ctx,
            "installed": self.installed,
            "pull_command": self.model.pull_command(),
            "reason": self.reason,
        }


# Curated HuggingFace models verified against metal-lm's supported architectures & formats.
CURATED_CATALOG: tuple[CatalogModel, ...] = (
    CatalogModel(
        repo_id="Qwen/Qwen2.5-0.5B-Instruct",
        name="Qwen2.5 0.5B Instruct",
        model_type="qwen2",
        params_b=0.5,
        precision="BF16",
        weight_gb=0.94,
        num_layers=24,
        num_kv_heads=2,
        head_dim=64,
        max_ctx=32768,
        tasks=("fast", "chat"),
        summary="Ultra-fast BF16 reference model (~145+ tok/s Q4, ~90 tok/s BF16 on M4)",
    ),
    CatalogModel(
        repo_id="mlx-community/gemma-3-1b-it-4bit",
        name="Gemma 3 1B Instruct",
        model_type="gemma3_text",
        params_b=1.0,
        precision="Q4_G64 (BF16)",
        weight_gb=0.70,
        num_layers=26,
        num_kv_heads=1,
        head_dim=256,
        max_ctx=32768,
        tasks=("fast", "chat"),
        summary="Tiny Gemma 3 with sliding-window attention and GeGLU",
    ),
    CatalogModel(
        repo_id="mlx-community/Qwen3-1.7B-4bit",
        name="Qwen3 1.7B",
        model_type="qwen3",
        params_b=1.7,
        precision="Q4_G64 (BF16)",
        weight_gb=1.05,
        num_layers=28,
        num_kv_heads=8,
        head_dim=128,
        max_ctx=40960,
        tasks=("fast", "chat", "reasoning"),
        summary="Compact Qwen3 with QK-Norm and <think> reasoning",
    ),
    CatalogModel(
        repo_id="mlx-community/Llama-3.2-3B-Instruct-4bit",
        name="Llama 3.2 3B Instruct",
        model_type="llama",
        params_b=3.2,
        precision="Q4_G64 (BF16)",
        weight_gb=1.85,
        num_layers=28,
        num_kv_heads=8,
        head_dim=128,
        max_ctx=131072,
        tasks=("fast", "chat"),
        summary="Snappy general-purpose Llama 3.2 with long RoPE scaling",
    ),
    CatalogModel(
        repo_id="mlx-community/Qwen3-4B-4bit",
        name="Qwen3 4B",
        model_type="qwen3",
        params_b=4.0,
        precision="Q4_G64 (BF16)",
        weight_gb=2.30,
        num_layers=36,
        num_kv_heads=8,
        head_dim=128,
        max_ctx=40960,
        tasks=("chat", "reasoning", "code"),
        summary="High-quality compact Qwen3 reasoning & coding model",
    ),
    CatalogModel(
        repo_id="mlx-community/gemma-3-4b-it-4bit",
        name="Gemma 3 4B Instruct",
        model_type="gemma3",
        params_b=4.3,
        precision="Q4_G64 (BF16)",
        weight_gb=2.55,
        num_layers=34,
        num_kv_heads=4,
        head_dim=256,
        max_ctx=131072,
        tasks=("chat",),
        summary="Gemma 3 4B text tower (dual local/global RoPE, head_dim=256)",
    ),
    CatalogModel(
        repo_id="mlx-community/Mistral-7B-Instruct-v0.3-4bit",
        name="Mistral 7B Instruct v0.3",
        model_type="mistral",
        params_b=7.2,
        precision="Q4_G64 (BF16)",
        weight_gb=4.10,
        num_layers=32,
        num_kv_heads=8,
        head_dim=128,
        max_ctx=32768,
        tasks=("chat",),
        summary="Classic fast 7B Mistral Instruct with native tool calling",
    ),
    CatalogModel(
        repo_id="mlx-community/Qwen2.5-Coder-7B-Instruct-4bit",
        name="Qwen2.5 Coder 7B Instruct",
        model_type="qwen2",
        params_b=7.6,
        precision="Q4_G64 (BF16)",
        weight_gb=4.30,
        num_layers=28,
        num_kv_heads=4,
        head_dim=128,
        max_ctx=32768,
        tasks=("code", "chat"),
        summary="Fast coding-agent workhorse for `metal-lm serve` (pi, Aider, OpenCode)",
    ),
    CatalogModel(
        repo_id="mlx-community/Meta-Llama-3.1-8B-Instruct-4bit",
        name="Llama 3.1 8B Instruct",
        model_type="llama",
        params_b=8.0,
        precision="Q4_G64 (BF16)",
        weight_gb=4.55,
        num_layers=32,
        num_kv_heads=8,
        head_dim=128,
        max_ctx=131072,
        tasks=("chat",),
        summary="Balanced 8B Llama 3.1 with 128K RoPE context",
    ),
    CatalogModel(
        repo_id="mlx-community/Qwen3-8B-4bit",
        name="Qwen3 8B",
        model_type="qwen3",
        params_b=8.2,
        precision="Q4_G64 (BF16)",
        weight_gb=4.70,
        num_layers=36,
        num_kv_heads=8,
        head_dim=128,
        max_ctx=40960,
        tasks=("chat", "reasoning", "code"),
        summary="Strong 8B all-rounder with QK-Norm, tool calling, and reasoning",
    ),
    CatalogModel(
        repo_id="nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16",
        name="Nemotron 3.5 Decision 8B (Q4)",
        model_type="ministral3",
        params_b=8.0,
        precision="Q4_G64 (BF16)",
        weight_gb=4.70,
        num_layers=32,
        num_kv_heads=8,
        head_dim=128,
        max_ctx=131072,
        tasks=("decision",),
        summary="Bidirectional single-pass decision scoring (`metal-lm decide` & `/v1/decisions`)",
        pull_extra_args="--quantize 4 --drop-source",
        is_causal=False,
    ),
    CatalogModel(
        repo_id="mlx-community/gemma-3-12b-it-4bit",
        name="Gemma 3 12B Instruct",
        model_type="gemma3",
        params_b=12.2,
        precision="Q4_G64 (BF16)",
        weight_gb=7.00,
        num_layers=48,
        num_kv_heads=8,
        head_dim=256,
        max_ctx=131072,
        tasks=("chat",),
        summary="High-quality 12B Gemma 3 with sliding-window attention",
    ),
    CatalogModel(
        repo_id="mlx-community/phi-4-4bit",
        name="Phi-4 14B",
        model_type="phi3",
        params_b=14.7,
        precision="Q4_G64 (BF16)",
        weight_gb=8.30,
        num_layers=40,
        num_kv_heads=10,
        head_dim=128,
        max_ctx=16384,
        tasks=("chat", "reasoning", "code"),
        summary="Strong STEM & reasoning 14B model (zero-copy fused QKV/GateUp)",
    ),
    CatalogModel(
        repo_id="mlx-community/Qwen2.5-Coder-14B-Instruct-4bit",
        name="Qwen2.5 Coder 14B Instruct",
        model_type="qwen2",
        params_b=14.8,
        precision="Q4_G64 (BF16)",
        weight_gb=8.40,
        num_layers=48,
        num_kv_heads=8,
        head_dim=128,
        max_ctx=32768,
        tasks=("code",),
        summary="Strong local 14B coding assistant for 16-24 GB+ Apple Silicon",
    ),
    CatalogModel(
        repo_id="mlx-community/Qwen3-14B-4bit",
        name="Qwen3 14B",
        model_type="qwen3",
        params_b=14.8,
        precision="Q4_G64 (BF16)",
        weight_gb=8.45,
        num_layers=40,
        num_kv_heads=8,
        head_dim=128,
        max_ctx=40960,
        tasks=("chat", "reasoning", "code"),
        summary="Flagship mid-size Qwen3 reasoning & coding model for 16-24 GB+ Macs",
    ),
    CatalogModel(
        repo_id="mlx-community/gemma-3-27b-it-4bit",
        name="Gemma 3 27B Instruct",
        model_type="gemma3",
        params_b=27.4,
        precision="Q4_G64 (BF16)",
        weight_gb=15.50,
        num_layers=62,
        num_kv_heads=16,
        head_dim=128,
        max_ctx=131072,
        tasks=("chat", "reasoning"),
        summary="Large dense Gemma 3 27B for 24-36 GB+ Apple Silicon",
    ),
    CatalogModel(
        repo_id="mlx-community/Qwen3-30B-A3B-4bit",
        name="Qwen3 30B-A3B MoE",
        model_type="qwen3_moe",
        params_b=30.5,
        precision="Q4_G64 (BF16)",
        weight_gb=17.20,
        num_layers=48,
        num_kv_heads=4,
        head_dim=128,
        max_ctx=40960,
        tasks=("moe", "chat", "code", "reasoning"),
        summary="128-expert MoE (3B active) — very fast decode on 32 GB+ Macs",
        is_moe=True,
    ),
    CatalogModel(
        repo_id="mlx-community/Qwen2.5-Coder-32B-Instruct-4bit",
        name="Qwen2.5 Coder 32B Instruct",
        model_type="qwen2",
        params_b=32.8,
        precision="Q4_G64 (BF16)",
        weight_gb=18.50,
        num_layers=64,
        num_kv_heads=8,
        head_dim=128,
        max_ctx=32768,
        tasks=("code",),
        summary="Flagship dense 32B coding model for 32-36 GB+ Apple Silicon",
    ),
    CatalogModel(
        repo_id="mlx-community/Qwen3-32B-4bit",
        name="Qwen3 32B",
        model_type="qwen3",
        params_b=32.8,
        precision="Q4_G64 (BF16)",
        weight_gb=18.55,
        num_layers=64,
        num_kv_heads=8,
        head_dim=128,
        max_ctx=40960,
        tasks=("chat", "reasoning", "code"),
        summary="Flagship dense Qwen3 32B for 36 GB+ Apple Silicon",
    ),
    CatalogModel(
        repo_id="mlx-community/Mixtral-8x7B-Instruct-v0.1-4bit",
        name="Mixtral 8x7B Instruct",
        model_type="mixtral",
        params_b=46.7,
        precision="Q4_G64 (BF16)",
        weight_gb=26.40,
        num_layers=32,
        num_kv_heads=8,
        head_dim=128,
        max_ctx=32768,
        tasks=("moe", "chat"),
        summary="8-expert sparse MoE (top-2 active) for 48-64 GB+ Macs",
        is_moe=True,
    ),
    CatalogModel(
        repo_id="mlx-community/Llama-3.3-70B-Instruct-4bit",
        name="Llama 3.3 70B Instruct",
        model_type="llama",
        params_b=70.6,
        precision="Q4_G64 (BF16)",
        weight_gb=39.60,
        num_layers=80,
        num_kv_heads=8,
        head_dim=128,
        max_ctx=131072,
        tasks=("chat", "reasoning", "code"),
        summary="70B dense frontier model for 64-128 GB Apple Silicon Studios/Max",
    ),
)

VALID_TASKS = frozenset({"fast", "chat", "code", "reasoning", "moe", "decision"})


def detect_hardware_profile(ram_gb_override: float | None = None) -> HardwareProfile:
    """Detect local Apple Silicon GPU capabilities via Metal (or simulate `--ram-gb`)."""
    if ram_gb_override is not None:
        if not math.isfinite(ram_gb_override) or ram_gb_override <= 0:
            raise MetalLMError("--ram-gb must be a finite positive number.")
        # macOS typically allocates ~67-75% of unified RAM to Metal's recommended working set.
        ws_gb = ram_gb_override * (0.75 if ram_gb_override >= 32.0 else 0.72)
        return HardwareProfile(
            device_name=f"Simulated Apple Silicon ({ram_gb_override:g} GB Unified RAM)",
            working_set_gb=ws_gb,
            supports_bfloat16=True,
            supports_apple9=True,
            is_override=True,
        )

    dev: DeviceInfo = get_device_info()
    return HardwareProfile(
        device_name=dev.device_name,
        working_set_gb=dev.recommended_max_working_set_gb,
        supports_bfloat16=dev.supports_bfloat16,
        supports_apple9=dev.supports_apple9,
        is_override=False,
    )


def _recommended_ctx_for_budget(model: CatalogModel, remaining_gb: float, requested_ctx: int) -> int:
    if remaining_gb <= 0.0:
        return 0
    if not model.is_causal:
        return min(requested_ctx, model.max_ctx)
    bytes_per_tok = 2 * model.num_layers * model.num_kv_heads * model.head_dim * 2
    if bytes_per_tok <= 0:
        return min(requested_ctx, model.max_ctx)
    max_fit = int((remaining_gb * (1024.0**3)) // bytes_per_tok)
    # Snap down to clean power-of-two / 1K context tiers
    for tier in (131072, 65536, 32768, 16384, 8192, 4096, 2048, 1024):
        if tier <= max_fit and tier <= model.max_ctx:
            return tier
    return max(0, min(max_fit, model.max_ctx))


def evaluate_catalog_model(
    model: CatalogModel,
    hw: HardwareProfile,
    *,
    ctx: int = 8192,
    installed_names: frozenset[str] = frozenset(),
) -> ModelRecommendation:
    """Evaluate whether `model` is compatible with `hw` and how well it fits in GPU memory."""
    overhead_gb = 0.35 + 0.03 * model.weight_gb
    kv_gb = model.kv_gb_for_ctx(ctx)
    total_gb = model.weight_gb + kv_gb + overhead_gb
    budget = max(0.1, hw.working_set_gb)
    util_pct = 100.0 * total_gb / budget

    short = default_model_dir(model.repo_id).name
    installed = (short in installed_names) or (f"{short}-Q4" in installed_names)

    if model.model_type not in SUPPORTED_MODEL_TYPES:
        return ModelRecommendation(
            model=model,
            fit="unsupported_gpu",
            compatible=False,
            kv_gb=kv_gb,
            overhead_gb=overhead_gb,
            total_gb=total_gb,
            budget_utilization_pct=util_pct,
            recommended_max_ctx=0,
            installed=installed,
            reason=f"Unsupported model_type '{model.model_type}'",
        )

    if model.requires_bf16 and not hw.supports_bfloat16:
        return ModelRecommendation(
            model=model,
            fit="unsupported_gpu",
            compatible=False,
            kv_gb=kv_gb,
            overhead_gb=overhead_gb,
            total_gb=total_gb,
            budget_utilization_pct=util_pct,
            recommended_max_ctx=0,
            installed=installed,
            reason="Requires Apple7+ GPU for BF16",
        )

    # Compute largest context that fits inside 90% of working set
    kv_budget_gb = (0.90 * budget) - model.weight_gb - overhead_gb
    rec_ctx = _recommended_ctx_for_budget(model, kv_budget_gb, ctx)

    if util_pct <= 70.0:
        fit = "optimal"
        reason = "Comfortable headroom for long context & multi-slot KV"
    elif util_pct <= 92.0:
        fit = "fits"
        reason = "Fits within GPU working set"
    elif util_pct <= 105.0:
        fit = "tight"
        reason = "Near Metal working-set limit; use smaller --max-ctx"
    else:
        fit = "too_large"
        reason = f"Needs ~{total_gb:.1f} GB (working set is {budget:.1f} GB)"

    return ModelRecommendation(
        model=model,
        fit=fit,
        compatible=(fit != "too_large"),
        kv_gb=kv_gb,
        overhead_gb=overhead_gb,
        total_gb=total_gb,
        budget_utilization_pct=util_pct,
        recommended_max_ctx=rec_ctx,
        installed=installed,
        reason=reason,
    )


def recommend_models(
    hw: HardwareProfile,
    *,
    ctx: int = 8192,
    task: str | None = None,
    include_all: bool = False,
    models_dir: Path | None = None,
    catalog: Sequence[CatalogModel] = CURATED_CATALOG,
) -> list[ModelRecommendation]:
    """Return hardware-evaluated model recommendations filtered by fit and optional task."""
    installed = frozenset(m.name for m in list_local_models(models_dir))
    task_norm = task.strip().lower() if task else None

    recs: list[ModelRecommendation] = []
    for entry in catalog:
        if task_norm and task_norm not in entry.tasks:
            continue
        rec = evaluate_catalog_model(entry, hw, ctx=ctx, installed_names=installed)
        if not include_all and not rec.compatible:
            continue
        recs.append(rec)
    return recs


def search_hub_compatible_models(
    query: str,
    hw: HardwareProfile,
    *,
    ctx: int = 8192,
    limit: int = 10,
    include_all: bool = False,
    token: str | None = None,
    models_dir: Path | None = None,
) -> list[ModelRecommendation]:
    """Search HuggingFace Hub for safetensors models matching `query`, inspect their
    `config.json`, and filter/rank them for the user's Apple Silicon hardware.
    """
    from huggingface_hub import HfApi

    from .hub import inspect_remote_config

    resolved_token = token or os.environ.get("HF_TOKEN")
    api = HfApi(token=resolved_token)
    installed = frozenset(m.name for m in list_local_models(models_dir))

    try:
        candidates = list(
            api.list_models(
                search=query,
                sort="downloads",
                direction=-1,
                limit=max(limit * 3, 15),
                expand=["siblings"],
            )
        )
    except Exception as exc:
        raise MetalLMError(f"HuggingFace Hub search failed: {exc}") from exc

    results: list[ModelRecommendation] = []
    for info in candidates:
        if len(results) >= limit:
            break
        siblings = getattr(info, "siblings", None) or []
        sf_sizes = [
            int(getattr(s, "size", 0) or 0)
            for s in siblings
            if str(getattr(s, "rfilename", "")).endswith(".safetensors")
        ]
        has_cfg = any(str(getattr(s, "rfilename", "")) == "config.json" for s in siblings)
        if not has_cfg or not sf_sizes:
            continue

        try:
            cfg = inspect_remote_config(info.id, token=resolved_token)
        except MetalLMError:
            continue

        compat, _ = check_config_compatibility(cfg)
        if not compat:
            continue

        text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
        model_type = str(text_cfg.get("model_type") or cfg.get("model_type") or "unknown").lower()
        try:
            n_layers = max(1, int(text_cfg.get("num_hidden_layers") or 32))
            n_q = max(1, int(text_cfg.get("num_attention_heads") or 32))
            n_kv = max(1, int(text_cfg.get("num_key_value_heads") or n_q))
            h_size = max(1, int(text_cfg.get("hidden_size") or 4096))
            head_dim = max(1, int(text_cfg.get("head_dim") or (h_size // max(1, n_q))))
            max_pos = max(1, int(text_cfg.get("max_position_embeddings") or 32768))
        except (TypeError, ValueError):
            continue

        total_sf_bytes = sum(sf_sizes)
        weight_gb = (
            total_sf_bytes / (1024.0**3)
            if total_sf_bytes > 0
            else max(0.5, (n_layers * h_size * h_size * 12) / (2.0 * (1024.0**3)))
        )
        prec = format_precision_from_config(cfg)
        is_moe = bool(text_cfg.get("num_experts") or text_cfg.get("num_local_experts"))
        is_causal = cfg.get("is_causal") is not False and text_cfg.get("is_causal") is not False

        entry = CatalogModel(
            repo_id=info.id,
            name=info.id.split("/")[-1],
            model_type=model_type,
            params_b=0.0,
            precision=prec,
            weight_gb=weight_gb,
            num_layers=n_layers,
            num_kv_heads=n_kv,
            head_dim=head_dim,
            max_ctx=max_pos,
            tasks=(("moe",) if is_moe else (("decision",) if not is_causal else ("chat",))),
            summary=f"HF Hub ({getattr(info, 'downloads', 0) or 0:,} downloads)",
            requires_bf16=("BF16" in prec),
            is_causal=is_causal,
            is_moe=is_moe,
        )
        rec = evaluate_catalog_model(entry, hw, ctx=ctx, installed_names=installed)
        if not include_all and not rec.compatible:
            continue
        results.append(rec)

    return results
