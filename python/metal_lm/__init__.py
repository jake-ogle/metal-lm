"""metal-lm Python bindings and CLI."""

from .decision import (
    DecisionConfig,
    PreparedQuestion,
    QuestionResult,
    evaluate_decisions,
    prepare_decision_questions,
)
from .hub import (
    LocalModelInfo,
    PullResult,
    check_config_compatibility,
    get_models_dir,
    list_local_models,
    pull_model,
    resolve_model_path,
    resolve_output_model_path,
)
from .native import (
    BenchResult,
    ChatMessage,
    Engine,
    EngineInfo,
    GenOptions,
    GenStats,
    QuantizeResult,
    Session,
    MetalLMError,
    TelemetrySnapshot,
    quantize_model,
)
from .server import create_app
from .telemetry import TelemetryRecorder
from .tools import ParsedToolCall, ToolCallStreamParser, format_openai_messages

__all__ = [
    "BenchResult",
    "ChatMessage",
    "DecisionConfig",
    "Engine",
    "EngineInfo",
    "GenOptions",
    "GenStats",
    "LocalModelInfo",
    "MetalLMError",
    "ParsedToolCall",
    "PreparedQuestion",
    "PullResult",
    "QuantizeResult",
    "QuestionResult",
    "Session",
    "TelemetryRecorder",
    "TelemetrySnapshot",
    "ToolCallStreamParser",
    "check_config_compatibility",
    "create_app",
    "evaluate_decisions",
    "format_openai_messages",
    "get_models_dir",
    "list_local_models",
    "prepare_decision_questions",
    "pull_model",
    "quantize_model",
    "resolve_model_path",
    "resolve_output_model_path",
]
