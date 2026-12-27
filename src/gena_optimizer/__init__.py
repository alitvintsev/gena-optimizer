"""gena-optimizer: small, composable tools for shrinking LLM prompts and context."""

from gena_optimizer.base import Optimizer
from gena_optimizer.compaction import (
    COMPACT_EN_STRUCTURED_INSTRUCTIONS,
    COMPACT_RU_INSTRUCTIONS,
    DEFAULT_INSTRUCTIONS,
    SUMMARY_HEADER_RU,
    CompactionResult,
    Compactor,
    auto_language_instructions,
)
from gena_optimizer.errors import (
    CompactionError,
    GenaOptimizerError,
    ModelError,
    TruncatedResponseError,
)
from gena_optimizer.hygiene import (
    DEFAULT_TRANSFORMS,
    PromptHygiene,
    TextTransform,
    collapse_whitespace,
    dedupe_lines,
    json_rows_to_csv,
    minify_json,
    strip_base64,
    strip_html,
)
from gena_optimizer.models import (
    AnthropicModel,
    CallableModel,
    ChatModel,
    OpenAICompatibleModel,
)
from gena_optimizer.pipeline import Pipeline, Result
from gena_optimizer.tokens import (
    CALIBRATED_CYRILLIC_PRESETS,
    TokenCounter,
    approximate_token_count,
    calibrated_script_counter,
    count_message_tokens,
    script_aware_counter,
    script_aware_token_count,
    tiktoken_counter,
)
from gena_optimizer.types import Message, MessageLike, as_messages

__version__ = "0.1.0"

__all__ = [
    "CALIBRATED_CYRILLIC_PRESETS",
    "COMPACT_EN_STRUCTURED_INSTRUCTIONS",
    "COMPACT_RU_INSTRUCTIONS",
    "DEFAULT_INSTRUCTIONS",
    "DEFAULT_TRANSFORMS",
    "SUMMARY_HEADER_RU",
    "AnthropicModel",
    "CallableModel",
    "ChatModel",
    "CompactionError",
    "CompactionResult",
    "Compactor",
    "GenaOptimizerError",
    "Message",
    "MessageLike",
    "ModelError",
    "OpenAICompatibleModel",
    "Optimizer",
    "Pipeline",
    "PromptHygiene",
    "Result",
    "TextTransform",
    "TokenCounter",
    "TruncatedResponseError",
    "__version__",
    "approximate_token_count",
    "as_messages",
    "auto_language_instructions",
    "calibrated_script_counter",
    "collapse_whitespace",
    "count_message_tokens",
    "dedupe_lines",
    "json_rows_to_csv",
    "minify_json",
    "script_aware_counter",
    "script_aware_token_count",
    "strip_base64",
    "strip_html",
    "tiktoken_counter",
]
