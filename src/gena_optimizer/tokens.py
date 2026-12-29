"""Token counting.

A token counter is any ``Callable[[str], int]``. The default is a dependency-free
estimate; pass a tokenizer-backed counter when you need exact numbers.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable

from gena_optimizer.types import Message

TokenCounter = Callable[[str], int]

_CHARS_PER_TOKEN = 4
_CYRILLIC_CHARS_PER_TOKEN = 2.5
_CJK_CHARS_PER_TOKEN = 1.5
_SYMBOL_DIGIT_CHARS_PER_TOKEN = 1.0
_TOKENS_PER_MESSAGE = 4  # rough cost of role and message framing

# Empirically calibrated (latin_chars_per_token, cyrillic_chars_per_token) presets from the
# 14-tokenizer fertility audit. Prevents global-BPE heuristics (2.5 chars/tok) from over-counting
# RU-adapted tokenizers (e.g. YandexGPT 5.2 chars/tok, GigaChat/T-Pro 4.8 chars/tok).
CALIBRATED_CYRILLIC_PRESETS: dict[str, tuple[float, float]] = {
    "conservative": (4.0, 2.5),
    "yandex": (5.3, 5.2),
    "gigachat": (5.3, 4.8),
    "tpro": (5.4, 4.8),
    "o200k": (5.6, 4.1),
    "deepseek": (5.5, 3.6),
    "qwen": (5.5, 3.2),
    "cl100k": (5.6, 2.3),
}


def _is_cyrillic(char: str) -> bool:
    code = ord(char)
    return 0x0400 <= code <= 0x052F or 0x2DE0 <= code <= 0x2DFF or 0xA640 <= code <= 0xA69F


def _is_cjk(char: str) -> bool:
    code = ord(char)
    return (
        0x3040 <= code <= 0x30FF
        or 0x3400 <= code <= 0x4DBF
        or 0x4E00 <= code <= 0x9FFF
        or 0xAC00 <= code <= 0xD7AF
    )


def approximate_token_count(text: str) -> int:
    """Estimate tokens as one per four characters (a common rule of thumb for English)."""
    return math.ceil(len(text) / _CHARS_PER_TOKEN)


def script_aware_token_count(
    text: str,
    *,
    latin_chars_per_token: float = _CHARS_PER_TOKEN,
    cyrillic_chars_per_token: float = _CYRILLIC_CHARS_PER_TOKEN,
    cjk_chars_per_token: float = _CJK_CHARS_PER_TOKEN,
    symbol_digit_chars_per_token: float | None = None,
) -> int:
    """Estimate tokens accounting for BPE fertility on Cyrillic, CJK, and structured symbols/digits.

    Global multilingual tokenizers typically require ~1.4x-2.0x more tokens per
    character on Cyrillic than on English prose, and ~1.0 char/token on dense
    JSON/XML/log digits and punctuation. Passing ``symbol_digit_chars_per_token``
    enables 4-class counting that avoids ~1.6x-1.9x undercounts on telemetry logs.
    """
    if latin_chars_per_token <= 0 or cyrillic_chars_per_token <= 0 or cjk_chars_per_token <= 0:
        raise ValueError("chars_per_token parameters must be positive")
    if symbol_digit_chars_per_token is not None and symbol_digit_chars_per_token <= 0:
        raise ValueError("symbol_digit_chars_per_token must be positive")
    if not text:
        return 0
    latin_inv = 1.0 / latin_chars_per_token
    cyrillic_inv = 1.0 / cyrillic_chars_per_token
    cjk_inv = 1.0 / cjk_chars_per_token
    sym_inv = (1.0 / symbol_digit_chars_per_token) if symbol_digit_chars_per_token else None
    estimate = 0.0
    for char in text:
        if _is_cyrillic(char):
            estimate += cyrillic_inv
        elif _is_cjk(char):
            estimate += cjk_inv
        elif sym_inv is not None and not (char.isascii() and (char.isalpha() or char == " ")):
            estimate += sym_inv
        else:
            estimate += latin_inv
    return math.ceil(estimate)


def script_aware_counter(
    *,
    latin_chars_per_token: float = _CHARS_PER_TOKEN,
    cyrillic_chars_per_token: float = _CYRILLIC_CHARS_PER_TOKEN,
    cjk_chars_per_token: float = _CJK_CHARS_PER_TOKEN,
    symbol_digit_chars_per_token: float | None = None,
) -> TokenCounter:
    """Return a configured :func:`script_aware_token_count` callable."""
    if latin_chars_per_token <= 0 or cyrillic_chars_per_token <= 0 or cjk_chars_per_token <= 0:
        raise ValueError("chars_per_token parameters must be positive")
    if symbol_digit_chars_per_token is not None and symbol_digit_chars_per_token <= 0:
        raise ValueError("symbol_digit_chars_per_token must be positive")
    return lambda text: script_aware_token_count(
        text,
        latin_chars_per_token=latin_chars_per_token,
        cyrillic_chars_per_token=cyrillic_chars_per_token,
        cjk_chars_per_token=cjk_chars_per_token,
        symbol_digit_chars_per_token=symbol_digit_chars_per_token,
    )


def calibrated_script_counter(
    preset: str = "conservative",
    *,
    symbol_digit_chars_per_token: float | None = _SYMBOL_DIGIT_CHARS_PER_TOKEN,
) -> TokenCounter:
    """Return a 4-class script-aware counter calibrated for a specific tokenizer family.

    Valid presets: ``conservative``, ``yandex``, ``gigachat``, ``tpro``, ``o200k``,
    ``deepseek``, ``qwen``, ``cl100k``. Includes ``symbol_digit_chars_per_token=1.0``
    by default so JSON/telemetry logs stay within ~0.90x-1.12x of provider token counts.
    """
    key = preset.strip().lower()
    if key not in CALIBRATED_CYRILLIC_PRESETS:
        valid = ", ".join(sorted(CALIBRATED_CYRILLIC_PRESETS))
        raise ValueError(f"unknown counter preset {preset!r}; valid presets: {valid}")
    latin_cpt, cyrillic_cpt = CALIBRATED_CYRILLIC_PRESETS[key]
    return script_aware_counter(
        latin_chars_per_token=latin_cpt,
        cyrillic_chars_per_token=cyrillic_cpt,
        symbol_digit_chars_per_token=symbol_digit_chars_per_token,
    )


def tiktoken_counter(encoding: str = "o200k_base") -> TokenCounter:
    """Return an exact counter backed by ``tiktoken`` (``pip install gena-optimizer[tiktoken]``)."""
    try:
        import tiktoken
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "tiktoken is not installed; run: pip install 'gena-optimizer[tiktoken]'"
        ) from exc
    encoder = tiktoken.get_encoding(encoding)
    return lambda text: len(encoder.encode(text))


def count_message_tokens(
    messages: Iterable[Message], counter: TokenCounter = approximate_token_count
) -> int:
    """Count the tokens in a conversation, including a small per-message overhead."""
    return sum(counter(message.content) + _TOKENS_PER_MESSAGE for message in messages)
