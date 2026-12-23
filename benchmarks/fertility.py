"""Deterministic Cyrillic vs English tokenizer fertility audit.

Measures exact chars/token, bytes/token, cross-lingual token premium (f_RU/EN),
and local estimator error (approximate chars/4, o200k_base, script_aware) across
offline counters and optional public Hugging Face tokenizers (RU-adapted vs global).

Default CLI runs offline (tiktoken + built-in estimators) with zero network access.
Pass ``--hf`` to also benchmark public Hugging Face tokenizers (downloads small
tokenizer metadata only, never model weights).
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from gena_optimizer import (
    approximate_token_count,
    script_aware_token_count,
    tiktoken_counter,
)

from .dataset import load

CounterFn = Callable[[str], int]

DEFAULT_HF_TOKENIZERS: tuple[tuple[str, str, str], ...] = (
    # (label, group, hf_repo_id)
    ("T-pro-it-2.0", "ru_adapted", "t-tech/T-pro-it-2.0"),
    ("T-lite-it-2.1", "ru_adapted", "t-tech/T-lite-it-2.1"),
    ("YandexGPT-5-Lite-8B", "ru_adapted", "yandex/YandexGPT-5-Lite-8B-instruct"),
    ("GigaChat3-10B-A1.8B", "ru_adapted", "ai-sage/GigaChat3-10B-A1.8B"),
    ("GigaChat-20B-A3B", "ru_adapted", "ai-sage/GigaChat-20B-A3B-instruct"),
    ("Qwen3-8B", "global_llm", "Qwen/Qwen3-8B"),
    ("Qwen2.5-7B", "global_llm", "Qwen/Qwen2.5-7B-Instruct"),
    ("DeepSeek-V3", "global_llm", "deepseek-ai/DeepSeek-V3"),
    (
        "LLMLingua2-XLM-R",
        "compressor_encoder",
        "microsoft/llmlingua-2-xlm-roberta-large-meetingbank",
    ),
    ("XProvence-BGE-M3", "compressor_encoder", "BAAI/bge-reranker-v2-m3"),
)


@dataclass(frozen=True, slots=True)
class TokenizerAuditRow:
    """Measured tokenization statistics across paired RU and EN dialogues."""

    name: str
    group: str
    source: str
    ru_cases: int
    en_cases: int
    ru_mean_chars: float
    en_mean_chars: float
    ru_mean_tokens: float
    en_mean_tokens: float
    ru_chars_per_token: float
    en_chars_per_token: float
    ru_bytes_per_token: float
    en_bytes_per_token: float
    raw_token_ratio_ru_en: float
    per_char_fertility_ru_en: float
    ratio_vs_approx4_ru: float
    ratio_vs_script_aware_ru: float
    ratio_vs_o200k_ru: float | None
    mape_approx4_ru: float
    mape_script_aware_ru: float
    mape_o200k_ru: float | None


def case_text(case: dict[str, Any]) -> str:
    """Join a case's history and question into one evaluation string."""
    parts = [msg["content"] for msg in case["history"]]
    parts.append(case["question"])
    return "\n\n".join(parts)


def evaluate_tokenizer(
    name: str,
    group: str,
    source: str,
    counter: CounterFn,
    cases: Sequence[dict[str, Any]],
    *,
    o200k_fn: CounterFn | None = None,
) -> TokenizerAuditRow:
    """Compute exact fertility and estimator-bias metrics on RU/EN cases."""
    by_lang: dict[str, list[str]] = defaultdict(list)
    for case in cases:
        by_lang[case["language"]].append(case_text(case))

    ru_texts = by_lang["ru"]
    en_texts = by_lang["en"]
    if not ru_texts or not en_texts:
        raise ValueError("cases must include both 'ru' and 'en' items")

    ru_chars = [len(t) for t in ru_texts]
    en_chars = [len(t) for t in en_texts]
    ru_bytes = [len(t.encode("utf-8")) for t in ru_texts]
    en_bytes = [len(t.encode("utf-8")) for t in en_texts]
    ru_toks = [counter(t) for t in ru_texts]
    en_toks = [counter(t) for t in en_texts]

    ru_mean_chars = sum(ru_chars) / len(ru_chars)
    en_mean_chars = sum(en_chars) / len(en_chars)
    ru_mean_toks = sum(ru_toks) / len(ru_toks)
    en_mean_toks = sum(en_toks) / len(en_toks)
    ru_cpt = sum(ru_chars) / sum(ru_toks)
    en_cpt = sum(en_chars) / sum(en_toks)
    ru_bpt = sum(ru_bytes) / sum(ru_toks)
    en_bpt = sum(en_bytes) / sum(en_toks)

    approx4_ru = [approximate_token_count(t) for t in ru_texts]
    script_ru = [script_aware_token_count(t) for t in ru_texts]

    def _mape(estimates: list[int], actuals: list[int]) -> float:
        return sum(abs(e - a) / a for e, a in zip(estimates, actuals, strict=True)) / len(actuals)

    ratio_o200k: float | None = None
    mape_o200k: float | None = None
    if o200k_fn is not None:
        o200k_ru = [o200k_fn(t) for t in ru_texts]
        ratio_o200k = sum(ru_toks) / sum(o200k_ru)
        mape_o200k = _mape(o200k_ru, ru_toks)

    return TokenizerAuditRow(
        name=name,
        group=group,
        source=source,
        ru_cases=len(ru_texts),
        en_cases=len(en_texts),
        ru_mean_chars=round(ru_mean_chars, 1),
        en_mean_chars=round(en_mean_chars, 1),
        ru_mean_tokens=round(ru_mean_toks, 1),
        en_mean_tokens=round(en_mean_toks, 1),
        ru_chars_per_token=round(ru_cpt, 3),
        en_chars_per_token=round(en_cpt, 3),
        ru_bytes_per_token=round(ru_bpt, 3),
        en_bytes_per_token=round(en_bpt, 3),
        raw_token_ratio_ru_en=round(ru_mean_toks / en_mean_toks, 3),
        per_char_fertility_ru_en=round(en_cpt / ru_cpt, 3),
        ratio_vs_approx4_ru=round(sum(ru_toks) / sum(approx4_ru), 3),
        ratio_vs_script_aware_ru=round(sum(ru_toks) / sum(script_ru), 3),
        ratio_vs_o200k_ru=round(ratio_o200k, 3) if ratio_o200k is not None else None,
        mape_approx4_ru=round(_mape(approx4_ru, ru_toks), 4),
        mape_script_aware_ru=round(_mape(script_ru, ru_toks), 4),
        mape_o200k_ru=round(mape_o200k, 4) if mape_o200k is not None else None,
    )


def load_hf_counter(repo_id: str) -> CounterFn:
    """Load only the tokenizer metadata from Hugging Face and return a token counter.

    Tries ``AutoTokenizer`` first, then falls back cleanly to raw ``tokenizer.json``
    (bypasses model-config schema quirks such as GigaChat3) or raw SentencePiece
    ``tokenizer.model`` (such as YandexGPT-5-Lite).
    """
    try:
        from transformers import AutoTokenizer  # type: ignore[import-not-found]

        tok = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=False)
        return lambda text: len(tok.encode(text, add_special_tokens=False))
    except Exception as auto_exc:
        from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

        try:
            from tokenizers import Tokenizer  # type: ignore[import-not-found]

            tok_json = hf_hub_download(repo_id, "tokenizer.json")
            fast_tok = Tokenizer.from_file(tok_json)
            return lambda text: len(fast_tok.encode(text, add_special_tokens=False).ids)
        except Exception:
            pass
        try:
            import sentencepiece as spm  # type: ignore[import-not-found]

            sp_path = hf_hub_download(repo_id, "tokenizer.model")
            sp = spm.SentencePieceProcessor()
            sp.load(sp_path)
            return lambda text: len(sp.encode(text))
        except Exception:
            raise auto_exc from None


def run_audit(
    *,
    cases: Sequence[dict[str, Any]] | None = None,
    include_tiktoken: bool = False,
    include_hf: bool = False,
    hf_specs: Sequence[tuple[str, str, str]] = DEFAULT_HF_TOKENIZERS,
) -> dict[str, Any]:
    """Run deterministic fertility audit over built-in, tiktoken, and optional HF tokenizers.

    Default flags (``include_tiktoken=False, include_hf=False``) guarantee zero
    network access even on a cold cache (since ``tiktoken`` downloads BPE files
    on first use).
    """
    if cases is None:
        cases, _ = load("eval")

    o200k: CounterFn | None = None
    offline_specs: list[tuple[str, str, str, CounterFn]] = [
        (
            "approx (chars/4)",
            "estimator",
            "gena_optimizer.approximate_token_count",
            approximate_token_count,
        ),
        (
            "script_aware (2.5 RU)",
            "estimator",
            "gena_optimizer.script_aware_token_count",
            script_aware_token_count,
        ),
    ]
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    if include_tiktoken or include_hf:
        try:
            o200k = tiktoken_counter("o200k_base")
            cl100k = tiktoken_counter("cl100k_base")
            offline_specs.append(
                ("tiktoken o200k_base", "global_llm", "tiktoken:o200k_base", o200k)
            )
            offline_specs.append(
                ("tiktoken cl100k_base", "global_llm", "tiktoken:cl100k_base", cl100k)
            )
        except Exception as exc:
            errors.append(
                {
                    "name": "tiktoken",
                    "repo_id": "o200k_base/cl100k_base",
                    "error_type": type(exc).__name__,
                    "detail": str(exc)[:200],
                }
            )

    for name, group, source, fn in offline_specs:
        rows.append(asdict(evaluate_tokenizer(name, group, source, fn, cases, o200k_fn=o200k)))

    if include_hf:
        for name, group, repo_id in hf_specs:
            try:
                fn = load_hf_counter(repo_id)
                rows.append(
                    asdict(
                        evaluate_tokenizer(name, group, f"hf:{repo_id}", fn, cases, o200k_fn=o200k)
                    )
                )
            except Exception as exc:
                errors.append(
                    {
                        "name": name,
                        "repo_id": repo_id,
                        "error_type": type(exc).__name__,
                        "detail": str(exc)[:200],
                    }
                )

    return {
        "n_cases": len(cases),
        "rows": rows,
        "errors": errors,
        "summary_note": (
            "per_char_fertility_ru_en = (EN chars/tok) / (RU chars/tok). "
            "Values > 1.0 mean Russian requires more tokens per character than English."
        ),
    }


def format_markdown(result: dict[str, Any]) -> str:
    """Render audit results as a compact Markdown table."""
    lines = [
        "# Cyrillic vs English Tokenizer Fertility Audit",
        "",
        f"Evaluated on {result['n_cases']} paired RU/EN benchmark dialogues.",
        "",
        "| Tokenizer | Group | RU tok (c/t) | EN tok (c/t) | RU/EN raw | f_RU/EN (per-char) | "
        "Actual/chars4 (MAPE) | Actual/script_aware (MAPE) | Actual/o200k |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in result["rows"]:
        o200k_str = "—" if row["ratio_vs_o200k_ru"] is None else f"{row['ratio_vs_o200k_ru']:.2f}x"
        lines.append(
            f"| {row['name']} | {row['group']} | "
            f"{row['ru_mean_tokens']:.0f} ({row['ru_chars_per_token']:.2f}) | "
            f"{row['en_mean_tokens']:.0f} ({row['en_chars_per_token']:.2f}) | "
            f"{row['raw_token_ratio_ru_en']:.2f}x | **{row['per_char_fertility_ru_en']:.2f}x** | "
            f"{row['ratio_vs_approx4_ru']:.2f}x ({row['mape_approx4_ru']:.1%}) | "
            f"{row['ratio_vs_script_aware_ru']:.2f}x ({row['mape_script_aware_ru']:.1%}) | "
            f"{o200k_str} |"
        )
    if result["errors"]:
        lines += ["", "## Skipped / unavailable tokenizers", ""]
        for err in result["errors"]:
            lines.append(
                f"- `{err['name']}` (`{err['repo_id']}`): {err['error_type']}: {err['detail']}"
            )
    return "\n".join(lines) + "\n"


def recommended_cyrillic_cpt(rows: Sequence[dict[str, Any]], group: str) -> float | None:
    """Compute harmonic mean RU chars/token for a tokenizer group."""
    values = [
        row["ru_chars_per_token"]
        for row in rows
        if row["group"] == group and row["ru_chars_per_token"] > 0
    ]
    if not values:
        return None
    hm = len(values) / sum(1.0 / v for v in values)
    return round(hm, 3) if math.isfinite(hm) else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tiktoken",
        action="store_true",
        help="Also load tiktoken o200k_base and cl100k_base (may download BPE files on cold cache)",
    )
    parser.add_argument(
        "--hf", action="store_true", help="Also load public HF + tiktoken tokenizers"
    )
    parser.add_argument("--format", choices=("markdown", "json"), default="markdown")
    parser.add_argument("--output", type=Path, help="Optional directory to save JSON and Markdown")
    args = parser.parse_args(argv)
    result = run_audit(include_tiktoken=args.tiktoken, include_hf=args.hf)
    md = format_markdown(result)
    if args.output is not None:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "fertility.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (args.output / "fertility.md").write_text(md, encoding="utf-8")
    if args.format == "json":
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(md, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
