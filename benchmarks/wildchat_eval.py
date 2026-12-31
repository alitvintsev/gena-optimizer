"""P2.2 Real long-tail dialogue harness for WildChat-1M (strictly label-free Pass-1).

Evaluates real-world multi-turn RU and EN dialogues (>=8 turns) under paired
character-length matching so cross-lingual comparisons isolate tokenizer fertility,
counter-induced censoring, prose-only drift, truncation rejection, and real savings
without length confounds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from gena_optimizer import (
    CALIBRATED_CYRILLIC_PRESETS,
    COMPACT_EN_STRUCTURED_INSTRUCTIONS,
    COMPACT_RU_INSTRUCTIONS,
    DEFAULT_INSTRUCTIONS,
    CallableModel,
    Compactor,
    Message,
    calibrated_script_counter,
    count_message_tokens,
    is_cyrillic_transcript,
)
from gena_optimizer.tokens import TokenCounter

from .gate0 import build_ollama_model
from .metering import MeteredModel, aggregate_records
from .paper_tables import is_prose_english_drift
from .run import code_fingerprint
from .stage_c import (
    build_ollama_kv_flusher,
    hf_tokenizer_counter,
    sublinear_summary_target,
)

WILDCHAT_MODES = ("en_struct_rel", "language_matched_rel")


def _normalize_lang(raw: str | None) -> str | None:
    if not raw:
        return None
    low = raw.strip().lower()
    if low in {"ru", "rus", "russian"}:
        return "ru"
    if low in {"en", "eng", "english"}:
        return "en"
    return None


def extract_wildchat_dialogue(
    raw_row: dict[str, Any],
    *,
    min_messages: int = 8,
    min_chars: int = 4000,
    max_chars: int = 42000,
) -> dict[str, Any] | None:
    """Filter and normalize one raw WildChat-1M record into a clean multi-turn dialogue."""
    lang = _normalize_lang(str(raw_row.get("language") or ""))
    if lang not in {"ru", "en"}:
        return None
    if raw_row.get("toxic") is True:
        return None
    conv = raw_row.get("conversation")
    if not isinstance(conv, list) or len(conv) < min_messages:
        return None

    turns: list[dict[str, str]] = []
    for item in conv:
        if not isinstance(item, dict):
            return None
        role = str(item.get("role") or "").strip().lower()
        content = str(item.get("content") or "").strip()
        if role not in {"user", "assistant"} or not content:
            continue
        turns.append({"role": role, "content": content})

    if len(turns) < min_messages:
        return None
    total_chars = sum(len(t["content"]) for t in turns)
    if total_chars < min_chars or total_chars > max_chars:
        return None

    # Enforce script consistency using our cleaned technical-ASCII detector.
    msgs = [Message(t["role"], t["content"]) for t in turns]
    if is_cyrillic_transcript(msgs) != (lang == "ru"):
        return None

    raw_id = raw_row.get("conversation_hash") or raw_row.get("id")
    if not raw_id:
        digest = hashlib.sha256(
            json.dumps(turns, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]
        raw_id = f"wc-{lang}-{digest}"
    return {
        "id": str(raw_id),
        "language": lang,
        "turn_count": len(turns),
        "char_count": total_chars,
        "turns": turns,
    }


def pair_match_ru_en(
    ru_items: Sequence[dict[str, Any]],
    en_items: Sequence[dict[str, Any]],
    *,
    n_per_lang: int = 30,
    max_char_ratio_diff: float = 0.15,
    seed: int = 2027,
) -> list[dict[str, Any]]:
    """Greedily match RU and EN dialogues 1:1 by character length (within +-15%) and turn count."""
    rng = random.Random(seed)
    ru_pool = list(ru_items)
    en_pool = list(en_items)
    rng.shuffle(ru_pool)
    rng.shuffle(en_pool)

    used_en: set[int] = set()
    matched_ru: list[dict[str, Any]] = []
    matched_en: list[dict[str, Any]] = []

    for r_item in ru_pool:
        if len(matched_ru) >= n_per_lang:
            break
        r_chars = int(r_item["char_count"])
        r_turns = int(r_item["turn_count"])
        best_idx: int | None = None
        best_score = float("inf")
        for idx, e_item in enumerate(en_pool):
            if idx in used_en:
                continue
            e_chars = int(e_item["char_count"])
            char_diff = abs(r_chars - e_chars) / max(1, max(r_chars, e_chars))
            if char_diff > max_char_ratio_diff:
                continue
            turn_diff = abs(r_turns - int(e_item["turn_count"])) / max(1, max(r_turns, 1))
            score = char_diff + 0.25 * turn_diff
            if score < best_score:
                best_score = score
                best_idx = idx
        if best_idx is not None:
            used_en.add(best_idx)
            matched_ru.append(r_item)
            matched_en.append(en_pool[best_idx])

    if len(matched_ru) < n_per_lang:
        raise ValueError(
            f"only matched {len(matched_ru)}/{n_per_lang} RU/EN pairs within "
            f"+-{max_char_ratio_diff:.0%} char ratio"
        )
    # Interleave RU and EN pairs cleanly.
    out: list[dict[str, Any]] = []
    for r_item, e_item in zip(matched_ru, matched_en, strict=True):
        out.append(r_item)
        out.append(e_item)
    return out


def load_wildchat_jsonl(path: Path) -> tuple[list[dict[str, Any]], str]:
    raw_bytes = path.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    items = [json.loads(line) for line in raw_bytes.decode("utf-8").splitlines() if line.strip()]
    if not items:
        raise ValueError(f"{path.name}: no WildChat dialogues found")
    return items, sha


def run_wildchat_dialogue(
    dialogue: dict[str, Any],
    mode: str,
    *,
    summarizer: MeteredModel,
    counter: TokenCounter,
    trigger_tokens: int = 1200,
    keep_recent: int = 4,
    max_summary_cap: int = 640,
    ensure_alternating_roles: bool = False,
) -> dict[str, Any]:
    """Replay one WildChat dialogue turn-by-turn (Pass-1 label-free compaction diagnostics)."""
    if mode not in WILDCHAT_MODES:
        raise ValueError(f"unknown WildChat mode: {mode!r}; valid={WILDCHAT_MODES}")
    summarizer.reset()

    rolling: list[Message] = []
    raw_history: list[Message] = []
    triggered = accepted = rejected = 0
    reasons: list[str] = []
    accepted_summaries: list[str] = []
    partial_truncated_summaries: list[str] = []
    censored_truncated = 0
    error: str | None = None
    started = time.perf_counter()

    turns = dialogue["turns"]
    try:
        # Replay in user+assistant pairs (2 messages per step) to mirror live chat turns.
        idx = 0
        while idx < len(turns):
            step = [Message(turns[idx]["role"], turns[idx]["content"])]
            idx += 1
            if idx < len(turns) and turns[idx]["role"] == "assistant" and step[0].role == "user":
                step.append(Message(turns[idx]["role"], turns[idx]["content"]))
                idx += 1
            rolling.extend(step)
            raw_history.extend(step)

            cur_tok = count_message_tokens(rolling, counter)
            if cur_tok > trigger_tokens and len(rolling) > keep_recent:
                triggered += 1
                older_tok = max(1, count_message_tokens(rolling[:-keep_recent], counter))
                r_target, r_cap = sublinear_summary_target(older_tok, max_cap=max_summary_cap)
                use_lang_matched = mode == "language_matched_rel"
                compactor = Compactor(
                    summarizer,
                    trigger_tokens=trigger_tokens,
                    keep_recent=keep_recent,
                    instructions=(
                        DEFAULT_INSTRUCTIONS
                        if use_lang_matched
                        else COMPACT_EN_STRUCTURED_INSTRUCTIONS
                    ),
                    language_matched=use_lang_matched,
                    ru_instructions=COMPACT_RU_INSTRUCTIONS,
                    en_instructions=COMPACT_EN_STRUCTURED_INSTRUCTIONS,
                    summary_max_tokens=r_cap,
                    target_summary_tokens=r_target,
                    preserve_tool_pairs=True,
                    ensure_alternating_roles=ensure_alternating_roles,
                    token_counter=counter,
                )
                comp_res = compactor.run(rolling)
                reasons.append(comp_res.reason)
                if comp_res.status == "accepted":
                    accepted += 1
                    rolling = comp_res.messages
                    if comp_res.candidate_summary:
                        accepted_summaries.append(comp_res.candidate_summary)
                elif comp_res.status == "rejected":
                    rejected += 1
                    if comp_res.reason == "truncated_response":
                        if comp_res.candidate_summary:
                            partial_truncated_summaries.append(comp_res.candidate_summary)
                        else:
                            censored_truncated += 1
                elif comp_res.status == "error":
                    error = comp_res.error_type or "CompactionError"
                    break
    except Exception as exc:
        error = type(exc).__name__

    raw_tok = count_message_tokens(raw_history, counter) if error is None else None
    final_tok = count_message_tokens(rolling, counter) if error is None else None
    loc_sav = (raw_tok - final_tok) / raw_tok if (raw_tok and final_tok is not None) else None

    is_ru = dialogue["language"] == "ru"
    prose_drift_acc = (
        sum(1 for txt in accepted_summaries if is_prose_english_drift(txt)) if is_ru else 0
    )
    prose_drift_partial = (
        sum(1 for txt in partial_truncated_summaries if is_prose_english_drift(txt)) if is_ru else 0
    )
    return {
        "id": dialogue["id"],
        "language": dialogue["language"],
        "mode": mode,
        "summarizer_model": summarizer.name,
        "turn_count": len(turns),
        "char_count": int(dialogue["char_count"]),
        "error": error,
        "raw_tokens": raw_tok,
        "final_tokens": final_tok,
        "local_saved_ratio": loc_sav,
        "compactions_triggered": triggered,
        "compactions_accepted": accepted,
        "compactions_rejected": rejected,
        "compaction_reasons": reasons,
        "accepted_summaries_count": len(accepted_summaries),
        "prose_drift_accepted": prose_drift_acc,
        "partial_truncated_count": len(partial_truncated_summaries),
        "prose_drift_partial": prose_drift_partial,
        "censored_truncated_count": censored_truncated,
        "latency_seconds": time.perf_counter() - started,
        **aggregate_records(summarizer.records),
    }


def summarize_wildchat(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate strictly label-free WildChat Pass-1 metrics by mode/language."""
    by_ml: dict[str, dict[str, Any]] = {}
    for mode in WILDCHAT_MODES:
        for lang in ("ru", "en"):
            grp = [r for r in rows if r["mode"] == mode and r["language"] == lang]
            if not grp:
                continue
            trig = sum(int(r["compactions_triggered"]) for r in grp)
            acc = sum(int(r["compactions_accepted"]) for r in grp)
            rej = sum(int(r["compactions_rejected"]) for r in grp)
            reasons = Counter(rsn for r in grp for rsn in r.get("compaction_reasons", []))
            ok_rows = [r for r in grp if r["error"] is None and r["raw_tokens"]]
            raw_sum = sum(int(r["raw_tokens"]) for r in ok_rows)
            fin_sum = sum(int(r["final_tokens"]) for r in ok_rows)
            acc_sum_n = sum(int(r["accepted_summaries_count"]) for r in grp)
            drift_acc = sum(int(r["prose_drift_accepted"]) for r in grp)
            part_n = sum(int(r["partial_truncated_count"]) for r in grp)
            drift_part = sum(int(r["prose_drift_partial"]) for r in grp)
            by_ml[f"{mode}/{lang}"] = {
                "n": len(grp),
                "errors": sum(r["error"] is not None for r in grp),
                "mean_chars": sum(int(r["char_count"]) for r in grp) / len(grp),
                "mean_raw_tokens": raw_sum / len(ok_rows) if ok_rows else None,
                "compactions_triggered": trig,
                "compactions_accepted": acc,
                "compactions_rejected": rej,
                "truncation_rejection_rate": (
                    reasons.get("truncated_response", 0) / trig if trig else 0.0
                ),
                "not_smaller_rate": reasons.get("not_smaller", 0) / trig if trig else 0.0,
                "local_saved_ratio": (raw_sum - fin_sum) / raw_sum if raw_sum else None,
                "accepted_summaries_count": acc_sum_n,
                "prose_drift_accepted": drift_acc,
                "prose_drift_rate": drift_acc / acc_sum_n if acc_sum_n else 0.0,
                "partial_truncated_count": part_n,
                "prose_drift_partial": drift_part,
                "censored_truncated_count": sum(int(r["censored_truncated_count"]) for r in grp),
                "compaction_reasons": dict(reasons),
            }
    return {"by_mode_language": by_ml}


def run_wildchat_eval(
    dialogues: Sequence[dict[str, Any]],
    *,
    modes: tuple[str, ...] = WILDCHAT_MODES,
    summarizer: MeteredModel,
    counter: TokenCounter,
    counter_preset: str = "qwen",
    trigger_tokens: int = 1200,
    keep_recent: int = 4,
    ensure_alternating_roles: bool = False,
    cache_flush: Callable[[], None] | None = None,
    output: Path | None = None,
    resume: bool = False,
    dataset_sha256: str | None = None,
) -> dict[str, Any]:
    """Run crash-safe Pass-1 WildChat evaluation with checkpoint_meta.json resume guard."""
    meta_sig = {
        "benchmark": "wildchat-pass1-v1",
        "dataset_sha256": dataset_sha256,
        "code_sha256": code_fingerprint(),
        "modes": list(modes),
        "summarizer_model": summarizer.name,
        "counter_preset": counter_preset,
        "trigger_tokens": trigger_tokens,
        "keep_recent": keep_recent,
        "ensure_alternating_roles": ensure_alternating_roles,
        "kv_cache_isolated": cache_flush is not None,
    }
    rows_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    ckpt_file = (output / "checkpoint.jsonl") if output is not None else None
    meta_file = (output / "checkpoint_meta.json") if output is not None else None

    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        if ckpt_file is not None and ckpt_file.exists():
            if not resume:
                raise ValueError("output contains checkpoint.jsonl; pass --resume or fresh dir")
            if (
                meta_file is not None
                and meta_file.exists()
                and json.loads(meta_file.read_text(encoding="utf-8")) != meta_sig
            ):
                raise ValueError("checkpoint_meta.json mismatch on --resume")
            for line in ckpt_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                rows_by_key[(str(rec["id"]), str(rec["mode"]))] = rec
        if meta_file is not None and not meta_file.exists():
            meta_file.write_text(json.dumps(meta_sig, indent=2) + "\n", encoding="utf-8")

    open_mode = "a" if (resume and ckpt_file is not None and ckpt_file.exists()) else "x"
    stream = ckpt_file.open(open_mode, encoding="utf-8") if ckpt_file is not None else None
    try:
        for dlg in dialogues:
            for mode in modes:
                key = (str(dlg["id"]), mode)
                if key in rows_by_key:
                    continue
                if cache_flush is not None:
                    cache_flush()
                row = run_wildchat_dialogue(
                    dlg,
                    mode,
                    summarizer=summarizer,
                    counter=counter,
                    trigger_tokens=trigger_tokens,
                    keep_recent=keep_recent,
                    ensure_alternating_roles=ensure_alternating_roles,
                )
                rows_by_key[key] = row
                if stream is not None:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
    finally:
        if stream is not None:
            stream.close()

    rows = list(rows_by_key.values())
    summary = summarize_wildchat(rows)
    result = {"meta": meta_sig, "sessions": len(dialogues), "summary": summary}
    if output is not None:
        (output / "results.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
        )
        (output / "summary.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("smoke", "live-ollama"))
    parser.add_argument("--input", type=Path, help="Paired WildChat JSONL path")
    parser.add_argument("--limit", type=int, default=60)
    parser.add_argument("--trigger-tokens", type=int, default=1200)
    parser.add_argument(
        "--counter-preset", choices=tuple(sorted(CALIBRATED_CYRILLIC_PRESETS)), default="qwen"
    )
    parser.add_argument("--hf-tokenizer")
    parser.add_argument("--ollama-model")
    parser.add_argument("--base-url", default="http://localhost:11434/v1")
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--reasoning-effort", choices=("none", "low", "medium", "high"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    counter: TokenCounter = (
        hf_tokenizer_counter(args.hf_tokenizer)
        if args.hf_tokenizer
        else calibrated_script_counter(args.counter_preset)
    )
    counter_label = f"hf:{args.hf_tokenizer}" if args.hf_tokenizer else args.counter_preset

    if args.command == "smoke":
        sample = [
            {
                "id": "wc-smoke-ru",
                "language": "ru",
                "turn_count": 8,
                "char_count": 4800,
                "turns": [
                    {
                        "role": "user" if i % 2 == 0 else "assistant",
                        "content": f"Шаг {i}: обсуждение архитектуры и расчёта нагрузки. " * 12,
                    }
                    for i in range(8)
                ],
            },
            {
                "id": "wc-smoke-en",
                "language": "en",
                "turn_count": 8,
                "char_count": 4800,
                "turns": [
                    {
                        "role": "user" if i % 2 == 0 else "assistant",
                        "content": f"Turn {i}: discussing architecture and latency budgets. " * 12,
                    }
                    for i in range(8)
                ],
            },
        ]
        fake_sum = MeteredModel(
            CallableModel(lambda m, n: "Краткая сводка / Compact summary."),
            name="fake-wildchat-sum",
            counter=counter,
            stages=("summary",),
        )
        res = run_wildchat_eval(
            sample, summarizer=fake_sum, counter=counter, counter_preset=counter_label
        )
        print(json.dumps(res["summary"], ensure_ascii=False, indent=2))
        return 0

    if not args.input or not args.ollama_model:
        parser.error("live-ollama requires --input and --ollama-model")
    dialogues, ds_sha = load_wildchat_jsonl(args.input)
    selected = dialogues[: args.limit]
    summarizer = build_ollama_model(
        args.ollama_model,
        counter=counter,
        base_url=args.base_url,
        stages=("summary",),
        timeout=args.timeout,
        reasoning_effort=args.reasoning_effort,
    )
    flusher = build_ollama_kv_flusher(args.base_url, args.ollama_model, timeout=args.timeout)
    res = run_wildchat_eval(
        selected,
        summarizer=summarizer,
        counter=counter,
        counter_preset=counter_label,
        trigger_tokens=args.trigger_tokens,
        cache_flush=flusher,
        output=args.output,
        resume=args.resume,
        dataset_sha256=ds_sha,
    )
    print(json.dumps(res["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
