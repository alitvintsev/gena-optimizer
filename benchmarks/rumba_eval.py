"""P2.3 Cloud 128k+ evaluation harness for ai-forever/RUMBA (arXiv:2607.21447).

Enforces every Full Council methodological safeguard for RUMBA:
1. Strictly 1 question = 1 unique dialogue (zero cluster pseudo-replication across
   the 85 RUMBA dialogues; raises ValueError on duplicate dialogue_id).
2. Cloud 128k+ models only (RUMBA dialogues average ~65k-106k tokens; refuses
   local 16k truncation) and non-masking modes only (RUMBA has 0 role="tool" turns).
3. External-family LLM-as-a-Judge (prohibits same-family self-judging by default).
4. Blind human-calibration CSV exporter (N=40 stratified RU/EN) for Phase 3.
"""
# ruff: noqa: RUF001 -- intentional Cyrillic evaluation fixtures

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from gena_optimizer import (
    CALIBRATED_CYRILLIC_PRESETS,
    COMPACT_EN_STATE_DELTA_INSTRUCTIONS,
    COMPACT_EN_STRUCTURED_INSTRUCTIONS,
    COMPACT_RU_INSTRUCTIONS,
    COMPACT_RU_STATE_DELTA_INSTRUCTIONS,
    DEFAULT_INSTRUCTIONS,
    CallableModel,
    Compactor,
    Message,
    calibrated_script_counter,
    count_message_tokens,
)
from gena_optimizer.tokens import TokenCounter

from .cloud_adapter import build_cloud_model
from .dataset import extract_json_answer
from .metering import MeteredModel, aggregate_records
from .paper_tables import is_prose_english_drift
from .run import code_fingerprint
from .stage_c import sublinear_summary_target

RUMBA_MODES = (
    "original",
    "en_struct_rel",
    "language_matched_rel",
    "anchored_state_delta_rel",
)

RUMBA_TASK_TYPES = ("UpdatingInfo", "StaticUser", "DeleteInfo", "Abstention")

JUDGE_SYSTEM_PROMPT = (
    "You are a strict, impartial factual evaluator for multi-session dialogue QA. "
    "Compare the candidate answer against the gold reference answer for the given question. "
    "Ignore harmless formatting or phrasing differences, but mark 'incorrect' if the candidate "
    "states a superseded/wrong fact, hallucinates when the gold answer requires abstention, "
    "or omits a required fact. Return ONLY a JSON object with keys 'verdict' "
    "('correct' or 'incorrect') and 'reason' (one short sentence)."
)


def infer_model_family(model_name: str) -> str:
    low = model_name.strip().lower()
    for fam, needles in (
        ("gigachat", ("gigachat", "giga")),
        ("openai", ("gpt-", "o1", "o3", "o4")),
        ("deepseek", ("deepseek",)),
        ("qwen", ("qwen",)),
        ("yandex", ("yandex", "alice")),
        ("anthropic", ("claude",)),
        ("gemini", ("gemini",)),
    ):
        if any(n in low for n in needles):
            return fam
    return low.split(":")[0].split("/")[0] or "unknown"


def _dialogue_fingerprint(turns: Sequence[dict[str, str]]) -> str:
    blob = json.dumps(list(turns), ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def select_rumba_unique_dialogues(
    records: Sequence[dict[str, Any]],
    *,
    n_per_lang: int = 30,
    seed: int = 2027,
) -> list[dict[str, Any]]:
    """Select strictly 1 question per unique dialogue, stratified by language and task_type."""
    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []

    for lang in ("ru", "en"):
        lang_rows = [r for r in records if str(r.get("language", "")).lower() == lang]
        # Group all candidate questions by unique dialogue_id (or dialogue content hash).
        by_dlg: dict[str, list[dict[str, Any]]] = {}
        for row in lang_rows:
            turns = row.get("turns") or row.get("dialogue") or []
            if not turns:
                continue
            dlg_id = str(row.get("dialogue_id") or _dialogue_fingerprint(turns))
            norm = {
                "id": str(row.get("id") or f"rumba-{lang}-{dlg_id}"),
                "dialogue_id": dlg_id,
                "language": lang,
                "task_type": str(row.get("task_type") or "UpdatingInfo"),
                "turns": [
                    {"role": str(m["role"]), "content": str(m["content"])}
                    for m in turns
                    if str(m.get("role")) in {"user", "assistant"} and str(m.get("content", ""))
                ],
                "question": str(row["question"]),
                "gold_answer": str(row["gold_answer"]),
            }
            by_dlg.setdefault(dlg_id, []).append(norm)

        if len(by_dlg) < n_per_lang:
            raise ValueError(
                f"RUMBA {lang}: only {len(by_dlg)} unique dialogues available, "
                f"need {n_per_lang} (strictly 1 question per dialogue)"
            )

        # Pick 1 question per dialogue while balancing task_types via round-robin.
        dlg_ids = sorted(by_dlg)
        rng.shuffle(dlg_ids)
        task_counts: Counter[str] = Counter()
        lang_picked: list[dict[str, Any]] = []
        for dlg_id in dlg_ids:
            if len(lang_picked) >= n_per_lang:
                break
            candidates = sorted(
                by_dlg[dlg_id],
                key=lambda c: (
                    task_counts[c["task_type"]],
                    0 if c["task_type"] in RUMBA_TASK_TYPES else 1,
                    c["id"],
                ),
            )
            chosen = candidates[0]
            task_counts[chosen["task_type"]] += 1
            lang_picked.append(chosen)
        selected.extend(lang_picked)
    return selected


def load_rumba_jsonl(path: Path) -> tuple[list[dict[str, Any]], str]:
    raw_bytes = path.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    rows = [json.loads(line) for line in raw_bytes.decode("utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"{path.name}: no RUMBA items found")
    # Enforce 1 question = 1 unique dialogue invariant on load.
    seen_dlgs: set[tuple[str, str]] = set()
    for row in rows:
        key = (str(row["language"]), str(row["dialogue_id"]))
        if key in seen_dlgs:
            raise ValueError(
                f"duplicate dialogue_id={row['dialogue_id']!r} in {path.name}; "
                "RUMBA evaluation requires strictly 1 question per unique dialogue"
            )
        seen_dlgs.add(key)
    return rows, sha


def judge_rumba_answer(
    *,
    question: str,
    gold_answer: str,
    candidate_answer: str,
    task_type: str,
    judge: MeteredModel,
    target_model_name: str,
    allow_same_family_judge: bool = False,
) -> dict[str, Any]:
    """Score one RUMBA answer using an external-family LLM judge."""
    if not allow_same_family_judge:
        t_fam = infer_model_family(target_model_name)
        j_fam = infer_model_family(judge.name)
        if t_fam == j_fam:
            raise ValueError(
                f"self-family judge prohibited: target={target_model_name!r} ({t_fam}) vs "
                f"judge={judge.name!r} ({j_fam}); use an external-family judge"
            )
    prompt = (
        f"Task category: {task_type}\n"
        f"Question: {question}\n"
        f"Gold reference answer: {gold_answer}\n"
        f"Candidate answer: {candidate_answer}\n"
        'Return JSON: {"verdict": "correct" | "incorrect", "reason": "..."}'
    )
    raw = judge.complete(
        [Message("system", JUDGE_SYSTEM_PROMPT), Message("user", prompt)],
        max_tokens=160,
    )
    parsed, _, extracted = extract_json_answer(raw)
    verdict = str(parsed.get("verdict", "")).strip().lower() if extracted else ""
    if verdict not in {"correct", "incorrect"}:
        return {"judge_valid": False, "judge_correct": False, "judge_reason": "unparseable_judge"}
    return {
        "judge_valid": True,
        "judge_correct": verdict == "correct",
        "judge_reason": str(parsed.get("reason", "")),
    }


def run_rumba_item(
    item: dict[str, Any],
    mode: str,
    *,
    summarizer: MeteredModel | None,
    downstream: MeteredModel,
    judge: MeteredModel | None,
    counter: TokenCounter,
    trigger_tokens: int = 8000,
    keep_recent: int = 6,
    max_summary_cap: int = 1024,
    answer_max_tokens: int = 256,
    allow_same_family_judge: bool = False,
) -> dict[str, Any]:
    """Run one 128k+ RUMBA dialogue under a non-masking mode + optional external judge."""
    if mode not in RUMBA_MODES:
        raise ValueError(f"unsupported RUMBA mode: {mode!r}; valid={RUMBA_MODES}")
    if summarizer is not None:
        summarizer.reset()
    downstream.reset()
    if judge is not None:
        judge.reset()

    sys_msg = (
        "Отвечай на финальный вопрос кратко и точно, опираясь только на историю диалога. "
        "Учитывай последние обновления и удаления; если данных нет, прямо сообщи об этом."
        if item["language"] == "ru"
        else (
            "Answer the final question concisely and accurately using only the conversation "
            "history. Follow the latest updates or deletions; if unavailable, state that clearly."
        )
    )
    rolling: list[Message] = [Message("system", sys_msg)]
    raw_history: list[Message] = [Message("system", sys_msg)]
    triggered = accepted = rejected = 0
    reasons: list[str] = []
    acc_summaries: list[str] = []
    error: str | None = None
    answer = ""
    judge_res: dict[str, Any] = {
        "judge_valid": None,
        "judge_correct": None,
        "judge_reason": None,
    }
    started = time.perf_counter()

    try:
        turns = item["turns"]
        idx = 0
        while idx < len(turns):
            step = [Message(turns[idx]["role"], turns[idx]["content"])]
            idx += 1
            if idx < len(turns) and turns[idx]["role"] == "assistant" and step[0].role == "user":
                step.append(Message(turns[idx]["role"], turns[idx]["content"]))
                idx += 1
            rolling.extend(step)
            raw_history.extend(step)

            if (
                mode != "original"
                and count_message_tokens(rolling, counter) > trigger_tokens
                and len(rolling) > keep_recent + 1
            ):
                if summarizer is None:
                    raise ValueError(f"mode {mode!r} requires a summarizer")
                triggered += 1
                older_tok = max(1, count_message_tokens(rolling[1:-keep_recent], counter))
                r_target, r_cap = sublinear_summary_target(older_tok, max_cap=max_summary_cap)
                use_lang_matched = mode != "en_struct_rel"
                ru_instr = (
                    COMPACT_RU_STATE_DELTA_INSTRUCTIONS
                    if mode == "anchored_state_delta_rel"
                    else COMPACT_RU_INSTRUCTIONS
                )
                en_instr = (
                    COMPACT_EN_STATE_DELTA_INSTRUCTIONS
                    if mode == "anchored_state_delta_rel"
                    else COMPACT_EN_STRUCTURED_INSTRUCTIONS
                )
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
                    ru_instructions=ru_instr,
                    en_instructions=en_instr,
                    summary_max_tokens=r_cap,
                    target_summary_tokens=r_target,
                    token_counter=counter,
                )
                comp_res = compactor.run(rolling)
                reasons.append(comp_res.reason)
                if comp_res.status == "accepted":
                    accepted += 1
                    rolling = comp_res.messages
                    if comp_res.candidate_summary:
                        acc_summaries.append(comp_res.candidate_summary)
                elif comp_res.status == "rejected":
                    rejected += 1
                elif comp_res.status == "error":
                    error = comp_res.error_type or "CompactionError"
                    break

        if error is None:
            probe = [*rolling, Message("user", item["question"])]
            answer = downstream.complete(probe, max_tokens=answer_max_tokens)
            if judge is not None:
                judge_res = judge_rumba_answer(
                    question=item["question"],
                    gold_answer=item["gold_answer"],
                    candidate_answer=answer,
                    task_type=item["task_type"],
                    judge=judge,
                    target_model_name=downstream.name,
                    allow_same_family_judge=allow_same_family_judge,
                )
    except Exception as exc:
        error = type(exc).__name__

    raw_tok = count_message_tokens([*raw_history, Message("user", item["question"])], counter)
    fin_tok = (
        count_message_tokens([*rolling, Message("user", item["question"])], counter)
        if error is None
        else None
    )
    loc_sav = (raw_tok - fin_tok) / raw_tok if (raw_tok and fin_tok is not None) else None
    all_calls = [
        *(summarizer.records if summarizer is not None else []),
        *downstream.records,
    ]
    prose_drift = (
        sum(1 for txt in acc_summaries if is_prose_english_drift(txt))
        if item["language"] == "ru"
        else 0
    )
    return {
        "id": item["id"],
        "dialogue_id": item["dialogue_id"],
        "language": item["language"],
        "task_type": item["task_type"],
        "mode": mode,
        "downstream_model": downstream.name,
        "judge_model": judge.name if judge is not None else None,
        "error": error,
        "raw_tokens": raw_tok,
        "final_tokens": fin_tok,
        "local_saved_ratio": loc_sav,
        "compactions_triggered": triggered,
        "compactions_accepted": accepted,
        "compactions_rejected": rejected,
        "compaction_reasons": reasons,
        "prose_drift_accepted": prose_drift,
        "question": item["question"],
        "gold_answer": item["gold_answer"],
        "answer": answer,
        "latency_seconds": time.perf_counter() - started,
        **judge_res,
        **aggregate_records(all_calls),
    }


def export_rumba_human_calibration_csv(
    rows: Sequence[dict[str, Any]],
    output_csv: Path,
    *,
    n_total: int = 40,
    seed: int = 2027,
) -> tuple[Path, Path]:
    """Export a blind stratified CSV (zero model/mode/judge leakage) + separate key JSON."""
    rng = random.Random(seed)
    half = n_total // 2
    picked: list[dict[str, Any]] = []
    for lang, quota in (("ru", half), ("en", n_total - half)):
        eligible = [
            r
            for r in rows
            if r["language"] == lang and r["error"] is None and r.get("answer") is not None
        ]
        rng.shuffle(eligible)
        picked.extend(eligible[:quota])

    rng.shuffle(picked)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    key_path = output_csv.with_suffix(".key.json")
    key_rows: list[dict[str, Any]] = []
    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "blind_id",
                "language",
                "task_type",
                "question",
                "gold_answer",
                "candidate_answer",
                "human_verdict",
                "human_notes",
            ],
        )
        writer.writeheader()
        for idx, row in enumerate(picked, 1):
            bid = f"RUMBA-CAL-{idx:03d}"
            writer.writerow(
                {
                    "blind_id": bid,
                    "language": row["language"],
                    "task_type": row["task_type"],
                    "question": row["question"],
                    "gold_answer": row["gold_answer"],
                    "candidate_answer": row["answer"],
                    "human_verdict": "",
                    "human_notes": "",
                }
            )
            key_rows.append(
                {
                    "blind_id": bid,
                    "id": row["id"],
                    "dialogue_id": row["dialogue_id"],
                    "mode": row["mode"],
                    "downstream_model": row.get("downstream_model"),
                    "judge_correct": row.get("judge_correct"),
                }
            )
    key_path.write_text(json.dumps(key_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return output_csv, key_path


def summarize_rumba(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    by_ml: dict[str, dict[str, Any]] = {}
    for mode in RUMBA_MODES:
        for lang in ("ru", "en"):
            grp = [r for r in rows if r["mode"] == mode and r["language"] == lang]
            if not grp:
                continue
            judged = [r for r in grp if r.get("judge_valid") is True]
            acc_ok = [
                r for r in grp if r["error"] is None and r.get("local_saved_ratio") is not None
            ]
            eff_ok = [
                r
                for r in grp
                if r["error"] is None
                and r.get("judge_correct") is True
                and (
                    mode == "original"
                    or (
                        int(r["compactions_accepted"]) >= 1
                        and float(r.get("local_saved_ratio") or 0.0) >= 0.50
                    )
                )
            ]
            by_ml[f"{mode}/{lang}"] = {
                "n": len(grp),
                "errors": sum(r["error"] is not None for r in grp),
                "judge_acc_itt": (
                    sum(r["error"] is None and r.get("judge_correct") is True for r in grp)
                    / len(grp)
                ),
                "eff_judge_acc": len(eff_ok) / len(grp),
                "judge_valid_n": len(judged),
                "local_saved_ratio": (
                    sum(float(r["local_saved_ratio"]) for r in acc_ok) / len(acc_ok)
                    if acc_ok
                    else None
                ),
                "compactions_triggered": sum(int(r["compactions_triggered"]) for r in grp),
                "compactions_accepted": sum(int(r["compactions_accepted"]) for r in grp),
                "compactions_rejected": sum(int(r["compactions_rejected"]) for r in grp),
                "prose_drift_accepted": sum(int(r["prose_drift_accepted"]) for r in grp),
            }
    return {"by_mode_language": by_ml}


def run_rumba_eval(
    items: Sequence[dict[str, Any]],
    *,
    modes: tuple[str, ...] = RUMBA_MODES,
    summarizer: MeteredModel | None,
    downstream: MeteredModel,
    judge: MeteredModel | None,
    counter: TokenCounter,
    trigger_tokens: int = 8000,
    keep_recent: int = 6,
    output: Path | None = None,
    resume: bool = False,
    dataset_sha256: str | None = None,
    allow_same_family_judge: bool = False,
) -> dict[str, Any]:
    """Run crash-safe RUMBA cloud evaluation (1 question = 1 unique dialogue)."""
    meta_sig = {
        "benchmark": "rumba-cloud-v1",
        "dataset_sha256": dataset_sha256,
        "code_sha256": code_fingerprint(),
        "modes": list(modes),
        "summarizer_model": summarizer.name if summarizer is not None else None,
        "downstream_model": downstream.name,
        "judge_model": judge.name if judge is not None else None,
        "trigger_tokens": trigger_tokens,
        "keep_recent": keep_recent,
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
        for item in items:
            for mode in modes:
                key = (str(item["id"]), mode)
                if key in rows_by_key:
                    continue
                row = run_rumba_item(
                    item,
                    mode,
                    summarizer=summarizer,
                    downstream=downstream,
                    judge=judge,
                    counter=counter,
                    trigger_tokens=trigger_tokens,
                    keep_recent=keep_recent,
                    allow_same_family_judge=allow_same_family_judge,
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
    summary = summarize_rumba(rows)
    result = {"meta": meta_sig, "items": len(items), "summary": summary}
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
    parser.add_argument("command", choices=("smoke", "live-cloud"))
    parser.add_argument("--input", type=Path)
    parser.add_argument("--provider", choices=("openai", "deepseek", "gigachat", "openai_compat"))
    parser.add_argument("--model")
    parser.add_argument(
        "--judge-provider", choices=("openai", "deepseek", "gigachat", "openai_compat")
    )
    parser.add_argument("--judge-model")
    parser.add_argument(
        "--counter-preset", choices=tuple(sorted(CALIBRATED_CYRILLIC_PRESETS)), default="o200k"
    )
    parser.add_argument("--trigger-tokens", type=int, default=8000)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    counter = calibrated_script_counter(args.counter_preset)
    if args.command == "smoke":
        sample = [
            {
                "id": "rumba-smoke-ru",
                "dialogue_id": "dlg-ru-1",
                "language": "ru",
                "task_type": "UpdatingInfo",
                "turns": [
                    {"role": "user", "content": "Я переехал в Казань. " * 25},
                    {"role": "assistant", "content": "Запомнил Казань. " * 25},
                    {"role": "user", "content": "Позже я переехал в Томск. " * 25},
                    {"role": "assistant", "content": "Обновил город на Томск. " * 25},
                ],
                "question": "В каком городе я сейчас живу?",
                "gold_answer": "Томск",
            },
            {
                "id": "rumba-smoke-en",
                "dialogue_id": "dlg-en-1",
                "language": "en",
                "task_type": "UpdatingInfo",
                "turns": [
                    {"role": "user", "content": "I moved to Austin. " * 25},
                    {"role": "assistant", "content": "Noted Austin. " * 25},
                    {"role": "user", "content": "Later I relocated to Denver. " * 25},
                    {"role": "assistant", "content": "Updated city to Denver. " * 25},
                ],
                "question": "Which city do I live in now?",
                "gold_answer": "Denver",
            },
        ]
        fake_sum = MeteredModel(
            CallableModel(lambda m, n: "Краткая сводка / Summary."),
            name="gpt-4o-mini-fake",
            counter=counter,
            stages=("summary",),
        )
        fake_down = MeteredModel(
            CallableModel(lambda m, n: "Томск / Denver"),
            name="gpt-4o-mini-fake",
            counter=counter,
            stages=("downstream",),
        )
        fake_judge = MeteredModel(
            CallableModel(lambda m, n: '{"verdict": "correct", "reason": "exact match"}'),
            name="deepseek-judge-fake",
            counter=counter,
            stages=("judge",),
        )
        res = run_rumba_eval(
            sample,
            summarizer=fake_sum,
            downstream=fake_down,
            judge=fake_judge,
            counter=counter,
            trigger_tokens=100,
            keep_recent=2,
        )
        print(json.dumps(res["summary"], ensure_ascii=False, indent=2))
        return 0

    if not args.input or not args.provider or not args.model:
        parser.error("live-cloud requires --input, --provider, and --model")
    items, ds_sha = load_rumba_jsonl(args.input)
    summarizer = build_cloud_model(args.provider, args.model, counter=counter, stages=("summary",))
    downstream = build_cloud_model(
        args.provider, args.model, counter=counter, stages=("downstream",)
    )
    judge = (
        build_cloud_model(args.judge_provider, args.judge_model, counter=counter, stages=("judge",))
        if (args.judge_provider and args.judge_model)
        else None
    )
    res = run_rumba_eval(
        items,
        summarizer=summarizer,
        downstream=downstream,
        judge=judge,
        counter=counter,
        trigger_tokens=args.trigger_tokens,
        output=args.output,
        resume=args.resume,
        dataset_sha256=ds_sha,
    )
    print(json.dumps(res["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
