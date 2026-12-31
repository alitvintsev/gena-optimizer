"""Regression tests for Stage A library and benchmark harness fixes."""
# ruff: noqa: RUF001 -- intentional Cyrillic test fixtures

from __future__ import annotations

import json

import pytest
from benchmarks.metering import MeteredModel, UsageTransport
from benchmarks.run import configuration, run_case, summarize
from benchmarks.study import select_variant

from gena_optimizer import (
    CALIBRATED_CYRILLIC_PRESETS,
    COMPACT_EN_STATE_DELTA_INSTRUCTIONS,
    COMPACT_EN_STRUCTURED_INSTRUCTIONS,
    COMPACT_RU_INSTRUCTIONS,
    COMPACT_RU_STATE_DELTA_INSTRUCTIONS,
    SUMMARY_HEADER_RU,
    AnthropicModel,
    CallableModel,
    Compactor,
    Message,
    ModelError,
    OpenAICompatibleModel,
    TruncatedResponseError,
    approximate_token_count,
    auto_language_instructions,
    calibrated_script_counter,
    dedupe_lines,
    is_cyrillic_transcript,
    json_rows_to_csv,
    minify_json,
    script_aware_counter,
    script_aware_token_count,
    strip_base64,
)


def test_script_aware_token_count_accounts_for_cyrillic_and_cjk_fertility():
    en = "a" * 100
    ru = "а" * 100
    cjk = "中" * 100
    assert script_aware_token_count("") == 0
    assert script_aware_token_count(en) == 25
    assert script_aware_token_count(ru) == 40
    assert script_aware_token_count(cjk) == 67
    assert script_aware_token_count(ru) > approximate_token_count(ru)
    custom = script_aware_counter(cyrillic_chars_per_token=2.0)
    assert custom(ru) == 50
    # Calibrated presets distinguish RU-adapted (Yandex 5.2 c/t) from global (Qwen 3.2 c/t).
    assert set(CALIBRATED_CYRILLIC_PRESETS) >= {"yandex", "gigachat", "qwen", "conservative"}
    assert calibrated_script_counter("yandex")(ru) < calibrated_script_counter("qwen")(ru)
    with pytest.raises(ValueError, match="unknown counter preset"):
        calibrated_script_counter("nonexistent")
    with pytest.raises(ValueError, match="positive"):
        script_aware_token_count("hi", cyrillic_chars_per_token=0)
    with pytest.raises(ValueError, match="positive"):
        script_aware_token_count("hi", symbol_digit_chars_per_token=0)


def test_four_class_script_counter_fixes_structured_telemetry_undercount():
    telemetry = (
        "[KAFKA_LAG entity=Спектр ts=2026-11-11T09:25:00Z] "
        '{"partitions":12,"max_lag":28,"p99_ms":6.3,"cache_hit":0.985}'
    )
    three_class = script_aware_token_count(telemetry)
    four_class = script_aware_token_count(telemetry, symbol_digit_chars_per_token=1.0)
    assert four_class > three_class * 1.4

    giga_4c = calibrated_script_counter("gigachat")
    giga_3c = calibrated_script_counter("gigachat", symbol_digit_chars_per_token=None)
    assert giga_4c(telemetry) > giga_3c(telemetry) * 1.5

    # Pure Russian prose stays nearly unchanged between 3-class and 4-class presets.
    prose = "Технический регламент обновления сервиса утверждён без изменений."
    assert 1.0 <= giga_4c(prose) / giga_3c(prose) <= 1.15


def test_is_cyrillic_transcript_handles_russian_with_code_diffs_and_tool_logs():
    ru_with_code = [
        Message("system", "English system instructions."),
        Message(
            "user",
            "Проверь этот патч сервиса авторизации:\n```python\n"
            "def validate_token(payload: dict[str, str], issuer: str) -> bool:\n"
            "    return payload.get('iss') == issuer and len(payload.get('sub', '')) > 0\n"
            "    # long ascii comments and identifiers " + "x" * 200 + "\n```",
        ),
        Message(
            "tool",
            '{"status":"passed","pipeline":"lint-unit-packaging","duration_s":55,"hash":"a1b2c3"}',
        ),
        Message("assistant", "Проверил дифф, багов в проверке токена нет."),
    ]
    en_with_code = [
        Message("user", "Review this auth patch:\n```python\ndef check(): return True\n```"),
        Message("assistant", "Reviewed the diff, token check looks clean."),
    ]
    assert is_cyrillic_transcript(ru_with_code) is True
    assert is_cyrillic_transcript(en_with_code) is False
    assert (
        auto_language_instructions(
            ru_with_code,
            ru_instructions=COMPACT_RU_STATE_DELTA_INSTRUCTIONS,
            en_instructions=COMPACT_EN_STATE_DELTA_INSTRUCTIONS,
        )
        == COMPACT_RU_STATE_DELTA_INSTRUCTIONS
    )
    assert (
        auto_language_instructions(
            en_with_code,
            ru_instructions=COMPACT_RU_STATE_DELTA_INSTRUCTIONS,
            en_instructions=COMPACT_EN_STATE_DELTA_INSTRUCTIONS,
        )
        == COMPACT_EN_STATE_DELTA_INSTRUCTIONS
    )


def test_minify_json_handles_crlf_fenced_blocks():
    text = 'Data:\r\n```json\r\n{\r\n  "a": 1,\r\n  "b": "x"\r\n}\r\n```\r\nDone.'
    assert minify_json(text) == 'Data:\r\n```json\r\n{"a":1,"b":"x"}\r\n```\r\nDone.'


def test_strip_base64_preserves_long_urls_and_deep_paths():
    long_url = "https://docs.example.com/" + "/".join(["segment12345"] * 25)
    long_path = "/" + "/".join(["directory_name"] * 20)
    raw_blob = "A" * 240
    text = f"See {long_url} and {long_path} plus payload {raw_blob} end"
    cleaned = strip_base64(text)
    assert long_url in cleaned
    assert long_path in cleaned
    assert raw_blob not in cleaned
    assert "[base64 data omitted]" in cleaned


def test_dedupe_lines_does_not_inflate_short_repeats():
    short = "да\nда"
    assert dedupe_lines(short) == short
    long_log = "ERROR connection refused to upstream\n" * 3
    assert dedupe_lines(long_log.strip()) == "ERROR connection refused to upstream [repeated 3x]"


def test_json_rows_to_csv_preserves_json_lowercase_booleans():
    rows = [
        {"id": 1, "active": True, "mass": "12,50 кг"},
        {"id": 2, "active": False, "mass": None},
    ]
    csv_out = json_rows_to_csv(json.dumps(rows, ensure_ascii=False))
    assert csv_out == 'id,active,mass\n1,true,"12,50 кг"\n2,false,'


def test_compactor_min_savings_ratio_prevents_one_token_thrashing():
    messages = [
        Message("system", "sys"),
        Message("user", "x" * 100),
        Message("assistant", "y" * 100),
        Message("user", "recent"),
    ]
    # Summary slightly smaller than older turns (~5% savings); rejected at min_savings_ratio=0.25.
    model = CallableModel(lambda msgs, max_tokens: "z" * 150)
    compactor = Compactor(
        model, trigger_tokens=1, keep_recent=1, min_savings_ratio=0.25, token_counter=len
    )
    res = compactor.run(messages)
    assert res.status == "rejected"
    assert res.reason == "below_min_savings"
    assert res.messages == messages
    # Candidate summary is preserved on rejection to prevent informative censoring.
    assert res.candidate_summary == "z" * 150
    with pytest.raises(ValueError, match="min_savings_ratio"):
        Compactor(model, min_savings_ratio=1.0)


def test_compactor_language_matched_routes_ru_and_en_with_localized_headers():
    seen = []

    def complete(messages, max_tokens):
        seen.append((messages[0].content, messages[1].content))
        return "Summary."

    ru_msgs = [
        Message("user", "Техническая спецификация узла Вектор. " * 15),
        Message("assistant", "Принято, сохраняю данные. " * 10),
        Message("user", "Вопрос"),
    ]
    en_msgs = [
        Message("user", "Technical specification for unit Vector. " * 15),
        Message("assistant", "Recorded specification values. " * 10),
        Message("user", "Question"),
    ]
    assert auto_language_instructions(ru_msgs) == COMPACT_RU_INSTRUCTIONS
    assert auto_language_instructions(en_msgs) == COMPACT_EN_STRUCTURED_INSTRUCTIONS

    comp = Compactor(
        CallableModel(complete),
        trigger_tokens=1,
        keep_recent=1,
        language_matched=True,
        target_summary_tokens=120,
        token_counter=len,
    )
    ru_res = comp.run(ru_msgs)
    en_res = comp.run(en_msgs)
    assert ru_res.status == "accepted" and ru_res.messages[0].content.startswith(SUMMARY_HEADER_RU)
    assert en_res.status == "accepted" and not en_res.messages[0].content.startswith(
        SUMMARY_HEADER_RU
    )
    assert seen[0][0] == COMPACT_RU_INSTRUCTIONS and "Целевой объём:" in seen[0][1]
    assert seen[1][0] == COMPACT_EN_STRUCTURED_INSTRUCTIONS and "Target length:" in seen[1][1]

    # Explicit Russian instructions (even with language_matched=False) use SUMMARY_HEADER_RU
    # and strip echoed headers during rolling compactions.
    echo_comp = Compactor(
        CallableModel(lambda m, n: SUMMARY_HEADER_RU + "Повторённая сводка."),
        trigger_tokens=1,
        keep_recent=1,
        instructions=COMPACT_RU_INSTRUCTIONS,
        language_matched=False,
        token_counter=len,
    )
    echo_res = echo_comp.run(ru_msgs)
    assert echo_res.status == "accepted"
    assert echo_res.messages[0].content == SUMMARY_HEADER_RU + "Повторённая сводка."
    assert echo_res.candidate_summary == "Повторённая сводка."


def test_compactor_target_summary_tokens_and_ru_instructions():
    seen = []

    def complete(messages, max_tokens):
        seen.append((messages, max_tokens))
        return "Краткая сводка."

    messages = [
        Message("user", "Факт 1: 0,75 мм. " * 20),
        Message("assistant", "Принято. " * 20),
        Message("user", "Вопрос"),
    ]
    compactor = Compactor(
        CallableModel(complete),
        trigger_tokens=1,
        keep_recent=1,
        instructions=COMPACT_RU_INSTRUCTIONS,
        summary_max_tokens=512,
        target_summary_tokens=180,
        token_counter=len,
    )
    res = compactor.run(messages)
    assert res.status == "accepted"
    assert "примерно в 180 токенов" in seen[0][0][1].content
    assert "Напиши сводку сейчас." in seen[0][0][1].content
    assert seen[0][0][0].content == COMPACT_RU_INSTRUCTIONS

    en_compactor = Compactor(
        CallableModel(complete),
        trigger_tokens=1,
        keep_recent=1,
        summary_max_tokens=512,
        target_summary_tokens=180,
        token_counter=len,
    )
    assert en_compactor.run(messages).status == "accepted"
    assert "about 180 tokens" in seen[1][0][1].content
    assert "Write the summary now." in seen[1][0][1].content


def test_compactor_preserves_tool_pairs_and_optional_role_alternation():
    messages = [
        Message("system", "sys"),
        Message("user", "start " * 30),
        Message("assistant", "thinking " * 30),
        Message("assistant", "calling tool"),
        Message("tool", "tool result"),
        Message("user", "final question"),
    ]
    model = CallableModel(lambda msgs, max_tokens: "summary")
    # keep_recent=2 would split right before tool reply; must pull back to its assistant turn.
    res = Compactor(model, trigger_tokens=1, keep_recent=2, token_counter=len).run(messages)
    assert res.status == "accepted"
    assert res.messages[2].role == "assistant"
    assert res.messages[3].role == "tool"

    # ensure_alternating_roles inserts an assistant ack when recent starts with a user turn.
    simple = [
        Message("system", "sys"),
        Message("user", "old " * 50),
        Message("assistant", "reply " * 50),
        Message("user", "new question"),
    ]
    alt = Compactor(
        model,
        trigger_tokens=1,
        keep_recent=1,
        ensure_alternating_roles=True,
        token_counter=len,
    ).run(simple)
    assert alt.status == "accepted"
    assert [m.role for m in alt.messages] == ["system", "user", "assistant", "user"]
    assert alt.messages[-1] == simple[-1]


def test_verify_ignores_trailing_punctuation_on_none():
    replies = iter(["Short summary.", "NONE."])
    model = CallableModel(lambda msgs, max_tokens: next(replies))
    messages = [
        Message("user", "old " * 50),
        Message("assistant", "reply " * 50),
        Message("user", "q"),
    ]
    res = Compactor(model, trigger_tokens=1, keep_recent=1, verify=True, token_counter=len).run(
        messages
    )
    assert res.status == "accepted"
    assert "Additional details" not in res.messages[0].content


def test_metering_handles_null_prompt_details_and_deepseek_cache_keys():
    null_details = UsageTransport(
        "openai",
        transport=lambda *_: {
            "usage": {
                "prompt_tokens": 120,
                "completion_tokens": 15,
                "prompt_tokens_details": None,
            }
        },
    )
    null_details("unused", {}, {}, 3)
    assert null_details.usage == {
        "input_tokens": 120,
        "output_tokens": 15,
        "cached_input_tokens": 0,
        "cache_write_input_tokens": 0,
    }

    deepseek = UsageTransport(
        "openai",
        transport=lambda *_: {
            "usage": {
                "prompt_tokens": 1000,
                "completion_tokens": 50,
                "prompt_cache_hit_tokens": 800,
                "prompt_cache_miss_tokens": 200,
            }
        },
    )
    deepseek("unused", {}, {}, 3)
    assert deepseek.usage == {
        "input_tokens": 1000,
        "output_tokens": 50,
        "cached_input_tokens": 800,
        "cache_write_input_tokens": 0,
    }


def test_run_case_records_compaction_reason_and_summarize_excludes_errors_from_savings():
    case = {
        "id": "case-1",
        "category": "updated_facts",
        "language": "ru",
        "history": [
            {"role": "user", "content": "Комната «Янтарь». " + "текст " * 60},
            {"role": "assistant", "content": "Принято."},
            {"role": "user", "content": "Ок."},
            {"role": "assistant", "content": "Готов."},
        ],
        "question": "Комната?",
    }
    label = {
        "id": "case-1",
        "reference_answer": {"room": "Янтарь"},
        "required_facts": [{"field": "room", "value": "Янтарь", "context_pattern": r"Янтарь"}],
        "forbidden_claims": [{"field": "room", "value": "Рубин"}],
    }
    config = configuration()
    config["compaction"]["trigger_tokens"] = 1

    # Case A: truncated summary records compaction_reason="truncated_response".
    trunc_sum = MeteredModel(
        CallableModel(lambda *_: (_ for _ in ()).throw(TruncatedResponseError("cut"))),
        name="trunc",
        counter=approximate_token_count,
    )
    downstream = MeteredModel(
        CallableModel(lambda *_: '{"room":"«Янтарь»"}'),
        name="ans",
        counter=approximate_token_count,
    )
    row_trunc = run_case(
        case, label, "compact", config, trunc_sum, downstream, approximate_token_count
    )
    assert row_trunc["compaction_status"] == "rejected"
    assert row_trunc["compaction_reason"] == "truncated_response"
    assert row_trunc["correct"] is False
    assert row_trunc["semantic_correct"] is True

    # Case B: optimization error has context_after=None; must not inflate local_saved_ratio_known.
    err_sum = MeteredModel(
        CallableModel(lambda *_: (_ for _ in ()).throw(ModelError("timeout"))),
        name="err",
        counter=approximate_token_count,
    )
    row_err = run_case(case, label, "compact", config, err_sum, downstream, approximate_token_count)
    assert row_err["compaction_status"] == "error"
    assert row_err["compaction_reason"] == "model_error"
    assert row_err["context_after"] is None

    agg = summarize([row_trunc, row_err])
    assert agg["context_before_known"] == row_trunc["context_before"]
    assert agg["context_after_known"] == row_trunc["context_after"]
    assert agg["local_saved_ratio_known"] == 0.0
    assert agg["unknown_contexts"] == 1
    assert agg["accepted_correct_rate"] is None


def test_select_variant_tiebreak_does_not_pick_reverse_alphabetically_when_prices_unknown():
    def row(mode):
        return {
            "mode": mode,
            "compaction_status": "accepted",
            "error": None,
            "correct": True,
            "required_fact_recall": 1.0,
            "forbidden_claims": 0,
            "context_before": 100,
            "context_after": 50,
            "cost_usd": None,
        }

    chosen = select_variant([row("structured-512"), row("prose-256"), row("structured-256")])
    assert chosen == "prose-256"


def test_phase15_truncated_partial_text_preserved_and_cyrillic_routing_strips_tech_ascii():
    # 1. OpenAICompatibleModel & AnthropicModel attach partial_text on TruncatedResponseError.
    oai = OpenAICompatibleModel(
        model="mock-oai",
        api_key="k",
        transport=lambda *_: {
            "choices": [
                {"finish_reason": "length", "message": {"content": "Частичная русская сводка..."}}
            ]
        },
    )
    with pytest.raises(TruncatedResponseError) as oai_exc:
        oai.complete([Message("user", "hi")], max_tokens=16)
    assert oai_exc.value.partial_text == "Частичная русская сводка..."

    ant = AnthropicModel(
        model="mock-ant",
        api_key="k",
        transport=lambda *_: {
            "stop_reason": "max_tokens",
            "content": [{"type": "text", "text": "Partial English summary..."}],
        },
    )
    with pytest.raises(TruncatedResponseError) as ant_exc:
        ant.complete([Message("user", "hi")], max_tokens=16)
    assert ant_exc.value.partial_text == "Partial English summary..."

    # Compactor forwards partial_text into candidate_summary (zero informative censoring).
    messages = [
        Message("user", "Контекст " * 50),
        Message("assistant", "Ответ " * 50),
        Message("user", "Вопрос"),
    ]
    comp_res = Compactor(oai, trigger_tokens=1, keep_recent=1, token_counter=len).run(messages)
    assert comp_res.status == "rejected"
    assert comp_res.reason == "truncated_response"
    assert comp_res.candidate_summary == "Частичная русская сводка..."

    # 2. Russian code-review / JSON support tickets with heavy inline code, URLs & paths
    #    must still route to Russian (never false-routed to English).
    ru_code_review = [
        Message(
            "user",
            "Проверь патч в `src/gena_optimizer/compaction.py` и `benchmarks/stage_c.py`: "
            '{"request_id": "req-991", "retry_policy": "exponential_backoff"} '
            "status=failed endpoint=https://api.internal.example.com/v2/deployments/prod "
            "Нужно вернуть старый таймаут и запретить авто-ретрай.",
        ),
        Message(
            "assistant",
            "Проверил `apply_observation_masking` и `Compactor._run` по ссылке "
            "https://git.internal.example.com/org/repo/pull/412 — подтверждаю правку.",
        ),
    ]
    assert is_cyrillic_transcript(ru_code_review) is True

    en_code_review = [
        Message(
            "user",
            "Please review `src/gena_optimizer/compaction.py` and keep timeout unchanged at "
            "https://git.internal.example.com/org/repo/pull/412.",
        ),
        Message("assistant", "Confirmed, keeping the previous timeout and disabling auto-retry."),
    ]
    assert is_cyrillic_transcript(en_code_review) is False
