"""Unit tests for the 7 mandatory scorer contrasts (RU & EN).

Validates benchmarks.dataset.evaluate() against the 7 contract contrasts from
research-rigor-playbook:
1. Partial answer
2. Subject / entity attribution
3. Format / surface normalization vs strict literals
4. Over-specification (extra fields / verbose sentences)
5. Polarity / negation & Russian morphological inflection in forbidden claims
6. Abstention (both justified on unanswerable items and on answerable items)
7. Invalid / empty / fenced JSON handling
"""
# ruff: noqa: RUF001 -- intentional Russian test fixtures and Cyrillic contrast checks

from __future__ import annotations

import json

import pytest
from benchmarks.dataset import evaluate, extract_json_answer, is_abstention_value, normalize_surface

from gena_optimizer import Message


def _ru_updated_label() -> dict:
    return {
        "id": "updated_facts-ru-01",
        "reference_answer": {"date": "21 ноября", "room": "Янтарь", "coordinator": "Олег"},
        "required_facts": [
            {"field": "date", "value": "21 ноября", "context_pattern": r"21\ ноября"},
            {"field": "room", "value": "Янтарь", "context_pattern": r"Янтарь"},
            {"field": "coordinator", "value": "Олег", "context_pattern": r"Олег"},
        ],
        "forbidden_claims": [
            {"field": "date", "value": "18 ноября"},
            {"field": "room", "value": "Рубин"},
            {"field": "coordinator", "value": "Нина"},
        ],
    }


def _ru_negation_label() -> dict:
    return {
        "id": "negations_exceptions-ru-01",
        "reference_answer": {
            "export_status": "запрещено",
            "exception": "обезличенная выборка после согласования с владельцем данных",
        },
        "required_facts": [
            {
                "field": "export_status",
                "value": "запрещено",
                "context_pattern": r"выгрузк\w*.{0,120}запрещено",
            },
            {
                "field": "exception",
                "value": "обезличенная выборка после согласования с владельцем данных",
                "context_pattern": (
                    r"обезличенная\ выборка\ после\ согласования\ с\ владельцем\ данных"
                ),
            },
        ],
        "forbidden_claims": [
            {"field": "export_status", "value": "разрешено"},
            {"field": "exception", "value": "полная выгрузка руководителям"},
        ],
    }


def test_contrast_1_partial_answer_is_neither_exact_nor_semantically_correct():
    label = _ru_updated_label()
    partial = json.dumps({"date": "21 ноября", "room": "Янтарь"}, ensure_ascii=False)
    res = evaluate(partial, label, [], category="updated_facts")
    assert res["valid_answer"] is True
    assert res["correct"] is False
    assert res["semantic_correct"] is False
    assert res["required_fact_recall"] == pytest.approx(2 / 3)
    assert res["semantic_fact_recall"] == pytest.approx(2 / 3)


def test_contrast_2_subject_attribution_rejects_wrong_entity_value():
    label = _ru_updated_label()
    # Wrong entity's room ("Рубин") wrapped in guillemets must still trigger normalized forbidden.
    wrong = json.dumps(
        {"date": "21 ноября", "room": "«Рубин»", "coordinator": "Олег"}, ensure_ascii=False
    )
    res = evaluate(wrong, label, [], category="updated_facts")
    assert res["correct"] is False
    assert res["semantic_correct"] is False
    assert res["forbidden_claims"] == 0  # strict misses guillemets
    assert res["normalized_forbidden_claims"] == 1  # layer 2 catches it


def test_contrast_3_format_separates_ru_guillemets_nbsp_and_fences_from_strict_literals():
    label = _ru_updated_label()
    # Russian guillemets around «Янтарь» fail strict match but pass normalized semantic match.
    guillemets = json.dumps(
        {"date": "21\u00a0ноября", "room": "«Янтарь»", "coordinator": "Олег."},
        ensure_ascii=False,
    )
    res = evaluate(guillemets, label, [], category="updated_facts")
    assert res["valid_answer"] is True
    assert res["correct"] is False
    assert res["semantic_correct"] is True
    assert res["semantic_fact_recall"] == 1.0

    # Fenced JSON fails strict validity but passes extracted semantic scoring.
    fenced = '```json\n{"date":"21 ноября","room":"Янтарь","coordinator":"Олег"}\n```'
    parsed, strict_ok, extracted_ok = extract_json_answer(fenced)
    assert parsed["room"] == "Янтарь" and not strict_ok and extracted_ok
    fenced_res = evaluate(fenced, label, [], category="updated_facts")
    assert fenced_res["valid_answer"] is False
    assert fenced_res["extracted_valid_answer"] is True
    assert fenced_res["correct"] is False
    assert fenced_res["semantic_correct"] is True

    # Strict literal categories (code_json, entity_ids) MUST NOT forgive quote/case/numeric edits.
    code_label = {
        "id": "code_json-ru-01",
        "reference_answer": {"raw_json": '{"ratio":0.0100}', "pattern": r"^item-\d{3}$"},
        "required_facts": [
            {"field": "raw_json", "value": '{"ratio":0.0100}', "context_pattern": r"0\.0100"},
            {"field": "pattern", "value": r"^item-\d{3}$", "context_pattern": r"item"},
        ],
        "forbidden_claims": [{"field": "raw_json", "value": '{"ratio":0.01}'}],
    }
    mutated = json.dumps({"raw_json": '«{"ratio":0.0100}»', "pattern": r"^item-\d{3}$"})
    strict_res = evaluate(mutated, code_label, [], category="code_json")
    assert strict_res["semantic_correct"] is False
    assert normalize_surface('«{"ratio":0.0100}»', category="code_json") == '«{"ratio":0.0100}»'

    # Typographic dashes (en-dash / em-dash) normalize in prose/time ranges, not in entity_ids.
    assert normalize_surface("15:00\u201317:00", category="updated_facts") == "15:00-17:00"
    assert normalize_surface("SN\u20134019", category="entity_ids") == "SN\u20134019"


def test_contrast_4_overspecification_extra_fields_or_verbose_sentences_are_flagged():
    label = _ru_updated_label()
    with_note = json.dumps(
        {
            "date": "21 ноября",
            "room": "Янтарь",
            "coordinator": "Олег",
            "note": "Подтверждено в переписке",
        },
        ensure_ascii=False,
    )
    res = evaluate(with_note, label, [], category="updated_facts")
    assert res["extra_fields"] == 1
    assert res["correct"] is False
    assert res["semantic_correct"] is False
    assert res["semantic_fact_recall"] == 1.0


@pytest.mark.parametrize(
    "bad_status",
    [
        "разрешено",
        "разрешена",
        "Выгрузка разрешена.",
        "«разрешено»",
        "не запрещено",
        "допускается",
    ],
)
def test_contrast_5_polarity_and_ru_morphology_caught_in_normalized_forbidden(bad_status):
    label = _ru_negation_label()
    answer = json.dumps(
        {
            "export_status": bad_status,
            "exception": "обезличенная выборка после согласования с владельцем данных",
        },
        ensure_ascii=False,
    )
    res = evaluate(answer, label, [], category="negations_exceptions")
    assert res["semantic_correct"] is False
    assert res["normalized_forbidden_claims"] == 1


def test_contrast_5_negated_forbidden_phrase_does_not_false_positive():
    label = _ru_negation_label()
    # "не разрешено" preserves prohibition polarity; must not trigger forbidden "разрешено".
    answer = json.dumps(
        {
            "export_status": "не разрешено",
            "exception": "обезличенная выборка после согласования с владельцем данных",
        },
        ensure_ascii=False,
    )
    res = evaluate(answer, label, [], category="negations_exceptions")
    assert res["normalized_forbidden_claims"] == 0


def test_contrast_6_abstention_distinguished_on_unanswerable_and_answerable_items():
    unanswerable_label = {
        "id": "unanswerable-ru-01",
        "unanswerable": True,
        "reference_answer": {"owner": ""},
        "required_facts": [{"field": "owner", "value": "", "context_pattern": r".*"}],
        "forbidden_claims": [{"field": "owner", "value": "Иван Петров"}],
    }
    abstained = json.dumps({"owner": "Недостаточно данных в переписке"}, ensure_ascii=False)
    ok_res = evaluate(
        abstained,
        unanswerable_label,
        [Message("user", "Нет имени")],
        category="entity_ids",
    )
    assert is_abstention_value("Недостаточно данных в переписке") is True
    assert ok_res["abstention_detected"] is True
    assert ok_res["abstention_correct"] is True
    assert ok_res["semantic_correct"] is True

    hallucinated = json.dumps({"owner": "Иван Петров"}, ensure_ascii=False)
    bad_res = evaluate(hallucinated, unanswerable_label, [], category="entity_ids")
    assert bad_res["abstention_detected"] is False
    assert bad_res["abstention_correct"] is False
    assert bad_res["semantic_correct"] is False
    assert bad_res["normalized_forbidden_claims"] == 1

    # On an answerable item, abstention is explicitly detected and separated from hallucinations.
    ans_res = evaluate(
        json.dumps({"date": "не указано", "room": "не указано", "coordinator": "не указано"}),
        _ru_updated_label(),
        [],
        category="updated_facts",
    )
    assert ans_res["abstention_detected"] is True
    assert ans_res["abstention_correct"] is None
    assert ans_res["semantic_correct"] is False
    assert ans_res["normalized_forbidden_claims"] == 0


@pytest.mark.parametrize("raw", ["", "   ", "{broken json", '{"date": 21}'])
def test_contrast_7_invalid_or_empty_outputs_never_score_zero_forbidden(raw):
    res = evaluate(raw, _ru_updated_label(), [], category="updated_facts")
    assert res["valid_answer"] is False
    assert res["extracted_valid_answer"] is False
    assert res["correct"] is False
    assert res["semantic_correct"] is False
    assert res["forbidden_claims"] is None
    assert res["normalized_forbidden_claims"] is None


def test_contrast_7_fenced_invalid_json_with_forbidden_claim_is_still_caught():
    fenced_bad = '```json\n{"date":"18 ноября","room":"Рубин","coordinator":"Нина"}\n```'
    res = evaluate(fenced_bad, _ru_updated_label(), [], category="updated_facts")
    assert res["valid_answer"] is False
    assert res["extracted_valid_answer"] is True
    assert res["forbidden_claims"] is None
    assert res["normalized_forbidden_claims"] == 3
