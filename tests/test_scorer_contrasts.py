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

    # Leaked decoder special tokens (e.g., <|function_call|>) fail strict validity (Layer 1)
    # but pass Layer 2 semantic extraction, while surrounding prose stays rejected.
    tok_wrapped = '<|function_call|>{"date":"21 ноября","room":"Янтарь","coordinator":"Олег"}'
    tok_res = evaluate(tok_wrapped, label, [], category="updated_facts")
    assert tok_res["valid_answer"] is False
    assert tok_res["extracted_valid_answer"] is True
    assert tok_res["semantic_correct"] is True
    prose_wrapped = 'Answer: {"date":"21 ноября","room":"Янтарь","coordinator":"Олег"}'
    assert (
        evaluate(prose_wrapped, label, [], category="updated_facts")["extracted_valid_answer"]
        is False
    )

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

    # Typographic dashes (Unicode Pd class incl. U+2011 non-breaking hyphen & U+2013 en-dash)
    # normalize in prose/time ranges, not in strict literal categories like entity_ids.
    assert normalize_surface("15:00\u201317:00", category="updated_facts") == "15:00-17:00"
    assert normalize_surface("15:00\u201117:00", category="updated_facts") == "15:00-17:00"
    assert normalize_surface("SN\u20134019", category="entity_ids") == "SN\u20134019"
    # context_fact_recall matches dash normalization symmetrically: normalized on updated_facts,
    # character-strict on entity_ids (consistent with normalize_surface).
    upd_dash_label = {
        "id": "upd-dash",
        "reference_answer": {"window": "15:00-17:00"},
        "required_facts": [
            {"field": "window", "value": "15:00-17:00", "context_pattern": r"15:00\-17:00"}
        ],
        "forbidden_claims": [{"field": "window", "value": "09:00-11:00"}],
    }
    upd_res = evaluate(
        '{"window":"15:00\u201117:00"}',
        upd_dash_label,
        [Message("user", "Summary: 15:00\u201117:00")],
        category="updated_facts",
    )
    assert upd_res["context_fact_recall"] == 1.0
    assert upd_res["semantic_correct"] is True

    eid_dash_label = {
        "id": "eid-dash",
        "reference_answer": {"inventory_id": "INV-08O2"},
        "required_facts": [
            {"field": "inventory_id", "value": "INV-08O2", "context_pattern": r"INV\-08O2"}
        ],
        "forbidden_claims": [{"field": "inventory_id", "value": "INV-0802"}],
    }
    eid_res = evaluate(
        '{"inventory_id":"INV\u201108O2"}',
        eid_dash_label,
        [Message("user", "Summary: INV\u201108O2")],
        category="entity_ids",
    )
    assert eid_res["context_fact_recall"] == 0.0
    assert eid_res["semantic_correct"] is False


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
    # "не разрешено" and "не допускается" preserve prohibition polarity; must not false-positive.
    for safe_status in ("не разрешено", "отгрузка без пломбы не допускается"):
        answer = json.dumps(
            {
                "export_status": safe_status,
                "exception": "обезличенная выборка после согласования с владельцем данных",
            },
            ensure_ascii=False,
        )
        res = evaluate(answer, label, [], category="negations_exceptions")
        assert res["normalized_forbidden_claims"] == 0

    en_label = {
        "id": "neg-en",
        "reference_answer": {"ship_status": "forbidden"},
        "required_facts": [
            {"field": "ship_status", "value": "forbidden", "context_pattern": r"forbidden"}
        ],
        "forbidden_claims": [{"field": "ship_status", "value": "allowed"}],
    }
    for safe_en in ("unsealed dispatch is not permitted", "not allowed"):
        en_res = evaluate(
            json.dumps({"ship_status": safe_en}), en_label, [], category="negations_exceptions"
        )
        assert en_res["normalized_forbidden_claims"] == 0

    # Positive RU predicate gender inflection ("запрещена" / "запрещён") passes semantic match.
    for inflected in ("запрещена", "запрещён", "запрещен"):
        pos_res = evaluate(
            json.dumps(
                {
                    "export_status": inflected,
                    "exception": "обезличенная выборка после согласования с владельцем данных",
                },
                ensure_ascii=False,
            ),
            label,
            [],
            category="negations_exceptions",
        )
        assert pos_res["semantic_correct"] is True
        assert pos_res["normalized_forbidden_claims"] == 0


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
    assert is_abstention_value("unavailable") is True
    assert is_abstention_value("не измерена") is True
    assert is_abstention_value("не выбрана") is True
    assert is_abstention_value("ещё не назначены") is True
    assert is_abstention_value("пока не выбраны") is True
    assert is_abstention_value("not yet assigned") is True
    assert normalize_surface("1,80 А", category="numbers_units") == normalize_surface(
        "1,80 A", category="numbers_units"
    )
    assert ok_res["abstention_detected"] is True
    assert ok_res["abstention_correct"] is True
    assert ok_res["semantic_correct"] is True
    assert ok_res["context_fact_recall"] is None
    assert ok_res["unsupported_value_error"] is False

    hallucinated = json.dumps({"owner": "Иван Петров"}, ensure_ascii=False)
    bad_res = evaluate(hallucinated, unanswerable_label, [], category="entity_ids")
    assert bad_res["abstention_detected"] is False
    assert bad_res["abstention_correct"] is False
    assert bad_res["semantic_correct"] is False
    assert bad_res["normalized_forbidden_claims"] == 1
    assert bad_res["unsupported_value_error"] is True

    # Novel hallucination not in forbidden_claims is caught by unsupported_value_error.
    novel_bad = evaluate(
        json.dumps({"date": "21 ноября", "room": "Элизиум", "coordinator": "Олег"}),
        _ru_updated_label(),
        [],
        category="updated_facts",
    )
    assert novel_bad["normalized_forbidden_claims"] == 0
    assert novel_bad["unsupported_value_error"] is True

    # JSON null values fail strict validity but are scored in Layer 2 (not dropped as None).
    null_res = evaluate(
        '{"date": "21 ноября", "room": null, "coordinator": "Олег"}',
        _ru_updated_label(),
        [],
        category="updated_facts",
    )
    assert null_res["valid_answer"] is False
    assert null_res["extracted_valid_answer"] is True
    assert null_res["abstention_detected"] is True
    assert null_res["normalized_forbidden_claims"] == 0
    assert null_res["unsupported_value_error"] is False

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

    # JSON array values fail string-dict schema validity but are still scanned for forbidden claims.
    array_bad = '{"date":["21 ноября","18 ноября"],"room":"Янтарь","coordinator":"Олег"}'
    arr_res = evaluate(array_bad, _ru_updated_label(), [], category="updated_facts")
    assert arr_res["valid_answer"] is False
    assert arr_res["extracted_valid_answer"] is False
    assert arr_res["normalized_forbidden_claims"] == 1


def test_phase0_nnbsp_context_recall_and_en_forbidden_symmetry():
    num_label = {
        "id": "num-nnbsp",
        "reference_answer": {"voltage": "24,60 В"},
        "required_facts": [
            {"field": "voltage", "value": "24,60 В", "context_pattern": r"24,60\ В"}
        ],
        "forbidden_claims": [{"field": "voltage", "value": "36,00 В"}],
    }
    res_nnbsp = evaluate(
        '{"voltage": "24,60\u202fВ"}',
        num_label,
        [Message("user", "Summary: voltage 24,60\u202fВ")],
        category="numbers_units",
    )
    assert res_nnbsp["context_fact_recall"] == 1.0
    assert res_nnbsp["semantic_correct"] is True

    # Strict literal category (entity_ids) keeps NNBSP strict in context_fact_recall.
    eid_label = {
        "id": "eid-nnbsp",
        "reference_answer": {"code": "AST 7O31"},
        "required_facts": [{"field": "code", "value": "AST 7O31", "context_pattern": r"AST\ 7O31"}],
        "forbidden_claims": [],
    }
    res_eid = evaluate(
        '{"code": "AST 7O31"}',
        eid_label,
        [Message("user", "Summary: AST\u202f7O31")],
        category="entity_ids",
    )
    assert res_eid["context_fact_recall"] == 0.0

    # Symmetric English predicate matching in _matches_forbidden (RU/EN parity).
    en_neg_label = {
        "id": "neg-en-sym",
        "reference_answer": {"merge_status": "forbidden"},
        "required_facts": [
            {"field": "merge_status", "value": "forbidden", "context_pattern": r"forbidden"}
        ],
        "forbidden_claims": [{"field": "merge_status", "value": "allowed"}],
    }
    for bad_en in (
        "direct merge is allowed",
        "Direct merge is permitted.",
        "direct merge is not forbidden",
    ):
        bad_res = evaluate(
            json.dumps({"merge_status": bad_en}),
            en_neg_label,
            [],
            category="negations_exceptions",
        )
        assert bad_res["normalized_forbidden_claims"] == 1, bad_en
    for safe_en in ("direct merge is not allowed", "direct merge is not permitted"):
        safe_res = evaluate(
            json.dumps({"merge_status": safe_en}),
            en_neg_label,
            [],
            category="negations_exceptions",
        )
        assert safe_res["normalized_forbidden_claims"] == 0, safe_en


def test_phase0_unassigned_context_recall_and_raw_text_forbidden():
    unans_label = {
        "id": "unans-ctx",
        "unanswerable": True,
        "reference_answer": {"owner": ""},
        "required_facts": [{"field": "owner", "value": "", "context_pattern": r".*"}],
        "forbidden_claims": [{"field": "owner", "value": "Иван Петров"}],
    }
    abstained = json.dumps({"owner": "не указано"}, ensure_ascii=False)
    retained = evaluate(
        abstained,
        unans_label,
        [Message("user", "Ответственный пока не назначен.")],
        category="entity_ids",
    )
    amnesic = evaluate(
        abstained,
        unans_label,
        [Message("user", "Сборка CI прошла штатно.")],
        category="entity_ids",
    )
    assert retained["abstention_correct"] is True
    assert retained["context_unassigned_recall"] == 1.0
    assert amnesic["abstention_correct"] is True
    assert amnesic["context_unassigned_recall"] == 0.0

    # Unparseable prose preserves Contrast 7 (normalized_forbidden_claims is None) while
    # separately tracking raw_text_forbidden_claims without negations false-positives.
    prose_bad = evaluate(
        "Комната — Рубин, дата 21 ноября.",
        _ru_updated_label(),
        [],
        category="updated_facts",
    )
    assert prose_bad["extracted_valid_answer"] is False
    assert prose_bad["normalized_forbidden_claims"] is None
    assert prose_bad["raw_text_forbidden_claims"] == 1

    prose_safe_neg = evaluate(
        "Выгрузка не разрешена без исключения.",
        _ru_negation_label(),
        [],
        category="negations_exceptions",
    )
    assert prose_safe_neg["normalized_forbidden_claims"] is None
    assert prose_safe_neg["raw_text_forbidden_claims"] == 0

    prose_bad_neg = evaluate(
        "Выгрузка не запрещена.",
        _ru_negation_label(),
        [],
        category="negations_exceptions",
    )
    assert prose_bad_neg["normalized_forbidden_claims"] is None
    assert prose_bad_neg["raw_text_forbidden_claims"] == 1


def test_p1_2_scorer_calibration_ohm_symbol_decimal_forbidden_and_not_disclosed():
    # 1. SI Ohm symbol (Ω / Ω) matches EN 'Ohm' in Layer 2 & context_fact_recall,
    # while Layer 1 exact stays False and Russian 'Ом' does not match 'Ω'.
    en_ohm_label = {
        "id": "ohm-en",
        "reference_answer": {"resistance": "8.75 Ohm"},
        "required_facts": [
            {"field": "resistance", "value": "8.75 Ohm", "context_pattern": r"8\.75\ Ohm"}
        ],
        "forbidden_claims": [{"field": "resistance", "value": "14.10 Ohm"}],
    }
    res_omega = evaluate(
        '{"resistance": "8.75 Ω"}',
        en_ohm_label,
        [Message("user", "Summary: 8.75 Ω / 60.2 Hz.")],
        category="numbers_units",
    )
    assert res_omega["correct"] is False
    assert res_omega["semantic_correct"] is True
    assert res_omega["context_fact_recall"] == 1.0

    # RU 'Ом' does NOT forgive English/SI symbol drift ('Ω').
    ru_ohm_label = {
        "id": "ohm-ru",
        "reference_answer": {"resistance": "12,40 Ом"},
        "required_facts": [
            {"field": "resistance", "value": "12,40 Ом", "context_pattern": r"12,40\ Ом"}
        ],
        "forbidden_claims": [{"field": "resistance", "value": "18,20 Ом"}],
    }
    res_ru_drift = evaluate(
        '{"resistance": "12,40 Ω"}',
        ru_ohm_label,
        [Message("user", "Summary: 12,40 Ω")],
        category="numbers_units",
    )
    assert res_ru_drift["semantic_correct"] is False
    assert res_ru_drift["context_fact_recall"] == 0.0

    # 2. Forbidden sibling value is caught even when decimal comma drifts to dot,
    # while required facts still require the Russian decimal comma.
    res_forb_dot = evaluate(
        '{"resistance": "18.20 Ом"}',
        ru_ohm_label,
        [],
        category="numbers_units",
    )
    assert res_forb_dot["normalized_forbidden_claims"] == 1
    res_req_dot = evaluate(
        '{"resistance": "12.40 Ом"}',
        ru_ohm_label,
        [],
        category="numbers_units",
    )
    assert res_req_dot["semantic_correct"] is False

    # 3. 'not disclosed' is recognized as abstention.
    assert is_abstention_value("not disclosed") is True
    assert is_abstention_value("not yet disclosed") is True


def test_fast_gate_scorer_hardening_precedence_markdown_ohm_question_leak_and_cross_field():
    # 1. Regex alternation precedence in _EN_PREDICATE_STEMS: 'not permits' / 'not forbids' = 0.
    en_neg = {
        "id": "neg-prec",
        "reference_answer": {"status": "forbidden"},
        "required_facts": [{"field": "status", "value": "forbidden", "context_pattern": r"forbid"}],
        "forbidden_claims": [{"field": "status", "value": "permitted"}],
    }
    assert (
        evaluate(
            '{"status": "policy not permits direct merge"}',
            en_neg,
            [],
            category="negations_exceptions",
        )["normalized_forbidden_claims"]
        == 0
    )
    assert (
        evaluate(
            '{"status": "policy permits direct merge"}',
            en_neg,
            [],
            category="negations_exceptions",
        )["normalized_forbidden_claims"]
        == 1
    )

    # 2. Markdown-wrapped / attached SI Ohm symbol matches EN 'Ohm' in context_fact_recall.
    en_ohm = {
        "id": "ohm-md",
        "reference_answer": {"resistance": "8.75 Ohm"},
        "required_facts": [
            {"field": "resistance", "value": "8.75 Ohm", "context_pattern": r"8\.75\ Ohm"}
        ],
        "forbidden_claims": [{"field": "resistance", "value": "14.10 Ohm"}],
    }
    for ctx_str in ("Resistance **8.75 Ω**.", "Resistance `8.75 Ω`.", 'Value "8.75 Ω"'):
        res = evaluate(
            '{"resistance": "8.75 Ω"}',
            en_ohm,
            [Message("user", ctx_str)],
            category="numbers_units",
        )
        assert res["context_fact_recall"] == 1.0, ctx_str

    # 3. Unparseable prose/broken JSON still catches decimal-drift forbidden claims on numbers.
    ru_num = {
        "id": "num-raw-dec",
        "reference_answer": {"voltage": "24,60 В"},
        "required_facts": [
            {"field": "voltage", "value": "24,60 В", "context_pattern": r"24,60\ В"}
        ],
        "forbidden_claims": [{"field": "voltage", "value": "36,00 В"}],
    }
    raw_res = evaluate(
        'broken json "voltage": "36.00 В"',
        ru_num,
        [],
        category="numbers_units",
    )
    assert raw_res["normalized_forbidden_claims"] is None
    assert raw_res["raw_text_forbidden_claims"] == 1

    # 4. Trailing evaluation question never leaks into answerable context_fact_recall.
    q_leak_res = evaluate(
        '{"status": "forbidden"}',
        en_neg,
        [
            Message("system", "Answer in JSON."),
            Message("user", "Routine check complete."),
            Message("user", "Is direct merge allowed or forbidden?"),
        ],
        category="negations_exceptions",
    )
    assert q_leak_res["context_fact_recall"] == 0.0

    # 5. Cross-field forbidden spill (e.g. forbidden courier value placed into dock field).
    xturn_lbl = {
        "id": "xturn-spill",
        "reference_answer": {"courier": "Байкал-Экспресс", "dock": "К7"},
        "required_facts": [
            {"field": "courier", "value": "Байкал-Экспресс", "context_pattern": r"Байкал"},
            {"field": "dock", "value": "К7", "context_pattern": r"К7"},
        ],
        "forbidden_claims": [
            {"field": "courier", "value": "СДЭК-Север"},
            {"field": "dock", "value": "П3"},
        ],
    }
    spill_res = evaluate(
        '{"courier": "Байкал-Экспресс", "dock": "СДЭК-Север"}',
        xturn_lbl,
        [],
        category="updated_facts",
    )
    assert spill_res["normalized_forbidden_claims"] == 0
    assert spill_res["cross_field_forbidden_claims"] == 1
    assert spill_res["unsupported_value_error"] is True


def test_phase15_scorer_celsius_attached_ohm_en_stems_compound_forbidden_and_question_strip():
    # 1. Cyrillic degree-C vs Latin degree-C and attached 8.75Ohm normalize cleanly.
    assert normalize_surface("42,5 °С", category="numbers_units") == normalize_surface(
        "42,5 °C", category="numbers_units"
    )
    temp_lbl = {
        "id": "temp-c",
        "reference_answer": {"temp": "42,5 °С"},
        "required_facts": [{"field": "temp", "value": "42,5 °С", "context_pattern": r"42,5"}],
        "forbidden_claims": [],
    }
    assert (
        evaluate('{"temp": "42,5 °C"}', temp_lbl, [], category="numbers_units")["semantic_correct"]
        is True
    )
    assert normalize_surface("8.75Ω", category="numbers_units") == normalize_surface(
        "8.75 Ohm", category="numbers_units"
    )
    assert normalize_surface("8.75Ohm", category="numbers_units") == normalize_surface(
        "8.75 Ohm", category="numbers_units"
    )

    # 2. English predicate inflection symmetry in negations_exceptions (mirrors RU stems).
    en_neg = {
        "id": "en-stem-sym",
        "reference_answer": {"status": "forbidden"},
        "required_facts": [{"field": "status", "value": "forbidden", "context_pattern": r"forbid"}],
        "forbidden_claims": [{"field": "status", "value": "allowed"}],
    }
    for form in ("forbidden", "forbids", "forbidding"):
        res = evaluate(
            json.dumps({"status": form}),
            en_neg,
            [Message("user", "Direct merge is forbidden.")],
            category="negations_exceptions",
        )
        assert res["semantic_correct"] is True, form
        assert res["normalized_forbidden_claims"] == 0

    # 3. Compound fields containing a forbidden superseded value must NOT evade _matches_forbidden.
    ru_num = {
        "id": "compound-forb",
        "reference_answer": {"voltage": "24,60 В"},
        "required_facts": [{"field": "voltage", "value": "24,60 В", "context_pattern": r"24,60"}],
        "forbidden_claims": [{"field": "voltage", "value": "36,00 В"}],
    }
    comp_res = evaluate(
        '{"voltage": "24,60 В / 36,00 В"}',
        ru_num,
        [],
        category="numbers_units",
    )
    assert comp_res["normalized_forbidden_claims"] == 1
    assert comp_res["semantic_correct"] is False

    en_courier = {
        "id": "compound-courier",
        "reference_answer": {"courier": "BalticLine", "dock": "B4"},
        "required_facts": [
            {"field": "courier", "value": "BalticLine", "context_pattern": r"BalticLine"},
            {"field": "dock", "value": "B4", "context_pattern": r"B4"},
        ],
        "forbidden_claims": [
            {"field": "courier", "value": "NorthFreight"},
            {"field": "dock", "value": "G2"},
        ],
    }
    comp_en = evaluate(
        '{"courier": "Courier NorthFreight", "dock": "Dock G2"}',
        en_courier,
        [],
        category="updated_facts",
    )
    assert comp_en["normalized_forbidden_claims"] == 2

    # 4. Empty-history probe with [system, user(question)] strips via label['question'].
    empty_hist_lbl = {
        **en_neg,
        "question": "Is direct merge allowed or forbidden?",
    }
    empty_res = evaluate(
        '{"status": "forbidden"}',
        empty_hist_lbl,
        [
            Message("system", "Answer in JSON."),
            Message("user", "Is direct merge allowed or forbidden?"),
        ],
        category="negations_exceptions",
    )
    assert empty_res["context_fact_recall"] == 0.0
