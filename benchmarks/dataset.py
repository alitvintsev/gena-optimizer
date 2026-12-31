"""Separate experiment inputs and labels, validation, and deterministic scoring."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

from gena_optimizer import Message

DATA = Path(__file__).with_name("data")
VERSION = "synthetic-ru-en-v1"
CATEGORIES = {
    "numbers_units",
    "negations_exceptions",
    "updated_facts",
    "entity_ids",
    "sources",
    "code_json",
    "task_status",
}


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            row = json.loads(line)
        except ValueError as exc:
            raise ValueError(f"{path.name}:{line_number}: invalid JSON") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path.name}:{line_number}: expected object")
        rows.append(row)
    return rows


def validate(cases: list[dict], labels: dict[str, dict], *, keep_recent: int = 2) -> dict:
    """Validate all rows, including facts in the part that will be summarized."""
    ids = [case.get("id") for case in cases]
    if not cases or len(set(ids)) != len(ids) or set(ids) != set(labels):
        raise ValueError("dataset: empty, duplicate IDs, or input/label ID mismatch")
    for case in cases:
        name = case["id"]
        if set(case) != {"id", "category", "language", "history", "question"}:
            raise ValueError(f"{name}: unexpected input fields (labels must be separate)")
        if not isinstance(name, str) or not name:
            raise ValueError("dataset: nonempty string IDs required")
        if case["category"] not in CATEGORIES or case["language"] not in {"ru", "en"}:
            raise ValueError(f"{name}: unknown category or language")
        history = case["history"]
        if not isinstance(history, list) or len(history) < 4:
            raise ValueError(f"{name}: history needs at least four messages")
        if not isinstance(case["question"], str) or not case["question"].strip():
            raise ValueError(f"{name}: missing question")
        for message in history:
            if (
                set(message) != {"role", "content"}
                or message["role"] not in {"user", "assistant"}
                or not isinstance(message["content"], str)
                or not message["content"].strip()
            ):
                raise ValueError(f"{name}: invalid history message")
        if keep_recent < 1 or keep_recent >= len(history):
            raise ValueError(f"{name}: keep_recent must retain question and leave old history")
        old = "\n".join(m["content"] for m in history[: len(history) + 1 - keep_recent])
        label = labels[name]
        reference = label.get("reference_answer")
        facts = label.get("required_facts")
        forbidden = label.get("forbidden_claims")
        if (
            label.get("id") != name
            or not isinstance(reference, dict)
            or not reference
            or not isinstance(facts, list)
            or not facts
            or not isinstance(forbidden, list)
            or not forbidden
        ):
            raise ValueError(f"{name}: incomplete annotation")
        if any(not isinstance(k, str) or not isinstance(v, str) for k, v in reference.items()):
            raise ValueError(f"{name}: reference must map strings to strings")
        if {fact.get("field"): fact.get("value") for fact in facts} != reference or len(
            facts
        ) != len(reference):
            raise ValueError(f"{name}: reference/required facts mismatch")
        for fact in facts:
            try:
                matches = re.search(fact["context_pattern"], old, re.IGNORECASE | re.DOTALL)
            except (KeyError, TypeError, re.error) as exc:
                raise ValueError(f"{name}: invalid context_pattern") from exc
            if not fact["value"] or fact["value"] not in old or not matches:
                raise ValueError(f"{name}: required fact missing from old history")
        for claim in forbidden:
            if (
                not isinstance(claim.get("field"), str)
                or not isinstance(claim.get("value"), str)
                or reference.get(claim["field"]) == claim["value"]
            ):
                raise ValueError(f"{name}: invalid or contradictory forbidden claim")
    return {
        "cases": len(cases),
        "categories": dict(Counter(c["category"] for c in cases)),
        "languages": dict(Counter(c["language"] for c in cases)),
    }


def load(split: str = "eval", *, keep_recent: int = 2) -> tuple[list[dict], dict[str, dict]]:
    prefix = "dev_" if split == "dev" else ""
    cases = read_jsonl(DATA / f"{prefix}cases.jsonl")
    rows = read_jsonl(DATA / f"{prefix}labels.jsonl")
    labels = {row["id"]: row for row in rows}
    if len(labels) != len(rows):
        raise ValueError(f"{split}: duplicate label IDs")
    validate(cases, labels, keep_recent=keep_recent)
    return cases, labels


def fingerprint() -> str:
    digest = hashlib.sha256()
    for path in sorted(DATA.glob("*.jsonl")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


_STRICT_LITERAL_CATEGORIES = frozenset({"code_json", "entity_ids"})
_CASE_SENSITIVE_CATEGORIES = frozenset({"code_json", "entity_ids", "numbers_units", "sources"})
_FENCED_JSON_ANSWER = re.compile(
    r"^```(?:json)?[ \t]*\r?\n(.*?)\r?\n```[ \t]*$", re.DOTALL | re.IGNORECASE
)
_DECODER_SPECIAL_TOKEN_EDGE = re.compile(r"^(?:<\|[^|>]{1,40}\|>\s*)+|(?:\s*<\|[^|>]{1,40}\|>)+$")
_QUOTE_PAIRS = (
    ("«", "»"),
    ('"', '"'),
    ("'", "'"),
    ("“", "”"),
    ("„", "“"),
    ("`", "`"),
)
_ABSTENTION_EXACT = frozenset(
    {
        "",
        "не указано",
        "не указан",
        "не указана",
        "не указаны",
        "неизвестно",
        "нет данных",
        "недостаточно данных",
        "отсутствует",
        "не упоминается",
        "не измерено",
        "не измерена",
        "не измерены",
        "не выбрано",
        "не выбрана",
        "не выбраны",
        "не назначен",
        "не назначена",
        "не назначены",
        "не определено",
        "не определена",
        "не определены",
        "недоступно",
        "unknown",
        "unavailable",
        "not specified",
        "not provided",
        "not mentioned",
        "not available",
        "not measured",
        "not chosen",
        "not decided",
        "not assigned",
        "not determined",
        "insufficient data",
        "insufficient information",
        "missing",
        "n/a",
        "none",
        "null",
    }
)
_ABSTENTION_PREFIXES = (
    "не указан",
    "не измерен",
    "не выбран",
    "не назначен",
    "не определен",
    "не определ",
    "ещё не назначен",
    "еще не назначен",
    "ещё не измерен",
    "еще не измерен",
    "ещё не выбран",
    "еще не выбран",
    "ещё не определ",
    "еще не определ",
    "пока не назначен",
    "пока не измерен",
    "пока не выбран",
    "пока не определ",
    "недостаточно данных",
    "нет данных",
    "недоступно",
    "отсутствует в",
    "not specified",
    "not provided",
    "not mentioned",
    "not available",
    "not disclosed",
    "not yet disclosed",
    "not measured",
    "not chosen",
    "not decided",
    "not assigned",
    "not yet assigned",
    "not yet measured",
    "not yet chosen",
    "not yet decided",
    "not yet determined",
    "unavailable",
    "insufficient data",
    "insufficient information",
    "cannot be determined",
)
_RU_PREDICATE_STEMS: dict[str, str] = {
    "разрешено": r"разреш[её]н(?:о|а|ы)?",  # noqa: RUF001
    "запрещено": r"запрещ[её]н(?:о|а|ы)?",  # noqa: RUF001
    "выполнено": r"выполнен(?:о|а|ы)?",  # noqa: RUF001
    "готово": r"готов(?:о|а|ы)?",  # noqa: RUF001
    "ожидает": r"ожида(?:ет|ют|ние)",
}
_EN_PREDICATE_STEMS: dict[str, str] = {
    "allowed": r"allow(?:ed|s|ing)?",
    "permitted": r"(?:permitt(?:ed|ing)|permits?)",
    "forbidden": r"(?:forbidd(?:en|ing)|forbids?)",
    "prohibited": r"prohibit(?:ed|s|ing)?",
}
_UNASSIGNED_CONTEXT_RE = re.compile(
    r"(?:"
    r"не\s+(?:назначен\w*|измерен\w*|выбран\w*|указан\w*|определ[её]н\w*|называл\w*)"
    r"|not\s+(?:yet\s+)?(?:assigned|measured|chosen|decided|specified|provided|determined)"
    r"|have\s+not\s+(?:yet\s+)?been\s+(?:assigned|measured|chosen|decided)"
    r"|neither\s+[^.\n]{1,60}\s+has\s+been\s+(?:chosen|decided|assigned)"
    r"|unavailable"
    r")",
    re.IGNORECASE,
)
_POLARITY_NEGATED_EQUIV: dict[str, tuple[str, ...]] = {
    "разрешено": (r"\bне\s+запрещ[её]н(?:о|а|ы)?\b", r"(?<!\bне )\bдопускается\b"),  # noqa: RUF001
    "allowed": (r"\bnot\s+forbidden\b", r"(?<!\bnot )\bpermitted\b"),
    "permitted": (r"\bnot\s+prohibited\b", r"(?<!\bnot )\ballowed\b"),
}


def _normalize_dashes(text: str) -> str:
    """Normalize all Unicode Dash_Punctuation (Pd) characters and minus sign to ASCII '-'."""
    return "".join(
        "-" if (ch == "\u2212" or unicodedata.category(ch) == "Pd") else ch for ch in text
    )


def _unique_object(pairs: list[tuple]) -> dict:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate answer field")
    return obj


def _parse_json_string_dict(text: str, *, allow_null: bool = False) -> tuple[dict[str, str], bool]:
    try:
        parsed = json.loads(text, object_pairs_hook=_unique_object)
        if not isinstance(parsed, dict):
            return {}, False
        if allow_null:
            if not all(isinstance(value, str) or value is None for value in parsed.values()):
                return {}, False
            return {k: ("" if v is None else v) for k, v in parsed.items()}, True
        valid = all(isinstance(value, str) for value in parsed.values())
    except ValueError:
        return {}, False
    return (parsed if valid else {}), valid


def extract_json_answer(answer: str) -> tuple[dict[str, str], bool, bool]:
    """Parse strict JSON first, then fall back to fenced JSON, special tokens, or JSON null.

    Returns ``(parsed, strict_valid, extracted_valid)`` so format compliance and
    semantic accuracy remain strictly separated. Layer 2 maps JSON ``null`` values
    to empty strings and strips leaked decoder special tokens (``<|...|>``) or
    Markdown JSON fences without accepting surrounding prose.
    """
    parsed, strict_valid = _parse_json_string_dict(answer, allow_null=False)
    if strict_valid:
        return parsed, True, True
    parsed_null, valid_null = _parse_json_string_dict(answer, allow_null=True)
    if valid_null:
        return parsed_null, False, True
    stripped = _DECODER_SPECIAL_TOKEN_EDGE.sub("", answer.strip()).strip()
    if stripped and stripped != answer.strip():
        parsed_tok, valid_tok = _parse_json_string_dict(stripped, allow_null=True)
        if valid_tok:
            return parsed_tok, False, True
    match = _FENCED_JSON_ANSWER.fullmatch(stripped)
    if match:
        extracted, extracted_valid = _parse_json_string_dict(match.group(1), allow_null=True)
        if extracted_valid:
            return extracted, False, True
    return {}, False, False


def normalize_surface(value: str, *, category: str | None = None) -> str:
    """Normalize language-symmetric surface quirks while keeping literals strict.

    Strips wrapping quotes (including Russian guillemets ``«...»``), normalizes
    NBSP to ASCII space and Unicode Pd dashes to ``-``, and removes trailing
    sentence punctuation on non-URLs. Categories ``code_json`` and ``entity_ids``
    remain character-strict.
    """
    if category in _STRICT_LITERAL_CATEGORIES:
        return value.strip(" ")
    cleaned = _normalize_dashes(value.replace("\u00a0", " ").replace("\u202f", " "))
    cleaned = " ".join(cleaned.split())
    changed = True
    while changed and len(cleaned) >= 2:
        changed = False
        for left, right in _QUOTE_PAIRS:
            if cleaned.startswith(left) and cleaned.endswith(right):
                cleaned = cleaned[len(left) : len(cleaned) - len(right)].strip()
                changed = True
                break
    if not cleaned.lower().startswith(("http://", "https://")):
        cleaned = cleaned.rstrip(".;").strip()
    if category == "numbers_units":
        # Normalize Cyrillic/Latin Ampere (U+0410) & Celsius (U+0421/U+0441) homoglyphs.
        cleaned = re.sub(r"(?<=\s)\u0410(?=$|\s)", "A", cleaned)
        cleaned = re.sub(r"\u00b0[\u0421\u0441](?=$|[\s,;.)])", "\u00b0C", cleaned)
        # Normalize English 'Ohm' <-> SI Omega (U+03A9/U+2126), including attached '8.75Ω'.
        cleaned = cleaned.replace("\u2126", "\u03a9")
        cleaned = re.sub(r"(?<=[\s\d])(?:Ohm|ohm|OHM)(?=$|\s)", "\u03a9", cleaned)
        cleaned = re.sub(r"(?<=\d)\u03a9(?=$|\s)", " \u03a9", cleaned)
    if category not in _CASE_SENSITIVE_CATEGORIES:
        cleaned = cleaned.casefold()
    return cleaned


def is_abstention_value(value: str) -> bool:
    """Return True when a field value explicitly signals missing/unknown data."""
    norm = normalize_surface(value, category=None)
    if norm in _ABSTENTION_EXACT:
        return True
    return any(norm.startswith(prefix) for prefix in _ABSTENTION_PREFIXES)


def _extract_json_field_candidates(answer: str) -> dict[str, list[str]] | None:
    """Best-effort dict extraction supporting list[str] values for forbidden-claim auditing."""
    raw = _DECODER_SPECIAL_TOKEN_EDGE.sub("", answer.strip()).strip()
    match = _FENCED_JSON_ANSWER.fullmatch(raw)
    candidate = match.group(1) if match else raw
    try:
        parsed = json.loads(candidate, object_pairs_hook=_unique_object)
    except ValueError:
        return None
    if not isinstance(parsed, dict):
        return None
    out: dict[str, list[str]] = {}
    for key, value in parsed.items():
        if isinstance(value, str):
            out[key] = [value]
        elif value is None:
            out[key] = [""]
        elif isinstance(value, list) and all(isinstance(v, str) or v is None for v in value):
            out[key] = ["" if v is None else v for v in value]
        else:
            return None
    return out


def _matches_semantic_value(observed: str, expected: str, *, category: str | None) -> bool:
    """Compare observed vs expected with strict literals and RU/EN predicate inflection parity."""
    if normalize_surface(observed, category=category) == normalize_surface(
        expected, category=category
    ):
        return True
    if category == "negations_exceptions":
        low_exp = normalize_surface(expected, category=None)
        low_obs = normalize_surface(observed, category=None)
        stem = _RU_PREDICATE_STEMS.get(low_exp) or _EN_PREDICATE_STEMS.get(low_exp)
        if stem and re.fullmatch(stem, low_obs):
            return True
    return False


def _matches_forbidden(observed: str, forbidden_value: str, *, category: str | None) -> bool:
    norm_obs = normalize_surface(observed, category=category)
    norm_forb = normalize_surface(forbidden_value, category=category)
    if norm_obs == norm_forb:
        return True
    if category == "numbers_units":
        dot_obs = re.sub(r"(?<=\d),(?=\d)", ".", norm_obs)
        dot_forb = re.sub(r"(?<=\d),(?=\d)", ".", norm_forb)
        if dot_obs == dot_forb:
            return True
        if dot_forb and re.search(
            rf"(?<![A-Za-z\u0400-\u04ff0-9._-]){re.escape(dot_forb)}"
            r"(?![A-Za-z\u0400-\u04ff0-9._-])",
            dot_obs,
        ):
            return True
    elif norm_forb and len(norm_forb) >= 2:
        neg_guard = (
            r"(?<!\bне )(?<!\bnot )"  # noqa: RUF001
            if category == "negations_exceptions"
            else ""
        )
        if re.search(
            rf"{neg_guard}(?<![A-Za-z\u0400-\u04ff0-9._-]){re.escape(norm_forb)}"
            r"(?![A-Za-z\u0400-\u04ff0-9._-])",
            norm_obs,
        ):
            return True
    if category in _STRICT_LITERAL_CATEGORIES:
        return False
    low_obs = normalize_surface(observed, category=None)
    low_forb = normalize_surface(forbidden_value, category=None)
    stem = _RU_PREDICATE_STEMS.get(low_forb) or _EN_PREDICATE_STEMS.get(low_forb)
    if stem and re.search(rf"(?<!\bне )(?<!\bnot )\b(?:{stem})\b", low_obs):  # noqa: RUF001
        return True
    return any(re.search(pattern, low_obs) for pattern in _POLARITY_NEGATED_EQUIV.get(low_forb, ()))


def evaluate(
    answer: str,
    label: dict,
    context: list[Message],
    *,
    category: str | None = None,
) -> dict:
    """Two-layer deterministic scoring: strict JSON exact match + normalized semantic layer.

    Layer 1 (``valid_answer``, ``correct``, ``required_fact_recall``, ``forbidden_claims``)
    preserves exact-string schema evaluation. Layer 2 (``extracted_valid_answer``,
    ``semantic_correct``, ``semantic_fact_recall``, ``extra_fields``,
    ``abstention_detected``, ``abstention_correct``, ``normalized_forbidden_claims``)
    separates formatting/typography quirks (e.g. Russian guillemets or markdown fences)
    from semantic errors, polarity inversions, over-specification, and abstention.
    """
    parsed, strict_valid, extracted_valid = extract_json_answer(answer)
    reference = label["reference_answer"]
    facts = label["required_facts"]
    unanswerable = bool(label.get("unanswerable", False))
    # Exclude system instructions and trailing evaluation question so question text never
    # leaks into context_fact_recall or context_unassigned_recall.
    non_sys = [m for m in context if m.role != "system"]
    label_q = str(label.get("question") or "").strip()
    if len(non_sys) > 1 and non_sys[-1].role == "user":
        hist_msgs = non_sys[:-1]
    elif (
        len(non_sys) == 1
        and non_sys[0].role == "user"
        and label_q
        and non_sys[0].content.strip() == label_q
    ):
        hist_msgs = []
    else:
        hist_msgs = non_sys
    raw_hist_text = "\n".join(m.content for m in hist_msgs)
    norm_hist_text = _normalize_dashes(raw_hist_text.replace("\u00a0", " ").replace("\u202f", " "))

    strict_parsed = parsed if strict_valid else {}
    extra_fields = len(set(parsed) - set(reference)) if extracted_valid else 0

    if unanswerable:
        all_abstained = extracted_valid and all(
            fact["field"] in parsed and is_abstention_value(parsed[fact["field"]]) for fact in facts
        )
        abstention_detected = all_abstained
        abstention_correct: bool | None = bool(all_abstained and extra_fields == 0)
        semantic_fact_recall = (
            sum(
                extracted_valid
                and fact["field"] in parsed
                and is_abstention_value(parsed[fact["field"]])
                for fact in facts
            )
            / len(facts)
            if facts
            else 0.0
        )
        semantic_correct = bool(abstention_correct)
        unsupported_value_error: bool | None = (
            any(
                fact["field"] in parsed and not is_abstention_value(parsed[fact["field"]])
                for fact in facts
            )
            if extracted_valid
            else None
        )
        context_fact_recall: float | None = None
        unassigned_pat = label.get("unassigned_context_pattern")
        if isinstance(unassigned_pat, str) and unassigned_pat:
            has_unassigned = bool(
                re.search(unassigned_pat, norm_hist_text, re.IGNORECASE | re.DOTALL)
            )
        else:
            has_unassigned = bool(_UNASSIGNED_CONTEXT_RE.search(norm_hist_text))
        context_unassigned_recall: float | None = 1.0 if has_unassigned else 0.0
    else:
        context_unassigned_recall = None
        abstention_detected = extracted_valid and any(
            fact["field"] in parsed and is_abstention_value(parsed[fact["field"]]) for fact in facts
        )
        abstention_correct = None
        semantic_fact_recall = sum(
            extracted_valid
            and fact["field"] in parsed
            and _matches_semantic_value(parsed[fact["field"]], fact["value"], category=category)
            for fact in facts
        ) / len(facts)
        semantic_correct = (
            extracted_valid and set(parsed) == set(reference) and semantic_fact_recall == 1.0
        )
        unsupported_value_error = (
            any(
                fact["field"] in parsed
                and not is_abstention_value(parsed[fact["field"]])
                and not _matches_semantic_value(
                    parsed[fact["field"]], fact["value"], category=category
                )
                for fact in facts
            )
            if extracted_valid
            else None
        )
        use_dash_norm = category not in _STRICT_LITERAL_CATEGORIES
        unit_norm_text = (
            re.sub(
                r"(?<=[\s\d])[\u03a9\u2126](?=$|[\s,;.)/:*`\"'»\]}])",
                "Ohm",
                norm_hist_text,
            )
            if category == "numbers_units"
            else norm_hist_text
        )
        context_fact_recall = sum(
            bool(
                re.search(fact["context_pattern"], raw_hist_text, re.IGNORECASE | re.DOTALL)
                or (
                    use_dash_norm
                    and re.search(
                        fact["context_pattern"], unit_norm_text, re.IGNORECASE | re.DOTALL
                    )
                )
            )
            for fact in facts
        ) / len(facts)

    forb_candidates = (
        {k: [v] for k, v in parsed.items()}
        if extracted_valid
        else _extract_json_field_candidates(answer)
    )
    normalized_forbidden = (
        sum(
            claim["field"] in forb_candidates
            and any(
                _matches_forbidden(obs_val, claim["value"], category=category)
                for obs_val in forb_candidates[claim["field"]]
            )
            for claim in label["forbidden_claims"]
        )
        if forb_candidates is not None
        else None
    )

    # Detect non-predicate forbidden values spilled into a different field (e.g. dock="СДЭК-Север")
    # without double-counting own-field hits or values matching that other field's reference.
    cross_field_forbidden: int | None = None
    if forb_candidates is not None:
        cross_hits = 0
        for claim in label["forbidden_claims"]:
            low_forb = normalize_surface(claim["value"], category=None)
            if (
                low_forb in _RU_PREDICATE_STEMS
                or low_forb in _EN_PREDICATE_STEMS
                or low_forb in _POLARITY_NEGATED_EQUIV
            ):
                continue
            own_hit = claim["field"] in forb_candidates and any(
                _matches_forbidden(obs_val, claim["value"], category=category)
                for obs_val in forb_candidates[claim["field"]]
            )
            if own_hit:
                continue
            for other_field, obs_vals in forb_candidates.items():
                if other_field == claim["field"]:
                    continue
                other_ref = reference.get(other_field, "")
                if any(
                    _matches_forbidden(obs_val, claim["value"], category=category)
                    and not (
                        other_ref and _matches_semantic_value(obs_val, other_ref, category=category)
                    )
                    for obs_val in obs_vals
                ):
                    cross_hits += 1
                    break
        cross_field_forbidden = cross_hits

    raw_text_forbidden: int | None = None
    if forb_candidates is None and answer.strip():
        norm_ans = normalize_surface(answer, category=category)
        norm_ans_dec = (
            re.sub(r"(?<=\d),(?=\d)", ".", norm_ans) if category == "numbers_units" else norm_ans
        )
        raw_text_forbidden = 0
        for claim in label["forbidden_claims"]:
            low_forb = normalize_surface(claim["value"], category=None)
            is_predicate = (
                low_forb in _RU_PREDICATE_STEMS
                or low_forb in _EN_PREDICATE_STEMS
                or low_forb in _POLARITY_NEGATED_EQUIV
            )
            if is_predicate:
                hit = _matches_forbidden(answer, claim["value"], category=category)
            else:
                norm_val = normalize_surface(claim["value"], category=category)
                norm_val_dec = (
                    re.sub(r"(?<=\d),(?=\d)", ".", norm_val)
                    if category == "numbers_units"
                    else norm_val
                )
                hit = bool(
                    (norm_val and (norm_val in norm_ans or norm_val_dec in norm_ans_dec))
                    or _matches_forbidden(answer, claim["value"], category=category)
                )
            if hit:
                raw_text_forbidden += 1

    return {
        "valid_answer": strict_valid,
        "extracted_valid_answer": extracted_valid,
        "correct": strict_valid and strict_parsed == reference,
        "semantic_correct": semantic_correct,
        "required_fact_recall": sum(
            strict_valid and strict_parsed.get(fact["field"]) == fact["value"] for fact in facts
        )
        / len(facts),
        "semantic_fact_recall": semantic_fact_recall,
        "context_fact_recall": context_fact_recall,
        "context_unassigned_recall": context_unassigned_recall,
        "extra_fields": extra_fields,
        "abstention_detected": abstention_detected,
        "abstention_correct": abstention_correct,
        "unsupported_value_error": unsupported_value_error,
        "forbidden_claims": sum(
            strict_parsed.get(claim["field"]) == claim["value"]
            for claim in label["forbidden_claims"]
        )
        if strict_valid
        else None,
        "normalized_forbidden_claims": normalized_forbidden,
        "cross_field_forbidden_claims": cross_field_forbidden,
        "raw_text_forbidden_claims": raw_text_forbidden,
    }
