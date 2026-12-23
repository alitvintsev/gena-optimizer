"""Unit tests for the offline Cyrillic vs English fertility audit."""

from __future__ import annotations

import json

import pytest
from benchmarks.fertility import evaluate_tokenizer, main, recommended_cyrillic_cpt, run_audit


def test_evaluate_tokenizer_measures_fertility_gap_deterministically():
    cases = [
        {
            "id": "ru-1",
            "language": "ru",
            "history": [{"role": "user", "content": "А" * 100}],  # noqa: RUF001
            "question": "Б" * 20,
        },
        {
            "id": "en-1",
            "language": "en",
            "history": [{"role": "user", "content": "A" * 100}],
            "question": "B" * 20,
        },
    ]

    def fake_global_bpe(text: str) -> int:
        # Simulate 2 chars/tok on Cyrillic, 4 chars/tok on Latin.
        cyr = sum(0x0400 <= ord(ch) <= 0x052F for ch in text)
        other = len(text) - cyr
        return cyr // 2 + other // 4

    row = evaluate_tokenizer("fake-bpe", "global_llm", "test", fake_global_bpe, cases)
    assert row.ru_chars_per_token == pytest.approx(2.033, rel=0.02)
    assert row.en_chars_per_token == pytest.approx(4.067, rel=0.02)
    assert row.per_char_fertility_ru_en == pytest.approx(2.0, rel=0.02)
    assert row.ratio_vs_approx4_ru > 1.8


def test_offline_fertility_audit_runs_without_network(tmp_path, capsys):
    assert main(["--format", "json", "--output", str(tmp_path)]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["n_cases"] == 28
    assert parsed["errors"] == []
    names = {row["name"] for row in parsed["rows"]}
    assert "approx (chars/4)" in names
    assert "script_aware (2.5 RU)" in names
    assert (tmp_path / "fertility.json").is_file()
    assert (tmp_path / "fertility.md").is_file()
    assert recommended_cyrillic_cpt(parsed["rows"], "estimator") is not None


def test_run_audit_captures_hf_errors_without_crashing(monkeypatch):
    def boom(repo_id: str):
        raise OSError("offline")

    monkeypatch.setattr("benchmarks.fertility.load_hf_counter", boom)
    monkeypatch.setattr("benchmarks.fertility.tiktoken_counter", lambda enc: lambda text: len(text))
    res = run_audit(include_hf=True, hf_specs=[("missing", "ru_adapted", "org/nonexistent")])
    assert len(res["errors"]) == 1
    assert res["errors"][0]["error_type"] == "OSError"
