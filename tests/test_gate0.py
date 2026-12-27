"""Unit tests for Gate 0 stratified suite, $0 baselines, and 2x2 factorial plumbing."""

from __future__ import annotations

import json
from collections import Counter

import pytest
from benchmarks.gate0 import (
    ALL_MODES,
    FACTORIAL_LLM_MODES,
    QUERY_AGNOSTIC_ZERO_MODES,
    QUERY_AWARE_ZERO_MODES,
    _select_stratified,
    apply_bm25_select,
    apply_head_tail,
    apply_observation_masking,
    apply_sliding_window,
    build_gate0_suite,
    main,
    run_gate0,
)
from benchmarks.metering import MeteredModel

from gena_optimizer import (
    COMPACT_EN_STRUCTURED_INSTRUCTIONS,
    COMPACT_RU_INSTRUCTIONS,
    DEFAULT_INSTRUCTIONS,
    CallableModel,
    Message,
)


def test_gate0_suite_is_balanced_across_languages_positions_and_unique_distractors():
    cases, labels = build_gate0_suite()
    assert len(cases) == 30
    assert len(labels) == 30
    assert Counter(c["language"] for c in cases) == {"ru": 15, "en": 15}
    assert Counter((c["language"], c["unanswerable"]) for c in cases) == {
        ("ru", False): 12,
        ("ru", True): 3,
        ("en", False): 12,
        ("en", True): 3,
    }
    ans = [c for c in cases if not c["unanswerable"]]
    assert Counter((c["language"], c["fact_position"]) for c in ans) == {
        ("ru", "start"): 4,
        ("ru", "middle"): 4,
        ("ru", "late_older"): 4,
        ("en", "start"): 4,
        ("en", "middle"): 4,
        ("en", "late_older"): 4,
    }
    # No two cases in the same language share the same distractor sequence.
    for lang in ("ru", "en"):
        sigs = [
            tuple(m["content"][:40] for m in c["history"][-2:])
            for c in cases
            if c["language"] == lang
        ]
        assert len(set(sigs)) == 15


def test_head_tail_fails_middle_and_late_positions_while_observation_masking_preserves_user_facts():
    res = run_gate0(modes=(*QUERY_AGNOSTIC_ZERO_MODES, *QUERY_AWARE_ZERO_MODES))
    by_mode = res["summary"]["by_mode"]
    assert by_mode["original"]["context_fact_recall_answerable"] == pytest.approx(1.0)
    assert by_mode["sliding_window"]["context_fact_recall_answerable"] == pytest.approx(0.0)
    # Stratified 3-position placement defeats head_tail: only start (~1/3) survives.
    assert by_mode["head_tail"]["context_fact_recall_answerable"] == pytest.approx(1 / 3)
    # Observation masking keeps user turns intact while compressing verbose assistant turns.
    assert by_mode["observation_masking"]["context_fact_recall_answerable"] == pytest.approx(1.0)
    assert by_mode["observation_masking"]["local_saved_ratio_known"] > 0.15
    # BM25 is explicitly tagged query_aware=True and achieves high retrieval recall.
    assert by_mode["bm25_select"]["query_aware"] is True
    assert by_mode["head_tail"]["query_aware"] is False
    assert by_mode["bm25_select"]["context_fact_recall_answerable"] >= 0.85


def test_gate0_2x2_factorial_routes_language_and_relative_target_budget():
    seen: list[tuple[str, str, int]] = []

    def fake_sum(messages, max_tokens):
        seen.append((messages[0].content, messages[1].content, max_tokens))
        return "Short summary."

    summarizer = MeteredModel(
        CallableModel(fake_sum), name="fake-sum", counter=len, stages=("summary",)
    )
    downstream = MeteredModel(
        CallableModel(lambda m, n: "{}"), name="fake-down", counter=len, stages=("downstream",)
    )
    run_gate0(
        modes=FACTORIAL_LLM_MODES,
        limit=2,
        summarizer=summarizer,
        downstream=downstream,
    )
    assert len(seen) == 18  # 2 cases x 9 de-confounded LLM modes (incl. language_matched_rel)
    en_default_calls = [item for item in seen if item[0] == DEFAULT_INSTRUCTIONS]
    en_struct_calls = [item for item in seen if item[0] == COMPACT_EN_STRUCTURED_INSTRUCTIONS]
    ru_calls = [item for item in seen if item[0] == COMPACT_RU_INSTRUCTIONS]
    assert len(en_default_calls) == 4  # en_abs, en_rel
    # en_struct_abs, en_struct_cap384, en_struct_rel (x2) + 1 EN case in language_matched_rel
    assert len(en_struct_calls) == 7
    # ru_abs, ru_cap384, ru_rel (x2) + 1 RU case in language_matched_rel
    assert len(ru_calls) == 7

    en_struct_rel = [item for item in en_struct_calls if "Target length:" in item[1]]
    ru_rel = [item for item in ru_calls if "Целевой объём:" in item[1]]
    assert len(en_struct_rel) == 3 and len(ru_rel) == 3
    assert all("Preserve the original language" in item[1] for item in en_struct_rel)
    assert all("Сохраняй исходный язык диалога" in item[1] for item in ru_rel)

    cap256_calls = [item for item in seen if item[2] == 256]
    assert len(cap256_calls) == 6  # en_abs, en_struct_abs, ru_abs x 2 cases
    cap384_no_target = [
        item
        for item in seen
        if item[2] == 384 and "Target length:" not in item[1] and "Целевой объём:" not in item[1]
    ]
    assert len(cap384_no_target) == 4  # en_struct_cap384, ru_cap384 x 2 cases


def test_select_stratified_provenance_and_resume(tmp_path):
    cases, _ = build_gate0_suite()
    subset = _select_stratified(cases, 10)
    assert len(subset) == 10
    assert Counter(c["language"] for c in subset) == {"ru": 5, "en": 5}
    assert Counter((c["language"], c["unanswerable"]) for c in subset) == {
        ("ru", False): 4,
        ("ru", True): 1,
        ("en", False): 4,
        ("en", True): 1,
    }
    for lang in ("ru", "en"):
        positions = {
            c["fact_position"] for c in subset if c["language"] == lang and not c["unanswerable"]
        }
        assert positions == {"start", "middle", "late_older"}

    assert main(["smoke-all", "--limit", "4", "--output", str(tmp_path)]) == 0
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert "provenance" in summary
    assert len(summary["provenance"]["scoring_and_code_sha256"]) == 64
    assert summary["provenance"]["settings"]["min_savings_ratio"] == 0.0

    rows = [
        json.loads(line)
        for line in (tmp_path / "results.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    llm_rows = [r for r in rows if r["mode"] in FACTORIAL_LLM_MODES]
    assert llm_rows and all(r["summary_text"] == "Offline synthetic summary." for r in llm_rows)

    # Simulate partial checkpoint truncation and verify --resume completes without duplicates.
    partial_dir = tmp_path / "partial"
    partial_dir.mkdir()
    (partial_dir / "checkpoint.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows[:10]) + "\n", encoding="utf-8"
    )
    assert main(["smoke-all", "--limit", "4", "--resume", "--output", str(partial_dir)]) == 0
    resumed_rows = [
        json.loads(line)
        for line in (partial_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(resumed_rows) == len(rows)
    assert len({(r["id"], r["mode"]) for r in resumed_rows}) == len(rows)


def test_zero_baselines_preserve_system_and_question():
    messages = [
        Message("system", "sys"),
        Message("user", "fact alpha 42"),
        Message("assistant", "long filler " * 30),
        Message("user", "distractor beta"),
        Message("assistant", "more filler " * 30),
        Message("user", "recent context"),
        Message("assistant", "recent reply"),
        Message("user", "what is alpha?"),
    ]
    for fn in (
        lambda m: apply_sliding_window(m, keep_recent=3),
        lambda m: apply_head_tail(m, keep_head=2, keep_recent=3),
        lambda m: apply_observation_masking(m, keep_recent=3),
        lambda m: apply_bm25_select(m, keep_recent=3, budget_ratio=0.4),
    ):
        out = fn(messages)
        assert out[0] == messages[0]
        assert out[-1] == messages[-1]


def test_gate0_cli_offline_smoke_and_live_guard(tmp_path, capsys):
    assert main(["smoke-all", "--limit", "4", "--output", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "OFFLINE ZERO-COST CHECK" in out
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["cases"] == 4
    assert len(summary["modes"]) == len(ALL_MODES)
    with pytest.raises(SystemExit) as exc:
        main(["live-ollama", "--ollama-model", "qwen3.5:9b"])
    assert exc.value.code == 2
