"""Offline unit tests for Stage C 4k-16k multi-turn rolling benchmark."""

from __future__ import annotations

import json
from collections import Counter

import pytest
from benchmarks.metering import MeteredModel
from benchmarks.stage_c import (
    STAGE_C_ALL_MODES,
    STAGE_C_ZERO_MODES,
    build_stage_c_suite,
    main,
    run_stage_c,
    sublinear_summary_target,
)

from gena_optimizer import (
    COMPACT_EN_STRUCTURED_INSTRUCTIONS,
    COMPACT_RU_INSTRUCTIONS,
    CallableModel,
    calibrated_script_counter,
)


def test_sublinear_summary_target_stays_bounded_at_32k_tokens():
    t_small, c_small = sublinear_summary_target(500)
    t_mid, c_mid = sublinear_summary_target(2500)
    t_huge, c_huge = sublinear_summary_target(32_000)
    assert 160 <= t_small < t_mid <= t_huge == 640
    assert 384 <= c_small <= c_mid <= c_huge == 1024
    with pytest.raises(ValueError, match="positive"):
        sublinear_summary_target(0)


def test_stage_c_suite_breaks_observation_masking_and_bm25_tautologies():
    sessions, labels = build_stage_c_suite(noise_blocks_per_round=3)
    assert len(sessions) == 12
    assert len(labels) == 12
    assert Counter(s["language"] for s in sessions) == {"ru": 6, "en": 6}
    assert Counter((s["language"], s["fact_source"]) for s in sessions) == {
        ("ru", "tool_only"): 3,
        ("ru", "cross_turn_update"): 2,
        ("ru", "unanswerable_rolling"): 1,
        ("en", "tool_only"): 3,
        ("en", "cross_turn_update"): 2,
        ("en", "unanswerable_rolling"): 1,
    }

    # Verify tool_only facts NEVER appear in user messages (breaks observation_masking tautology).
    for sess in sessions:
        if sess["fact_source"] != "tool_only":
            continue
        user_text = "\n".join(
            m["content"] for rnd in sess["rounds"] for m in rnd if m["role"] == "user"
        )
        tool_text = "\n".join(
            m["content"] for rnd in sess["rounds"] for m in rnd if m["role"] == "tool"
        )
        for fact in labels[sess["id"]]["required_facts"]:
            assert fact["value"] not in user_text
            assert fact["value"] in tool_text

    # Run offline zero-baselines: observation_masking MUST fail tool-only sessions (0.0 recall).
    res = run_stage_c(modes=STAGE_C_ZERO_MODES, noise_blocks_per_round=3, counter_preset="qwen")
    by_ml = res["summary"]["by_mode_language"]
    for lang in ("ru", "en"):
        assert by_ml[f"original/{lang}"]["final_ctx_recall_ans"] == pytest.approx(1.0)
        assert by_ml[f"head_tail/{lang}"]["tool_only_ctx_recall"] == pytest.approx(1 / 3)
        assert by_ml[f"head_tail/{lang}"]["cross_turn_ctx_recall"] == pytest.approx(0.0)
        assert by_ml[f"observation_masking/{lang}"]["tool_only_ctx_recall"] == pytest.approx(0.0)
        # Same-entity noise + coreferent updates break BM25's Gate 0 ceiling completely.
        assert by_ml[f"bm25_select/{lang}"]["cross_turn_ctx_recall"] == pytest.approx(0.0)


def test_stage_c_rolling_triggers_multiple_compactions_and_language_matched_routing(tmp_path):
    seen_sys: list[str] = []

    def fake_sum(messages, max_tokens):
        seen_sys.append(messages[0].content)
        return "Short summary."

    counter = calibrated_script_counter("yandex")
    summarizer = MeteredModel(
        CallableModel(fake_sum), name="fake-sum", counter=counter, stages=("summary",)
    )
    downstream = MeteredModel(
        CallableModel(lambda m, n: "{}"), name="fake-down", counter=counter, stages=("downstream",)
    )
    res = run_stage_c(
        modes=("original", "language_matched_rel"),
        limit=2,
        noise_blocks_per_round=3,
        trigger_tokens=500,
        summarizer=summarizer,
        downstream=downstream,
        counter=counter,
        counter_preset="yandex",
        output=tmp_path,
    )
    rows = [
        json.loads(line)
        for line in (tmp_path / "results.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    lm_rows = [r for r in rows if r["mode"] == "language_matched_rel"]
    assert len(lm_rows) == 2
    # Each 3-round session triggers >= 2 sequential rolling compactions & logs candidate summaries.
    assert all(r["compactions_triggered"] >= 2 for r in lm_rows)
    assert all(len(r["candidate_summaries"]) >= 2 for r in lm_rows)
    assert COMPACT_RU_INSTRUCTIONS in seen_sys
    assert COMPACT_EN_STRUCTURED_INSTRUCTIONS in seen_sys
    assert res["provenance"]["dataset_version"] == "stagec-ru-en-rolling-v1"


def test_stage_c_cli_smoke_resume_and_live_guard(tmp_path, capsys):
    assert main(["smoke-all", "--limit", "2", "--output", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "OFFLINE ZERO-COST CHECK" in out
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["sessions"] == 2
    assert len(summary["modes"]) == len(STAGE_C_ALL_MODES)

    # Verify --resume completes cleanly from a truncated checkpoint without duplicates.
    rows = (tmp_path / "results.jsonl").read_text(encoding="utf-8").splitlines()
    partial = tmp_path / "partial"
    partial.mkdir()
    (partial / "checkpoint.jsonl").write_text("\n".join(rows[:4]) + "\n", encoding="utf-8")
    assert main(["smoke-all", "--limit", "2", "--resume", "--output", str(partial)]) == 0
    resumed = (partial / "results.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(resumed) == len(rows)

    with pytest.raises(SystemExit) as exc:
        main(["live-ollama", "--ollama-model", "qwen3.5:9b"])
    assert exc.value.code == 2
