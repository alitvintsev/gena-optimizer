"""Offline unit tests for Stage C v2 4k-16k multi-turn rolling benchmark (24 sessions)."""

from __future__ import annotations

import json
from collections import Counter

import pytest
from benchmarks.gate0 import build_gate0_suite
from benchmarks.metering import MeteredModel
from benchmarks.stage_c import (
    STAGE_C_ALL_MODES,
    STAGE_C_ZERO_MODES,
    _select_stage_c_stratified,
    build_stage_c_suite,
    main,
    run_stage_c,
    run_stage_c_session,
    sublinear_summary_target,
    summarize_stage_c,
)

from gena_optimizer import (
    COMPACT_EN_STRUCTURED_INSTRUCTIONS,
    COMPACT_RU_INSTRUCTIONS,
    CallableModel,
    CompactionError,
    calibrated_script_counter,
)


def test_sublinear_summary_target_activates_min_and_stays_bounded_at_32k():
    t_tiny, c_tiny = sublinear_summary_target(100)
    t_mid, c_mid = sublinear_summary_target(2500)
    t_huge, c_huge = sublinear_summary_target(32_000)
    assert t_tiny == 160 < t_mid < t_huge == 640
    assert 384 <= c_tiny <= c_mid <= c_huge == 1024
    with pytest.raises(ValueError, match="positive"):
        sublinear_summary_target(0)


def test_stage_c_v2_24_independent_sessions_balanced_and_gate0_disjoint():
    sessions, labels = build_stage_c_suite(noise_blocks_per_round=14)
    assert len(sessions) == 24
    assert len(labels) == 24
    assert Counter(s["language"] for s in sessions) == {"ru": 12, "en": 12}
    assert Counter((s["language"], s["fact_source"]) for s in sessions) == {
        ("ru", "tool_only"): 6,
        ("ru", "cross_turn_update"): 3,
        ("ru", "unanswerable_rolling"): 3,
        ("en", "tool_only"): 6,
        ("en", "cross_turn_update"): 3,
        ("en", "unanswerable_rolling"): 3,
    }
    # Balanced tool_only across rounds R1/R2/R3 and across all 3 categories (0% collinearity).
    for lang in ("ru", "en"):
        tool_sess = [
            s for s in sessions if s["language"] == lang and s["fact_source"] == "tool_only"
        ]
        assert Counter(s["gold_intro_round"] for s in tool_sess) == {1: 2, 2: 2, 3: 2}
        assert Counter(s["category"] for s in tool_sess) == {
            "numbers_units": 2,
            "entity_ids": 2,
            "negations_exceptions": 2,
        }
        unans_sess = [s for s in sessions if s["language"] == lang and s["unanswerable"]]
        assert Counter(s["gold_intro_round"] for s in unans_sess) == {1: 1, 2: 1, 3: 1}

    # All 24 session entities are unique across RU/EN and disjoint from Gate 0.
    entities = [s["entity"] for s in sessions]
    assert len(set(entities)) == 24
    gate0_cases, _ = build_gate0_suite()
    gate0_text = "\n".join(c["question"] for c in gate0_cases)
    for ent in entities:
        assert ent not in gate0_text

    # tool_only facts NEVER appear in user messages.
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


def test_default_noise_blocks_reach_4k_and_trigger_3_compactions_on_all_presets():
    sessions, labels = build_stage_c_suite(noise_blocks_per_round=14)
    ru_pol = next(s for s in sessions if s["id"] == "stagec-ru-tool-policy-r3")
    en_pol = next(s for s in sessions if s["id"] == "stagec-en-tool-policy-r3")

    for preset in ("yandex", "gigachat", "qwen", "o200k"):
        counter = calibrated_script_counter(preset)
        for sess in (ru_pol, en_pol):
            fake_sum = MeteredModel(
                CallableModel(lambda m, n: "Empty placeholder summary without facts."),
                name="fake-sum",
                counter=counter,
                stages=("summary",),
            )
            fake_down = MeteredModel(
                CallableModel(lambda m, n: "{}"),
                name="fake-down",
                counter=counter,
                stages=("downstream",),
            )
            row = run_stage_c_session(
                sess,
                labels[sess["id"]],
                "language_matched_rel",
                summarizer=fake_sum,
                downstream=fake_down,
                counter=counter,
                trigger_tokens=1200,
            )
            assert row["raw_final_tokens"] >= 4000, f"{preset}/{sess['id']} below 4k"
            assert row["compactions_triggered"] == 3, f"{preset}/{sess['id']} <3 compactions"
            assert row["compactions_accepted"] == 3
            assert row["all_compactions_accepted"] is True
            # No R3 verbatim leak when summary drops all facts.
            assert row["context_fact_recall"] == pytest.approx(0.0)
            # All 3 rolling compactions recorded under stage 'summary' (never 'verification').
            sum_calls = [c for c in row["call_records"] if c["model"] == "fake-sum"]
            assert len(sum_calls) == 3
            assert all(c["stage"] == "summary" for c in sum_calls)


def test_stage_c_zero_baselines_break_observation_masking_head_tail_and_bm25():
    res = run_stage_c(modes=STAGE_C_ZERO_MODES, noise_blocks_per_round=14, counter_preset="qwen")
    by_ml = res["summary"]["by_mode_language"]
    for lang in ("ru", "en"):
        assert by_ml[f"original/{lang}"]["final_ctx_recall_ans"] == pytest.approx(1.0)
        assert by_ml[f"sliding_window/{lang}"]["final_ctx_recall_ans"] == pytest.approx(0.0)
        assert by_ml[f"head_tail/{lang}"]["tool_only_ctx_recall"] == pytest.approx(1 / 3)
        assert by_ml[f"head_tail/{lang}"]["cross_turn_ctx_recall"] == pytest.approx(0.0)
        assert by_ml[f"observation_masking/{lang}"]["tool_only_ctx_recall"] == pytest.approx(0.0)
        assert by_ml[f"observation_masking/{lang}"]["cross_turn_ctx_recall"] == pytest.approx(1.0)
        assert by_ml[f"bm25_select/{lang}"]["cross_turn_ctx_recall"] == pytest.approx(0.0)


def test_stage_c_error_excludes_phantom_savings_and_num_ctx_truncation_guard():
    sessions, labels = build_stage_c_suite(noise_blocks_per_round=14)
    sess = next(s for s in sessions if s["id"] == "stagec-ru-tool-num-r1")
    counter = calibrated_script_counter("yandex")

    # 1. Crash on compaction 2 must null out context_fact_recall/local_saved and exclude NetInSav.
    calls = {"n": 0}

    def fail_on_second(messages, max_tokens):
        calls["n"] += 1
        if calls["n"] == 2:
            raise CompactionError("empty summary")
        return "Short summary."

    orig_row = run_stage_c_session(
        sess,
        labels[sess["id"]],
        "original",
        summarizer=None,
        downstream=MeteredModel(
            CallableModel(lambda m, n: "{}"), name="d", counter=counter, stages=("downstream",)
        ),
        counter=counter,
    )
    err_row = run_stage_c_session(
        sess,
        labels[sess["id"]],
        "language_matched_rel",
        summarizer=MeteredModel(
            CallableModel(fail_on_second), name="s", counter=counter, stages=("summary",)
        ),
        downstream=MeteredModel(
            CallableModel(lambda m, n: "{}"), name="d", counter=counter, stages=("downstream",)
        ),
        counter=counter,
    )
    assert err_row["error"] == "CompactionError"
    assert err_row["context_fact_recall"] is None
    assert err_row["local_saved_ratio"] is None
    agg = summarize_stage_c([orig_row, err_row])["by_mode_language"]["language_matched_rel/ru"]
    assert agg["errors"] == 1
    assert agg["matched_economics_n"] == 0
    assert agg["net_input_saved_ratio"] is None

    # 2. Silent num_ctx truncation guard on original (prompt_tokens plateaus despite +1500 raw tok).
    class _PlateauTransport:
        def __init__(self) -> None:
            self.usage: dict[str, int] | None = None
            self.response_metadata: dict[str, object] = {}

    plateau = _PlateauTransport()

    def _plateau_complete(messages, max_tokens):
        plateau.usage = {
            "input_tokens": 1500,
            "output_tokens": 20,
            "cached_input_tokens": 0,
            "cache_write_input_tokens": 0,
        }
        return "{}"

    down_trunc = MeteredModel(
        CallableModel(_plateau_complete),
        name="mock-4k",
        counter=counter,
        transport=plateau,  # type: ignore[arg-type]
        stages=("downstream",),
    )
    trunc_row = run_stage_c_session(
        sess,
        labels[sess["id"]],
        "original",
        summarizer=None,
        downstream=down_trunc,
        counter=counter,
    )
    assert trunc_row["error"] == "ContextTruncatedByServer"


def test_stage_c_stratified_limit_language_routing_resume_and_meta_guard(tmp_path, capsys):
    sessions, _ = build_stage_c_suite(noise_blocks_per_round=14)
    sub = _select_stage_c_stratified(sessions, 6)
    assert len(sub) == 6
    assert Counter(s["language"] for s in sub) == {"ru": 3, "en": 3}
    for lang in ("ru", "en"):
        assert {s["fact_source"] for s in sub if s["language"] == lang} == {
            "tool_only",
            "cross_turn_update",
            "unanswerable_rolling",
        }

    # Verify language_matched_rel routes RU and EN instructions cleanly.
    seen_sys: list[str] = []
    counter = calibrated_script_counter("yandex")
    run_stage_c(
        modes=("original", "language_matched_rel"),
        limit=2,
        noise_blocks_per_round=14,
        summarizer=MeteredModel(
            CallableModel(lambda m, n: seen_sys.append(m[0].content) or "Short summary."),
            name="fake-sum",
            counter=counter,
            stages=("summary",),
        ),
        downstream=MeteredModel(
            CallableModel(lambda m, n: "{}"),
            name="fake-down",
            counter=counter,
            stages=("downstream",),
        ),
        counter=counter,
        counter_preset="yandex",
    )
    assert COMPACT_RU_INSTRUCTIONS in seen_sys
    assert COMPACT_EN_STRUCTURED_INSTRUCTIONS in seen_sys

    # CLI smoke-all + resume with missing trailing newline + duplicate row deduplication.
    assert main(["smoke-all", "--limit", "2", "--output", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "OFFLINE ZERO-COST CHECK" in out
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["sessions"] == 2
    assert summary["version"] == "stagec-ru-en-rolling-v2"
    assert len(summary["modes"]) == len(STAGE_C_ALL_MODES)

    rows = (tmp_path / "results.jsonl").read_text(encoding="utf-8").splitlines()
    partial = tmp_path / "partial"
    partial.mkdir()
    # Include a duplicate row and omit trailing newline to test crash-safe repair.
    (partial / "checkpoint.jsonl").write_text(
        "\n".join([rows[0], rows[0], rows[1], rows[2]]), encoding="utf-8"
    )
    (partial / "checkpoint_meta.json").write_text(
        (tmp_path / "checkpoint_meta.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    assert main(["smoke-all", "--limit", "2", "--resume", "--output", str(partial)]) == 0
    resumed = (partial / "results.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(resumed) == len(rows)

    # Mismatched counter_preset on --resume must fail fast rather than mixing runs.
    with pytest.raises(ValueError, match=r"checkpoint_meta\.json mismatch"):
        main(
            [
                "smoke-all",
                "--limit",
                "2",
                "--counter-preset",
                "yandex",
                "--resume",
                "--output",
                str(partial),
            ]
        )

    with pytest.raises(SystemExit) as exc:
        main(["live-ollama", "--ollama-model", "qwen3.5:9b"])
    assert exc.value.code == 2
