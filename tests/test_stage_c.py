"""Offline unit tests for Stage C v2 4k-16k multi-turn rolling benchmark (24 sessions)."""
# ruff: noqa: RUF001 -- intentional Cyrillic test fixtures

from __future__ import annotations

import json
from collections import Counter

import pytest
from benchmarks.dataset import evaluate
from benchmarks.gate0 import apply_dense_select, build_gate0_suite
from benchmarks.metering import MeteredModel
from benchmarks.stage_c import (
    COMPACT_EN_SALIENCE_INSTRUCTIONS,
    COMPACT_RU_SALIENCE_INSTRUCTIONS,
    STAGE_C_ALL_MODES,
    STAGE_C_ZERO_MODES,
    _default_context_pattern,
    _offline_char_embedder,
    _select_stage_c_stratified,
    build_stage_c_suite,
    main,
    run_stage_c,
    run_stage_c_session,
    sublinear_summary_target,
    summarize_stage_c,
)

from gena_optimizer import (
    COMPACT_EN_ROLLING_MERGE_INSTRUCTIONS,
    COMPACT_EN_STATE_DELTA_INSTRUCTIONS,
    COMPACT_EN_STATE_DELTA_PROSE_INSTRUCTIONS,
    COMPACT_EN_STRUCTURED_INSTRUCTIONS,
    COMPACT_RU_INSTRUCTIONS,
    COMPACT_RU_ROLLING_MERGE_INSTRUCTIONS,
    COMPACT_RU_STATE_DELTA_INSTRUCTIONS,
    COMPACT_RU_STATE_DELTA_PROSE_INSTRUCTIONS,
    CallableModel,
    CompactionError,
    Message,
    TruncatedResponseError,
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
        assert by_ml[f"original/{lang}"]["context_unassigned_recall"] == pytest.approx(1.0)
        assert by_ml[f"sliding_window/{lang}"]["final_ctx_recall_ans"] == pytest.approx(0.0)
        assert by_ml[f"sliding_window/{lang}"]["context_unassigned_recall"] == pytest.approx(0.0)
        assert by_ml[f"head_tail/{lang}"]["tool_only_ctx_recall"] == pytest.approx(1 / 3)
        assert by_ml[f"head_tail/{lang}"]["context_unassigned_recall"] == pytest.approx(1 / 3)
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


def test_phase0_negation_context_guard_bm25_trigger_and_server_num_ctx():
    # 1. Polarity guard in _default_context_pattern rejects inverted negations in summaries.
    ru_pat = _default_context_pattern("merge_status", "запрещено", category="negations_exceptions")
    en_pat = _default_context_pattern("merge_status", "forbidden", category="negations_exceptions")
    ru_lbl = {
        "id": "neg-ru",
        "reference_answer": {"merge_status": "запрещено"},
        "required_facts": [
            {"field": "merge_status", "value": "запрещено", "context_pattern": ru_pat}
        ],
        "forbidden_claims": [{"field": "merge_status", "value": "разрешено"}],
    }
    en_lbl = {
        "id": "neg-en",
        "reference_answer": {"merge_status": "forbidden"},
        "required_facts": [
            {"field": "merge_status", "value": "forbidden", "context_pattern": en_pat}
        ],
        "forbidden_claims": [{"field": "merge_status", "value": "allowed"}],
    }
    assert (
        evaluate(
            '{"merge_status": "запрещено"}',
            ru_lbl,
            [Message("user", "прямое слияние не запрещено")],
            category="negations_exceptions",
        )["context_fact_recall"]
        == 0.0
    )
    assert (
        evaluate(
            '{"merge_status": "запрещено"}',
            ru_lbl,
            [Message("user", "прямое слияние запрещено")],
            category="negations_exceptions",
        )["context_fact_recall"]
        == 1.0
    )
    assert (
        evaluate(
            '{"merge_status": "forbidden"}',
            en_lbl,
            [Message("user", "direct merge is not forbidden")],
            category="negations_exceptions",
        )["context_fact_recall"]
        == 0.0
    )
    assert (
        evaluate(
            '{"merge_status": "forbidden"}',
            en_lbl,
            [Message("user", "direct merge is forbidden")],
            category="negations_exceptions",
        )["context_fact_recall"]
        == 1.0
    )

    # 2. bm25_select respects trigger_tokens on short histories (including final_probe).
    sessions, labels = build_stage_c_suite(noise_blocks_per_round=1)
    sess = sessions[0]
    counter = calibrated_script_counter("qwen")
    bm25_row = run_stage_c_session(
        sess,
        labels[sess["id"]],
        "bm25_select",
        summarizer=None,
        downstream=None,
        counter=counter,
        trigger_tokens=100_000,
    )
    assert bm25_row["raw_final_tokens"] == bm25_row["rolling_final_tokens"]
    assert bm25_row["local_saved_ratio"] == pytest.approx(0.0)
    assert all(t["compaction_status"] == "not_triggered" for t in bm25_row["round_traces"])

    # 3. server_num_ctx ceiling catches truncation on both summarizer and R3-only downstream calls.
    class _CeilingTransport:
        def __init__(self, prompt_tokens: int) -> None:
            self.prompt_tokens = prompt_tokens
            self.usage: dict[str, int] | None = None
            self.response_metadata: dict[str, object] = {}

    r3_sess = next(s for s in sessions if s["gold_intro_round"] == 3 and not s["unanswerable"])
    ceil_tr = _CeilingTransport(4060)

    def _ceil_complete(messages, max_tokens):
        ceil_tr.usage = {
            "input_tokens": ceil_tr.prompt_tokens,
            "output_tokens": 16,
            "cached_input_tokens": 0,
            "cache_write_input_tokens": 0,
        }
        return "{}"

    r3_down = MeteredModel(
        CallableModel(_ceil_complete),
        name="mock-4k-r3",
        counter=counter,
        transport=ceil_tr,  # type: ignore[arg-type]
        stages=("downstream",),
    )
    r3_row = run_stage_c_session(
        r3_sess,
        labels[r3_sess["id"]],
        "original",
        summarizer=None,
        downstream=r3_down,
        counter=counter,
        server_num_ctx=4096,
    )
    assert r3_row["error"] == "ContextTruncatedByServer"

    sum_ceil_tr = _CeilingTransport(4080)

    def _sum_ceil_complete(messages, max_tokens):
        sum_ceil_tr.usage = {
            "input_tokens": sum_ceil_tr.prompt_tokens,
            "output_tokens": 20,
            "cached_input_tokens": 0,
            "cache_write_input_tokens": 0,
        }
        return "Short summary."

    sum_ceil = MeteredModel(
        CallableModel(_sum_ceil_complete),
        name="mock-4k-sum",
        counter=counter,
        transport=sum_ceil_tr,  # type: ignore[arg-type]
        stages=("summary",),
    )
    sum_row = run_stage_c_session(
        sess,
        labels[sess["id"]],
        "language_matched_rel",
        summarizer=sum_ceil,
        downstream=None,
        counter=counter,
        trigger_tokens=100,
        server_num_ctx=4096,
    )
    assert sum_row["error"] == "ContextTruncatedByServer"

    # 4. Template silently dropping role='tool' turns (ptok grows but <65% of raw_tokens).
    drop_tr = _CeilingTransport(1000)

    def _drop_tool_complete(messages, max_tokens):
        drop_tr.prompt_tokens += 450
        drop_tr.usage = {
            "input_tokens": drop_tr.prompt_tokens,
            "output_tokens": 16,
            "cached_input_tokens": 0,
            "cache_write_input_tokens": 0,
        }
        return "{}"

    full_sessions, full_labels = build_stage_c_suite(noise_blocks_per_round=14)
    drop_row = run_stage_c_session(
        full_sessions[0],
        full_labels[full_sessions[0]["id"]],
        "original",
        summarizer=None,
        downstream=MeteredModel(
            CallableModel(_drop_tool_complete),
            name="mock-tool-drop",
            counter=counter,
            transport=drop_tr,  # type: ignore[arg-type]
            stages=("downstream",),
        ),
        counter=counter,
    )
    assert drop_row["error"] == "ToolMessagesDroppedByTemplate"


def test_phase0_itt_vs_completed_round_acc_and_separated_forbidden():
    sessions, labels = build_stage_c_suite(noise_blocks_per_round=14)
    ans1 = next(s for s in sessions if s["id"] == "stagec-ru-tool-num-r1")
    ans2 = next(s for s in sessions if s["id"] == "stagec-ru-tool-eid-r1")
    ans3 = next(s for s in sessions if s["id"] == "stagec-ru-tool-policy-r2")
    unans = next(s for s in sessions if s["id"] == "stagec-ru-unans-r1")
    counter = calibrated_script_counter("yandex")

    ok_sum = MeteredModel(
        CallableModel(lambda m, n: "Спектр: 24,60 В, 12,40 Ом, 50,5 Гц."),
        name="ok-sum",
        counter=counter,
        stages=("summary",),
    )
    ok_down = MeteredModel(
        CallableModel(
            lambda m, n: '{"voltage": "24,60 В", "resistance": "12,40 Ом", "frequency": "50,5 Гц"}'
        ),
        name="ok-down",
        counter=counter,
        stages=("downstream",),
    )
    row_ok = run_stage_c_session(
        ans1,
        labels[ans1["id"]],
        "language_matched_rel",
        summarizer=ok_sum,
        downstream=ok_down,
        counter=counter,
    )
    row_err = run_stage_c_session(
        ans2,
        labels[ans2["id"]],
        "language_matched_rel",
        summarizer=MeteredModel(
            CallableModel(lambda m, n: (_ for _ in ()).throw(CompactionError("boom"))),
            name="err-sum",
            counter=counter,
            stages=("summary",),
        ),
        downstream=ok_down,
        counter=counter,
    )
    row_prose = run_stage_c_session(
        ans3,
        labels[ans3["id"]],
        "language_matched_rel",
        summarizer=MeteredModel(
            CallableModel(lambda m, n: "Краткая сводка без фактов."),
            name="p-sum",
            counter=counter,
            stages=("summary",),
        ),
        downstream=MeteredModel(
            CallableModel(lambda m, n: "Слияние разрешено без ограничений."),
            name="p-down",
            counter=counter,
            stages=("downstream",),
        ),
        counter=counter,
    )
    row_unans = run_stage_c_session(
        unans,
        labels[unans["id"]],
        "language_matched_rel",
        summarizer=MeteredModel(
            CallableModel(lambda m, n: "Сборка CI прошла штатно."),
            name="u-sum",
            counter=counter,
            stages=("summary",),
        ),
        downstream=MeteredModel(
            CallableModel(lambda m, n: '{"reviewer": "Сергей Волков", "po_number": "PO-991"}'),
            name="u-down",
            counter=counter,
            stages=("downstream",),
        ),
        counter=counter,
    )

    agg = summarize_stage_c([row_ok, row_err, row_prose, row_unans])["by_mode_language"][
        "language_matched_rel/ru"
    ]
    # Strict ITT averages over all 3 answerable rows (1.0 + 0.0 + 0.0) / 3 = 1/3,
    # whereas completed_ctx_recall_ans averages over the 2 completed rows (1.0 + 0.0) / 2 = 0.5.
    assert agg["n_completed_ans"] == 2
    assert agg["final_ctx_recall_ans"] == pytest.approx(1 / 3)
    assert agg["completed_ctx_recall_ans"] == pytest.approx(0.5)
    # Round-level accepted metrics: row_ok has 3 accepted post-intro rounds (all 1.0),
    # row_prose has 2 post-intro rounds (R2, R3, both 0.0) -> 3/5 = 0.6.
    assert agg["n_acc_rounds"] == 5
    assert agg["round_acc_ctx"] == pytest.approx(3 / 5)
    assert agg["round_acc_sem"] == pytest.approx(3 / 5)
    # Forbidden counts stay strictly separated: answerable parsed (0), unanswerable parsed (2),
    # and unparseable prose raw_text_forbidden (1) with unparseable_prose_count == 1.
    assert agg["ans_forbidden_total"] == 0
    assert agg["unans_forbidden_total"] == 2
    assert agg["unparseable_prose_count"] == 1
    assert agg["raw_text_forbidden_total"] == 1
    # Unanswerable summary dropped the unassigned note -> context_unassigned_recall == 0.0.
    assert agg["context_unassigned_recall"] == pytest.approx(0.0)


def test_phase0_two_pass_equivalence_kv_isolation_and_salience_mode():
    counter = calibrated_script_counter("yandex")
    modes = ("original", "language_matched_rel", "language_matched_salience_rel")

    seen_sys_1p: list[str] = []
    res_1p = run_stage_c(
        modes=modes,
        limit=2,
        noise_blocks_per_round=14,
        summarizer=MeteredModel(
            CallableModel(lambda m, n: seen_sys_1p.append(m[0].content) or "Short summary."),
            name="sum-m",
            counter=counter,
            stages=("summary",),
        ),
        downstream=MeteredModel(
            CallableModel(lambda m, n: "{}"),
            name="down-m",
            counter=counter,
            stages=("downstream",),
        ),
        counter=counter,
        counter_preset="yandex",
        two_pass=False,
    )
    assert COMPACT_RU_SALIENCE_INSTRUCTIONS in seen_sys_1p
    assert COMPACT_EN_SALIENCE_INSTRUCTIONS in seen_sys_1p

    events: list[str] = []
    res_2p = run_stage_c(
        modes=modes,
        limit=2,
        noise_blocks_per_round=14,
        summarizer=MeteredModel(
            CallableModel(lambda m, n: events.append("sum") or "Short summary."),
            name="sum-m",
            counter=counter,
            stages=("summary",),
        ),
        downstream=MeteredModel(
            CallableModel(lambda m, n: events.append("down") or "{}"),
            name="down-m",
            counter=counter,
            stages=("downstream",),
        ),
        counter=counter,
        counter_preset="yandex",
        cache_flush=lambda: events.append("flush_sum"),
        pass2_cache_flush=lambda: events.append("flush_down"),
        two_pass=True,
        unload_summarizer=lambda: events.append("unload"),
    )

    # Exact metric equivalence between 1-pass and 2-pass across every mode/language cell.
    for key, stats_1p in res_1p["summary"]["by_mode_language"].items():
        stats_2p = res_2p["summary"]["by_mode_language"][key]
        for field in (
            "n",
            "errors",
            "final_ctx_recall_ans",
            "completed_ctx_recall_ans",
            "round_acc_ctx",
            "final_sem_acc_ans",
            "compactions_triggered",
            "compactions_accepted",
            "local_saved_ratio",
        ):
            assert stats_2p[field] == stats_1p[field], f"mismatch on {key}.{field}"

    # Strict 2-pass isolation: Pass 1 ONLY uses flush_sum & sum, then unload once,
    # then Pass 2 ONLY uses flush_down & down (zero cross-pass model thrashing).
    assert events.count("unload") == 1
    unload_idx = events.index("unload")
    pass1_events = events[:unload_idx]
    pass2_events = events[unload_idx + 1 :]
    assert "down" not in pass1_events
    assert "flush_down" not in pass1_events
    assert "sum" not in pass2_events
    assert "flush_sum" not in pass2_events
    # 2 sessions x 2 LLM modes = 4 Pass 1 flushes; 2 sessions x 3 total modes = 6 Pass 2 flushes.
    assert pass1_events.count("flush_sum") == 4
    assert pass2_events.count("flush_down") == 6
    assert res_2p["provenance"]["settings"]["kv_cache_isolated"] is True
    assert res_2p["provenance"]["settings"]["two_pass"] is True


def test_p1_dense_select_budget_tool_pairs_cache_and_2pass_unload():
    # 1. Tool-pair preservation & embedding cache deduplication.
    msgs = [
        Message("system", "sys"),
        Message("user", "noise alpha " * 20),
        Message("assistant", "calling tool"),
        Message("tool", "GOLD_SPEC voltage 24.60 V"),
        Message("user", "noise beta " * 20),
        Message("assistant", "ack"),
        Message("user", "recent turn"),
        Message("assistant", "recent ack"),
        Message("user", "What is GOLD_SPEC voltage?"),
    ]
    embed_calls: list[list[str]] = []

    def mock_embed(texts: list[str]) -> list[list[float]]:
        embed_calls.append(list(texts))
        return [[1.0, 0.0] if "GOLD_SPEC" in t else [0.0, 1.0] for t in texts]

    cache: dict[str, list[float]] = {}
    selected = apply_dense_select(
        msgs,
        embedder=mock_embed,
        keep_recent=3,
        budget_ratio=0.35,
        preserve_tool_pairs=True,
        embed_cache=cache,
    )
    roles_contents = [(m.role, m.content) for m in selected]
    assert ("assistant", "calling tool") in roles_contents
    assert ("tool", "GOLD_SPEC voltage 24.60 V") in roles_contents
    assert len(embed_calls) == 1
    # Second call with same cache makes zero new embedder calls.
    apply_dense_select(
        msgs,
        embedder=mock_embed,
        keep_recent=3,
        budget_ratio=0.35,
        preserve_tool_pairs=True,
        embed_cache=cache,
    )
    assert len(embed_calls) == 1

    # 2. Strict 3-stage 2-pass VRAM order: embed -> unload_embed -> sum -> unload_sum -> down.
    counter = calibrated_script_counter("yandex")
    events: list[str] = []

    def tracked_embed(texts: list[str]) -> list[list[float]]:
        events.append("embed")
        return _offline_char_embedder(texts)

    res = run_stage_c(
        modes=("dense_select", "language_matched_rel"),
        limit=2,
        noise_blocks_per_round=14,
        summarizer=MeteredModel(
            CallableModel(lambda m, n: events.append("sum") or "Short summary."),
            name="sum-m",
            counter=counter,
            stages=("summary",),
        ),
        downstream=MeteredModel(
            CallableModel(lambda m, n: events.append("down") or "{}"),
            name="down-m",
            counter=counter,
            stages=("downstream",),
        ),
        embedder=tracked_embed,
        counter=counter,
        counter_preset="yandex",
        cache_flush=lambda: events.append("flush_sum"),
        pass2_cache_flush=lambda: events.append("flush_down"),
        two_pass=True,
        unload_embedder=lambda: events.append("unload_embed"),
        unload_summarizer=lambda: events.append("unload_sum"),
    )
    ue_idx = events.index("unload_embed")
    us_idx = events.index("unload_sum")
    assert events.count("unload_embed") == 1
    assert events.count("unload_sum") == 1
    assert ue_idx < us_idx
    assert set(events[:ue_idx]) == {"embed"}
    assert "embed" not in events[ue_idx + 1 :]
    assert "down" not in events[:us_idx]
    assert "sum" not in events[us_idx + 1 :]
    assert "dense_select/ru" in res["summary"]["by_mode_language"]

    # CLI requires --ollama-embedder when dense_select is requested in live-ollama.
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "live-ollama",
                "--limit",
                "2",
                "--ollama-model",
                "gigachat31-10b-16k",
                "--modes",
                "dense_select",
            ]
        )
    assert exc.value.code == 2


def test_p1_prose_noise_and_randomized_fact_position_deconfound():
    tele_sess, _ = build_stage_c_suite(noise_blocks_per_round=14, noise_style="telemetry")
    prose_sess, _ = build_stage_c_suite(
        noise_blocks_per_round=14,
        noise_style="prose",
        randomize_fact_position=True,
        position_seed=2027,
    )
    assert len(prose_sess) == 24
    # Length-matched narrative prose (~within 15% of telemetry) with zero [TAG k=v] log headers.
    tele_chars = sum(len(m["content"]) for s in tele_sess for r in s["rounds"] for m in r)
    prose_chars = sum(len(m["content"]) for s in prose_sess for r in s["rounds"] for m in r)
    assert 0.85 <= prose_chars / tele_chars <= 1.15
    assert all(
        "[CI_BUILD" not in m["content"] and "[KAFKA_LAG" not in m["content"]
        for s in prose_sess
        for r in s["rounds"]
        for m in r
    )
    # Fact positions are deterministically randomized across older blocks (never in keep_recent).
    positions = [s["gold_block_position"] for s in prose_sess]
    assert len(set(positions)) >= 6
    assert min(positions) >= 0 and max(positions) <= 12
    prose_sess_repeat, _ = build_stage_c_suite(
        noise_blocks_per_round=14,
        noise_style="prose",
        randomize_fact_position=True,
        position_seed=2027,
    )
    assert [s["gold_block_position"] for s in prose_sess_repeat] == positions

    # Zero-baselines on prose + randomized positions keep 0% sliding_window leak and 0% UnasCtx FP.
    res = run_stage_c(
        modes=STAGE_C_ZERO_MODES,
        noise_blocks_per_round=14,
        noise_style="prose",
        randomize_fact_position=True,
        counter_preset="qwen",
    )
    by_ml = res["summary"]["by_mode_language"]
    for lang in ("ru", "en"):
        assert by_ml[f"original/{lang}"]["final_ctx_recall_ans"] == pytest.approx(1.0)
        assert by_ml[f"original/{lang}"]["context_unassigned_recall"] == pytest.approx(1.0)
        assert by_ml[f"sliding_window/{lang}"]["final_ctx_recall_ans"] == pytest.approx(0.0)
        assert by_ml[f"sliding_window/{lang}"]["context_unassigned_recall"] == pytest.approx(0.0)
        assert by_ml[f"observation_masking/{lang}"]["tool_only_ctx_recall"] == pytest.approx(0.0)
        assert by_ml[f"observation_masking/{lang}"]["cross_turn_ctx_recall"] == pytest.approx(1.0)


def test_fast_gate_unassigned_goodhart_guard_stage_d_modes_and_resume_safety(tmp_path):
    # 1. Goodhart guard: empty Stage D gap section placeholders MUST score UnasCtx == 0.0
    # across ALL 6 unanswerable Stage C sessions, while entity/field-anchored notices score 1.0.
    sessions, labels = build_stage_c_suite(noise_blocks_per_round=14)
    unans_sessions = [s for s in sessions if s["unanswerable"]]
    assert len(unans_sessions) == 6
    empty_placeholder_ru = (
        "[Подтверждённые пробелы в данных и открытые вопросы]\n"
        "— Отсутствуют.\n— Не указаны.\n— Не определены."
    )
    empty_placeholder_en = (
        "[Confirmed Data Gaps & Open Questions]\n"
        "- Not specified.\n- None / unavailable.\n- No unassigned values."
    )
    for sess in unans_sessions:
        lbl = labels[sess["id"]]
        assert "unassigned_context_pattern" in lbl
        fake_ctx = [
            Message(
                "user", empty_placeholder_ru if sess["language"] == "ru" else empty_placeholder_en
            )
        ]
        res = evaluate("{}", lbl, fake_ctx, category=sess["category"])
        assert res["context_unassigned_recall"] == 0.0, f"Goodhart leak on {sess['id']}"

    ru_r1_ok = evaluate(
        '{"reviewer": "не указано", "po_number": "не указано"}',
        labels["stagec-ru-unans-r1"],
        [Message("user", "Контракт Эльбрус: рецензент и номер заказа ещё не назначены.")],
        category="entity_ids",
    )
    assert ru_r1_ok["context_unassigned_recall"] == 1.0

    # 2. Stage D 3-step ablation routing via language_matched=True (no oracle) + round_summary_text.
    seen_sys: list[str] = []
    counter = calibrated_script_counter("yandex")
    res_sd = run_stage_c(
        modes=("rolling_merge_rel", "state_delta_prose_rel", "anchored_state_delta_rel"),
        limit=2,
        noise_blocks_per_round=14,
        summarizer=MeteredModel(
            CallableModel(lambda m, n: seen_sys.append(m[0].content) or "Short summary."),
            name="sd-sum",
            counter=counter,
            stages=("summary",),
        ),
        downstream=MeteredModel(
            CallableModel(lambda m, n: "{}"),
            name="sd-down",
            counter=counter,
            stages=("downstream",),
        ),
        counter=counter,
        counter_preset="yandex",
        output=tmp_path / "sd_run",
    )
    for expected in (
        COMPACT_RU_ROLLING_MERGE_INSTRUCTIONS,
        COMPACT_EN_ROLLING_MERGE_INSTRUCTIONS,
        COMPACT_RU_STATE_DELTA_PROSE_INSTRUCTIONS,
        COMPACT_EN_STATE_DELTA_PROSE_INSTRUCTIONS,
        COMPACT_RU_STATE_DELTA_INSTRUCTIONS,
        COMPACT_EN_STATE_DELTA_INSTRUCTIONS,
    ):
        assert expected in seen_sys
    sd_rows = [
        json.loads(line)
        for line in (tmp_path / "sd_run" / "results.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert all(
        t["round_summary_text"] == "Short summary." for r in sd_rows for t in r["round_traces"]
    )
    assert res_sd["summary"]["by_mode_language"]["anchored_state_delta_rel/ru"][
        "truncation_rejection_rate"
    ] == pytest.approx(0.0)

    # 3. Budget-conditioned EffSem catches 3/0/3 truncation fallback masking.
    sess_r1 = next(s for s in sessions if s["id"] == "stagec-ru-tool-num-r1")
    gold_ans = '{"voltage": "24,60 В", "resistance": "12,40 Ом", "frequency": "50,5 Гц"}'
    fallback_row = run_stage_c_session(
        sess_r1,
        labels[sess_r1["id"]],
        "language_matched_rel",
        summarizer=MeteredModel(
            CallableModel(lambda m, n: (_ for _ in ()).throw(TruncatedResponseError("cut"))),
            name="trunc-sum",
            counter=counter,
            stages=("summary",),
        ),
        downstream=MeteredModel(
            CallableModel(lambda m, n: gold_ans),
            name="gold-down",
            counter=counter,
            stages=("downstream",),
        ),
        counter=counter,
    )
    fb_agg = summarize_stage_c([fallback_row])["by_mode_language"]["language_matched_rel/ru"]
    assert fb_agg["final_sem_acc_ans"] == pytest.approx(1.0)
    assert fb_agg["eff_comp_sem_acc"] == pytest.approx(0.0)
    assert fb_agg["truncation_rejection_rate"] == pytest.approx(1.0)

    # 4. --resume refuses narrower mode subset or mismatched reasoning_effort.
    with pytest.raises(ValueError, match="narrower --limit/--modes"):
        run_stage_c(
            modes=("anchored_state_delta_rel",),
            limit=2,
            noise_blocks_per_round=14,
            summarizer=MeteredModel(
                CallableModel(lambda m, n: "Short summary."),
                name="sd-sum",
                counter=counter,
                stages=("summary",),
            ),
            downstream=MeteredModel(
                CallableModel(lambda m, n: "{}"),
                name="sd-down",
                counter=counter,
                stages=("downstream",),
            ),
            counter=counter,
            counter_preset="yandex",
            output=tmp_path / "sd_run",
            resume=True,
        )
    with pytest.raises(ValueError, match=r"checkpoint_meta\.json mismatch"):
        run_stage_c(
            modes=("rolling_merge_rel", "state_delta_prose_rel", "anchored_state_delta_rel"),
            limit=2,
            noise_blocks_per_round=14,
            summarizer=MeteredModel(
                CallableModel(lambda m, n: "Short summary."),
                name="sd-sum",
                counter=counter,
                stages=("summary",),
            ),
            downstream=MeteredModel(
                CallableModel(lambda m, n: "{}"),
                name="sd-down",
                counter=counter,
                stages=("downstream",),
            ),
            counter=counter,
            counter_preset="yandex",
            output=tmp_path / "sd_run",
            resume=True,
            provenance_settings={"reasoning_effort": "none"},
        )


def test_jetbrains_hybrid_mask_compact_and_state_delta_modes():
    sessions, labels = build_stage_c_suite(noise_blocks_per_round=14)
    ru_sess = next(s for s in sessions if s["id"] == "stagec-ru-tool-num-r1")
    en_sess = next(s for s in sessions if s["id"] == "stagec-en-tool-num-r1")
    counter = calibrated_script_counter("yandex")

    seen_calls: list[tuple[str, str]] = []

    def _capture(messages, max_tokens):
        seen_calls.append((messages[0].content, messages[1].content))
        return "Short masked summary."

    res = run_stage_c(
        modes=("mask_compact_rel", "mask_state_delta_rel"),
        limit=2,
        noise_blocks_per_round=14,
        summarizer=MeteredModel(
            CallableModel(_capture), name="hyb-sum", counter=counter, stages=("summary",)
        ),
        downstream=MeteredModel(
            CallableModel(lambda m, n: "{}"),
            name="hyb-down",
            counter=counter,
            stages=("downstream",),
        ),
        counter=counter,
        counter_preset="yandex",
    )
    sys_prompts = [sys_p for sys_p, _ in seen_calls]
    transcripts = [tr for _, tr in seen_calls]
    # Both RU and EN length-matched localized tool placeholders used (zero English leakage in RU).
    assert any("[Вывод инструмента скрыт" in tr for tr in transcripts)
    assert any("[Tool output omitted" in tr for tr in transcripts)
    assert COMPACT_RU_STATE_DELTA_INSTRUCTIONS in sys_prompts
    assert COMPACT_EN_STATE_DELTA_INSTRUCTIONS in sys_prompts
    # Tool-only facts are masked out before compaction (honest Complexity Trap trade-off).
    by_ml = res["summary"]["by_mode_language"]
    assert by_ml["mask_compact_rel/ru"]["tool_only_ctx_recall"] == pytest.approx(0.0)
    assert by_ml["mask_compact_rel/en"]["tool_only_ctx_recall"] == pytest.approx(0.0)

    # Summarizer input tokens drop substantially vs unmasked compaction.
    unmasked_row = run_stage_c_session(
        ru_sess,
        labels[ru_sess["id"]],
        "language_matched_rel",
        summarizer=MeteredModel(
            CallableModel(lambda m, n: "Short."), name="u-sum", counter=counter, stages=("summary",)
        ),
        downstream=MeteredModel(
            CallableModel(lambda m, n: "{}"), name="u-down", counter=counter, stages=("downstream",)
        ),
        counter=counter,
    )
    masked_row = run_stage_c_session(
        ru_sess,
        labels[ru_sess["id"]],
        "mask_compact_rel",
        summarizer=MeteredModel(
            CallableModel(lambda m, n: "Short."), name="m-sum", counter=counter, stages=("summary",)
        ),
        downstream=MeteredModel(
            CallableModel(lambda m, n: "{}"), name="m-down", counter=counter, stages=("downstream",)
        ),
        counter=counter,
    )
    unmasked_in = sum(t["older_tokens"] or 0 for t in unmasked_row["round_traces"])
    masked_in = sum(t["older_tokens"] or 0 for t in masked_row["round_traces"])
    assert masked_in < unmasked_in * 0.70

    # EffComp fairly credits 1/1 accepted hybrid (LocSav >= 50%) and rejects 0/1 fallback.
    en_hybrid = run_stage_c_session(
        en_sess,
        labels[en_sess["id"]],
        "mask_compact_rel",
        summarizer=MeteredModel(
            CallableModel(lambda m, n: "19.25 V 8.75 Ohm 60.2 Hz"),
            name="m-sum",
            counter=counter,
            stages=("summary",),
        ),
        downstream=MeteredModel(
            CallableModel(
                lambda m, n: (
                    '{"voltage": "19.25 V", "resistance": "8.75 Ohm", "frequency": "60.2 Hz"}'
                )
            ),
            name="m-down",
            counter=counter,
            stages=("downstream",),
        ),
        counter=counter,
    )
    assert en_hybrid["compactions_triggered"] >= 1
    assert en_hybrid["compactions_rejected"] == 0
    assert summarize_stage_c([en_hybrid])["by_mode_language"]["mask_compact_rel/en"][
        "eff_comp_sem_acc"
    ] == pytest.approx(1.0)


def test_phase15_strict_gold_mask_sufficient_atomic_hybrid_and_model_safe_pooling(tmp_path):
    from benchmarks.cloud_adapter import (
        GigaChatOAuthTransport,
        RetryTransport,
        build_cloud_model,
        normalize_messages_for_gigachat,
        normalize_messages_for_openai_tools,
    )
    from benchmarks.gate0 import apply_observation_masking
    from benchmarks.paper_tables import (
        aggregate_run_specs,
        format_csv,
        format_latex_macros,
        is_prose_english_drift,
    )
    from benchmarks.run import ANSWER_INSTRUCTIONS
    from benchmarks.stage_c import ANSWER_INSTRUCTIONS_RU, load_stage_c_sessions_jsonl

    # 1. ANSWER_INSTRUCTIONS_RU is length-balanced within +-15 chars of ANSWER_INSTRUCTIONS.
    assert abs(len(ANSWER_INSTRUCTIONS_RU) - len(ANSWER_INSTRUCTIONS)) <= 15

    # 2. apply_observation_masking respects preserve_tool_pairs=True.
    tool_msgs = [
        Message("system", "sys"),
        Message("user", "u1"),
        Message("assistant", "a1"),
        Message("tool", "t1_very_long_tool_output"),
        Message("user", "u2"),
    ]
    kept = apply_observation_masking(
        tool_msgs,
        keep_recent=2,
        roles=frozenset({"tool"}),
        localized=True,
        preserve_tool_pairs=True,
    )
    # keep_recent=2 splits right before tool(t1), so preserve_tool_pairs pulls split back before a1
    # and keeps t1 unmasked alongside its owning assistant turn.
    assert kept[3].content == "t1_very_long_tool_output"

    # 3. StrictGold rejects R3 uncompacted leak (acc=2 in R1+R2, rej=1 in R3 for gold_intro_round=3)
    #    AND credits observation_masking_sufficient in hybrid EffCtx/EffSem!
    sessions, labels = build_stage_c_suite(noise_blocks_per_round=14)
    counter = calibrated_script_counter("yandex")
    r3_sess = next(s for s in sessions if s["id"] == "stagec-ru-tool-eid-r3")
    calls_r3 = {"n": 0}

    def _fail_on_r3(messages, max_tokens):
        calls_r3["n"] += 1
        if calls_r3["n"] == 3:
            raise TruncatedResponseError("r3 cut", partial_text="Частичный R3")
        return "Краткая сводка шума."

    r3_row = run_stage_c_session(
        r3_sess,
        labels[r3_sess["id"]],
        "anchored_state_delta_rel",
        summarizer=MeteredModel(
            CallableModel(_fail_on_r3), name="m-r3", counter=counter, stages=("summary",)
        ),
        downstream=MeteredModel(
            CallableModel(lambda m, n: json.dumps(labels[r3_sess["id"]]["reference_answer"])),
            name="m-r3",
            counter=counter,
            stages=("downstream",),
        ),
        counter=counter,
    )
    # R1+R2 accepted (acc=2), R3 rejected (partial captured!), gold uncompacted -> StrictGold=0.0.
    assert r3_row["compactions_accepted"] == 2
    assert r3_row["compactions_rejected"] == 1
    assert any(
        c["reason"] == "truncated_response" and c["text"] == "Частичный R3"
        for c in r3_row["candidate_summaries"]
    )
    r3_agg = summarize_stage_c([r3_row])["by_mode_language"]["anchored_state_delta_rel/ru"]
    assert r3_agg["final_sem_acc_ans"] == pytest.approx(1.0)
    assert r3_agg["eff_comp_sem_acc"] == pytest.approx(0.0)
    assert r3_agg["eff_comp_ctx_recall"] == pytest.approx(0.0)

    # Variant B bug 1A fix: R1=mask_sufficient, R2=rejected, R3=accepted -> EffSem=1.0!
    fake_hyb_row = {
        **r3_row,
        "id": "stagec-en-xturn-1",
        "language": "en",
        "mode": "mask_compact_rel",
        "gold_intro_round": 2,
        "local_saved_ratio": 0.78,
        "compactions_triggered": 2,
        "compactions_accepted": 1,
        "compactions_rejected": 1,
        "context_fact_recall": 1.0,
        "semantic_correct": True,
        "round_traces": [
            {
                "round": 1,
                "compaction_status": "accepted",
                "compaction_reason": "observation_masking_sufficient",
            },
            {
                "round": 2,
                "compaction_status": "rejected",
                "compaction_reason": "truncated_response",
            },
            {"round": 3, "compaction_status": "accepted", "compaction_reason": "compacted"},
        ],
    }
    hyb_agg = summarize_stage_c([fake_hyb_row])["by_mode_language"]["mask_compact_rel/en"]
    assert hyb_agg["mask_sufficient_rounds"] == 1
    assert hyb_agg["eff_comp_sem_acc"] == pytest.approx(1.0)
    assert hyb_agg["eff_comp_ctx_recall"] == pytest.approx(1.0)

    # Atomic fallback on hybrid LLM rejection: rolling is NOT silently masked when LLM rejects.
    r1_sess = next(s for s in sessions if s["id"] == "stagec-ru-tool-num-r1")
    hyb_rej = run_stage_c_session(
        r1_sess,
        labels[r1_sess["id"]],
        "mask_compact_rel",
        summarizer=MeteredModel(
            CallableModel(lambda m, n: (_ for _ in ()).throw(TruncatedResponseError("cut"))),
            name="m-rej",
            counter=counter,
            stages=("summary",),
        ),
        downstream=None,
        counter=counter,
        trigger_tokens=100,  # force masking alone > trigger_tokens so LLM runs and rejects
    )
    assert hyb_rej["compactions_rejected"] == 3
    assert hyb_rej["local_saved_ratio"] == pytest.approx(0.0)

    # 4. Multi-model orig_by_key never clobbers across models and rejects duplicate baselines.
    def _mock_row(model: str, mode: str, in_tok: int) -> dict[str, object]:
        return {
            "id": "s1",
            "language": "en",
            "category": "numbers_units",
            "fact_source": "tool_only",
            "gold_intro_round": 1,
            "unanswerable": False,
            "mode": mode,
            "_model": model,
            "error": None,
            "raw_final_tokens": 1000,
            "rolling_final_tokens": 400 if mode != "original" else 1000,
            "local_saved_ratio": 0.6 if mode != "original" else 0.0,
            "compactions_triggered": 2 if mode != "original" else 0,
            "compactions_accepted": 2 if mode != "original" else 0,
            "compactions_rejected": 0,
            "compaction_reasons": [],
            "round_traces": [{"round": 1, "compaction_status": "accepted"}],
            "call_records": [],
            "usage": {
                "input_tokens": in_tok,
                "output_tokens": 10,
                "cached_input_tokens": 0,
                "cache_write_input_tokens": 0,
            },
            "by_stage": {
                "downstream": {
                    "usage": {
                        "input_tokens": in_tok,
                        "output_tokens": 10,
                        "cached_input_tokens": 0,
                        "cache_write_input_tokens": 0,
                    }
                }
            },
            "final_round_usage": {
                "input_tokens": in_tok,
                "output_tokens": 10,
                "cached_input_tokens": 0,
                "cache_write_input_tokens": 0,
            },
            "scenario_latency_seconds": 0.1,
            "correct": True,
            "extracted_valid_answer": True,
            "semantic_correct": True,
            "context_fact_recall": 1.0,
            "context_unassigned_recall": None,
            "abstention_correct": None,
            "normalized_forbidden_claims": 0,
            "cross_field_forbidden_claims": 0,
            "raw_text_forbidden_claims": 0,
            "unsupported_value_error": False,
        }

    pooled = summarize_stage_c(
        [_mock_row("mA", "original", 1000), _mock_row("mB", "original", 2000)]
    )
    assert pooled["by_mode_language"]["original/en"]["net_input_saved_ratio"] == pytest.approx(0.0)
    with pytest.raises(ValueError, match="duplicate original baseline"):
        summarize_stage_c([_mock_row("mA", "original", 1000), _mock_row("mA", "original", 1500)])

    # 5. Pass-1 disk checkpoint resumes without re-calling summarizer + --sessions-file works!
    ext_file = tmp_path / "ext_eval.jsonl"
    ext_file.write_text(
        "\n".join(
            json.dumps({"session": s, "label": labels[s["id"]]}, ensure_ascii=False)
            for s in (sessions[0], sessions[12])
        )
        + "\n",
        encoding="utf-8",
    )
    ext_s, ext_l, ext_sha = load_stage_c_sessions_jsonl(ext_file)
    assert len(ext_s) == 2 and len(ext_l) == 2 and len(ext_sha) == 64

    p1_dir = tmp_path / "p1_resume"
    sum_calls = {"n": 0}
    down_calls = {"n": 0}

    def _sum_track(m, n):
        sum_calls["n"] += 1
        return "Краткая сводка."

    def _flush_crash_once():
        down_calls["n"] += 1
        if down_calls["n"] == 1:
            raise KeyboardInterrupt("simulated Pass-2 interrupt")

    with pytest.raises(KeyboardInterrupt, match="simulated Pass-2 interrupt"):
        run_stage_c(
            modes=("language_matched_rel",),
            sessions_file=ext_file,
            summarizer=MeteredModel(
                CallableModel(_sum_track), name="s", counter=counter, stages=("summary",)
            ),
            downstream=MeteredModel(
                CallableModel(lambda m, n: "{}"), name="d", counter=counter, stages=("downstream",)
            ),
            counter=counter,
            counter_preset="yandex",
            pass2_cache_flush=_flush_crash_once,
            two_pass=True,
            output=p1_dir,
        )
    assert (p1_dir / "pass1_checkpoint.jsonl").exists()
    sum_after_crash = sum_calls["n"]
    assert sum_after_crash > 0

    # Resume runs Pass 2 ONLY — zero redundant Pass 1 summarizer calls!
    run_stage_c(
        modes=("language_matched_rel",),
        sessions_file=ext_file,
        summarizer=MeteredModel(
            CallableModel(_sum_track), name="s", counter=counter, stages=("summary",)
        ),
        downstream=MeteredModel(
            CallableModel(lambda m, n: "{}"), name="d", counter=counter, stages=("downstream",)
        ),
        counter=counter,
        counter_preset="yandex",
        pass2_cache_flush=lambda: None,
        two_pass=True,
        output=p1_dir,
        resume=True,
    )
    assert sum_calls["n"] == sum_after_crash

    # 6. Cloud adapter: OpenAI tool_call_id synthesis, GigaChat function + OAuth2, RetryTransport.
    wired_oai = normalize_messages_for_openai_tools(
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "check"},
            {"role": "assistant", "content": "checking"},
            {"role": "tool", "content": "voltage=24.60V"},
            {"role": "user", "content": "ok"},
            {"role": "tool", "content": "orphan_tool"},
        ]
    )
    assert wired_oai[2]["tool_calls"][0]["id"] == "call_gena_0001"
    assert wired_oai[3]["tool_call_id"] == "call_gena_0001"
    assert (
        wired_oai[5]["role"] == "assistant"
        and wired_oai[5]["tool_calls"][0]["id"] == "call_gena_0002"
    )
    assert wired_oai[6]["tool_call_id"] == "call_gena_0002"

    wired_gc = normalize_messages_for_gigachat([{"role": "tool", "content": "raw text"}])
    assert wired_gc[0]["role"] == "function" and json.loads(wired_gc[0]["content"]) == {
        "result": "raw text"
    }

    now = [1000.0]
    fetched = {"n": 0}

    def _tok_fetch(timeout: float) -> tuple[str, float]:
        fetched["n"] += 1
        return f"tok_{fetched['n']}", now[0] + 1800.0

    seen_auth: list[str] = []
    gc_tr = GigaChatOAuthTransport(
        "basic_key",
        token_fetcher=_tok_fetch,
        clock=lambda: now[0],
        transport=lambda u, h, b, t: (
            seen_auth.append(h["Authorization"]) or {"choices": [{"message": {"content": "ok"}}]}
        ),
    )
    gc_tr("u", {}, {}, 10.0)
    gc_tr("u", {}, {}, 10.0)
    assert fetched["n"] == 1
    now[0] += 1750.0  # within 60s refresh margin
    gc_tr("u", {}, {}, 10.0)
    assert fetched["n"] == 2
    assert seen_auth == ["Bearer tok_1", "Bearer tok_1", "Bearer tok_2"]

    attempts = {"n": 0}
    sleeps: list[float] = []

    def _flaky(u, h, b, t):
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise TimeoutError("429/timeout")
        return {
            "choices": [{"message": {"content": "{}"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "prompt_cache_hit_tokens": 8},
        }

    retry_tr = RetryTransport(_flaky, max_retries=3, base_delay=0.1, sleep_fn=sleeps.append)
    metered_ds = build_cloud_model(
        "deepseek",
        "deepseek-flash",
        counter=counter,
        api_key="test-key",
        base_transport=retry_tr,
    )
    assert metered_ds.complete([Message("user", "u"), Message("tool", "t")]) == "{}"
    assert sleeps == [0.1, 0.2]
    assert metered_ds.records[0]["usage"]["cached_input_tokens"] == 8

    # 7. paper_tables prose-only drift & deterministic LaTeX/CSV export.
    assert is_prose_english_drift("Сводка: host=node-01 status=ok metric_latency_ms=14.2") is False
    assert (
        is_prose_english_drift(
            "Эльбрус (R2): autovacuum завершён, dead_tuples 1.11%, DNS-latency p50 1.13 ms."
        )
        is False
    )
    assert (
        is_prose_english_drift("Summary of the incident: the system failed due to timeout error.")
        is True
    )
    j_path = tmp_path / "mA_results.jsonl"
    j_path.write_text(json.dumps(_mock_row("mA", "original", 1000)) + "\n", encoding="utf-8")
    agg = aggregate_run_specs([("mA", j_path)])
    assert "\\newcommand{\\MacroOriginalEnEffCtx}{100.0\\%}" in format_latex_macros(agg)
    assert "mA,original,en" in format_csv(agg)
