"""Unit tests for the deterministic K* prefix-cache & fertility economics simulator."""

from __future__ import annotations

import json

import pytest
from benchmarks.economics import (
    PRESETS,
    CompactionScenario,
    build_reference_report,
    compute_break_even,
    main,
    simulate_session,
)


def test_warm_cache_same_model_minimax_break_even_matches_analytical_formula():
    # L=10,000, H_rec=2,000, r=0.50, f=1.0, no reasoning, overhead=350:
    # sum_cost = (10350 * 0.15 + 5000 * 0.60) / 1e6 = 0.0045525
    # cache_penalty = (5000 + 2000) * (0.15 - 0.015) / 1e6 = 0.000945
    # savings/turn (warm) = 5000 * 0.015 / 1e6 = 0.000075
    # K*_warm = 0.0054975 / 0.000075 = 73.3
    res = compute_break_even(
        CompactionScenario(
            older_tokens_en=10_000,
            recent_tokens_en=2_000,
            compression_ratio=0.50,
            summarizer=PRESETS["minimax_m31_flash"],
            downstream=PRESETS["minimax_m31_flash"],
            fertility_multiplier=1.0,
            summarizer_overhead_tokens=350,
            reasoning_tokens=0,
            cache_mode="warm",
        )
    )
    assert res.compaction_cost_usd == pytest.approx(0.0045525)
    assert res.cache_invalidation_penalty_usd == pytest.approx(0.000945)
    assert res.per_turn_savings_usd == pytest.approx(0.000075)
    assert res.break_even_turns_k == pytest.approx(73.3)
    assert res.net_savings_at_turns(10) < 0
    assert res.net_savings_at_turns(74) > 0


def test_pre_cache_local_pruning_breaks_even_immediately():
    res = compute_break_even(
        CompactionScenario(
            older_tokens_en=10_000,
            recent_tokens_en=2_000,
            compression_ratio=0.50,
            summarizer=PRESETS["local_zero_api"],
            downstream=PRESETS["claude_sonnet"],
            fertility_multiplier=1.51,
            cache_mode="warm",
            pre_cache_pruning=True,
        )
    )
    # Signed upfront preserves Turn-0 cache-write savings without clipping to 0.0.
    assert res.upfront_cost_usd < 0.0
    assert res.break_even_turns_k == 0.0
    assert res.net_savings_at_turns(0) > 0.0
    assert res.net_savings_at_turns(1) > res.net_savings_at_turns(0)


def test_post_cache_local_pruning_still_pays_anthropic_cache_write_penalty():
    res = compute_break_even(
        CompactionScenario(
            older_tokens_en=10_000,
            recent_tokens_en=2_000,
            compression_ratio=0.50,
            summarizer=PRESETS["local_zero_api"],
            downstream=PRESETS["claude_sonnet"],
            fertility_multiplier=1.0,
            cache_mode="warm",
            pre_cache_pruning=False,
        )
    )
    # Invalidated = 7000 tokens * (3.75 - 0.30) / 1e6; savings = 5000 * 0.30 / 1e6 -> K* = 16.1
    assert res.compaction_cost_usd == 0.0
    assert res.break_even_turns_k == pytest.approx(16.1)


def test_asymmetric_cheap_to_flagship_drastically_lowers_break_even_vs_same_model():
    same = compute_break_even(
        CompactionScenario(
            older_tokens_en=10_000,
            recent_tokens_en=2_000,
            compression_ratio=0.30,
            summarizer=PRESETS["gpt_4_1"],
            downstream=PRESETS["gpt_4_1"],
            fertility_multiplier=1.51,
            cache_mode="warm",
        )
    )
    asym = compute_break_even(
        CompactionScenario(
            older_tokens_en=10_000,
            recent_tokens_en=2_000,
            compression_ratio=0.30,
            summarizer=PRESETS["gpt_4o_mini"],
            downstream=PRESETS["gpt_4_1"],
            fertility_multiplier=1.51,
            cache_mode="warm",
        )
    )
    assert asym.break_even_turns_k < same.break_even_turns_k / 4


def test_higher_cyrillic_fertility_inflates_dollar_compaction_cost_and_cache_penalty():
    en = compute_break_even(
        CompactionScenario(
            older_tokens_en=4_000,
            recent_tokens_en=1_000,
            compression_ratio=0.50,
            summarizer=PRESETS["minimax_m31_flash"],
            downstream=PRESETS["minimax_m31_flash"],
            fertility_multiplier=1.0,
            cache_mode="warm",
        )
    )
    ru = compute_break_even(
        CompactionScenario(
            older_tokens_en=4_000,
            recent_tokens_en=1_000,
            compression_ratio=0.50,
            summarizer=PRESETS["minimax_m31_flash"],
            downstream=PRESETS["minimax_m31_flash"],
            fertility_multiplier=1.51,
            cache_mode="warm",
        )
    )
    assert ru.compaction_cost_usd > en.compaction_cost_usd * 1.45
    assert ru.cache_invalidation_penalty_usd == pytest.approx(
        en.cache_invalidation_penalty_usd * 1.51
    )


def test_session_simulation_demonstrates_thrashing_loss_vs_asymmetric_gain():
    report = build_reference_report()
    thrashing = report["trajectory_thrashing_same_model"]
    stabilized = report["trajectory_stabilized_asymmetric"]
    assert thrashing["compaction_triggers"] >= 5
    assert thrashing["roi_savings_ratio"] < 0  # thrashing loses money under warm cache
    assert stabilized["roi_savings_ratio"] > 0  # stabilized asymmetric saves money

    lagged = simulate_session(
        turns=12,
        tokens_per_turn_en=1_000,
        trigger_tokens=10_000,
        keep_recent_turns=2,
        compression_ratio=0.40,
        summarizer=PRESETS["gpt_4o_mini"],
        downstream=PRESETS["gpt_4_1"],
        fertility_multiplier=1.51,
        local_counter_underestimate=1.51,
    )
    calibrated = simulate_session(
        turns=12,
        tokens_per_turn_en=1_000,
        trigger_tokens=10_000,
        keep_recent_turns=2,
        compression_ratio=0.40,
        summarizer=PRESETS["gpt_4o_mini"],
        downstream=PRESETS["gpt_4_1"],
        fertility_multiplier=1.51,
        local_counter_underestimate=1.0,
    )
    assert lagged.max_context_tokens > calibrated.max_context_tokens


def test_economics_cli_outputs_valid_json_and_markdown(capsys):
    assert main(["--format", "json"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert "k_star_matrix_ru_151" in parsed
    assert main(["--format", "markdown"]) == 0
    md = capsys.readouterr().out
    assert "Break-even turns K*" in md


def test_asymmetric_summarizer_fertility_and_pre_cache_write_savings():
    same_fert = simulate_session(
        turns=12,
        tokens_per_turn_en=1_000,
        trigger_tokens=8_000,
        keep_recent_turns=2,
        compression_ratio=0.35,
        summarizer=PRESETS["gpt_4o_mini"],
        downstream=PRESETS["gpt_4_1"],
        fertility_multiplier=1.51,
        summarizer_fertility_multiplier=1.51,
    )
    ru_adapted_sum = simulate_session(
        turns=12,
        tokens_per_turn_en=1_000,
        trigger_tokens=8_000,
        keep_recent_turns=2,
        compression_ratio=0.35,
        summarizer=PRESETS["gpt_4o_mini"],
        downstream=PRESETS["gpt_4_1"],
        fertility_multiplier=1.51,
        summarizer_fertility_multiplier=1.10,
    )
    assert ru_adapted_sum.compaction_triggers >= 1
    assert ru_adapted_sum.compacted_cost_usd < same_fert.compacted_cost_usd
    with pytest.raises(ValueError, match="summarizer_fertility_multiplier"):
        simulate_session(
            turns=4,
            tokens_per_turn_en=1_000,
            trigger_tokens=2_000,
            keep_recent_turns=1,
            compression_ratio=0.4,
            summarizer=PRESETS["gpt_4o_mini"],
            downstream=PRESETS["gpt_4_1"],
            summarizer_fertility_multiplier=0.0,
        )

    post_cache = compute_break_even(
        CompactionScenario(
            older_tokens_en=10_000,
            recent_tokens_en=2_000,
            compression_ratio=0.40,
            summarizer=PRESETS["gpt_4o_mini"],
            downstream=PRESETS["claude_sonnet"],
            fertility_multiplier=1.51,
            cache_mode="warm",
            pre_cache_pruning=False,
        )
    )
    pre_cache = compute_break_even(
        CompactionScenario(
            older_tokens_en=10_000,
            recent_tokens_en=2_000,
            compression_ratio=0.40,
            summarizer=PRESETS["gpt_4o_mini"],
            downstream=PRESETS["claude_sonnet"],
            fertility_multiplier=1.51,
            cache_mode="warm",
            pre_cache_pruning=True,
        )
    )
    assert pre_cache.cache_invalidation_penalty_usd < 0.0
    assert pre_cache.upfront_cost_usd < post_cache.upfront_cost_usd
    assert pre_cache.break_even_turns_k < post_cache.break_even_turns_k


def test_phase15_rejection_rate_2026_tariffs_and_subproportional_output_fertility():
    # 1. Rejection rate multiplies expected compaction cost by 1 / (1 - rejection_rate).
    clean = compute_break_even(
        CompactionScenario(
            older_tokens_en=10_000,
            recent_tokens_en=2_000,
            compression_ratio=0.50,
            summarizer=PRESETS["deepseek_flash_offpeak"],
            downstream=PRESETS["deepseek_flash_offpeak"],
            fertility_multiplier=1.51,
            cache_mode="warm",
            rejection_rate=0.0,
        )
    )
    rej50 = compute_break_even(
        CompactionScenario(
            older_tokens_en=10_000,
            recent_tokens_en=2_000,
            compression_ratio=0.50,
            summarizer=PRESETS["deepseek_flash_offpeak"],
            downstream=PRESETS["deepseek_flash_offpeak"],
            fertility_multiplier=1.51,
            cache_mode="warm",
            rejection_rate=0.50,
        )
    )
    assert rej50.compaction_cost_usd == pytest.approx(clean.compaction_cost_usd * 2.0)
    assert rej50.break_even_turns_k > clean.break_even_turns_k * 1.5
    with pytest.raises(ValueError, match="rejection_rate"):
        CompactionScenario(
            older_tokens_en=10_000,
            recent_tokens_en=2_000,
            compression_ratio=0.50,
            summarizer=PRESETS["deepseek_flash_offpeak"],
            downstream=PRESETS["deepseek_flash_offpeak"],
            rejection_rate=1.0,
        )

    # 2. Sub-proportional output_fertility_exponent (arXiv:2612.13913) lowers output cost.
    lin_out = simulate_session(
        turns=12,
        tokens_per_turn_en=800,
        trigger_tokens=10_000,
        keep_recent_turns=4,
        compression_ratio=0.40,
        summarizer=PRESETS["deepseek_v4_pro_offpeak"],
        downstream=PRESETS["deepseek_v4_pro_offpeak"],
        fertility_multiplier=1.51,
        output_fertility_exponent=1.0,
    )
    sub_out = simulate_session(
        turns=12,
        tokens_per_turn_en=800,
        trigger_tokens=10_000,
        keep_recent_turns=4,
        compression_ratio=0.40,
        summarizer=PRESETS["deepseek_v4_pro_offpeak"],
        downstream=PRESETS["deepseek_v4_pro_offpeak"],
        fertility_multiplier=1.51,
        output_fertility_exponent=0.5,
    )
    assert sub_out.full_history_cost_usd < lin_out.full_history_cost_usd

    # 3. Reference report includes rejection_rate_sensitivity_r50 and fixed-threshold RU vs EN.
    report = build_reference_report()
    assert "rejection_rate_sensitivity_r50" in report
    assert "trajectory_fixed_threshold_en_vs_ru" in report
    en_tr = report["trajectory_fixed_threshold_en_vs_ru"]["en"]
    ru_tr = report["trajectory_fixed_threshold_en_vs_ru"]["ru"]
    assert ru_tr["compaction_triggers"] >= en_tr["compaction_triggers"]
