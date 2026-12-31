"""Deterministic break-even (K*) calculator and multi-turn trajectory simulator.

Models real provider billing under:
- Cyrillic / non-English tokenizer fertility multipliers (f >= 1.0),
- warm prefix caching (cache read discount + cache write / invalidation penalty)
  vs cold cache (TTL expiry / batch / stateless reuse),
- same-model compaction vs asymmetric cheap-compressor -> flagship-downstream
  vs $0 local extractive/pre-cache pruning,
- repeated-compaction thrashing (no hysteresis) vs min_savings_ratio + cooldown.

Tariff presets are illustrative published PAYG rates (USD per million tokens) for
analytical sensitivity analysis, not live subscription invoices.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass


@dataclass(frozen=True, slots=True)
class ModelTariff:
    """Published PAYG rates in USD per 1,000,000 tokens."""

    name: str
    input_per_million: float
    output_per_million: float
    cached_input_per_million: float
    cache_write_input_per_million: float | None = None

    def __post_init__(self) -> None:
        rates = (
            self.input_per_million,
            self.output_per_million,
            self.cached_input_per_million,
            0.0
            if self.cache_write_input_per_million is None
            else self.cache_write_input_per_million,
        )
        if any(not math.isfinite(rate) or rate < 0 for rate in rates):
            raise ValueError("tariff rates must be finite and nonnegative")

    @property
    def effective_cache_write_per_million(self) -> float:
        """Token rate charged when writing/re-prefilling an uncached prefix."""
        if self.cache_write_input_per_million is not None:
            return self.cache_write_input_per_million
        return self.input_per_million


@dataclass(frozen=True, slots=True)
class CompactionScenario:
    """Parameters for a single compaction event evaluated over K subsequent turns."""

    older_tokens_en: int
    recent_tokens_en: int
    compression_ratio: float
    summarizer: ModelTariff
    downstream: ModelTariff
    fertility_multiplier: float = 1.0
    summarizer_fertility_multiplier: float | None = None
    summarizer_overhead_tokens: int = 350
    reasoning_tokens: int = 0
    verify_pass: bool = False
    verify_output_tokens: int = 120
    cache_mode: str = "warm"
    pre_cache_pruning: bool = False
    rejection_rate: float = 0.0

    def __post_init__(self) -> None:
        if self.older_tokens_en <= 0 or self.recent_tokens_en < 0:
            raise ValueError("older_tokens_en must be positive and recent_tokens_en >= 0")
        if not (0.0 < self.compression_ratio < 1.0):
            raise ValueError("compression_ratio must be strictly in (0, 1)")
        if self.fertility_multiplier <= 0:
            raise ValueError("fertility_multiplier must be positive")
        if (
            self.summarizer_fertility_multiplier is not None
            and self.summarizer_fertility_multiplier <= 0
        ):
            raise ValueError("summarizer_fertility_multiplier must be positive")
        if self.summarizer_overhead_tokens < 0 or self.reasoning_tokens < 0:
            raise ValueError("overhead and reasoning tokens must be nonnegative")
        if self.cache_mode not in {"warm", "cold"}:
            raise ValueError("cache_mode must be 'warm' or 'cold'")
        if not (0.0 <= self.rejection_rate < 1.0):
            raise ValueError("rejection_rate must be in [0, 1)")


@dataclass(frozen=True, slots=True)
class BreakEvenResult:
    """Exact USD breakdown and break-even turn count K*."""

    older_tokens_actual: float
    recent_tokens_actual: float
    summary_tokens_actual: float
    compaction_cost_usd: float
    cache_invalidation_penalty_usd: float
    upfront_cost_usd: float
    per_turn_savings_usd: float
    break_even_turns_k: float

    def net_savings_at_turns(self, turns: int) -> float:
        """Positive value means compaction saved USD over ``turns`` subsequent calls."""
        if turns < 0:
            raise ValueError("turns must be nonnegative")
        return turns * self.per_turn_savings_usd - self.upfront_cost_usd


@dataclass(frozen=True, slots=True)
class TrajectoryResult:
    """Simulated cumulative cost and compaction events over an N-turn session."""

    turns: int
    compaction_triggers: int
    compaction_accepted: int
    compaction_rejected: int
    full_history_cost_usd: float
    compacted_cost_usd: float
    final_context_tokens: int
    max_context_tokens: int

    @property
    def roi_savings_ratio(self) -> float:
        if self.full_history_cost_usd <= 0:
            return 0.0
        return (self.full_history_cost_usd - self.compacted_cost_usd) / self.full_history_cost_usd


# Illustrative published PAYG tariffs (USD / 1M tokens) checked for analytical modeling.
PRESETS: dict[str, ModelTariff] = {
    "deepseek_flash_offpeak": ModelTariff(
        name="DeepSeek-Flash (off-peak, 50x cache)",
        input_per_million=0.15,
        output_per_million=0.60,
        cached_input_per_million=0.003,
    ),
    "deepseek_v4_pro_offpeak": ModelTariff(
        name="DeepSeek-V4-Pro (off-peak, 30x cache)",
        input_per_million=0.66,
        output_per_million=1.98,
        cached_input_per_million=0.022,
    ),
    "minimax_m31_flash": ModelTariff(
        name="MiniMax-M3.1-Flash",
        input_per_million=0.15,
        output_per_million=0.60,
        cached_input_per_million=0.015,
    ),
    "deepseek_v3": ModelTariff(
        name="DeepSeek-V3 (legacy)",
        input_per_million=0.28,
        output_per_million=0.42,
        cached_input_per_million=0.028,
    ),
    "gpt_4_1": ModelTariff(
        name="GPT-4.1",
        input_per_million=2.00,
        output_per_million=8.00,
        cached_input_per_million=0.50,
    ),
    "gpt_4o_mini": ModelTariff(
        name="GPT-4o-mini",
        input_per_million=0.15,
        output_per_million=0.60,
        cached_input_per_million=0.075,
    ),
    "claude_sonnet": ModelTariff(
        name="Claude-Sonnet",
        input_per_million=3.00,
        output_per_million=15.00,
        cached_input_per_million=0.30,
        cache_write_input_per_million=3.75,
    ),
    "gigachat_4_ultra": ModelTariff(
        name="GigaChat-4-Ultra (cold-cache proxy)",
        input_per_million=0.50,
        output_per_million=1.50,
        cached_input_per_million=0.50,
    ),
    "local_zero_api": ModelTariff(
        name="Local-Zero-API (XProvence / Masking)",
        input_per_million=0.0,
        output_per_million=0.0,
        cached_input_per_million=0.0,
    ),
}

FERTILITY_PROFILES: dict[str, float] = {
    "en_baseline": 1.00,
    "ru_adapted_tokenizer": 1.10,
    "ru_o200k": 1.31,
    "ru_minimax": 1.51,
    "ru_global_bpe_high": 1.75,
}


def compute_break_even(scenario: CompactionScenario) -> BreakEvenResult:
    """Compute exact upfront compaction cost, cache invalidation penalty, and K*."""
    f_down = scenario.fertility_multiplier
    f_sum = (
        scenario.summarizer_fertility_multiplier
        if scenario.summarizer_fertility_multiplier is not None
        else f_down
    )

    older_down = scenario.older_tokens_en * f_down
    recent_down = scenario.recent_tokens_en * f_down
    summary_down = older_down * scenario.compression_ratio

    older_sum = scenario.older_tokens_en * f_sum
    summary_sum = older_sum * scenario.compression_ratio

    # Compaction wraps older turns into <transcript> under a distinct system prompt,
    # so the summarizer pays uncached input pricing on the compacted slice.
    sum_in_tokens = scenario.summarizer_overhead_tokens + older_sum
    sum_out_tokens = summary_sum + scenario.reasoning_tokens
    compaction_cost = (
        sum_in_tokens * scenario.summarizer.input_per_million
        + sum_out_tokens * scenario.summarizer.output_per_million
    ) / 1_000_000.0

    if scenario.verify_pass:
        verify_in_tokens = scenario.summarizer_overhead_tokens + older_sum + summary_sum
        verify_out_tokens = scenario.verify_output_tokens * f_sum + scenario.reasoning_tokens
        compaction_cost += (
            verify_in_tokens * scenario.summarizer.input_per_million
            + verify_out_tokens * scenario.summarizer.output_per_million
        ) / 1_000_000.0

    # Rejected compactions (e.g., truncated_response / not_smaller) still bill summarizer tokens;
    # achieving one accepted compaction costs an expected 1 / (1 - rejection_rate) attempts.
    if scenario.rejection_rate > 0.0:
        compaction_cost /= 1.0 - scenario.rejection_rate

    down = scenario.downstream
    if scenario.cache_mode == "cold":
        cache_penalty = 0.0
        per_turn_savings = (older_down - summary_down) * down.input_per_million / 1_000_000.0
    else:
        # Under warm prefix caching, each subsequent turn pays cached_input_per_million
        # on the retained prefix. Mutating the prefix after it was cached invalidates
        # cache entries for both the new summary and the preserved recent tail.
        write_delta = down.effective_cache_write_per_million - down.cached_input_per_million
        if scenario.pre_cache_pruning:
            # Pruning before initial cache write avoids writing (older_down - summary_down).
            first_turn_write_savings = (older_down - summary_down) * max(0.0, write_delta) / 1e6
            cache_penalty = -first_turn_write_savings
        else:
            invalidated_tokens = summary_down + recent_down
            cache_penalty = invalidated_tokens * max(0.0, write_delta) / 1_000_000.0
        per_turn_savings = (older_down - summary_down) * down.cached_input_per_million / 1_000_000.0

    # Keep upfront signed so pre_cache_pruning Turn-0 cache-write savings are never clipped.
    upfront = compaction_cost + cache_penalty
    if upfront <= 0.0:
        k_star = 0.0
    elif per_turn_savings <= 0.0:
        k_star = math.inf
    else:
        k_star = upfront / per_turn_savings
    return BreakEvenResult(
        older_tokens_actual=older_down,
        recent_tokens_actual=recent_down,
        summary_tokens_actual=summary_down,
        compaction_cost_usd=compaction_cost,
        cache_invalidation_penalty_usd=cache_penalty,
        upfront_cost_usd=upfront,
        per_turn_savings_usd=per_turn_savings,
        break_even_turns_k=k_star,
    )


def simulate_session(
    *,
    turns: int,
    tokens_per_turn_en: int,
    trigger_tokens: int,
    keep_recent_turns: int,
    compression_ratio: float,
    summarizer: ModelTariff,
    downstream: ModelTariff,
    fertility_multiplier: float = 1.0,
    summarizer_fertility_multiplier: float | None = None,
    output_tokens_per_turn: int = 200,
    output_fertility_exponent: float = 1.0,
    rejection_rate: float = 0.0,
    min_savings_ratio: float = 0.0,
    cooldown_turns: int = 0,
    cache_mode: str = "warm",
    reasoning_tokens: int = 0,
    summarizer_overhead_tokens: int = 350,
    local_counter_underestimate: float = 1.0,
) -> TrajectoryResult:
    """Simulate cumulative full-history vs compacted cost across a multi-turn session.

    ``local_counter_underestimate`` models trigger lag when a local estimator (e.g.
    English ``chars/4``) undercounts real provider tokens by factor ``> 1.0``.
    ``output_fertility_exponent`` in ``[0, 1]`` allows modeling sub-proportional output
    length on high-fertility languages (arXiv:2612.13913).
    """
    if turns <= 0 or tokens_per_turn_en <= 0 or trigger_tokens <= 0:
        raise ValueError("turns, tokens_per_turn_en, and trigger_tokens must be positive")
    if not (0.0 < compression_ratio < 1.0):
        raise ValueError("compression_ratio must be in (0, 1)")
    if not (0.0 <= min_savings_ratio < 1.0) or cooldown_turns < 0:
        raise ValueError("min_savings_ratio must be in [0, 1) and cooldown_turns >= 0")
    if not (0.0 <= rejection_rate < 1.0):
        raise ValueError("rejection_rate must be in [0, 1)")
    if not (0.0 <= output_fertility_exponent <= 1.0):
        raise ValueError("output_fertility_exponent must be in [0, 1]")
    if cache_mode not in {"warm", "cold"}:
        raise ValueError("cache_mode must be 'warm' or 'cold'")
    if local_counter_underestimate <= 0:
        raise ValueError("local_counter_underestimate must be positive")
    if summarizer_fertility_multiplier is not None and summarizer_fertility_multiplier <= 0:
        raise ValueError("summarizer_fertility_multiplier must be positive")

    turn_tokens = round(tokens_per_turn_en * fertility_multiplier)
    turn_output = round(output_tokens_per_turn * (fertility_multiplier**output_fertility_exponent))
    sum_fertility_scale = (
        summarizer_fertility_multiplier / fertility_multiplier
        if summarizer_fertility_multiplier is not None
        else 1.0
    )

    full_history: list[int] = []
    compact_history: list[int] = []
    full_cost = 0.0
    compact_cost = 0.0
    full_cached_prefix = 0
    compact_cached_prefix = 0
    triggers = accepted = rejected = 0
    cooldown_remaining = 0
    max_compact_ctx = 0

    for _ in range(turns):
        full_history.append(turn_tokens)
        compact_history.append(turn_tokens)

        # Full-history downstream billing
        full_total = sum(full_history)
        full_cost += _downstream_turn_cost(
            full_total, full_cached_prefix, turn_output, downstream, cache_mode
        )
        if cache_mode == "warm":
            full_cached_prefix = full_total

        # Compaction decision on compact_history
        compact_total = sum(compact_history)
        perceived_total = compact_total / local_counter_underestimate
        if (
            perceived_total > trigger_tokens
            and len(compact_history) > keep_recent_turns
            and cooldown_remaining == 0
        ):
            triggers += 1
            split = len(compact_history) - keep_recent_turns
            older_tokens = sum(compact_history[:split])
            recent_slice = compact_history[split:]
            summary_tokens = max(1, round(older_tokens * compression_ratio))

            # Charge summarizer regardless of acceptance/rejection (using its own fertility
            # and expected retry multiplier 1 / (1 - rejection_rate) for truncation waste).
            sum_in = summarizer_overhead_tokens + older_tokens * sum_fertility_scale
            sum_out = summary_tokens * sum_fertility_scale + reasoning_tokens
            attempt_cost = (
                sum_in * summarizer.input_per_million + sum_out * summarizer.output_per_million
            ) / 1_000_000.0
            compact_cost += attempt_cost / (1.0 - rejection_rate)

            candidate_total = summary_tokens + sum(recent_slice)
            savings_ratio = (compact_total - candidate_total) / compact_total
            if candidate_total < compact_total and savings_ratio >= min_savings_ratio:
                accepted += 1
                compact_history = [summary_tokens, *recent_slice]
                compact_cached_prefix = 0  # Prefix mutated -> KV cache invalidated
                cooldown_remaining = cooldown_turns
            else:
                rejected += 1
        elif cooldown_remaining > 0:
            cooldown_remaining -= 1

        final_turn_ctx = sum(compact_history)
        max_compact_ctx = max(max_compact_ctx, final_turn_ctx)
        compact_cost += _downstream_turn_cost(
            final_turn_ctx, compact_cached_prefix, turn_output, downstream, cache_mode
        )
        if cache_mode == "warm":
            compact_cached_prefix = final_turn_ctx

    return TrajectoryResult(
        turns=turns,
        compaction_triggers=triggers,
        compaction_accepted=accepted,
        compaction_rejected=rejected,
        full_history_cost_usd=full_cost,
        compacted_cost_usd=compact_cost,
        final_context_tokens=sum(compact_history),
        max_context_tokens=max_compact_ctx,
    )


def _downstream_turn_cost(
    total_input: int,
    cached_prefix: int,
    output_tokens: int,
    tariff: ModelTariff,
    cache_mode: str,
) -> float:
    if cache_mode == "cold":
        input_cost = total_input * tariff.input_per_million
    else:
        cached = min(total_input, cached_prefix)
        uncached = total_input - cached
        input_cost = (
            cached * tariff.cached_input_per_million
            + uncached * tariff.effective_cache_write_per_million
        )
    return (input_cost + output_tokens * tariff.output_per_million) / 1_000_000.0


def build_reference_report() -> dict[str, object]:
    """Generate the analytical K* reference tables for Stage A / Gate 0."""
    matrix_rows = []
    pairings = [
        (
            "same-model DeepSeek-Flash (off-peak, 50x cache)",
            "deepseek_flash_offpeak",
            "deepseek_flash_offpeak",
            0,
            False,
        ),
        (
            "same-model DeepSeek-V4-Pro (off-peak, 30x cache)",
            "deepseek_v4_pro_offpeak",
            "deepseek_v4_pro_offpeak",
            0,
            False,
        ),
        ("same-model MiniMax-M3.1-Flash", "minimax_m31_flash", "minimax_m31_flash", 40, False),
        ("same-model DeepSeek-V3 (legacy)", "deepseek_v3", "deepseek_v3", 0, False),
        ("same-model GPT-4.1", "gpt_4_1", "gpt_4_1", 0, False),
        ("same-model Claude-Sonnet", "claude_sonnet", "claude_sonnet", 0, False),
        (
            "asymmetric DeepSeek-Flash -> DeepSeek-V4-Pro",
            "deepseek_flash_offpeak",
            "deepseek_v4_pro_offpeak",
            0,
            False,
        ),
        ("asymmetric GPT-4o-mini -> GPT-4.1", "gpt_4o_mini", "gpt_4_1", 0, False),
        ("asymmetric MiniMax -> Claude-Sonnet", "minimax_m31_flash", "claude_sonnet", 40, False),
        ("local $0 extractive -> GPT-4.1 (post-cache)", "local_zero_api", "gpt_4_1", 0, False),
        (
            "local $0 extractive -> Claude-Sonnet (post-cache)",
            "local_zero_api",
            "claude_sonnet",
            0,
            False,
        ),
        (
            "local $0 extractive -> Claude-Sonnet (pre-cache)",
            "local_zero_api",
            "claude_sonnet",
            0,
            True,
        ),
    ]
    for label, sum_key, down_key, reasoning, pre_cache in pairings:
        row: dict[str, object] = {"pairing": label}
        for ratio in (0.25, 0.50, 0.70):
            for cache_mode in ("cold", "warm"):
                res = compute_break_even(
                    CompactionScenario(
                        older_tokens_en=10_000,
                        recent_tokens_en=2_000,
                        compression_ratio=ratio,
                        summarizer=PRESETS[sum_key],
                        downstream=PRESETS[down_key],
                        fertility_multiplier=1.51,
                        reasoning_tokens=reasoning,
                        cache_mode=cache_mode,
                        pre_cache_pruning=pre_cache,
                    )
                )
                row[f"k_{cache_mode}_r{int(ratio * 100)}"] = round(res.break_even_turns_k, 2)
        matrix_rows.append(row)

    fertility_rows = []
    for profile_name, fertility in FERTILITY_PROFILES.items():
        warm = compute_break_even(
            CompactionScenario(
                older_tokens_en=4_000,
                recent_tokens_en=1_000,
                compression_ratio=0.50,
                summarizer=PRESETS["minimax_m31_flash"],
                downstream=PRESETS["minimax_m31_flash"],
                fertility_multiplier=fertility,
                reasoning_tokens=40,
                cache_mode="warm",
            )
        )
        cold = compute_break_even(
            CompactionScenario(
                older_tokens_en=4_000,
                recent_tokens_en=1_000,
                compression_ratio=0.50,
                summarizer=PRESETS["minimax_m31_flash"],
                downstream=PRESETS["minimax_m31_flash"],
                fertility_multiplier=fertility,
                reasoning_tokens=40,
                cache_mode="cold",
            )
        )
        fertility_rows.append(
            {
                "profile": profile_name,
                "fertility": fertility,
                "older_tokens": round(warm.older_tokens_actual),
                "compaction_cost_usd": round(warm.compaction_cost_usd, 6),
                "cache_penalty_usd": round(warm.cache_invalidation_penalty_usd, 6),
                "k_cold": round(cold.break_even_turns_k, 2),
                "k_warm": round(warm.break_even_turns_k, 2),
            }
        )

    thrashing = simulate_session(
        turns=25,
        tokens_per_turn_en=800,
        trigger_tokens=10_000,
        keep_recent_turns=4,
        compression_ratio=0.80,
        summarizer=PRESETS["minimax_m31_flash"],
        downstream=PRESETS["minimax_m31_flash"],
        fertility_multiplier=1.51,
        min_savings_ratio=0.0,
        cooldown_turns=0,
        cache_mode="warm",
    )
    stabilized = simulate_session(
        turns=25,
        tokens_per_turn_en=800,
        trigger_tokens=10_000,
        keep_recent_turns=4,
        compression_ratio=0.30,
        summarizer=PRESETS["gpt_4o_mini"],
        downstream=PRESETS["gpt_4_1"],
        fertility_multiplier=1.51,
        min_savings_ratio=0.25,
        cooldown_turns=6,
        cache_mode="warm",
    )
    # Real cross-lingual ROI mechanisms (equal f_sum==f_down cancels in single-event K*):
    # (1) truncation rejection overhead 1/(1 - TrRej), (2) asymmetric f_sum != f_down,
    # (3) multi-turn trigger/invalidation frequency under a fixed token threshold.
    rejection_rows = []
    for rej in (0.0, 0.25, 0.50, 0.70):
        ds_warm = compute_break_even(
            CompactionScenario(
                older_tokens_en=10_000,
                recent_tokens_en=2_000,
                compression_ratio=0.50,
                summarizer=PRESETS["deepseek_flash_offpeak"],
                downstream=PRESETS["deepseek_flash_offpeak"],
                fertility_multiplier=1.51,
                cache_mode="warm",
                rejection_rate=rej,
            )
        )
        gpt_warm = compute_break_even(
            CompactionScenario(
                older_tokens_en=10_000,
                recent_tokens_en=2_000,
                compression_ratio=0.50,
                summarizer=PRESETS["gpt_4_1"],
                downstream=PRESETS["gpt_4_1"],
                fertility_multiplier=1.51,
                cache_mode="warm",
                rejection_rate=rej,
            )
        )
        rejection_rows.append(
            {
                "rejection_rate": rej,
                "k_warm_deepseek_flash_50x": round(ds_warm.break_even_turns_k, 1),
                "k_warm_gpt_4_1": round(gpt_warm.break_even_turns_k, 1),
            }
        )

    traj_en = simulate_session(
        turns=25,
        tokens_per_turn_en=800,
        trigger_tokens=10_000,
        keep_recent_turns=4,
        compression_ratio=0.35,
        summarizer=PRESETS["deepseek_v4_pro_offpeak"],
        downstream=PRESETS["deepseek_v4_pro_offpeak"],
        fertility_multiplier=1.00,
        output_fertility_exponent=0.5,
        min_savings_ratio=0.20,
        cooldown_turns=4,
        cache_mode="warm",
    )
    traj_ru = simulate_session(
        turns=25,
        tokens_per_turn_en=800,
        trigger_tokens=10_000,
        keep_recent_turns=4,
        compression_ratio=0.35,
        summarizer=PRESETS["deepseek_v4_pro_offpeak"],
        downstream=PRESETS["deepseek_v4_pro_offpeak"],
        fertility_multiplier=1.51,
        output_fertility_exponent=0.5,
        min_savings_ratio=0.20,
        cooldown_turns=4,
        cache_mode="warm",
    )

    return {
        "k_star_matrix_ru_151": matrix_rows,
        "fertility_sensitivity_minimax_4k": fertility_rows,
        "rejection_rate_sensitivity_r50": rejection_rows,
        "trajectory_fixed_threshold_en_vs_ru": {
            "en": {**asdict(traj_en), "roi_savings_ratio": round(traj_en.roi_savings_ratio, 4)},
            "ru": {**asdict(traj_ru), "roi_savings_ratio": round(traj_ru.roi_savings_ratio, 4)},
        },
        "trajectory_thrashing_same_model": {
            **asdict(thrashing),
            "roi_savings_ratio": round(thrashing.roi_savings_ratio, 4),
        },
        "trajectory_stabilized_asymmetric": {
            **asdict(stabilized),
            "roi_savings_ratio": round(stabilized.roi_savings_ratio, 4),
        },
    }


def format_markdown(report: dict[str, object]) -> str:
    lines = [
        "# Prefix-Cache & Cyrillic Fertility Economics (Analytical K* Report)",
        "",
        "Illustrative published PAYG tariffs; RU fertility baseline f=1.51 (L_EN=10k, H_rec=2k).",
        "",
        "## 1. Break-even turns K* (cold / warm cache)",
        "",
        "| Pairing | r=0.25 (cold / warm) | r=0.50 (cold / warm) | r=0.70 (cold / warm) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for row in report["k_star_matrix_ru_151"]:  # type: ignore[attr-defined]
        lines.append(
            f"| {row['pairing']} | {row['k_cold_r25']} / **{row['k_warm_r25']}** | "
            f"{row['k_cold_r50']} / **{row['k_warm_r50']}** | "
            f"{row['k_cold_r70']} / **{row['k_warm_r70']}** |"
        )
    lines += [
        "",
        "## 2. Single-event fertility scaling (equal f_sum==f_down cancels in K*, inflates USD)",
        "",
        "| Profile | f | Older tokens | Compaction USD | Cache penalty USD | K* cold | K* warm |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report["fertility_sensitivity_minimax_4k"]:  # type: ignore[attr-defined]
        lines.append(
            f"| {row['profile']} | {row['fertility']:.2f} | {row['older_tokens']} | "
            f"{row['compaction_cost_usd']:.6f} | {row['cache_penalty_usd']:.6f} | "
            f"{row['k_cold']} | **{row['k_warm']}** |"
        )
    lines += [
        "",
        "## 3. True cross-lingual K* driver: truncation/rejection overhead 1/(1 - TrRej) (r=0.50)",
        "",
        "| TrRej (rejection_rate) | K* warm DeepSeek-Flash (50x) | K* warm GPT-4.1 (4x) |",
        "| ---: | ---: | ---: |",
    ]
    for row in report["rejection_rate_sensitivity_r50"]:  # type: ignore[attr-defined]
        lines.append(
            f"| {row['rejection_rate']:.0%} | **{row['k_warm_deepseek_flash_50x']}** | "
            f"**{row['k_warm_gpt_4_1']}** |"
        )
    t_en_ru = report["trajectory_fixed_threshold_en_vs_ru"]
    t_en = t_en_ru["en"]  # type: ignore[index]
    t_ru = t_en_ru["ru"]  # type: ignore[index]
    t_bad = report["trajectory_thrashing_same_model"]
    t_good = report["trajectory_stabilized_asymmetric"]
    lines += [
        "",
        "## 4. Multi-turn trajectory simulations (fixed threshold RU vs EN; thrashing vs stable)",
        "",
        (
            "- **Fixed threshold 10k (DeepSeek-V4-Pro 30x cache, 25 turns, r=0.35):** "
            f"EN triggers={t_en['compaction_triggers']} (ROI={t_en['roi_savings_ratio']:.1%}) vs "
            f"RU (f=1.51) triggers={t_ru['compaction_triggers']} "
            f"(ROI={t_ru['roi_savings_ratio']:.1%})."
        ),
        (
            "- **Thrashing same-model (r=0.80, no hysteresis):** "
            f"triggers={t_bad['compaction_triggers']}, "
            f"full=${t_bad['full_history_cost_usd']:.5f} vs "
            f"compacted=${t_bad['compacted_cost_usd']:.5f} "
            f"(ROI={t_bad['roi_savings_ratio']:.1%})."
        ),
        (
            "- **Stabilized asymmetric GPT-4o-mini -> GPT-4.1 "
            "(r=0.30, min_savings=25%, cooldown=6):** "
            f"triggers={t_good['compaction_triggers']}, "
            f"full=${t_good['full_history_cost_usd']:.5f} vs "
            f"compacted=${t_good['compacted_cost_usd']:.5f} "
            f"(ROI={t_good['roi_savings_ratio']:.1%})."
        ),
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=("markdown", "json"), default="markdown")
    args = parser.parse_args(argv)
    report = build_reference_report()
    if args.format == "json":
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(format_markdown(report), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
