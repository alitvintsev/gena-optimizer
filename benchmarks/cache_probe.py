"""P2.4 Live prefix-cache K* probe (K = 1..20 follow-up turns, RU vs EN).

Empirically measures real provider ``cached_input_tokens`` / ``prompt_cache_hit_tokens``
before and after a compaction event on warm cloud sessions (e.g., DeepSeek-Flash off-peak
50x prefix cache), comparing cumulative billed USD of ``warm_uncompacted`` vs
``warm_compacted`` directly against the analytical predictions of ``benchmarks/economics.py``.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from gena_optimizer import (
    Compactor,
    Message,
    OpenAICompatibleModel,
    calibrated_script_counter,
    count_message_tokens,
)
from gena_optimizer.tokens import TokenCounter

from .cloud_adapter import CLOUD_MODEL_PRICES, build_cloud_model
from .economics import PRESETS, CompactionScenario, compute_break_even
from .metering import MeteredModel, UsageTransport, cost_for_usage


class PrefixCacheMockTransport:
    """Deterministic prefix-cache simulator for offline testing of K* probe accounting."""

    def __init__(self, counter: TokenCounter) -> None:
        self._counter = counter
        self._cached_prefixes: list[str] = []

    def __call__(
        self, url: str, headers: Mapping[str, str], body: Mapping[str, Any], timeout: float
    ) -> dict[str, Any]:
        msgs = body.get("messages", [])
        serialized = "\n".join(f"{m.get('role')}:{m.get('content')}" for m in msgs)
        total_in = max(1, self._counter(serialized))
        best_hit = 0
        for prev in self._cached_prefixes:
            if serialized.startswith(prev):
                best_hit = max(best_hit, min(total_in, self._counter(prev)))
        self._cached_prefixes.append(serialized)
        is_sum = "transcript" in serialized.lower() or "сводк" in serialized.lower()
        reply = "Краткая сводка состояния и фактов." if is_sum else "Подтверждаю, учёл шаг."
        out_tok = max(8, self._counter(reply))
        return {
            "model": body.get("model", "mock-cache"),
            "choices": [{"finish_reason": "stop", "message": {"content": reply}}],
            "usage": {
                "prompt_tokens": total_in,
                "completion_tokens": out_tok,
                "prompt_cache_hit_tokens": best_hit,
                "prompt_cache_miss_tokens": total_in - best_hit,
            },
        }


def build_probe_sessions(
    *,
    n_per_lang: int = 3,
    seed_turns: int = 12,
    followup_k: int = 20,
) -> list[dict[str, Any]]:
    """Build 6 length-matched RU/EN warm-prefix sessions (3 RU + 3 EN) for K=1..20 probing."""
    sessions: list[dict[str, Any]] = []
    for lang in ("ru", "en"):
        for idx in range(1, n_per_lang + 1):
            if lang == "ru":
                sys_p = f"Ты технический ассистент контура Проба-{idx}. Отвечай кратко."
                prefix = [
                    {
                        "role": "user" if t % 2 == 0 else "assistant",
                        "content": (
                            f"[Проба-{idx} шаг {t}] Зафиксирован параметр узла {t * 17} мс, "
                            f"квота {400 + t * 25} запросов/мин, проверка стабильности пройдена. "
                            * 5
                        ),
                    }
                    for t in range(1, seed_turns + 1)
                ]
                followups = [
                    (
                        f"Уточнение #{k} по Проба-{idx}: подтверди статус "
                        "последнего шага одним предложением."
                    )
                    for k in range(1, followup_k + 1)
                ]
            else:
                sys_p = f"You are a technical assistant for Probe-{idx}. Reply concisely."
                prefix = [
                    {
                        "role": "user" if t % 2 == 0 else "assistant",
                        "content": (
                            f"[Probe-{idx} step {t}] Recorded node metric {t * 17} ms, "
                            f"quota {400 + t * 25} req/min, stability check completed cleanly. " * 5
                        ),
                    }
                    for t in range(1, seed_turns + 1)
                ]
                followups = [
                    (
                        f"Follow-up #{k} for Probe-{idx}: confirm the latest "
                        "step status in one sentence."
                    )
                    for k in range(1, followup_k + 1)
                ]
            sessions.append(
                {
                    "id": f"cache-probe-{lang}-{idx}",
                    "language": lang,
                    "system": sys_p,
                    "prefix_turns": prefix,
                    "followups": followups,
                }
            )
    return sessions


def run_cache_probe_session(
    probe: dict[str, Any],
    *,
    summarizer: MeteredModel,
    downstream: MeteredModel,
    counter: TokenCounter,
    prices: dict[str, float],
    keep_recent: int = 2,
    answer_max_tokens: int = 48,
    summary_max_tokens: int = 256,
) -> dict[str, Any]:
    """Run paired warm_uncompacted vs warm_compacted trajectories over K follow-up turns."""
    base_msgs = [
        Message("system", probe["system"]),
        *(Message(m["role"], m["content"]) for m in probe["prefix_turns"]),
    ]
    followups: list[str] = list(probe["followups"])

    # 1. Warm uncompacted trajectory (prefix warms at Turn 1, hits cache on Turns 2..K).
    downstream.reset()
    uncomp_hist = list(base_msgs)
    uncomp_turns: list[dict[str, Any]] = []
    uncomp_cum_usd = 0.0
    for k_idx, q in enumerate(followups, 1):
        uncomp_hist.append(Message("user", q))
        reply = downstream.complete(uncomp_hist, max_tokens=answer_max_tokens)
        uncomp_hist.append(Message("assistant", reply))
        rec = downstream.records[-1]
        usd = cost_for_usage(rec.get("usage"), prices) or 0.0
        uncomp_cum_usd += usd
        usage = rec.get("usage") or {}
        in_tok = int(usage.get("input_tokens", 0))
        hit_tok = int(usage.get("cached_input_tokens", 0))
        uncomp_turns.append(
            {
                "k": k_idx,
                "input_tokens": in_tok,
                "cached_input_tokens": hit_tok,
                "cache_hit_ratio": hit_tok / in_tok if in_tok else 0.0,
                "turn_cost_usd": usd,
                "cumulative_cost_usd": uncomp_cum_usd,
            }
        )

    # 2. Warm compacted trajectory: prime prefix cache on Turn 0, then compact and run K turns.
    #    Use a distinct system tag so the two arms never share provider cache entries.
    comp_base = [
        Message("system", probe["system"] + " [arm=compacted]"),
        *(Message(m["role"], m["content"]) for m in probe["prefix_turns"]),
    ]
    summarizer.reset()
    downstream.reset()
    # Warm the uncompacted prefix once before compacting (simulating a warm active session).
    _ = downstream.complete(
        [*comp_base, Message("user", "Acknowledge warm context.")], max_tokens=16
    )

    compactor = Compactor(
        summarizer,
        trigger_tokens=1,
        keep_recent=keep_recent,
        language_matched=True,
        summary_max_tokens=summary_max_tokens,
        target_summary_tokens=min(160, summary_max_tokens // 2),
        token_counter=counter,
    )
    comp_res = compactor.run(comp_base)
    comp_cost_usd = sum(cost_for_usage(r.get("usage"), prices) or 0.0 for r in summarizer.records)
    comp_hist = list(comp_res.messages)

    comp_turns: list[dict[str, Any]] = []
    comp_cum_usd = comp_cost_usd
    empirical_k_star: int | None = None
    for k_idx, q in enumerate(followups, 1):
        comp_hist.append(Message("user", q))
        reply = downstream.complete(comp_hist, max_tokens=answer_max_tokens)
        comp_hist.append(Message("assistant", reply))
        rec = downstream.records[-1]
        usd = cost_for_usage(rec.get("usage"), prices) or 0.0
        comp_cum_usd += usd
        usage = rec.get("usage") or {}
        in_tok = int(usage.get("input_tokens", 0))
        hit_tok = int(usage.get("cached_input_tokens", 0))
        if (
            empirical_k_star is None
            and comp_cum_usd <= uncomp_turns[k_idx - 1]["cumulative_cost_usd"]
        ):
            empirical_k_star = k_idx
        comp_turns.append(
            {
                "k": k_idx,
                "input_tokens": in_tok,
                "cached_input_tokens": hit_tok,
                "cache_hit_ratio": hit_tok / in_tok if in_tok else 0.0,
                "turn_cost_usd": usd,
                "cumulative_cost_usd": comp_cum_usd,
            }
        )

    older_tok = max(1, count_message_tokens(comp_base[1:-keep_recent], counter))
    recent_tok = max(1, count_message_tokens(comp_base[-keep_recent:], counter))
    sum_tok = max(1, count_message_tokens(comp_res.messages[1:-keep_recent], counter))
    ratio = min(0.95, max(0.05, sum_tok / older_tok))
    tariff = PRESETS.get("deepseek_flash_offpeak")
    analytical_k = (
        compute_break_even(
            CompactionScenario(
                older_tokens_en=older_tok,
                recent_tokens_en=recent_tok,
                compression_ratio=ratio,
                summarizer=tariff,
                downstream=tariff,
                cache_mode="warm",
            )
        ).break_even_turns_k
        if tariff is not None
        else None
    )
    return {
        "id": probe["id"],
        "language": probe["language"],
        "compaction_status": comp_res.status,
        "compaction_reason": comp_res.reason,
        "compaction_cost_usd": comp_cost_usd,
        "empirical_break_even_k": empirical_k_star,
        "analytical_k_star_reference": round(analytical_k, 2) if analytical_k is not None else None,
        "uncompacted_final_usd": uncomp_cum_usd,
        "compacted_final_usd": comp_cum_usd,
        "net_savings_at_k_usd": uncomp_cum_usd - comp_cum_usd,
        "uncompacted_turns": uncomp_turns,
        "compacted_turns": comp_turns,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("offline-sim", "live-cloud"))
    parser.add_argument("--provider", choices=("openai", "deepseek"), default="deepseek")
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--n-per-lang", type=int, default=3)
    parser.add_argument("--followup-k", type=int, default=20)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    counter = calibrated_script_counter("qwen")
    probes = build_probe_sessions(n_per_lang=args.n_per_lang, followup_k=args.followup_k)
    prices = CLOUD_MODEL_PRICES.get(args.model, CLOUD_MODEL_PRICES["deepseek-flash"])

    if args.command == "offline-sim":
        mock_tr = PrefixCacheMockTransport(counter)
        u_sum = UsageTransport("openai", transport=mock_tr)
        u_down = UsageTransport("openai", transport=mock_tr)
        summarizer = MeteredModel(
            OpenAICompatibleModel(model=args.model, api_key="mock", transport=u_sum),
            name=args.model,
            counter=counter,
            prices=prices,
            transport=u_sum,
            stages=("summary",),
        )
        downstream = MeteredModel(
            OpenAICompatibleModel(model=args.model, api_key="mock", transport=u_down),
            name=args.model,
            counter=counter,
            prices=prices,
            transport=u_down,
            stages=("downstream",),
        )
    else:
        summarizer = build_cloud_model(
            args.provider, args.model, counter=counter, stages=("summary",), prices=prices
        )
        downstream = build_cloud_model(
            args.provider, args.model, counter=counter, stages=("downstream",), prices=prices
        )

    rows = [
        run_cache_probe_session(
            p, summarizer=summarizer, downstream=downstream, counter=counter, prices=prices
        )
        for p in probes
    ]
    report = {
        "command": args.command,
        "model": args.model,
        "followup_k": args.followup_k,
        "sessions": [
            {k: v for k, v in r.items() if k not in {"uncompacted_turns", "compacted_turns"}}
            for r in rows
        ],
    }
    if args.output is not None:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "probe_results.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (args.output / "probe_summary.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
