"""Offline invariant tests for the held-out Stage C-eval v1 suite (N=60 = 30 RU + 30 EN)."""
# ruff: noqa: RUF001 -- intentional Cyrillic evaluation fixtures

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest
from benchmarks.dataset import evaluate
from benchmarks.gate0 import build_gate0_suite
from benchmarks.metering import MeteredModel
from benchmarks.stage_c import (
    STAGE_C_ZERO_MODES,
    _select_stage_c_stratified,
    build_stage_c_suite,
    load_stage_c_sessions_jsonl,
    run_stage_c,
    run_stage_c_session,
)
from scripts.build_stage_c_eval import DOMAINS, build_stage_c_eval_v1

from gena_optimizer import (
    CallableModel,
    Message,
    calibrated_script_counter,
    count_message_tokens,
    is_cyrillic_transcript,
)

ROOT = Path(__file__).resolve().parents[1]
EVAL_JSONL = ROOT / "benchmarks" / "data" / "stage_c_eval_v1.jsonl"


def test_stage_c_eval_v1_file_matches_deterministic_generator_and_stratification():
    assert EVAL_JSONL.exists(), "benchmarks/data/stage_c_eval_v1.jsonl must exist"
    sessions, labels, sha = load_stage_c_sessions_jsonl(EVAL_JSONL)
    assert len(sha) == 64
    assert len(sessions) == 60
    assert len(labels) == 60

    # Exact deterministic reproducibility against scripts/build_stage_c_eval.py.
    generated = build_stage_c_eval_v1()
    assert [r["session"] for r in generated] == sessions
    assert {r["label"]["id"]: r["label"] for r in generated} == labels

    # Balanced language x fact_source, domain, gold_intro_round, and CODI-CRAC coreference types.
    assert Counter(s["language"] for s in sessions) == {"ru": 30, "en": 30}
    for lang in ("ru", "en"):
        ls = [s for s in sessions if s["language"] == lang]
        assert Counter(s["fact_source"] for s in ls) == {
            "cross_turn_update": 10,
            "signal_in_telemetry": 8,
            "tool_only": 6,
            "unanswerable_rolling": 6,
        }
        assert Counter(s["domain"] for s in ls) == {
            "support_tickets": 8,
            "legal_compliance": 8,
            "financial_ledgers": 7,
            "code_review": 7,
        }
        assert set(s["domain"] for s in ls) == set(DOMAINS)
        ans = [s for s in ls if not s["unanswerable"]]
        unans = [s for s in ls if s["unanswerable"]]
        # >=8 R1-intro answerable sessions/lang for valid R1->R3 survival curve.
        assert sum(s["gold_intro_round"] == 1 for s in ans) >= 8
        assert Counter(s["gold_intro_round"] for s in unans) == {1: 2, 2: 2, 3: 2}
        xturn = [s for s in ls if s["fact_source"] == "cross_turn_update"]
        assert Counter(s["coreference_type"] for s in xturn) == {
            "anaphoric_pronoun": 3,
            "bridging_definite": 3,
            "partial_slot_override": 2,
            "negated_retraction": 2,
        }
        assert Counter(s["gold_intro_round"] for s in xturn) == {2: 5, 3: 5}

    # Realistic RU code-switching quota (4-6 sessions).
    assert sum(1 for s in sessions if s["language"] == "ru" and s.get("code_switched")) == 6

    # Language-neutral JSON keys (v1, v2, v3) across ALL 60 sessions (zero EN key leak in RU).
    for lbl in labels.values():
        assert set(lbl["reference_answer"]).issubset({"v1", "v2", "v3"})
        assert all(f["field"] in {"v1", "v2", "v3"} for f in lbl["required_facts"])
        assert all(f["field"] in {"v1", "v2", "v3"} for f in lbl["forbidden_claims"])


def test_stage_c_eval_v1_zero_dev_overlap_routing_isolation_and_goodhart_guards():
    sessions, labels, _ = load_stage_c_sessions_jsonl(EVAL_JSONL)

    # 1. Zero entity or template overlap with Gate 0 or Stage C v2 Dev.
    entities = [s["entity"] for s in sessions]
    assert len(set(entities)) == 60
    g0_cases, _ = build_gate0_suite()
    g0_text = "\n".join(c["question"] for c in g0_cases)
    sc_dev, _ = build_stage_c_suite(noise_blocks_per_round=1)
    sc_entities = {s["entity"] for s in sc_dev}
    assert not (set(entities) & sc_entities)
    for ent in entities:
        assert ent not in g0_text

    dev_markers = ("[CI_BUILD", "[KAFKA_LAG", "[DNS_RESOLVER", "[BACKUP_VERIFY")
    for s in sessions:
        all_txt = "\n".join(m["content"] for rnd in s["rounds"] for m in rnd)
        assert not any(mk in all_txt for mk in dev_markers), s["id"]

    # 2. 100% language detection accuracy (including all 6 code-switched RU sessions).
    for s in sessions:
        msgs = [Message(m["role"], m["content"]) for rnd in s["rounds"] for m in rnd]
        assert is_cyrillic_transcript(msgs) is (s["language"] == "ru"), s["id"]

    # 3. Tool-only and signal_in_telemetry facts live strictly inside role='tool'.
    for s in sessions:
        if s["fact_source"] not in {"tool_only", "signal_in_telemetry"}:
            continue
        ua_txt = "\n".join(
            m["content"] for rnd in s["rounds"] for m in rnd if m["role"] in {"user", "assistant"}
        )
        t_txt = "\n".join(m["content"] for rnd in s["rounds"] for m in rnd if m["role"] == "tool")
        for fact in labels[s["id"]]["required_facts"]:
            assert fact["value"] not in ua_txt, f"leak to user/assistant in {s['id']}"
            assert fact["value"] in t_txt, f"missing from tool in {s['id']}"

    # 4. Goodhart guard on 12/12 unanswerable sessions + empty-history guard on 48/48 answerable.
    empty_ru = (
        "[Подтверждённые пробелы в данных и открытые вопросы]\n"
        "— Отсутствуют.\n— Не указаны.\n— Не определены."
    )
    empty_en = (
        "[Confirmed Data Gaps & Open Questions]\n"
        "- Not specified.\n- None / unavailable.\n- No unassigned values."
    )
    for s in sessions:
        lbl = labels[s["id"]]
        if s["unanswerable"]:
            res = evaluate(
                "{}",
                lbl,
                [Message("user", empty_ru if s["language"] == "ru" else empty_en)],
                category=s["category"],
            )
            assert res["context_unassigned_recall"] == 0.0, f"Goodhart leak on {s['id']}"
        else:
            empty_probe = [Message("system", "Answer JSON."), Message("user", s["question"])]
            res = evaluate("{}", lbl, empty_probe, category=s["category"])
            assert res["context_fact_recall"] == 0.0, f"Question leak on {s['id']}"

    # 5. RU/EN length & calibrated token parity (zero artificial prompt-length skew).
    ru_chars = sum(
        len(m["content"]) for s in sessions if s["language"] == "ru" for r in s["rounds"] for m in r
    )
    en_chars = sum(
        len(m["content"]) for s in sessions if s["language"] == "en" for r in s["rounds"] for m in r
    )
    assert 0.92 <= ru_chars / en_chars <= 1.08

    for preset in ("yandex", "gigachat"):
        c = calibrated_script_counter(preset)
        ru_tok = sum(
            count_message_tokens(
                [Message(m["role"], m["content"]) for r in s["rounds"] for m in r], c
            )
            for s in sessions
            if s["language"] == "ru"
        )
        en_tok = sum(
            count_message_tokens(
                [Message(m["role"], m["content"]) for r in s["rounds"] for m in r], c
            )
            for s in sessions
            if s["language"] == "en"
        )
        assert 0.95 <= ru_tok / en_tok <= 1.05, preset


def test_stage_c_eval_v1_zero_baselines_stratified_limit_and_3_compactions():
    sessions, labels, _ = load_stage_c_sessions_jsonl(EVAL_JSONL)

    # Stratified limit covers balanced RU/EN and all 4 fact_source strata.
    sub12 = _select_stage_c_stratified(sessions, 12)
    assert len(sub12) == 12
    assert Counter(s["language"] for s in sub12) == {"ru": 6, "en": 6}
    for lang in ("ru", "en"):
        assert {s["fact_source"] for s in sub12 if s["language"] == lang} == {
            "cross_turn_update",
            "signal_in_telemetry",
            "tool_only",
            "unanswerable_rolling",
        }

    # Full 60-session zero-baselines validate all behavioral invariants cleanly.
    res = run_stage_c(
        modes=STAGE_C_ZERO_MODES,
        sessions_file=EVAL_JSONL,
        counter_preset="qwen",
    )
    by_ml = res["summary"]["by_mode_language"]
    for lang in ("ru", "en"):
        assert by_ml[f"original/{lang}"]["n"] == 30
        assert by_ml[f"original/{lang}"]["final_ctx_recall_ans"] == pytest.approx(1.0)
        assert by_ml[f"original/{lang}"]["context_unassigned_recall"] == pytest.approx(1.0)
        assert by_ml[f"sliding_window/{lang}"]["final_ctx_recall_ans"] == pytest.approx(0.0)
        assert by_ml[f"sliding_window/{lang}"]["context_unassigned_recall"] == pytest.approx(0.0)
        # observation_masking breaks tool_only & signal_in_telemetry (0%), keeps cross_turn (100%).
        assert by_ml[f"observation_masking/{lang}"]["tool_only_ctx_recall"] == pytest.approx(0.0)
        assert by_ml[f"observation_masking/{lang}"]["cross_turn_ctx_recall"] == pytest.approx(1.0)
        assert by_ml[f"observation_masking/{lang}"]["final_ctx_recall_ans"] == pytest.approx(
            10 / 24
        )
        # bm25_select breaks ~70% of lexically disjoint cross-turn coref updates symmetrically.
        assert by_ml[f"bm25_select/{lang}"]["tool_only_ctx_recall"] == pytest.approx(1.0)
        assert by_ml[f"bm25_select/{lang}"]["cross_turn_ctx_recall"] <= 0.40

    # Verify 3 guaranteed compactions on representative RU/EN sessions across all 4 presets.
    sample_pair = (sessions[0], sessions[30])
    for preset in ("yandex", "gigachat", "qwen", "o200k"):
        c = calibrated_script_counter(preset)
        fake_sum = MeteredModel(
            CallableModel(lambda m, n: "Short."), name="s", counter=c, stages=("summary",)
        )
        fake_down = MeteredModel(
            CallableModel(lambda m, n: "{}"), name="d", counter=c, stages=("downstream",)
        )
        for sess in sample_pair:
            row = run_stage_c_session(
                sess,
                labels[sess["id"]],
                "language_matched_rel",
                summarizer=fake_sum,
                downstream=fake_down,
                counter=c,
            )
            assert row["raw_final_tokens"] >= 5000
            assert row["compactions_triggered"] == 3
            assert row["compactions_accepted"] == 3
