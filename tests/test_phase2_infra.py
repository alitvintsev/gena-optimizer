"""Offline unit tests for Phase 2 infrastructure: WildChat-1M, RUMBA 128k, and live K* probe."""

from __future__ import annotations

import csv
import json

import pytest
from benchmarks.cache_probe import (
    PrefixCacheMockTransport,
    build_probe_sessions,
    run_cache_probe_session,
)
from benchmarks.cache_probe import main as cache_probe_main
from benchmarks.cloud_adapter import CLOUD_MODEL_PRICES
from benchmarks.metering import MeteredModel, UsageTransport
from benchmarks.rumba_eval import (
    export_rumba_human_calibration_csv,
    infer_model_family,
    judge_rumba_answer,
    load_rumba_jsonl,
    run_rumba_eval,
    run_rumba_item,
    select_rumba_unique_dialogues,
)
from benchmarks.rumba_eval import main as rumba_main
from benchmarks.wildchat_eval import (
    extract_wildchat_dialogue,
    pair_match_ru_en,
    run_wildchat_eval,
)
from benchmarks.wildchat_eval import main as wildchat_main

from gena_optimizer import (
    COMPACT_EN_STRUCTURED_INSTRUCTIONS,
    CallableModel,
    OpenAICompatibleModel,
    TruncatedResponseError,
    calibrated_script_counter,
)


def test_wildchat_filter_pair_matching_drift_and_resume(tmp_path):
    # 1. Filtering rejects toxic, short, or script-mismatched dialogues.
    ru_turns = [
        {
            "role": "user" if i % 2 == 0 else "assistant",
            "content": f"Шаг {i}: обсуждаем архитектуру распределённого хранилища. " * 14,
        }
        for i in range(8)
    ]
    en_turns = [
        {
            "role": "user" if i % 2 == 0 else "assistant",
            "content": f"Turn {i}: discussing distributed storage architecture design. " * 14,
        }
        for i in range(8)
    ]
    assert (
        extract_wildchat_dialogue({"language": "Russian", "toxic": True, "conversation": ru_turns})
        is None
    )
    assert (
        extract_wildchat_dialogue({"language": "Russian", "conversation": en_turns}) is None
    )  # wrong script!
    ok_ru = extract_wildchat_dialogue(
        {"id": "ru-1", "language": "Russian", "conversation": ru_turns}
    )
    ok_en = extract_wildchat_dialogue(
        {"id": "en-1", "language": "English", "conversation": en_turns}
    )
    assert ok_ru is not None and ok_en is not None

    # 2. Greedy 1:1 length pairing respects max_char_ratio_diff.
    paired = pair_match_ru_en([ok_ru], [ok_en], n_per_lang=1, max_char_ratio_diff=0.20)
    assert [p["language"] for p in paired] == ["ru", "en"]
    with pytest.raises(ValueError, match="only matched"):
        pair_match_ru_en([ok_ru], [ok_en], n_per_lang=2)

    # 3. Pass-1 eval tracks prose-only EN drift on both accepted & partial truncated summaries.
    counter = calibrated_script_counter("qwen")
    calls = {"n": 0}

    def _sum_with_drift_and_trunc(messages, max_tokens):
        calls["n"] += 1
        if messages[0].content == COMPACT_EN_STRUCTURED_INSTRUCTIONS:
            return "Summary of the conversation: the team agreed on the updated design."
        if calls["n"] == 3:
            raise TruncatedResponseError(
                "cut", partial_text="The system summary was interrupted during processing."
            )
        return "Краткая русская сводка по архитектуре."

    out_dir = tmp_path / "wc_out"
    res = run_wildchat_eval(
        paired,
        summarizer=MeteredModel(
            CallableModel(_sum_with_drift_and_trunc),
            name="mock-wc",
            counter=counter,
            stages=("summary",),
        ),
        counter=counter,
        counter_preset="qwen",
        trigger_tokens=400,
        output=out_dir,
    )
    by_ml = res["summary"]["by_mode_language"]
    assert by_ml["en_struct_rel/ru"]["prose_drift_accepted"] >= 1
    assert by_ml["language_matched_rel/ru"]["prose_drift_accepted"] == 0
    assert (out_dir / "checkpoint_meta.json").exists()

    # Resume runs zero redundant calls and rejects mismatched trigger_tokens.
    before_resume = calls["n"]
    run_wildchat_eval(
        paired,
        summarizer=MeteredModel(
            CallableModel(_sum_with_drift_and_trunc),
            name="mock-wc",
            counter=counter,
            stages=("summary",),
        ),
        counter=counter,
        counter_preset="qwen",
        trigger_tokens=400,
        output=out_dir,
        resume=True,
    )
    assert calls["n"] == before_resume
    with pytest.raises(ValueError, match=r"checkpoint_meta\.json mismatch"):
        run_wildchat_eval(
            paired,
            summarizer=MeteredModel(
                CallableModel(_sum_with_drift_and_trunc),
                name="mock-wc",
                counter=counter,
                stages=("summary",),
            ),
            counter=counter,
            counter_preset="qwen",
            trigger_tokens=999,
            output=out_dir,
            resume=True,
        )
    assert wildchat_main(["smoke"]) == 0


def test_rumba_unique_dialogues_external_judge_and_blind_human_export(tmp_path):
    # 1. Strictly 1 question per unique dialogue + balanced task_type selection.
    raw = []
    for lang in ("ru", "en"):
        for d in range(1, 5):
            tasks = ("UpdatingInfo", "StaticUser", "DeleteInfo", "Abstention")
            for t_idx, task in enumerate(tasks):
                raw.append(
                    {
                        "id": f"r-{lang}-{d}-{t_idx}",
                        "dialogue_id": f"dlg-{d}",
                        "language": lang,
                        "task_type": task,
                        "turns": [
                            {"role": "user", "content": f"Dialogue {d} turn 1 " * 20},
                            {"role": "assistant", "content": f"Ack {d} " * 20},
                            {"role": "user", "content": f"Dialogue {d} turn 2 " * 20},
                            {"role": "assistant", "content": f"Ack 2 {d} " * 20},
                        ],
                        "question": f"Q {d}-{t_idx}?",
                        "gold_answer": f"A {d}-{t_idx}",
                    }
                )
    picked = select_rumba_unique_dialogues(raw, n_per_lang=4, seed=42)
    assert len(picked) == 8
    # Strictly unique dialogue_ids per language!
    assert len({p["dialogue_id"] for p in picked if p["language"] == "ru"}) == 4
    assert len({p["dialogue_id"] for p in picked if p["language"] == "en"}) == 4

    # load_rumba_jsonl refuses duplicate dialogue_ids.
    dup_file = tmp_path / "dup.jsonl"
    dup_file.write_text(
        json.dumps(picked[0]) + "\n" + json.dumps({**picked[0], "id": "dup-q"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate dialogue_id"):
        load_rumba_jsonl(dup_file)

    # 2. Self-family judge is prohibited by default; external-family judge succeeds.
    assert infer_model_family("gpt-4o-mini") == "openai"
    assert infer_model_family("DeepSeek-V4-Pro") == "deepseek"
    assert infer_model_family("GigaChat-Max") == "gigachat"

    counter = calibrated_script_counter("o200k")
    same_judge = MeteredModel(
        CallableModel(lambda m, n: '{"verdict": "correct", "reason": "ok"}'),
        name="gpt-4.1",
        counter=counter,
        stages=("judge",),
    )
    with pytest.raises(ValueError, match="self-family judge prohibited"):
        judge_rumba_answer(
            question="Q?",
            gold_answer="A",
            candidate_answer="A",
            task_type="StaticUser",
            judge=same_judge,
            target_model_name="gpt-4o-mini",
        )

    ext_judge = MeteredModel(
        CallableModel(lambda m, n: '{"verdict": "correct", "reason": "matches"}'),
        name="deepseek-v4-pro",
        counter=counter,
        stages=("judge",),
    )
    jres = judge_rumba_answer(
        question="Q?",
        gold_answer="A",
        candidate_answer="A",
        task_type="StaticUser",
        judge=ext_judge,
        target_model_name="gpt-4o-mini",
    )
    assert jres["judge_valid"] is True and jres["judge_correct"] is True

    # 3. Masking modes are explicitly rejected for RUMBA (0 tool turns).
    dummy_down = MeteredModel(
        CallableModel(lambda m, n: "A"), name="gpt-4o-mini", counter=counter, stages=("downstream",)
    )
    with pytest.raises(ValueError, match="unsupported RUMBA mode"):
        run_rumba_item(
            picked[0],
            "mask_compact_rel",
            summarizer=None,
            downstream=dummy_down,
            judge=None,
            counter=counter,
        )

    # 4. Blind human calibration CSV omits model/mode/judge_verdict completely.
    out_dir = tmp_path / "rumba_run"
    run_rumba_eval(
        picked[:2],
        modes=("original", "language_matched_rel"),
        summarizer=MeteredModel(
            CallableModel(lambda m, n: "Сводка / Summary."),
            name="gpt-4o-mini",
            counter=counter,
            stages=("summary",),
        ),
        downstream=dummy_down,
        judge=ext_judge,
        counter=counter,
        trigger_tokens=50,
        keep_recent=2,
        output=out_dir,
    )
    saved_rows = [
        json.loads(line)
        for line in (out_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    csv_path, key_path = export_rumba_human_calibration_csv(
        saved_rows, tmp_path / "blind_cal.csv", n_total=4
    )
    with csv_path.open(encoding="utf-8") as f:
        headers = next(csv.reader(f))
    assert "mode" not in headers
    assert "downstream_model" not in headers
    assert "judge_correct" not in headers
    assert len(json.loads(key_path.read_text(encoding="utf-8"))) >= 2
    assert rumba_main(["smoke"]) == 0


def test_cache_probe_prefix_invalidation_and_deepseek_50x_economics(tmp_path):
    counter = calibrated_script_counter("qwen")
    prices = CLOUD_MODEL_PRICES["deepseek-flash"]
    mock_tr = PrefixCacheMockTransport(counter)
    u_sum = UsageTransport("openai", transport=mock_tr)
    u_down = UsageTransport("openai", transport=mock_tr)
    summarizer = MeteredModel(
        OpenAICompatibleModel(model="deepseek-flash", api_key="mock", transport=u_sum),
        name="deepseek-flash",
        counter=counter,
        prices=prices,
        transport=u_sum,
        stages=("summary",),
    )
    downstream = MeteredModel(
        OpenAICompatibleModel(model="deepseek-flash", api_key="mock", transport=u_down),
        name="deepseek-flash",
        counter=counter,
        prices=prices,
        transport=u_down,
        stages=("downstream",),
    )
    probes = build_probe_sessions(n_per_lang=1, seed_turns=10, followup_k=10)
    assert len(probes) == 2

    res = run_cache_probe_session(
        probes[0],
        summarizer=summarizer,
        downstream=downstream,
        counter=counter,
        prices=prices,
    )
    assert res["compaction_status"] == "accepted"
    # Warm uncompacted hits cache from turn 2 onward; compacted invalidates cache at turn 1!
    assert res["uncompacted_turns"][0]["cache_hit_ratio"] == 0.0
    assert res["uncompacted_turns"][1]["cache_hit_ratio"] > 0.80
    assert res["compacted_turns"][0]["cache_hit_ratio"] == 0.0
    assert res["compacted_turns"][1]["cache_hit_ratio"] > 0.65
    # Under 50x DeepSeek-Flash cache discount, 10 turns is well below K* -> negative net savings.
    assert res["compacted_final_usd"] > res["uncompacted_final_usd"]
    assert res["empirical_break_even_k"] is None

    # CLI offline-sim writes probe_results.json and probe_summary.json cleanly.
    out_dir = tmp_path / "probe_out"
    assert (
        cache_probe_main(
            ["offline-sim", "--n-per-lang", "1", "--followup-k", "5", "--output", str(out_dir)]
        )
        == 0
    )
    assert (out_dir / "probe_results.json").exists()
    assert (out_dir / "probe_summary.json").exists()
