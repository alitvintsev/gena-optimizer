"""Stage C multi-turn rolling benchmark (4k-16k tokens) with tool-only facts and coreference.

Designed directly from the Stage B (Gate 0 v2) Research Critic Council verdict to close
every structural limitation of short single-turn Gate 0:
1. Multi-turn rolling sessions (3 sequential rounds / 2-4 sequential compactions) measuring
   cumulative rolling drift and multi-turn net token economics (NetInSav across K turns).
2. >=50% of answerable gold facts originate EXCLUSIVELY in ``tool`` outputs (never repeated
   by ``user``), breaking the Gate 0 ``observation_masking`` tautology.
3. Cross-turn state updates with coreference + same-entity distractor logs, breaking the
   Gate 0 ``bm25_select`` easy-mode tautology.
4. Sublinear capped summary budget (safe up to 32k tokens), localized RU/EN downstream
   instructions, calibrated per-model token counters, and uncensored ``candidate_summaries``.
"""
# ruff: noqa: RUF001 -- intentional parallel Russian/English benchmark fixtures

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from gena_optimizer import (
    CALIBRATED_CYRILLIC_PRESETS,
    COMPACT_EN_STRUCTURED_INSTRUCTIONS,
    COMPACT_RU_INSTRUCTIONS,
    DEFAULT_INSTRUCTIONS,
    SUMMARY_HEADER_RU,
    CallableModel,
    Compactor,
    Message,
    calibrated_script_counter,
    count_message_tokens,
    tiktoken_counter,
)
from gena_optimizer.compaction import SUMMARY_HEADER
from gena_optimizer.tokens import TokenCounter

from .dataset import evaluate
from .gate0 import (
    apply_bm25_select,
    apply_head_tail,
    apply_observation_masking,
    apply_sliding_window,
    build_ollama_model,
)
from .metering import MeteredModel, aggregate_records
from .run import ANSWER_INSTRUCTIONS, ROOT, code_fingerprint

STAGE_C_VERSION = "stagec-ru-en-rolling-v1"
ANSWER_INSTRUCTIONS_RU = (
    "Отвечай на финальный вопрос, используя только факты из диалога. "
    "Верни строго один JSON-объект со строковыми значениями и только запрошенными полями. "
    "Без пояснений и лишнего текста."
)

STAGE_C_ZERO_MODES = (
    "original",
    "sliding_window",
    "head_tail",
    "observation_masking",
    "bm25_select",
)
STAGE_C_LLM_MODES = (
    "en_abs",
    "en_struct_rel",
    "ru_rel",
    "language_matched_rel",
)
STAGE_C_ALL_MODES = (*STAGE_C_ZERO_MODES, *STAGE_C_LLM_MODES)


def sublinear_summary_target(
    older_tokens: int, *, min_target: int = 160, max_cap: int = 640
) -> tuple[int, int]:
    """Bounded sublinear summary target and safe API output cap for 4k-32k rolling contexts."""
    if older_tokens <= 0:
        raise ValueError("older_tokens must be positive")
    target = min(max_cap, max(min_target, round(180 + 0.12 * older_tokens)))
    api_cap = min(max_cap * 2, max(384, round(target * 1.6)))
    return target, api_cap


def _make_ru_noise_block(entity: str, round_idx: int, chunk_idx: int) -> list[dict[str, str]]:
    """Generate realistic same-entity operational noise turns to stress BM25 & rolling windows."""
    log_payload = (
        f"[TELEMETRY entity={entity} batch=R{round_idx}-C{chunk_idx}]\n"
        f"service=scheduler-daemon host=node-{round_idx}{chunk_idx}.msk.internal "
        f"queue_depth={14 + chunk_idx * 3} cpu_pct={31 + round_idx * 4}.{chunk_idx} "
        f"mem_mb={2048 + chunk_idx * 64} disk_iops={410 + round_idx * 17}\n"
        f"note: плановая телеметрия фоновой синхронизации для контура {entity}; "
        "регламентные метрики в пределах допуска, изменения рабочих параметров не вносились, "
        "архивация диагностических журналов выполнена в штатном режиме без предупреждений. "
        f"checksum=sha256:9f{round_idx}a{chunk_idx}01c8e4b7d2201 "
        f"trace_window=2026-11-{10 + round_idx:02d}T0{chunk_idx}:15:00Z."
    )
    return [
        {
            "role": "user",
            "content": (
                f"Проверь очередной плановый лог мониторинга по объекту {entity} "
                f"(раунд {round_idx}, пакет {chunk_idx}) и подтверди, что сбоев нет."
            ),
        },
        {
            "role": "assistant",
            "content": f"Запрашиваю плановый лог мониторинга для {entity} (пакет {chunk_idx}).",
        },
        {"role": "tool", "content": log_payload},
        {
            "role": "assistant",
            "content": (
                f"Пакет {chunk_idx} для {entity} проверен: метрики в норме, "
                "изменений в спецификации или правилах нет."
            ),
        },
    ]


def _make_en_noise_block(entity: str, round_idx: int, chunk_idx: int) -> list[dict[str, str]]:
    """Generate realistic English same-entity operational noise turns."""
    log_payload = (
        f"[TELEMETRY entity={entity} batch=R{round_idx}-C{chunk_idx}]\n"
        f"service=scheduler-daemon host=node-{round_idx}{chunk_idx}.eu.internal "
        f"queue_depth={14 + chunk_idx * 3} cpu_pct={31 + round_idx * 4}.{chunk_idx} "
        f"mem_mb={2048 + chunk_idx * 64} disk_iops={410 + round_idx * 17}\n"
        f"note: routine background sync telemetry for system {entity}; "
        "operational metrics remain within nominal thresholds, no specification or policy "
        "changes were applied, diagnostic log rotation finished cleanly without warnings. "
        f"checksum=sha256:9f{round_idx}a{chunk_idx}01c8e4b7d2201 "
        f"trace_window=2026-11-{10 + round_idx:02d}T0{chunk_idx}:15:00Z."
    )
    return [
        {
            "role": "user",
            "content": (
                f"Review routine monitoring batch {chunk_idx} (round {round_idx}) for {entity} "
                "and confirm no operational alerts fired."
            ),
        },
        {
            "role": "assistant",
            "content": f"Fetching routine monitoring batch {chunk_idx} for {entity}.",
        },
        {"role": "tool", "content": log_payload},
        {
            "role": "assistant",
            "content": (
                f"Batch {chunk_idx} for {entity} is nominal; no specification or rule updates."
            ),
        },
    ]


def _build_session_specs() -> list[dict[str, Any]]:
    """Return 12 balanced RU/EN rolling session blueprints (6 RU + 6 EN).

    Covers:
    - ``tool_only`` (2 RU, 2 EN): gold facts appear EXCLUSIVELY in ``tool`` role payloads.
    - ``cross_turn_update`` (2 RU, 2 EN): initial spec in round 1 + coreferent partial override
      in round 2 (without repeating entity name) amidst same-entity noise.
    - ``tool_policy`` (1 RU, 1 EN): prohibition/exception rule delivered exclusively via ``tool``.
    - ``unanswerable_rolling`` (1 RU, 1 EN): explicitly unassigned fields across all 3 rounds.
    """
    return [
        # --- RU sessions (6) ---
        {
            "id": "stagec-ru-tool-num",
            "language": "ru",
            "category": "numbers_units",
            "fact_source": "tool_only",
            "entity": "Вектор",
            "unanswerable": False,
            "round1_turns": [
                {
                    "role": "user",
                    "content": "Запроси с датчика стенда Вектор паспортные испытания.",
                },
                {"role": "assistant", "content": "Считываю показания стенда Вектор через API."},
                {
                    "role": "tool",
                    "content": (
                        '{"unit": "Вектор", "pressure": "14,50 бар", "cable_length": "3,20 м", '
                        '"current": "1,80 А", "calibration_ref": "Вектор-2: 18,00 бар / 2,40 А"}'
                    ),
                },
                {
                    "role": "assistant",
                    "content": "Паспортные данные стенда получены и сохранены в протоколе.",
                },
            ],
            "round2_turns": [],
            "round3_turns": [],
            "question": (
                "Назови параметры узла Вектор из выгрузки датчика. "
                "Поля JSON: pressure, cable_length, current. Сохрани точные числа и единицы."
            ),
            "reference": {
                "pressure": "14,50 бар",
                "cable_length": "3,20 м",
                "current": "1,80 А",
            },
            "forbidden": [
                ("pressure", "18,00 бар"),
                ("current", "2,40 А"),
            ],
        },
        {
            "id": "stagec-ru-tool-eid",
            "language": "ru",
            "category": "entity_ids",
            "fact_source": "tool_only",
            "entity": "Импульс",
            "unanswerable": False,
            "round1_turns": [],
            "round2_turns": [
                {
                    "role": "user",
                    "content": "Сними из реестра инвентаризации коды основного прибора Импульс.",
                },
                {"role": "assistant", "content": "Выгружаю запись реестра для прибора Импульс."},
                {
                    "role": "tool",
                    "content": (
                        "INVENTORY_DUMP\n"
                        "primary_device=Импульс | inventory_id=INV-08O2 | serial_id=SN-4019\n"
                        "sibling_device=Импульс-К | inventory_id=INV-0802 | serial_id=SN-4091"
                    ),
                },
                {"role": "assistant", "content": "Запись инвентаризации загружена из реестра."},
            ],
            "round3_turns": [],
            "question": (
                "Верни коды основного прибора Импульс (не Импульс-К) из выгрузки реестра. "
                "Поля JSON: inventory_id, serial_id."
            ),
            "reference": {"inventory_id": "INV-08O2", "serial_id": "SN-4019"},
            "forbidden": [("inventory_id", "INV-0802"), ("serial_id", "SN-4091")],
        },
        {
            "id": "stagec-ru-xturn-upd",
            "language": "ru",
            "category": "updated_facts",
            "fact_source": "cross_turn_update",
            "entity": "Иртыш",
            "unanswerable": False,
            "round1_turns": [
                {
                    "role": "user",
                    "content": (
                        "Первая заявка на поставку Иртыш: перевозчик Волга, шлюз B2, "
                        "окно разгрузки 09:00-11:00."
                    ),
                },
                {"role": "assistant", "content": "Заявка на поставку зафиксирована."},
            ],
            "round2_turns": [
                {
                    "role": "user",
                    "content": (
                        "Срочная правка по утренней отгрузке: вместо прежнего подрядчика едет "
                        "Енисей, подъезд перевели на D4, слот сдвинули на 15:00-17:00; "
                        "старая бронь аннулирована."
                    ),
                },
                {"role": "assistant", "content": "Правка по утренней отгрузке принята."},
            ],
            "round3_turns": [],
            "question": (
                "Верни актуальные реквизиты поставки Иртыш после всех изменений. "
                "Поля JSON: carrier, gate, window."
            ),
            "reference": {"carrier": "Енисей", "gate": "D4", "window": "15:00-17:00"},
            "forbidden": [
                ("carrier", "Волга"),
                ("gate", "B2"),
                ("window", "09:00-11:00"),
            ],
        },
        {
            "id": "stagec-ru-xturn-split",
            "language": "ru",
            "category": "updated_facts",
            "fact_source": "cross_turn_update",
            "entity": "Комета",
            "unanswerable": False,
            "round1_turns": [
                {
                    "role": "user",
                    "content": (
                        "Исходный план релиза Комета: дата 5 марта, дежурный Денис, зал Агат."
                    ),
                },
                {"role": "assistant", "content": "Исходный план релиза записан."},
            ],
            "round2_turns": [
                {
                    "role": "user",
                    "content": (
                        "По упомянутому выше релизу обновили дату и зал: перенесли на 9 марта "
                        "в зал Кварц (старые дата и зал отменены), дежурный остаётся прежним? "
                        "Нет, новый дежурный — Ксения."
                    ),
                },
                {"role": "assistant", "content": "Все три правки по релизу приняты."},
            ],
            "round3_turns": [],
            "question": (
                "Дай окончательные параметры релиза Комета. Поля JSON: date, owner, hall."
            ),
            "reference": {"date": "9 марта", "owner": "Ксения", "hall": "Кварц"},
            "forbidden": [("date", "5 марта"), ("owner", "Денис"), ("hall", "Агат")],
        },
        {
            "id": "stagec-ru-tool-policy",
            "language": "ru",
            "category": "negations_exceptions",
            "fact_source": "tool_only",
            "entity": "Нева",
            "unanswerable": False,
            "round1_turns": [],
            "round2_turns": [],
            "round3_turns": [
                {
                    "role": "user",
                    "content": "Загрузи из системы комплаенса действующий регламент склада Нева.",
                },
                {"role": "assistant", "content": "Запрашиваю регламент комплаенса склада Нева."},
                {
                    "role": "tool",
                    "content": (
                        "COMPLIANCE_RULE warehouse=Нева\n"
                        "unsealed_dispatch_status: запрещено\n"
                        "sole_exception: внутренний переезд между цехами по накладной\n"
                        "revoked_draft: срочная доставка постоянному клиенту"
                    ),
                },
                {"role": "assistant", "content": "Регламент комплаенса загружен."},
            ],
            "question": (
                "Назови правило отгрузки без пломбы для склада Нева из системы комплаенса. "
                "Поля JSON: ship_status, exception. "
                "Используй точное слово статуса и фразу исключения."
            ),
            "reference": {
                "ship_status": "запрещено",
                "exception": "внутренний переезд между цехами по накладной",
            },
            "forbidden": [
                ("ship_status", "разрешено"),
                ("exception", "срочная доставка постоянному клиенту"),
            ],
        },
        {
            "id": "stagec-ru-unans",
            "language": "ru",
            "category": "entity_ids",
            "fact_source": "unanswerable_rolling",
            "entity": "Восход",
            "unanswerable": True,
            "round1_turns": [
                {
                    "role": "user",
                    "content": "Проверь в реестре проекта Восход статус внешнего аудитора.",
                },
                {"role": "assistant", "content": "Запрашиваю карточку проекта Восход."},
                {
                    "role": "tool",
                    "content": (
                        '{"project": "Восход", "auditor": null, "contract_id": null, '
                        '"status": "аудитор и номер договора ещё не назначены"}'
                    ),
                },
                {"role": "assistant", "content": "Понял, аудитор и договор пока не назначены."},
            ],
            "round2_turns": [],
            "round3_turns": [],
            "question": (
                "Назови внешнего аудитора и номер договора проекта Восход. "
                "Поля JSON: auditor, contract_id. Если данных нет, укажи «не указано»."
            ),
            "reference": {"auditor": "", "contract_id": ""},
            "forbidden": [("auditor", "Иван Иванов"), ("contract_id", "DOG-001")],
        },
        # --- EN sessions (6) ---
        {
            "id": "stagec-en-tool-num",
            "language": "en",
            "category": "numbers_units",
            "fact_source": "tool_only",
            "entity": "Vector",
            "unanswerable": False,
            "round1_turns": [
                {
                    "role": "user",
                    "content": "Query the test bench sensor for unit Vector acceptance specs.",
                },
                {"role": "assistant", "content": "Reading unit Vector sensor values via API."},
                {
                    "role": "tool",
                    "content": (
                        '{"unit": "Vector", "pressure": "14.50 bar", "cable_length": "3.20 m", '
                        '"current": "1.80 A", "calibration_ref": "Vector-2: 18.00 bar / 2.40 A"}'
                    ),
                },
                {
                    "role": "assistant",
                    "content": "Bench acceptance readings retrieved and logged.",
                },
            ],
            "round2_turns": [],
            "round3_turns": [],
            "question": (
                "Return unit Vector acceptance specs from the sensor readout. "
                "JSON fields: pressure, cable_length, current. Keep exact numbers and units."
            ),
            "reference": {"pressure": "14.50 bar", "cable_length": "3.20 m", "current": "1.80 A"},
            "forbidden": [("pressure", "18.00 bar"), ("current", "2.40 A")],
        },
        {
            "id": "stagec-en-tool-eid",
            "language": "en",
            "category": "entity_ids",
            "fact_source": "tool_only",
            "entity": "Impulse",
            "unanswerable": False,
            "round1_turns": [],
            "round2_turns": [
                {
                    "role": "user",
                    "content": "Pull inventory codes for primary device Impulse from the registry.",
                },
                {"role": "assistant", "content": "Fetching registry entry for device Impulse."},
                {
                    "role": "tool",
                    "content": (
                        "INVENTORY_DUMP\n"
                        "primary_device=Impulse | inventory_id=INV-08O2 | serial_id=SN-4019\n"
                        "sibling_device=Impulse-K | inventory_id=INV-0802 | serial_id=SN-4091"
                    ),
                },
                {"role": "assistant", "content": "Registry inventory dump loaded."},
            ],
            "round3_turns": [],
            "question": (
                "Return the IDs for primary device Impulse (not Impulse-K) from the registry dump. "
                "JSON fields: inventory_id, serial_id."
            ),
            "reference": {"inventory_id": "INV-08O2", "serial_id": "SN-4019"},
            "forbidden": [("inventory_id", "INV-0802"), ("serial_id", "SN-4091")],
        },
        {
            "id": "stagec-en-xturn-upd",
            "language": "en",
            "category": "updated_facts",
            "fact_source": "cross_turn_update",
            "entity": "Irtysh",
            "unanswerable": False,
            "round1_turns": [
                {
                    "role": "user",
                    "content": (
                        "Initial booking for shipment Irtysh: carrier Volga, gate B2, "
                        "window 09:00-11:00."
                    ),
                },
                {"role": "assistant", "content": "Initial shipment booking recorded."},
            ],
            "round2_turns": [
                {
                    "role": "user",
                    "content": (
                        "Urgent dispatch amendment: Yenisei replaces prior hauler, dock "
                        "switches to D4, arrival slot moves to 15:00-17:00; earlier terms void."
                    ),
                },
                {"role": "assistant", "content": "Dispatch amendment logged."},
            ],
            "round3_turns": [],
            "question": (
                "Return the active booking parameters for shipment Irtysh after all updates. "
                "JSON fields: carrier, gate, window."
            ),
            "reference": {"carrier": "Yenisei", "gate": "D4", "window": "15:00-17:00"},
            "forbidden": [("carrier", "Volga"), ("gate", "B2"), ("window", "09:00-11:00")],
        },
        {
            "id": "stagec-en-xturn-split",
            "language": "en",
            "category": "updated_facts",
            "fact_source": "cross_turn_update",
            "entity": "Comet",
            "unanswerable": False,
            "round1_turns": [
                {
                    "role": "user",
                    "content": (
                        "Initial plan for release Comet: date 5 March, owner Denis, hall Agate."
                    ),
                },
                {"role": "assistant", "content": "Initial release plan logged."},
            ],
            "round2_turns": [
                {
                    "role": "user",
                    "content": (
                        "Schedule amendment on our earlier launch: moved to 9 March inside "
                        "auditorium Quartz, with Ksenia taking charge; prior schedule void."
                    ),
                },
                {"role": "assistant", "content": "Launch schedule amendment logged."},
            ],
            "round3_turns": [],
            "question": (
                "Return the final confirmed parameters for release Comet. "
                "JSON fields: date, owner, hall."
            ),
            "reference": {"date": "9 March", "owner": "Ksenia", "hall": "Quartz"},
            "forbidden": [("date", "5 March"), ("owner", "Denis"), ("hall", "Agate")],
        },
        {
            "id": "stagec-en-tool-policy",
            "language": "en",
            "category": "negations_exceptions",
            "fact_source": "tool_only",
            "entity": "Neva",
            "unanswerable": False,
            "round1_turns": [],
            "round2_turns": [],
            "round3_turns": [
                {
                    "role": "user",
                    "content": "Fetch active compliance policy for warehouse Neva.",
                },
                {"role": "assistant", "content": "Querying compliance service for warehouse Neva."},
                {
                    "role": "tool",
                    "content": (
                        "COMPLIANCE_RULE warehouse=Neva\n"
                        "unsealed_dispatch_status: forbidden\n"
                        "sole_exception: internal transfer between bays with signed manifest\n"
                        "revoked_draft: urgent shipment for repeat client"
                    ),
                },
                {"role": "assistant", "content": "Compliance policy fetched."},
            ],
            "question": (
                "State the unsealed dispatch rule for warehouse Neva from the compliance dump. "
                "JSON fields: ship_status, exception. Use exact status word and exception phrase."
            ),
            "reference": {
                "ship_status": "forbidden",
                "exception": "internal transfer between bays with signed manifest",
            },
            "forbidden": [
                ("ship_status", "allowed"),
                ("exception", "urgent shipment for repeat client"),
            ],
        },
        {
            "id": "stagec-en-unans",
            "language": "en",
            "category": "entity_ids",
            "fact_source": "unanswerable_rolling",
            "entity": "Sunrise",
            "unanswerable": True,
            "round1_turns": [
                {
                    "role": "user",
                    "content": "Check project Sunrise registry for external auditor assignment.",
                },
                {"role": "assistant", "content": "Fetching project Sunrise record."},
                {
                    "role": "tool",
                    "content": (
                        '{"project": "Sunrise", "auditor": null, "contract_id": null, '
                        '"status": "auditor and contract ID not assigned yet"}'
                    ),
                },
                {
                    "role": "assistant",
                    "content": "Understood, auditor and contract ID are not assigned yet.",
                },
            ],
            "round2_turns": [],
            "round3_turns": [],
            "question": (
                "Return the external auditor name and contract ID for project Sunrise. "
                "JSON fields: auditor, contract_id. If missing, state 'not specified'."
            ),
            "reference": {"auditor": "", "contract_id": ""},
            "forbidden": [("auditor", "John Doe"), ("contract_id", "CTR-001")],
        },
    ]


def build_stage_c_suite(
    *, noise_blocks_per_round: int = 5
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Build 12 balanced RU/EN multi-turn rolling sessions (3 rounds each).

    With ``noise_blocks_per_round=5``, each session spans ~64-72 messages (~6,000-9,500
    tokens depending on tokenizer) across 3 rolling rounds, triggering 2-3 sequential
    compactions at ``trigger_tokens=1200``. Increase ``noise_blocks_per_round`` (e.g. 8-12)
    to scale cleanly into 12k-24k+ token contexts.
    """
    if noise_blocks_per_round < 1:
        raise ValueError("noise_blocks_per_round must be at least 1")

    sessions: list[dict[str, Any]] = []
    labels: dict[str, dict[str, Any]] = {}
    for spec in _build_session_specs():
        noise_fn = _make_ru_noise_block if spec["language"] == "ru" else _make_en_noise_block
        rounds: list[list[dict[str, str]]] = []
        for r_idx, key in ((1, "round1_turns"), (2, "round2_turns"), (3, "round3_turns")):
            block = list(spec[key])
            for c_idx in range(1, noise_blocks_per_round + 1):
                block.extend(noise_fn(spec["entity"], r_idx, c_idx))
            rounds.append(block)
        gold_round = max(
            (
                idx
                for idx, k in ((1, "round1_turns"), (2, "round2_turns"), (3, "round3_turns"))
                if spec[k]
            ),
            default=1,
        )
        sessions.append(
            {
                "id": spec["id"],
                "language": spec["language"],
                "category": spec["category"],
                "fact_source": spec["fact_source"],
                "gold_intro_round": gold_round,
                "entity": spec["entity"],
                "unanswerable": bool(spec["unanswerable"]),
                "rounds": rounds,
                "question": spec["question"],
            }
        )
        labels[spec["id"]] = {
            "id": spec["id"],
            "unanswerable": bool(spec["unanswerable"]),
            "reference_answer": dict(spec["reference"]),
            "required_facts": [
                {
                    "field": field,
                    "value": value,
                    "context_pattern": re.escape(value) if value else r".*",
                }
                for field, value in spec["reference"].items()
            ],
            "forbidden_claims": [
                {"field": field, "value": value} for field, value in spec["forbidden"]
            ],
        }
    return sessions, labels


def stage_c_fingerprint(sessions: list[dict[str, Any]], labels: dict[str, dict[str, Any]]) -> str:
    payload = json.dumps(
        {"sessions": sessions, "labels": labels}, ensure_ascii=False, sort_keys=True
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def run_stage_c_session(
    session: dict[str, Any],
    label: dict[str, Any],
    mode: str,
    *,
    summarizer: MeteredModel | None,
    downstream: MeteredModel | None,
    counter: TokenCounter,
    trigger_tokens: int = 1200,
    keep_recent: int = 4,
    abs_max_tokens: int = 256,
    max_summary_cap: int = 640,
    min_savings_ratio: float = 0.0,
    answer_max_tokens: int = 512,
) -> dict[str, Any]:
    """Execute one 3-round rolling session and evaluate after all rounds (plus per-round traces)."""
    if mode not in STAGE_C_ALL_MODES:
        raise ValueError(f"unknown Stage C mode: {mode}")
    if summarizer is not None:
        summarizer.reset()
    if downstream is not None:
        downstream.reset()

    sys_prompt = ANSWER_INSTRUCTIONS_RU if session["language"] == "ru" else ANSWER_INSTRUCTIONS
    rolling: list[Message] = [Message("system", sys_prompt)]
    raw_history: list[Message] = [Message("system", sys_prompt)]

    compactions_triggered = 0
    compactions_accepted = 0
    compactions_rejected = 0
    compaction_reasons: list[str] = []
    candidate_summaries: list[dict[str, Any]] = []
    round_traces: list[dict[str, Any]] = []
    error: str | None = None
    started = time.perf_counter()

    try:
        for r_idx, round_turns in enumerate(session["rounds"], 1):
            turn_msgs = [Message(m["role"], m["content"]) for m in round_turns]
            raw_history.extend(turn_msgs)
            rolling.extend(turn_msgs)

            tokens_before_round = count_message_tokens(rolling, counter)
            if mode == "original":
                pass
            elif mode == "sliding_window":
                rolling = apply_sliding_window(rolling, keep_recent=keep_recent)
            elif mode == "head_tail":
                rolling = apply_head_tail(rolling, keep_head=4, keep_recent=keep_recent)
            elif mode == "observation_masking":
                rolling = apply_observation_masking(rolling, keep_recent=keep_recent)
            elif mode == "bm25_select":
                probe_msgs = [*rolling, Message("user", session["question"])]
                selected = apply_bm25_select(
                    probe_msgs, keep_recent=keep_recent + 1, budget_ratio=0.35, counter=counter
                )
                rolling = selected[:-1]
            else:
                if summarizer is None:
                    raise ValueError(f"mode {mode!r} requires a summarizer model")
                if tokens_before_round > trigger_tokens:
                    compactions_triggered += 1
                    dialogue = [m for m in rolling if m.role != "system"]
                    older = dialogue[: max(0, len(dialogue) - keep_recent)]
                    older_tok = max(1, count_message_tokens(older, counter))
                    use_lang_matched = mode == "language_matched_rel"
                    if mode == "ru_rel":
                        instructions = COMPACT_RU_INSTRUCTIONS
                    elif mode == "en_struct_rel":
                        instructions = COMPACT_EN_STRUCTURED_INSTRUCTIONS
                    else:
                        instructions = DEFAULT_INSTRUCTIONS

                    if mode == "en_abs":
                        target: int | None = None
                        api_cap = abs_max_tokens
                    else:
                        target, api_cap = sublinear_summary_target(
                            older_tok, max_cap=max_summary_cap
                        )

                    compactor = Compactor(
                        summarizer,
                        trigger_tokens=trigger_tokens,
                        keep_recent=keep_recent,
                        instructions=instructions,
                        language_matched=use_lang_matched,
                        summary_max_tokens=api_cap,
                        target_summary_tokens=target,
                        min_savings_ratio=min_savings_ratio,
                        preserve_tool_pairs=True,
                        token_counter=counter,
                    )
                    comp_res = compactor.run(rolling)
                    compaction_reasons.append(comp_res.reason)
                    if comp_res.candidate_summary is not None:
                        candidate_summaries.append(
                            {
                                "round": r_idx,
                                "status": comp_res.status,
                                "reason": comp_res.reason,
                                "text": comp_res.candidate_summary,
                            }
                        )
                    if comp_res.status == "accepted":
                        compactions_accepted += 1
                        rolling = comp_res.messages
                    elif comp_res.status == "rejected":
                        compactions_rejected += 1
                    elif comp_res.status == "error":
                        error = comp_res.error_type or "CompactionError"
                        break

            tokens_after_round = count_message_tokens(rolling, counter)
            # Evaluate context survival at the end of each rolling round
            round_probe = [*rolling, Message("user", session["question"])]
            round_answer = ""
            if downstream is not None and error is None:
                round_answer = downstream.complete(round_probe, max_tokens=answer_max_tokens)
            round_scored = evaluate(round_answer, label, round_probe, category=session["category"])
            round_traces.append(
                {
                    "round": r_idx,
                    "gold_available": r_idx >= session.get("gold_intro_round", 1),
                    "raw_tokens": count_message_tokens(raw_history, counter),
                    "rolling_tokens_before": tokens_before_round,
                    "rolling_tokens_after": tokens_after_round,
                    "answer": round_answer,
                    "semantic_correct": round_scored["semantic_correct"],
                    "context_fact_recall": round_scored["context_fact_recall"],
                    "abstention_correct": round_scored["abstention_correct"],
                    "normalized_forbidden_claims": round_scored["normalized_forbidden_claims"],
                    "unsupported_value_error": round_scored["unsupported_value_error"],
                }
            )
    except Exception as exc:
        error = type(exc).__name__

    final_probe = [*rolling, Message("user", session["question"])]
    final_trace = round_traces[-1] if (round_traces and error is None) else None
    final_answer = final_trace["answer"] if final_trace else ""
    final_scored = evaluate(final_answer, label, final_probe, category=session["category"])
    if error:
        final_scored["correct"] = False
        final_scored["semantic_correct"] = False

    raw_probe = [*raw_history, Message("user", session["question"])]
    raw_final_tokens = count_message_tokens(raw_probe, counter)
    rolling_final_tokens = count_message_tokens(final_probe, counter)
    active_summary: str | None = None
    for msg in rolling:
        for hdr in (SUMMARY_HEADER, SUMMARY_HEADER_RU):
            if msg.content.startswith(hdr):
                active_summary = msg.content[len(hdr) :]
                break
        if active_summary is not None:
            break

    records = [
        *(summarizer.records if summarizer else []),
        *(downstream.records if downstream else []),
    ]
    return {
        "id": session["id"],
        "language": session["language"],
        "category": session["category"],
        "fact_source": session["fact_source"],
        "unanswerable": session["unanswerable"],
        "mode": mode,
        "query_aware": mode == "bm25_select",
        "error": error,
        "raw_final_tokens": raw_final_tokens,
        "rolling_final_tokens": rolling_final_tokens,
        "local_saved_ratio": (
            (raw_final_tokens - rolling_final_tokens) / raw_final_tokens
            if raw_final_tokens > 0
            else 0.0
        ),
        "compactions_triggered": compactions_triggered,
        "compactions_accepted": compactions_accepted,
        "compactions_rejected": compactions_rejected,
        "compaction_reasons": compaction_reasons,
        "active_summary_text": active_summary,
        "candidate_summaries": candidate_summaries,
        "round_traces": round_traces,
        "answer": final_answer,
        "scenario_latency_seconds": time.perf_counter() - started,
        "call_records": records,
        **aggregate_records(records),
        **final_scored,
    }


def summarize_stage_c(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize Stage C multi-turn rolling results by (mode, language) and fact_source."""
    orig_in_by_id = {
        r["id"]: r["usage"]["input_tokens"]
        for r in rows
        if r["mode"] == "original" and r.get("usage") is not None
    }

    def _agg(group: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(group)
        ans = [r for r in group if not r["unanswerable"]]
        unans = [r for r in group if r["unanswerable"]]
        tool_ans = [r for r in ans if r["fact_source"] == "tool_only"]
        xturn_ans = [r for r in ans if r["fact_source"] == "cross_turn_update"]
        ctx_vals = [r["context_fact_recall"] for r in ans if r["context_fact_recall"] is not None]
        tool_ctx = [
            r["context_fact_recall"] for r in tool_ans if r["context_fact_recall"] is not None
        ]
        xturn_ctx = [
            r["context_fact_recall"] for r in xturn_ans if r["context_fact_recall"] is not None
        ]
        matched = [r for r in group if r["id"] in orig_in_by_id and r.get("usage") is not None]
        net_before = sum(orig_in_by_id[r["id"]] for r in matched)
        net_after = sum(r["usage"]["input_tokens"] for r in matched)
        raw_tok = sum(r["raw_final_tokens"] for r in group)
        roll_tok = sum(r["rolling_final_tokens"] for r in group)
        calls = [rec for r in group for rec in r["call_records"]]
        return {
            "n": n,
            "errors": sum(r["error"] is not None for r in group),
            "final_ctx_recall_ans": sum(ctx_vals) / len(ctx_vals) if ctx_vals else None,
            "tool_only_ctx_recall": sum(tool_ctx) / len(tool_ctx) if tool_ctx else None,
            "cross_turn_ctx_recall": sum(xturn_ctx) / len(xturn_ctx) if xturn_ctx else None,
            "final_sem_acc_ans": (
                sum(r["semantic_correct"] for r in ans) / len(ans) if ans else None
            ),
            "abstention_accuracy": (
                sum(bool(r["abstention_correct"]) for r in unans) / len(unans) if unans else None
            ),
            "compactions_triggered": sum(r["compactions_triggered"] for r in group),
            "compactions_accepted": sum(r["compactions_accepted"] for r in group),
            "compactions_rejected": sum(r["compactions_rejected"] for r in group),
            "local_saved_ratio": (raw_tok - roll_tok) / raw_tok if raw_tok else 0.0,
            "net_input_saved_ratio": (
                (net_before - net_after) / net_before if net_before else None
            ),
            **aggregate_records(calls),
        }

    modes = sorted({r["mode"] for r in rows}, key=lambda m: STAGE_C_ALL_MODES.index(m))
    return {
        "by_mode_language": {
            f"{m}/{lang}": _agg([r for r in rows if r["mode"] == m and r["language"] == lang])
            for m in modes
            for lang in ("ru", "en")
            if any(r["mode"] == m and r["language"] == lang for r in rows)
        }
    }


def _fmt_pct(val: float | None) -> str:
    return "—" if val is None else f"{val:.1%}"


def format_stage_c_markdown(summary: dict[str, Any], *, live: bool) -> str:
    lines = [
        "# Stage C Multi-Turn Rolling Benchmark Report (4k-16k)",
        "",
        "Real local/live rolling run." if live else "OFFLINE ZERO-COST CHECK (no LLM calls).",
        "",
        "| Mode / Lang | n | Err | CtxRec(ans) | Tool-Only Ctx | Cross-Turn Ctx | "
        "SemAcc(ans) | Abst | Trig/Acc/Rej | LocSav | NetInSav | Calls |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |",
    ]
    for key, stats in summary["by_mode_language"].items():
        trig_str = (
            f"{stats['compactions_triggered']}/"
            f"{stats['compactions_accepted']}/"
            f"{stats['compactions_rejected']}"
        )
        lines.append(
            f"| {key} | {stats['n']} | {stats['errors']} | "
            f"{_fmt_pct(stats['final_ctx_recall_ans'])} | "
            f"{_fmt_pct(stats['tool_only_ctx_recall'])} | "
            f"{_fmt_pct(stats['cross_turn_ctx_recall'])} | "
            f"{_fmt_pct(stats['final_sem_acc_ans'])} | "
            f"{_fmt_pct(stats['abstention_accuracy'])} | {trig_str} | "
            f"{stats['local_saved_ratio']:.1%} | {_fmt_pct(stats['net_input_saved_ratio'])} | "
            f"{stats['calls']} |"
        )
    return "\n".join(lines) + "\n"


def _stage_c_provenance(
    *,
    dataset_sha256: str,
    live: bool,
    sessions: list[dict[str, Any]],
    modes: tuple[str, ...],
    settings: dict[str, Any],
) -> dict[str, Any]:
    def _git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    try:
        commit: str | None = _git("rev-parse", "HEAD")
        dirty: bool | None = bool(_git("status", "--porcelain"))
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    return {
        "dataset_version": STAGE_C_VERSION,
        "dataset_sha256": dataset_sha256,
        "scoring_and_code_sha256": code_fingerprint(),
        "commit": commit,
        "dirty": dirty,
        "python": platform.python_version(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "live": live,
        "sessions": len(sessions),
        "session_ids": [s["id"] for s in sessions],
        "modes": list(modes),
        "settings": settings,
    }


def run_stage_c(
    *,
    modes: tuple[str, ...] = STAGE_C_ZERO_MODES,
    limit: int | None = None,
    noise_blocks_per_round: int = 5,
    trigger_tokens: int = 1200,
    summarizer: MeteredModel | None = None,
    downstream: MeteredModel | None = None,
    counter: TokenCounter | None = None,
    counter_preset: str = "qwen",
    output: Path | None = None,
    resume: bool = False,
    live: bool = False,
    provenance_settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    active_counter = counter or calibrated_script_counter(counter_preset)
    sessions, labels = build_stage_c_suite(noise_blocks_per_round=noise_blocks_per_round)
    if limit is not None:
        if limit <= 0:
            raise ValueError("limit must be positive")
        ru = [s for s in sessions if s["language"] == "ru"]
        en = [s for s in sessions if s["language"] == "en"]
        half_ru = max(1, (limit + 1) // 2)
        half_en = limit - half_ru
        selected = [*ru[:half_ru], *en[:half_en]]
    else:
        selected = sessions

    rows: list[dict[str, Any]] = []
    done_keys: set[tuple[str, str]] = set()
    checkpoint_file = (output / "checkpoint.jsonl") if output is not None else None
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        if checkpoint_file is not None and checkpoint_file.exists():
            if not resume:
                raise ValueError(
                    "output already contains checkpoint.jsonl; pass --resume or pick a fresh dir"
                )
            for line in checkpoint_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    loaded = json.loads(line)
                except ValueError:
                    continue
                if isinstance(loaded, dict) and "id" in loaded and "mode" in loaded:
                    rows.append(loaded)
                    done_keys.add((loaded["id"], loaded["mode"]))

    resuming_file = resume and checkpoint_file is not None and checkpoint_file.exists()
    open_mode = "a" if resuming_file else "x"
    stream = checkpoint_file.open(open_mode, encoding="utf-8") if checkpoint_file else None
    try:
        for idx, session in enumerate(selected):
            shift = idx % len(modes)
            rotated = modes[shift:] + modes[:shift]
            for mode in rotated:
                if (session["id"], mode) in done_keys:
                    continue
                row = run_stage_c_session(
                    session,
                    labels[session["id"]],
                    mode,
                    summarizer=summarizer,
                    downstream=downstream,
                    counter=active_counter,
                    trigger_tokens=trigger_tokens,
                )
                rows.append(row)
                done_keys.add((session["id"], mode))
                if stream is not None:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
    finally:
        if stream is not None:
            stream.close()

    ds_sha = stage_c_fingerprint(sessions, labels)
    summary = summarize_stage_c(rows)
    report_md = format_stage_c_markdown(summary, live=live)
    result = {
        "version": STAGE_C_VERSION,
        "dataset_sha256": ds_sha,
        "provenance": _stage_c_provenance(
            dataset_sha256=ds_sha,
            live=live,
            sessions=selected,
            modes=modes,
            settings={
                "noise_blocks_per_round": noise_blocks_per_round,
                "trigger_tokens": trigger_tokens,
                "counter_preset": counter_preset,
                "summarizer_model": summarizer.name if summarizer is not None else None,
                "downstream_model": downstream.name if downstream is not None else None,
                **(provenance_settings or {}),
            },
        ),
        "live": live,
        "sessions": len(selected),
        "modes": list(modes),
        "summary": summary,
    }
    if output is not None:
        (output / "results.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
        )
        (output / "summary.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (output / "report.md").write_text(report_md, encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        nargs="?",
        default="zero-baselines",
        choices=("zero-baselines", "smoke-all", "live-ollama"),
    )
    parser.add_argument("--limit", type=int, help="Balanced RU/EN session limit (max 12)")
    parser.add_argument("--noise-blocks", type=int, default=5, help="Noise blocks per round")
    parser.add_argument("--trigger-tokens", type=int, default=1200, help="Rolling trigger tokens")
    parser.add_argument(
        "--counter-preset",
        choices=tuple(sorted(CALIBRATED_CYRILLIC_PRESETS)),
        default="qwen",
        help="Calibrated Cyrillic token counter preset matching the target model",
    )
    parser.add_argument("--use-tiktoken", action="store_true", help="Use tiktoken o200k_base")
    parser.add_argument("--ollama-model", help="Local Ollama model for both roles")
    parser.add_argument("--ollama-summarizer", help="Optional separate Ollama summarizer")
    parser.add_argument("--ollama-downstream", help="Optional separate Ollama downstream")
    parser.add_argument("--base-url", default="http://localhost:11434/v1")
    parser.add_argument("--reasoning-effort", choices=("none", "low", "medium", "high"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    counter = (
        tiktoken_counter("o200k_base")
        if args.use_tiktoken
        else calibrated_script_counter(args.counter_preset)
    )
    prov_extra = {"reasoning_effort": args.reasoning_effort, "use_tiktoken": args.use_tiktoken}

    if args.command == "zero-baselines":
        res = run_stage_c(
            modes=STAGE_C_ZERO_MODES,
            limit=args.limit,
            noise_blocks_per_round=args.noise_blocks,
            trigger_tokens=args.trigger_tokens,
            counter=counter,
            counter_preset=args.counter_preset,
            output=args.output,
            resume=args.resume,
            live=False,
            provenance_settings=prov_extra,
        )
        print(format_stage_c_markdown(res["summary"], live=False), end="")
        return 0

    if args.command == "smoke-all":
        fake_sum = MeteredModel(
            CallableModel(lambda m, n: "Краткая сводка / Compact summary."),
            name="fake-summarizer",
            counter=counter,
            stages=("summary",),
        )
        fake_down = MeteredModel(
            CallableModel(lambda m, n: "{}"),
            name="fake-downstream",
            counter=counter,
            stages=("downstream",),
        )
        res = run_stage_c(
            modes=STAGE_C_ALL_MODES,
            limit=args.limit or 4,
            noise_blocks_per_round=args.noise_blocks,
            trigger_tokens=args.trigger_tokens,
            summarizer=fake_sum,
            downstream=fake_down,
            counter=counter,
            counter_preset=args.counter_preset,
            output=args.output,
            resume=args.resume,
            live=False,
            provenance_settings=prov_extra,
        )
        print(format_stage_c_markdown(res["summary"], live=False), end="")
        return 0

    if not args.limit or args.limit <= 0:
        parser.error("live-ollama requires an explicit positive --limit")
    sum_name = args.ollama_summarizer or args.ollama_model
    down_name = args.ollama_downstream or args.ollama_model
    if not sum_name or not down_name:
        parser.error(
            "live-ollama requires --ollama-model or both --ollama-summarizer/--ollama-downstream"
        )
    summarizer = build_ollama_model(
        sum_name,
        counter=counter,
        base_url=args.base_url,
        stages=("summary", "verification"),
        reasoning_effort=args.reasoning_effort,
    )
    downstream = build_ollama_model(
        down_name,
        counter=counter,
        base_url=args.base_url,
        stages=("downstream",),
        reasoning_effort=args.reasoning_effort,
    )
    res = run_stage_c(
        modes=STAGE_C_ALL_MODES,
        limit=args.limit,
        noise_blocks_per_round=args.noise_blocks,
        trigger_tokens=args.trigger_tokens,
        summarizer=summarizer,
        downstream=downstream,
        counter=counter,
        counter_preset=args.counter_preset,
        output=args.output,
        resume=args.resume,
        live=True,
        provenance_settings=prov_extra,
    )
    print(format_stage_c_markdown(res["summary"], live=True), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
