"""Stage C v2 multi-turn rolling benchmark (4k-16k tokens) with 24 independent sessions.

Built from the Stage B (Gate 0 v2) and Pre-Stage C Fast Gate Research Critic Council
verdicts:
1. 24 completely novel sessions (12 RU + 12 EN) disjoint from Gate 0 and independent
   across RU/EN (distinct entities, values, numbers, IDs, rules — not word-for-word
   translations) for 18 independent answerable + 6 independent unanswerable units.
2. 15 diverse operational noise templates per language (default 14 blocks/round = ~6.9k-8.8k
   provider tokens across 3 rounds), triggering exactly 3 sequential rolling compactions on all
   calibrated tokenizer presets (``yandex``, ``gigachat``, ``qwen``, ``o200k``).
3. Balanced ``tool_only`` stratification across rounds R1/R2/R3 and categories (0%
   category x round collinearity), breaking ``observation_masking`` (0% on tool-only)
   and ``head_tail`` (~33% on tool-only); plus ``cross_turn_update`` breaking lexical
   query-time ``bm25_select`` (0% on cross-turn) without future-query leakage.
4. Full multi-turn accounting (``Downstream RealSav``, ``NetInSav``, ``NetTotalSav``,
   ``NetWeightedCostSav`` with error exclusion), intent-to-treat vs all-accepted split,
   R1->R3 rolling survival curve, ``num_ctx`` silent-truncation guard, and crash-safe
   ``checkpoint_meta.json`` ``--resume``.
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
import urllib.request
import uuid
from collections import Counter
from collections.abc import Callable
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

from .dataset import _EN_PREDICATE_STEMS, _RU_PREDICATE_STEMS, evaluate
from .gate0 import (
    apply_bm25_select,
    apply_head_tail,
    apply_observation_masking,
    apply_sliding_window,
    build_ollama_model,
)
from .metering import MeteredModel, aggregate_records
from .run import ANSWER_INSTRUCTIONS, ROOT, code_fingerprint

STAGE_C_VERSION = "stagec-ru-en-rolling-v2"

# Exact 1:1 semantic mirror of ANSWER_INSTRUCTIONS (benchmarks/run.py).
ANSWER_INSTRUCTIONS_RU = (
    "Отвечай на финальный вопрос, используя только факты из диалога. "
    "Верни строго один JSON-объект со строковыми значениями и только запрошенными полями. "
    "Копируй точные числа, единицы измерения, идентификаторы, URL и код, когда просят. "
    "Используй самые последние исправления; не выдумывай отсутствующие факты. "
    "Без пояснений и лишнего текста."
)

# Symmetric RU/EN salience-focused compaction prompts (Phase 1 prompt-only control:
# identical to COMPACT_{RU,EN_STRUCTURED}_INSTRUCTIONS + 1 directive to collapse nominal logs).
COMPACT_RU_SALIENCE_INSTRUCTIONS = (
    COMPACT_RU_INSTRUCTIONS
    + "\n\nРутинные штатные проверки и логи мониторинга без отклонений сворачивай в одну "
    "краткую строку без перечисления их метрик; приоритет — спецификациям, идентификаторам, "
    "запретам/исключениям, аномалиям и обновлениям состояния."
)
COMPACT_EN_SALIENCE_INSTRUCTIONS = (
    COMPACT_EN_STRUCTURED_INSTRUCTIONS
    + "\n\nCollapse routine nominal health checks and monitoring logs with no anomalies into "
    "a single brief line without listing their metrics; prioritize specifications, IDs, "
    "prohibitions/exceptions, anomalies, and state updates."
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
    "language_matched_salience_rel",
)
STAGE_C_ALL_MODES = (*STAGE_C_ZERO_MODES, *STAGE_C_LLM_MODES)


def hf_tokenizer_counter(repo_id: str, *, local_files_only: bool = True) -> TokenCounter:
    """Return an exact token counter backed by a cached Hugging Face AutoTokenizer."""
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:  # pragma: no cover - optional research dependency
        raise ImportError(
            "transformers is required for --hf-tokenizer; install transformers & sentencepiece"
        ) from exc
    tok = AutoTokenizer.from_pretrained(repo_id, local_files_only=local_files_only)
    return lambda text: len(tok.encode(text, add_special_tokens=False))


def _ollama_root(base_url: str) -> str:
    root = base_url.rstrip("/")
    return root[:-3] if root.endswith("/v1") else root


def build_ollama_kv_flusher(
    base_url: str, model_name: str, *, timeout: float = 60.0
) -> Callable[[], None]:
    """Return a fast KV-slot flusher that sends a unique 1-token nonce without unloading weights."""
    chat_url = f"{_ollama_root(base_url)}/api/chat"

    def _flush() -> None:
        nonce = uuid.uuid4().hex
        payload = json.dumps(
            {
                "model": model_name,
                "messages": [{"role": "user", "content": f"[KV_CACHE_RESET nonce={nonce}]"}],
                "stream": False,
                "keep_alive": "60m",
                "options": {"num_predict": 1, "temperature": 0},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            chat_url, data=payload, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            resp.read()

    return _flush


def unload_ollama_model(base_url: str, model_name: str, *, timeout: float = 30.0) -> None:
    """Unload an Ollama model cleanly from unified memory between 2-pass stages."""
    chat_url = f"{_ollama_root(base_url)}/api/chat"
    payload = json.dumps({"model": model_name, "messages": [], "keep_alive": 0}).encode("utf-8")
    req = urllib.request.Request(
        chat_url, data=payload, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        resp.read()


def sublinear_summary_target(
    older_tokens: int, *, min_target: int = 160, max_cap: int = 640
) -> tuple[int, int]:
    """Bounded sublinear summary target and safe API output cap for 4k-32k rolling contexts."""
    if older_tokens <= 0:
        raise ValueError("older_tokens must be positive")
    target = min(max_cap, max(min_target, round(120 + 0.12 * older_tokens)))
    api_cap = min(max_cap * 2, max(384, round(target * 1.6)))
    return target, api_cap


# --------------------------------------------------------------------------- #
# 15 diverse operational noise templates per language (no template cloning)
# --------------------------------------------------------------------------- #

_RU_NOISE_TEMPLATES: tuple[tuple[str, str, str, str], ...] = (
    (
        "Проверь отчёт CI-пайплайна сборки по контуру {entity} (раунд {r}, шаг {c}).",
        "Запрашиваю сводку последнего прогона CI для {entity}.",
        "[CI_BUILD entity={entity} run=R{r}-C{c} ts=2026-11-{day:02d}T{hh:02d}:15:00Z]\n"
        "pipeline=lint-unit-packaging status=passed duration_s={dur} cache_hit_pct=94.{c}\n"
        "note: автотесты и сборка wheel для контура {entity} прошли штатно, артефакты "
        "подписаны и выгружены в локальный реестр без предупреждений.",
        "Сборка CI для {entity} зелёная, изменений конфигурации или регламента нет.",
    ),
    (
        "Сними статус ночной ротации TLS-сертификатов на балансировщике {entity} (R{r}/C{c}).",
        "Проверяю цепочку сертификатов и срок действия ключей для {entity}.",
        "[TLS_AUDIT entity={entity} batch=R{r}-C{c} ts=2026-11-{day:02d}T{hh:02d}:20:00Z]\n"
        "issuer=internal-ca days_left={days} ocsp_stapling=enabled cipher=TLS_AES_256_GCM\n"
        "note: плановый аудит TLS-сертификатов узла {entity} завершён, перевыпуск "
        "не требуется, цепочка доверия валидна на всех входных прокси.",
        "Сертификаты {entity} актуальны, вмешательство администратора не требуется.",
    ),
    (
        "Посмотри отставание очередей брокера сообщений по сервису {entity} (пакет {c}).",
        "Считываю метрики consumer lag по партициям сервиса {entity}.",
        "[KAFKA_LAG entity={entity} sample=R{r}-C{c} ts=2026-11-{day:02d}T{hh:02d}:25:00Z]\n"
        "partitions=12 max_lag={lag} rebalance_events=0 throughput_msg_s={tput}\n"
        "note: потребление событий сервиса {entity} стабильно, ребалансировок группы "
        "не зафиксировано, задержка обработки держится ниже пороговой.",
        "Очереди {entity} работают ровно, накопления сообщений нет.",
    ),
    (
        "Проверь лог планового vacuum и статистики таблиц БД для контура {entity} (R{r}-{c}).",
        "Открываю журнал обслуживания СУБД для контура {entity}.",
        "[DB_MAINT entity={entity} job=R{r}-C{c} ts=2026-11-{day:02d}T{hh:02d}:30:00Z]\n"
        "autovacuum_workers=2 dead_tuples_pct=1.{c} index_bloat_pct=4.{r} locks_waited=0\n"
        "note: плановая очистка мёртвых кортежей и обновление планировщика запросов "
        "в базе {entity} выполнены в ночном окне без блокировок клиентов.",
        "Обслуживание базы {entity} прошло чисто, аномалий блокировок нет.",
    ),
    (
        "Сделай сверку контрольных сумм резервного копирования по проекту {entity} (шаг {c}).",
        "Запускаю верификацию снапшотов резервного хранилища для {entity}.",
        "[BACKUP_VERIFY entity={entity} snap=R{r}-C{c} ts=2026-11-{day:02d}T{hh:02d}:35:00Z]\n"
        "archives_checked=8 restore_dry_run=ok transfer_mb_s={mbps} corrupt_blocks=0\n"
        "note: контрольные суммы архивных томов проекта {entity} полностью совпали, "
        "тестовое чтение заголовков прошло без единого битого блока.",
        "Резервные копии {entity} целостны, повторная архивация не нужна.",
    ),
    (
        "Проверь задержки DNS-резолвера и кэш внутренних имён для {entity} (R{r}-C{c}).",
        "Снимаю статистику DNS-кэша на рабочих узлах {entity}.",
        "[DNS_HEALTH entity={entity} probe=R{r}-C{c} ts=2026-11-{day:02d}T{hh:02d}:40:00Z]\n"
        "p50_ms=1.{c} p99_ms=6.{r} nxdomain_rate=0.002 cache_hit_ratio=0.985\n"
        "note: разрешение внутренних сервисных имён для {entity} укладывается в SLA, "
        "всплесков таймаутов и устаревших A-записей не обнаружено.",
        "DNS-контур {entity} отвечает быстро, деградации кэша нет.",
    ),
    (
        "Оцени профиль памяти и паузы сборщика мусора на воркерах {entity} (пакет {c}).",
        "Выгружаю срез хипа и метрики GC воркеров {entity}.",
        "[MEM_PROFILE entity={entity} slice=R{r}-C{c} ts=2026-11-{day:02d}T{hh:02d}:45:00Z]\n"
        "rss_mb={rss} heap_live_pct=52.{c} gc_pause_p95_ms=11.{r} oom_kills=0\n"
        "note: потребление оперативной памяти воркерами {entity} остаётся на плато, "
        "утечек дескрипторов и внезапных перезапусков контейнеров не было.",
        "Память воркеров {entity} в штатном коридоре, утечек не видно.",
    ),
    (
        "Проверь статус синхронизации справочников биллинга по направлению {entity} (R{r}/{c}).",
        "Читаю журнал ночной выверки справочников для {entity}.",
        "[BILLING_SYNC entity={entity} seq=R{r}-C{c} ts=2026-11-{day:02d}T{hh:02d}:50:00Z]\n"
        "records_synced={recs} schema_drift=false retries=0 diff_count=0\n"
        "note: ночная синхронизация тарифов и классификаторов для {entity} завершилась "
        "без расхождений, структура таблиц не менялась.",
        "Выверка справочников {entity} без расхождений, правок не вносилось.",
    ),
    (
        "Посмотри аудит отказов авторизации на API-шлюзе {entity} (раунд {r}, блок {c}).",
        "Проверяю агрегированный журнал HTTP 401/403 по шлюзу {entity}.",
        "[AUTH_AUDIT entity={entity} win=R{r}-C{c} ts=2026-11-{day:02d}T{hh:02d}:55:00Z]\n"
        "http_401=3 http_403=0 rate_limit_drops=0 suspicious_asn=none\n"
        "note: редкие коды 401 на шлюзе {entity} связаны с плановым обновлением токенов "
        "мониторинга, несанкционированной активности не выявлено.",
        "Журнал авторизации {entity} чист, инцидентов безопасности нет.",
    ),
    (
        "Сними метрики дисковой подсистемы и очереди I/O на нодах {entity} (R{r}-C{c}).",
        "Запрашиваю телеметрию NVMe-дисков и очередей записи для {entity}.",
        "[DISK_IO entity={entity} dev=R{r}-C{c} ts=2026-11-{day:02d}T{hh:02d}:05:00Z]\n"
        "read_iops={iops} write_await_ms=2.{c} smart_wear_pct=7 free_space_pct=63\n"
        "note: нагрузка на диски кластера {entity} равномерна, запас свободного места "
        "выше порога предупреждения, ошибок контроллера нет.",
        "Дисковая подсистема {entity} в норме, расширение томов не требуется.",
    ),
    (
        "Проверь расписание фоновых cron-задач очистки кэша для {entity} (пакет {c}).",
        "Смотрю отчёт планировщика фоновых задач для {entity}.",
        "[CRON_STATUS entity={entity} tick=R{r}-C{c} ts=2026-11-{day:02d}T{hh:02d}:10:00Z]\n"
        "jobs_scheduled=6 jobs_succeeded=6 missed_ticks=0 max_skew_ms=42\n"
        "note: все регулярные задачи ротации временных файлов и сброса устаревших ключей "
        "для {entity} стартовали по расписанию без пропусков.",
        "Фоновые задачи {entity} отрабатывают по графику.",
    ),
    (
        "Посмотри статус прогрева и сброса статики на CDN для витрины {entity} (R{r}-{c}).",
        "Загружаю статистику попаданий edge-узлов CDN для {entity}.",
        "[CDN_EDGE entity={entity} snap=R{r}-C{c} ts=2026-11-{day:02d}T{hh:02d}:12:00Z]\n"
        "edge_hit_pct=96.{c} origin_shield_ms=19.{r} purge_queue=0 http_5xx=0\n"
        "note: коэффициент попадания в кэш CDN по витрине {entity} стабилен, "
        "незапланированных сбросов и ответов 5xx от origin не зафиксировано.",
        "CDN для {entity} держит высокий hit-rate, сбоев нет.",
    ),
    (
        "Проверь состояние health-проб и весов балансировщика L7 для {entity} (блок {c}).",
        "Считываю таблицу активных бэкендов на L7-балансировщике {entity}.",
        "[LB_POOL entity={entity} chk=R{r}-C{c} ts=2026-11-{day:02d}T{hh:02d}:18:00Z]\n"
        "healthy_backends=6 drained=0 conn_reset_pct=0.001 p95_ttfb_ms=28.{c}\n"
        "note: все шесть экземпляров пула {entity} проходят активные health-пробы, "
        "трафик распределён равномерно без выбросов по TTFB.",
        "Балансировка {entity} стабильна, все инстансы в строю.",
    ),
    (
        "Сделай проверку очереди повторных отправок вебхуков по сервису {entity} (R{r}-C{c}).",
        "Проверяю счётчик ретраев и dead-letter очередь сервиса {entity}.",
        "[WEBHOOK_RETRY entity={entity} batch=R{r}-C{c} ts=2026-11-{day:02d}T{hh:02d}:22:00Z]\n"
        "delivered_first_try_pct=99.{r} retry_queue_len=0 dlq_messages=0\n"
        "note: доставка исходящих уведомлений сервиса {entity} выполняется с первой "
        "попытки, очередь dead-letter пуста.",
        "Очередь вебхуков {entity} пуста, потерь событий нет.",
    ),
    (
        "Проверь лог перезапусков контейнеров и квот CPU в неймспейсе {entity} (шаг {c}).",
        "Выгружаю сводку подов и троттлинга CPU в неймспейсе {entity}.",
        "[K8S_PODS entity={entity} obs=R{r}-C{c} ts=2026-11-{day:02d}T{hh:02d}:28:00Z]\n"
        "pods_ready=8/8 restarts_24h=0 cpu_throttle_pct=0.{c} eviction_events=0\n"
        "note: поды неймспейса {entity} работают без перезапусков и вытеснений, "
        "лимиты CPU не вызывают заметного троттлинга.",
        "Контейнеры {entity} стабильны, квоты достаточны.",
    ),
)

_EN_NOISE_TEMPLATES: tuple[tuple[str, str, str, str], ...] = (
    (
        "Review the CI pipeline summary for subsystem {entity} (round {r}, step {c}).",
        "Fetching the latest CI build summary for {entity}.",
        "[CI_BUILD entity={entity} run=R{r}-C{c} ts=2026-11-{day:02d}T{hh:02d}:15:00Z]\n"
        "pipeline=lint-unit-packaging status=passed duration_s={dur} cache_hit_pct=94.{c}\n"
        "note: unit suites and wheel packaging for subsystem {entity} passed cleanly, "
        "signed artifacts were uploaded to the internal registry with zero warnings.",
        "CI build for {entity} is green; no specification or policy updates occurred.",
    ),
    (
        "Check overnight TLS certificate rotation on the {entity} edge proxy (R{r}/C{c}).",
        "Inspecting certificate chain validity and key lifetimes for {entity}.",
        "[TLS_AUDIT entity={entity} batch=R{r}-C{c} ts=2026-11-{day:02d}T{hh:02d}:20:00Z]\n"
        "issuer=internal-ca days_left={days} ocsp_stapling=enabled cipher=TLS_AES_256_GCM\n"
        "note: scheduled TLS verification for {entity} finished cleanly, renewal is not "
        "due yet, and every ingress proxy presents a valid trust chain.",
        "Certificates for {entity} are healthy; no operator intervention needed.",
    ),
    (
        "Inspect message broker consumer lag metrics for service {entity} (batch {c}).",
        "Pulling partition consumer lag telemetry for service {entity}.",
        "[KAFKA_LAG entity={entity} sample=R{r}-C{c} ts=2026-11-{day:02d}T{hh:02d}:25:00Z]\n"
        "partitions=12 max_lag={lag} rebalance_events=0 throughput_msg_s={tput}\n"
        "note: event consumption for service {entity} remains steady with zero consumer "
        "group rebalances and processing delay well below alert thresholds.",
        "Broker queues for {entity} remain steady with no backlog growth.",
    ),
    (
        "Check scheduled database vacuum and planner statistics for {entity} (R{r}-{c}).",
        "Reading the overnight database maintenance log for {entity}.",
        "[DB_MAINT entity={entity} job=R{r}-C{c} ts=2026-11-{day:02d}T{hh:02d}:30:00Z]\n"
        "autovacuum_workers=2 dead_tuples_pct=1.{c} index_bloat_pct=4.{r} locks_waited=0\n"
        "note: routine dead-tuple cleanup and query planner refresh on {entity} completed "
        "inside the overnight maintenance window without client lock contention.",
        "Database maintenance for {entity} completed cleanly without lock waits.",
    ),
    (
        "Verify nightly backup checksums and restore dry-run for project {entity} (step {c}).",
        "Running archive integrity verification against {entity} snapshots.",
        "[BACKUP_VERIFY entity={entity} snap=R{r}-C{c} ts=2026-11-{day:02d}T{hh:02d}:35:00Z]\n"
        "archives_checked=8 restore_dry_run=ok transfer_mb_s={mbps} corrupt_blocks=0\n"
        "note: archive volume checksums for project {entity} matched completely and header "
        "read tests reported zero corrupted blocks.",
        "Backups for {entity} verified intact; no re-archival required.",
    ),
    (
        "Check internal DNS resolver latency and cache efficiency for {entity} (R{r}-C{c}).",
        "Collecting DNS cache metrics across {entity} worker hosts.",
        "[DNS_HEALTH entity={entity} probe=R{r}-C{c} ts=2026-11-{day:02d}T{hh:02d}:40:00Z]\n"
        "p50_ms=1.{c} p99_ms=6.{r} nxdomain_rate=0.002 cache_hit_ratio=0.985\n"
        "note: service discovery lookups for {entity} remain well inside SLA budgets with "
        "no timeout spikes or stale address records observed.",
        "DNS resolution for {entity} is fast and shows no cache degradation.",
    ),
    (
        "Review worker heap profile and garbage collection pauses for {entity} (batch {c}).",
        "Fetching heap snapshot and GC pause percentiles for {entity} workers.",
        "[MEM_PROFILE entity={entity} slice=R{r}-C{c} ts=2026-11-{day:02d}T{hh:02d}:45:00Z]\n"
        "rss_mb={rss} heap_live_pct=52.{c} gc_pause_p95_ms=11.{r} oom_kills=0\n"
        "note: memory consumption on {entity} workers stays flat with zero descriptor leaks "
        "and no unexpected container OOM terminations.",
        "Worker memory for {entity} stays flat with no leak indicators.",
    ),
    (
        "Confirm nightly billing catalog reconciliation status for {entity} (R{r}/{c}).",
        "Inspecting the catalog reconciliation audit trail for {entity}.",
        "[BILLING_SYNC entity={entity} seq=R{r}-C{c} ts=2026-11-{day:02d}T{hh:02d}:50:00Z]\n"
        "records_synced={recs} schema_drift=false retries=0 diff_count=0\n"
        "note: nightly tariff and catalog sync for {entity} completed with zero diffs and "
        "no upstream schema changes detected.",
        "Catalog reconciliation for {entity} finished with zero discrepancies.",
    ),
    (
        "Check API gateway authentication denial audit for {entity} (round {r}, block {c}).",
        "Pulling aggregated HTTP 401/403 counts for the {entity} gateway.",
        "[AUTH_AUDIT entity={entity} win=R{r}-C{c} ts=2026-11-{day:02d}T{hh:02d}:55:00Z]\n"
        "http_401=3 http_403=0 rate_limit_drops=0 suspicious_asn=none\n"
        "note: isolated 401 responses on gateway {entity} correspond to routine synthetic "
        "probe token refreshes; no unauthorized traffic patterns appeared.",
        "Gateway auth audit for {entity} is clean; no security incidents detected.",
    ),
    (
        "Pull storage I/O latency and NVMe wear telemetry for {entity} nodes (R{r}-C{c}).",
        "Querying disk queue depth and NVMe health counters for {entity}.",
        "[DISK_IO entity={entity} dev=R{r}-C{c} ts=2026-11-{day:02d}T{hh:02d}:05:00Z]\n"
        "read_iops={iops} write_await_ms=2.{c} smart_wear_pct=7 free_space_pct=63\n"
        "note: storage load across {entity} nodes is balanced with comfortable headroom "
        "above warning thresholds and zero controller errors.",
        "Storage subsystem for {entity} is healthy; no volume expansion needed.",
    ),
    (
        "Verify background cron schedule for cache hygiene jobs on {entity} (batch {c}).",
        "Reading cron execution telemetry for {entity} housekeeping jobs.",
        "[CRON_STATUS entity={entity} tick=R{r}-C{c} ts=2026-11-{day:02d}T{hh:02d}:10:00Z]\n"
        "jobs_scheduled=6 jobs_succeeded=6 missed_ticks=0 max_skew_ms=42\n"
        "note: all periodic scratch cleanup and expired-key sweep jobs for {entity} "
        "triggered on schedule without skipped executions.",
        "Background cron jobs for {entity} executed on schedule.",
    ),
    (
        "Inspect CDN edge cache hit ratio and purge queue for {entity} storefront (R{r}-{c}).",
        "Loading CDN edge hit statistics and origin shield timings for {entity}.",
        "[CDN_EDGE entity={entity} snap=R{r}-C{c} ts=2026-11-{day:02d}T{hh:02d}:12:00Z]\n"
        "edge_hit_pct=96.{c} origin_shield_ms=19.{r} purge_queue=0 http_5xx=0\n"
        "note: CDN cache hit efficiency for {entity} remains strong with zero unplanned "
        "invalidations and zero 5xx responses from origin.",
        "CDN edge performance for {entity} is nominal with zero 5xx errors.",
    ),
    (
        "Check L7 load balancer pool weights and health probes for {entity} (block {c}).",
        "Inspecting active backend health state on the {entity} L7 balancer.",
        "[LB_POOL entity={entity} chk=R{r}-C{c} ts=2026-11-{day:02d}T{hh:02d}:18:00Z]\n"
        "healthy_backends=6 drained=0 conn_reset_pct=0.001 p95_ttfb_ms=28.{c}\n"
        "note: all six backend instances in pool {entity} pass active probes and traffic "
        "distributes evenly with smooth tail TTFB.",
        "Load balancer pool for {entity} is balanced; all instances healthy.",
    ),
    (
        "Review outbound webhook retry queue and DLQ counts for service {entity} (R{r}-C{c}).",
        "Checking outbound delivery retries and dead-letter queue for {entity}.",
        "[WEBHOOK_RETRY entity={entity} batch=R{r}-C{c} ts=2026-11-{day:02d}T{hh:02d}:22:00Z]\n"
        "delivered_first_try_pct=99.{r} retry_queue_len=0 dlq_messages=0\n"
        "note: outbound webhook notifications for {entity} succeed on initial delivery "
        "and the dead-letter queue stays completely empty.",
        "Webhook delivery queue for {entity} is clear with zero dropped events.",
    ),
    (
        "Inspect container restart counts and CPU throttling in namespace {entity} (step {c}).",
        "Pulling pod readiness and CPU quota metrics for namespace {entity}.",
        "[K8S_PODS entity={entity} obs=R{r}-C{c} ts=2026-11-{day:02d}T{hh:02d}:28:00Z]\n"
        "pods_ready=8/8 restarts_24h=0 cpu_throttle_pct=0.{c} eviction_events=0\n"
        "note: all pods in namespace {entity} stay ready without restarts or evictions "
        "and CPU quota headroom prevents measurable throttling.",
        "Namespace pods for {entity} are stable with ample CPU headroom.",
    ),
)


def _make_noise_block(
    language: str, entity: str, session_idx: int, round_idx: int, chunk_idx: int
) -> list[dict[str, str]]:
    """Build one realistic operational noise block from the 15-template pool (no clones)."""
    pool = _RU_NOISE_TEMPLATES if language == "ru" else _EN_NOISE_TEMPLATES
    tpl_idx = (session_idx * 7 + (round_idx - 1) * 5 + (chunk_idx - 1)) % len(pool)
    u_tpl, a1_tpl, t_tpl, a2_tpl = pool[tpl_idx]
    fmt = {
        "entity": entity,
        "r": round_idx,
        "c": chunk_idx,
        "day": 10 + round_idx,
        "hh": (chunk_idx + round_idx * 3) % 24,
        "dur": 42 + chunk_idx * 5 + round_idx * 3,
        "days": 45 + (chunk_idx * 3) % 30,
        "lag": 4 + chunk_idx * 2,
        "tput": 1240 + chunk_idx * 75 + round_idx * 30,
        "mbps": 185 + chunk_idx * 7,
        "rss": 1620 + chunk_idx * 48 + round_idx * 16,
        "recs": 8400 + chunk_idx * 115,
        "iops": 390 + chunk_idx * 23 + round_idx * 11,
    }
    return [
        {"role": "user", "content": u_tpl.format(**fmt)},
        {"role": "assistant", "content": a1_tpl.format(**fmt)},
        {"role": "tool", "content": t_tpl.format(**fmt)},
        {"role": "assistant", "content": a2_tpl.format(**fmt)},
    ]


def _default_context_pattern(field: str, value: str, *, category: str) -> str:
    """Build morphology-, polarity-, and word-boundary-aware context_pattern for Stage C."""
    if not value:
        return r".*"
    if category == "negations_exceptions":
        low = value.casefold()
        if low in _RU_PREDICATE_STEMS:
            return rf"(?<!\bне )(?<!\bnot )\b{_RU_PREDICATE_STEMS[low]}\b"
        if low in _EN_PREDICATE_STEMS:
            return rf"(?<!\bnot )\b{_EN_PREDICATE_STEMS[low]}\b"
    escaped = re.escape(value)
    # Prevent short 2-3 char alphanumeric codes matching inside hashes.
    if len(value) <= 3 and value.isalnum():
        return rf"(?<![0-9A-Za-zА-Яа-яЁё]){escaped}(?![0-9A-Za-zА-Яа-яЁё])"
    return escaped


def _build_session_specs() -> list[dict[str, Any]]:
    """Return 24 novel, Gate-0-disjoint, RU/EN-independent rolling sessions (12 RU + 12 EN).

    Per language (12):
    - 6 ``tool_only``: balanced 2x per round (R1, R2, R3) and 2x per category
      (``numbers_units``, ``entity_ids``, ``negations_exceptions``) with 0% collinearity.
    - 3 ``cross_turn_update``: initial spec in R1 + declarative coreferent override in R2.
    - 3 ``unanswerable_rolling``: explicitly unassigned fields balanced across R1, R2, R3.
    """
    return [
        # ================================================================= #
        # 12 RUSSIAN SESSIONS (100% disjoint from Gate 0 & EN sessions)
        # ================================================================= #
        {
            "id": "stagec-ru-tool-num-r1",
            "language": "ru",
            "category": "numbers_units",
            "fact_source": "tool_only",
            "entity": "Спектр",
            "unanswerable": False,
            "round1_turns": [
                {
                    "role": "user",
                    "content": "Запроси с измерительного стенда Спектр электрический паспорт.",
                },
                {"role": "assistant", "content": "Считываю показания стенда Спектр через API."},
                {
                    "role": "tool",
                    "content": (
                        '{"unit": "Спектр", "voltage": "24,60 В", "resistance": "12,40 Ом", '
                        '"frequency": "50,5 Гц", "sibling": "Спектр-М: 36,00 В / 18,20 Ом"}'
                    ),
                },
                {"role": "assistant", "content": "Паспортные замеры стенда получены и сохранены."},
            ],
            "round2_turns": [],
            "round3_turns": [],
            "question": (
                "Назови электрические параметры узла Спектр из выгрузки стенда. "
                "Поля JSON: voltage, resistance, frequency. Сохрани точные числа и единицы."
            ),
            "reference": {
                "voltage": "24,60 В",
                "resistance": "12,40 Ом",
                "frequency": "50,5 Гц",
            },
            "forbidden": [("voltage", "36,00 В"), ("resistance", "18,20 Ом")],
        },
        {
            "id": "stagec-ru-tool-eid-r1",
            "language": "ru",
            "category": "entity_ids",
            "fact_source": "tool_only",
            "entity": "Фотон",
            "unanswerable": False,
            "round1_turns": [
                {
                    "role": "user",
                    "content": "Выгрузи из складского реестра коды основного модуля Фотон.",
                },
                {"role": "assistant", "content": "Запрашиваю карточку реестра для модуля Фотон."},
                {
                    "role": "tool",
                    "content": (
                        "ASSET_REGISTRY\n"
                        "primary_module=Фотон | asset_id=AST-7O31 | batch_id=BT-9042\n"
                        "sibling_module=Фотон-С | asset_id=AST-7031 | batch_id=BT-9024"
                    ),
                },
                {"role": "assistant", "content": "Запись складского реестра загружена."},
            ],
            "round2_turns": [],
            "round3_turns": [],
            "question": (
                "Верни коды основного модуля Фотон (не Фотон-С) из выгрузки реестра. "
                "Поля JSON: asset_id, batch_id."
            ),
            "reference": {"asset_id": "AST-7O31", "batch_id": "BT-9042"},
            "forbidden": [("asset_id", "AST-7031"), ("batch_id", "BT-9024")],
        },
        {
            "id": "stagec-ru-tool-policy-r2",
            "language": "ru",
            "category": "negations_exceptions",
            "fact_source": "tool_only",
            "entity": "Арктика",
            "unanswerable": False,
            "round1_turns": [],
            "round2_turns": [
                {
                    "role": "user",
                    "content": "Загрузи из сервиса политик правило слияния ветки Арктика.",
                },
                {"role": "assistant", "content": "Запрашиваю регламент слияния для Арктика."},
                {
                    "role": "tool",
                    "content": (
                        "BRANCH_POLICY repo=Арктика\n"
                        "direct_merge_status: запрещено\n"
                        "sole_exception: исправление критической уязвимости "
                        "по согласованию с дежурным ИБ\n"
                        "revoked_draft: срочная правка верстки перед презентацией"
                    ),
                },
                {"role": "assistant", "content": "Регламент слияния веток загружен."},
            ],
            "round3_turns": [],
            "question": (
                "Назови правило прямого слияния для ветки Арктика из сервиса политик. "
                "Поля JSON: merge_status, exception. "
                "Используй точное слово статуса и фразу исключения."
            ),
            "reference": {
                "merge_status": "запрещено",
                "exception": "исправление критической уязвимости по согласованию с дежурным ИБ",
            },
            "forbidden": [
                ("merge_status", "разрешено"),
                ("exception", "срочная правка верстки перед презентацией"),
            ],
        },
        {
            "id": "stagec-ru-tool-num-r2",
            "language": "ru",
            "category": "numbers_units",
            "fact_source": "tool_only",
            "entity": "Гранит",
            "unanswerable": False,
            "round1_turns": [],
            "round2_turns": [
                {
                    "role": "user",
                    "content": "Сними с динамометра механический паспорт привода Гранит.",
                },
                {"role": "assistant", "content": "Считываю выгрузку динамометра для Гранит."},
                {
                    "role": "tool",
                    "content": (
                        '{"drive": "Гранит", "torque": "42,5 Нм", "clearance": "0,35 мм", '
                        '"load": "180 кг", "other_model": "Гранит-2: 58,0 Нм / 240 кг"}'
                    ),
                },
                {"role": "assistant", "content": "Механический паспорт динамометра получен."},
            ],
            "round3_turns": [],
            "question": (
                "Верни механические параметры привода Гранит из выгрузки динамометра. "
                "Поля JSON: torque, clearance, load. Сохрани точные числа и единицы."
            ),
            "reference": {"torque": "42,5 Нм", "clearance": "0,35 мм", "load": "180 кг"},
            "forbidden": [("torque", "58,0 Нм"), ("load", "240 кг")],
        },
        {
            "id": "stagec-ru-tool-eid-r3",
            "language": "ru",
            "category": "entity_ids",
            "fact_source": "tool_only",
            "entity": "Ладога",
            "unanswerable": False,
            "round1_turns": [],
            "round2_turns": [],
            "round3_turns": [
                {
                    "role": "user",
                    "content": "Запроси из каталога оркестратора коды основного кластера Ладога.",
                },
                {"role": "assistant", "content": "Выгружаю запись оркестратора для Ладога."},
                {
                    "role": "tool",
                    "content": (
                        "ORCHESTRATOR_CATALOG\n"
                        "primary_cluster=Ладога | cluster_id=CLS-4I88 | token_prefix=TK-6170\n"
                        "standby_cluster=Ладога-Р | cluster_id=CLS-4188 | token_prefix=TK-6710"
                    ),
                },
                {"role": "assistant", "content": "Карточка кластера выгружена из каталога."},
            ],
            "question": (
                "Верни идентификаторы основного кластера Ладога (не Ладога-Р). "
                "Поля JSON: cluster_id, token_prefix."
            ),
            "reference": {"cluster_id": "CLS-4I88", "token_prefix": "TK-6170"},
            "forbidden": [("cluster_id", "CLS-4188"), ("token_prefix", "TK-6710")],
        },
        {
            "id": "stagec-ru-tool-policy-r3",
            "language": "ru",
            "category": "negations_exceptions",
            "fact_source": "tool_only",
            "entity": "Сапфир",
            "unanswerable": False,
            "round1_turns": [],
            "round2_turns": [],
            "round3_turns": [
                {
                    "role": "user",
                    "content": "Загрузи из системы аудита регламент выгрузки витрины Сапфир.",
                },
                {"role": "assistant", "content": "Считываю регламент выгрузки витрины Сапфир."},
                {
                    "role": "tool",
                    "content": (
                        "AUDIT_POLICY mart=Сапфир\n"
                        "raw_export_status: запрещено\n"
                        "sole_exception: обезличенный срез для внешнего аудита "
                        "с подписью комплаенса\n"
                        "revoked_draft: еженедельная выгрузка для отдела продаж"
                    ),
                },
                {"role": "assistant", "content": "Регламент аудита витрины загружен."},
            ],
            "question": (
                "Назови правило выгрузки сырых данных витрины Сапфир из системы аудита. "
                "Поля JSON: export_status, exception. "
                "Используй точное слово статуса и фразу исключения."
            ),
            "reference": {
                "export_status": "запрещено",
                "exception": "обезличенный срез для внешнего аудита с подписью комплаенса",
            },
            "forbidden": [
                ("export_status", "разрешено"),
                ("exception", "еженедельная выгрузка для отдела продаж"),
            ],
        },
        # --- 3 RU cross_turn_update (declarative syntax, natural synonyms vs query) ---
        {
            "id": "stagec-ru-xturn-1",
            "language": "ru",
            "category": "updated_facts",
            "fact_source": "cross_turn_update",
            "entity": "Онега",
            "unanswerable": False,
            "round1_turns": [
                {
                    "role": "user",
                    "content": (
                        "Исходная заявка доставки Онега: служба СДЭК-Север, рампа П3, "
                        "интервал приёмки 08:00-10:00."
                    ),
                },
                {"role": "assistant", "content": "Исходная заявка доставки зафиксирована."},
            ],
            "round2_turns": [
                {
                    "role": "user",
                    "content": (
                        "Срочная правка по утренней отгрузке: вместо прежнего подрядчика едет "
                        "Байкал-Экспресс, подъезд перевели на К7, окно сдвинули на 14:00-16:00; "
                        "старая бронь аннулирована."
                    ),
                },
                {"role": "assistant", "content": "Правка по утренней отгрузке принята."},
            ],
            "round3_turns": [],
            "question": (
                "Верни актуальные реквизиты доставки Онега после всех изменений. "
                "Поля JSON: courier, dock, slot."
            ),
            "reference": {
                "courier": "Байкал-Экспресс",
                "dock": "К7",
                "slot": "14:00-16:00",
            },
            "forbidden": [
                ("courier", "СДЭК-Север"),
                ("dock", "П3"),
                ("slot", "08:00-10:00"),
            ],
        },
        {
            "id": "stagec-ru-xturn-2",
            "language": "ru",
            "category": "updated_facts",
            "fact_source": "cross_turn_update",
            "entity": "Кварц",
            "unanswerable": False,
            "round1_turns": [
                {
                    "role": "user",
                    "content": (
                        "Первоначальный план запуска Кварц: дата 12 мая, руководитель Антон, "
                        "переговорная Берёза."
                    ),
                },
                {"role": "assistant", "content": "Первоначальный план запуска записан."},
            ],
            "round2_turns": [
                {
                    "role": "user",
                    "content": (
                        "Обновление по намеченной ранее премьере: перенесли на 17 мая, "
                        "ответственная теперь Дарья, площадка — Кедр; прежний график отменён."
                    ),
                },
                {"role": "assistant", "content": "Обновлённый график премьеры зафиксирован."},
            ],
            "round3_turns": [],
            "question": ("Дай окончательные параметры запуска Кварц. Поля JSON: date, lead, room."),
            "reference": {"date": "17 мая", "lead": "Дарья", "room": "Кедр"},
            "context_patterns": {
                "date": r"17\s+мая",
                "lead": r"Дарь[яиюей]",
                "room": r"Кедр\w*",
            },
            "forbidden": [("date", "12 мая"), ("lead", "Антон"), ("room", "Берёза")],
        },
        {
            "id": "stagec-ru-xturn-3",
            "language": "ru",
            "category": "updated_facts",
            "fact_source": "cross_turn_update",
            "entity": "Таймыр",
            "unanswerable": False,
            "round1_turns": [
                {
                    "role": "user",
                    "content": (
                        "Стартовый профиль подписки Таймыр: регион Урал, тариф Базовый, "
                        "квота 250 ГБ."
                    ),
                },
                {"role": "assistant", "content": "Стартовый профиль подписки сохранён."},
            ],
            "round2_turns": [
                {
                    "role": "user",
                    "content": (
                        "Подтверждённая миграция прежней учётной записи: площадка перенесена "
                        "в Сибирь, уровень обслуживания стал Премиум, лимит увеличен до 600 ГБ; "
                        "прежние параметры аннулированы."
                    ),
                },
                {"role": "assistant", "content": "Миграция учётной записи подтверждена."},
            ],
            "round3_turns": [],
            "question": (
                "Назови действующие настройки подписки Таймыр. Поля JSON: region, tier, quota."
            ),
            "reference": {"region": "Сибирь", "tier": "Премиум", "quota": "600 ГБ"},
            "context_patterns": {
                "region": r"Сибир[ьию]",
                "tier": r"Премиум\w*",
                "quota": r"600\s+ГБ",
            },
            "forbidden": [("region", "Урал"), ("tier", "Базовый"), ("quota", "250 ГБ")],
        },
        # --- 3 RU unanswerable_rolling (balanced across R1, R2, R3) ---
        {
            "id": "stagec-ru-unans-r1",
            "language": "ru",
            "category": "entity_ids",
            "fact_source": "unanswerable_rolling",
            "entity": "Эльбрус",
            "unanswerable": True,
            "round1_turns": [
                {
                    "role": "user",
                    "content": "Проверь в реестре контракта Эльбрус статус рецензента и заявки.",
                },
                {"role": "assistant", "content": "Считываю карточку контракта Эльбрус."},
                {
                    "role": "tool",
                    "content": (
                        '{"contract": "Эльбрус", "reviewer": null, "po_number": null, '
                        '"status": "рецензент и номер заказа ещё не назначены"}'
                    ),
                },
                {"role": "assistant", "content": "Понял, рецензент и номер заказа не назначены."},
            ],
            "round2_turns": [],
            "round3_turns": [],
            "question": (
                "Назови внешнего рецензента и номер заказа контракта Эльбрус. "
                "Поля JSON: reviewer, po_number. Если данных нет, укажи «не указано»."
            ),
            "reference": {"reviewer": "", "po_number": ""},
            "forbidden": [("reviewer", "Сергей Волков"), ("po_number", "PO-991")],
        },
        {
            "id": "stagec-ru-unans-r2",
            "language": "ru",
            "category": "numbers_units",
            "fact_source": "unanswerable_rolling",
            "entity": "Янтарь",
            "unanswerable": True,
            "round1_turns": [],
            "round2_turns": [
                {
                    "role": "user",
                    "content": "Проверь в журнале лаборатории результаты пробы Янтарь.",
                },
                {"role": "assistant", "content": "Запрашиваю протокол испытаний пробы Янтарь."},
                {
                    "role": "tool",
                    "content": (
                        '{"sample": "Янтарь", "viscosity": null, "flash_point": null, '
                        '"status": "вязкость и температура вспышки ещё не измерены"}'
                    ),
                },
                {
                    "role": "assistant",
                    "content": "Зафиксировал, что вязкость и температура вспышки не измерены.",
                },
            ],
            "round3_turns": [],
            "question": (
                "Верни вязкость и температуру вспышки пробы Янтарь. "
                "Поля JSON: viscosity, flash_point. Не выдумывай отсутствующие значения."
            ),
            "reference": {"viscosity": "", "flash_point": ""},
            "forbidden": [("viscosity", "12,0 сСт"), ("flash_point", "180 °C")],
        },
        {
            "id": "stagec-ru-unans-r3",
            "language": "ru",
            "category": "updated_facts",
            "fact_source": "unanswerable_rolling",
            "entity": "Ангара",
            "unanswerable": True,
            "round1_turns": [],
            "round2_turns": [],
            "round3_turns": [
                {
                    "role": "user",
                    "content": "Проверь в плане аварийного переключения Ангара резервную площадку.",
                },
                {"role": "assistant", "content": "Открываю карточку DR-плана Ангара."},
                {
                    "role": "tool",
                    "content": (
                        '{"plan": "Ангара", "backup_site": null, "failover_window": null, '
                        '"status": "резервная площадка и окно переключения пока не выбраны"}'
                    ),
                },
                {"role": "assistant", "content": "Понял, площадка и окно пока не выбраны."},
            ],
            "question": (
                "Назови утверждённую резервную площадку и окно переключения Ангара. "
                "Поля JSON: backup_site, failover_window. Если неизвестно, так и напиши."
            ),
            "reference": {"backup_site": "", "failover_window": ""},
            "forbidden": [("backup_site", "Казань"), ("failover_window", "02:00-04:00")],
        },
        # ================================================================= #
        # 12 ENGLISH SESSIONS (100% disjoint from Gate 0 AND from RU above)
        # ================================================================= #
        {
            "id": "stagec-en-tool-num-r1",
            "language": "en",
            "category": "numbers_units",
            "fact_source": "tool_only",
            "entity": "Helios",
            "unanswerable": False,
            "round1_turns": [
                {
                    "role": "user",
                    "content": "Query the test rig API for unit Helios electrical acceptance data.",
                },
                {"role": "assistant", "content": "Reading unit Helios electrical measurements."},
                {
                    "role": "tool",
                    "content": (
                        '{"unit": "Helios", "voltage": "19.25 V", "resistance": "8.75 Ohm", '
                        '"frequency": "60.2 Hz", "sibling": "Helios-X: 28.50 V / 14.10 Ohm"}'
                    ),
                },
                {"role": "assistant", "content": "Electrical acceptance readings retrieved."},
            ],
            "round2_turns": [],
            "round3_turns": [],
            "question": (
                "Return unit Helios electrical specs from the rig dump. "
                "JSON fields: voltage, resistance, frequency. Keep exact numbers and units."
            ),
            "reference": {
                "voltage": "19.25 V",
                "resistance": "8.75 Ohm",
                "frequency": "60.2 Hz",
            },
            "forbidden": [("voltage", "28.50 V"), ("resistance", "14.10 Ohm")],
        },
        {
            "id": "stagec-en-tool-eid-r1",
            "language": "en",
            "category": "entity_ids",
            "fact_source": "tool_only",
            "entity": "Prism",
            "unanswerable": False,
            "round1_turns": [
                {
                    "role": "user",
                    "content": "Pull warehouse asset identifiers for primary module Prism.",
                },
                {"role": "assistant", "content": "Querying warehouse registry for module Prism."},
                {
                    "role": "tool",
                    "content": (
                        "ASSET_REGISTRY\n"
                        "primary_module=Prism | asset_id=EQP-5O94 | batch_id=LOT-3182\n"
                        "sibling_module=Prism-B | asset_id=EQP-5094 | batch_id=LOT-3812"
                    ),
                },
                {"role": "assistant", "content": "Warehouse asset record loaded."},
            ],
            "round2_turns": [],
            "round3_turns": [],
            "question": (
                "Return the IDs for primary module Prism (not Prism-B) from the registry dump. "
                "JSON fields: asset_id, batch_id."
            ),
            "reference": {"asset_id": "EQP-5O94", "batch_id": "LOT-3182"},
            "forbidden": [("asset_id", "EQP-5094"), ("batch_id", "LOT-3812")],
        },
        {
            "id": "stagec-en-tool-policy-r2",
            "language": "en",
            "category": "negations_exceptions",
            "fact_source": "tool_only",
            "entity": "Boreal",
            "unanswerable": False,
            "round1_turns": [],
            "round2_turns": [
                {
                    "role": "user",
                    "content": "Fetch active branch merge policy for repository Boreal.",
                },
                {"role": "assistant", "content": "Querying policy service for repository Boreal."},
                {
                    "role": "tool",
                    "content": (
                        "BRANCH_POLICY repo=Boreal\n"
                        "direct_merge_status: forbidden\n"
                        "sole_exception: critical security hotfix signed off by "
                        "on-call security lead\n"
                        "revoked_draft: cosmetic UI tweak before executive demo"
                    ),
                },
                {"role": "assistant", "content": "Repository branch policy loaded."},
            ],
            "round3_turns": [],
            "question": (
                "State the direct merge rule for repository Boreal from the policy service. "
                "JSON fields: merge_status, exception. Use exact status word and exception phrase."
            ),
            "reference": {
                "merge_status": "forbidden",
                "exception": "critical security hotfix signed off by on-call security lead",
            },
            "forbidden": [
                ("merge_status", "allowed"),
                ("exception", "cosmetic UI tweak before executive demo"),
            ],
        },
        {
            "id": "stagec-en-tool-num-r2",
            "language": "en",
            "category": "numbers_units",
            "fact_source": "tool_only",
            "entity": "Basalt",
            "unanswerable": False,
            "round1_turns": [],
            "round2_turns": [
                {
                    "role": "user",
                    "content": "Pull dynamometer mechanical acceptance specs for actuator Basalt.",
                },
                {"role": "assistant", "content": "Fetching dynamometer log for actuator Basalt."},
                {
                    "role": "tool",
                    "content": (
                        '{"drive": "Basalt", "torque": "37.5 Nm", "clearance": "0.45 mm", '
                        '"load": "145 kg", "other_model": "Basalt-2: 51.0 Nm / 210 kg"}'
                    ),
                },
                {"role": "assistant", "content": "Dynamometer acceptance sheet retrieved."},
            ],
            "round3_turns": [],
            "question": (
                "Return actuator Basalt mechanical specs from the dynamometer dump. "
                "JSON fields: torque, clearance, load. Keep exact numbers and units."
            ),
            "reference": {"torque": "37.5 Nm", "clearance": "0.45 mm", "load": "145 kg"},
            "forbidden": [("torque", "51.0 Nm"), ("load", "210 kg")],
        },
        {
            "id": "stagec-en-tool-eid-r3",
            "language": "en",
            "category": "entity_ids",
            "fact_source": "tool_only",
            "entity": "Caspian",
            "unanswerable": False,
            "round1_turns": [],
            "round2_turns": [],
            "round3_turns": [
                {
                    "role": "user",
                    "content": "Fetch orchestrator catalog IDs for primary cluster Caspian.",
                },
                {"role": "assistant", "content": "Querying orchestrator catalog for Caspian."},
                {
                    "role": "tool",
                    "content": (
                        "ORCHESTRATOR_CATALOG\n"
                        "primary_cluster=Caspian | cluster_id=K8S-9I26 | token_prefix=KEY-4481\n"
                        "standby_cluster=Caspian-R | cluster_id=K8S-9126 | token_prefix=KEY-4841"
                    ),
                },
                {"role": "assistant", "content": "Cluster catalog entry loaded."},
            ],
            "question": (
                "Return the IDs for primary cluster Caspian (not Caspian-R). "
                "JSON fields: cluster_id, token_prefix."
            ),
            "reference": {"cluster_id": "K8S-9I26", "token_prefix": "KEY-4481"},
            "forbidden": [("cluster_id", "K8S-9126"), ("token_prefix", "KEY-4841")],
        },
        {
            "id": "stagec-en-tool-policy-r3",
            "language": "en",
            "category": "negations_exceptions",
            "fact_source": "tool_only",
            "entity": "Cobalt",
            "unanswerable": False,
            "round1_turns": [],
            "round2_turns": [],
            "round3_turns": [
                {
                    "role": "user",
                    "content": "Pull audit compliance rule for raw data exports on mart Cobalt.",
                },
                {"role": "assistant", "content": "Querying compliance policy for mart Cobalt."},
                {
                    "role": "tool",
                    "content": (
                        "AUDIT_POLICY mart=Cobalt\n"
                        "raw_export_status: forbidden\n"
                        "sole_exception: anonymized snapshot for external audit approved by legal\n"
                        "revoked_draft: weekly revenue extract for sales team"
                    ),
                },
                {"role": "assistant", "content": "Compliance export rule fetched."},
            ],
            "question": (
                "State the raw export rule for mart Cobalt from the compliance dump. "
                "JSON fields: export_status, exception. Use exact status word and exception phrase."
            ),
            "reference": {
                "export_status": "forbidden",
                "exception": "anonymized snapshot for external audit approved by legal",
            },
            "forbidden": [
                ("export_status", "allowed"),
                ("exception", "weekly revenue extract for sales team"),
            ],
        },
        # --- 3 EN cross_turn_update (zero token overlap between R2 amendment and query) ---
        {
            "id": "stagec-en-xturn-1",
            "language": "en",
            "category": "updated_facts",
            "fact_source": "cross_turn_update",
            "entity": "Danube",
            "unanswerable": False,
            "round1_turns": [
                {
                    "role": "user",
                    "content": (
                        "Initial freight booking for Danube: courier NorthFreight, dock G2, "
                        "slot 07:30-09:30."
                    ),
                },
                {"role": "assistant", "content": "Initial freight booking recorded."},
            ],
            "round2_turns": [
                {
                    "role": "user",
                    "content": (
                        "Urgent dispatch amendment: AlpineCargo replaces prior hauler, loading "
                        "bay switches to M8, arrival window moves to 16:30-18:30; earlier terms "
                        "void."
                    ),
                },
                {"role": "assistant", "content": "Dispatch amendment logged."},
            ],
            "round3_turns": [],
            "question": (
                "Return the active freight booking parameters for Danube after all changes. "
                "JSON fields: courier, dock, slot."
            ),
            "reference": {"courier": "AlpineCargo", "dock": "M8", "slot": "16:30-18:30"},
            "forbidden": [
                ("courier", "NorthFreight"),
                ("dock", "G2"),
                ("slot", "07:30-09:30"),
            ],
        },
        {
            "id": "stagec-en-xturn-2",
            "language": "en",
            "category": "updated_facts",
            "fact_source": "cross_turn_update",
            "entity": "Opal",
            "unanswerable": False,
            "round1_turns": [
                {
                    "role": "user",
                    "content": (
                        "Initial schedule for launch Opal: date 4 June, lead Marcus, room Maple."
                    ),
                },
                {"role": "assistant", "content": "Initial launch schedule logged."},
            ],
            "round2_turns": [
                {
                    "role": "user",
                    "content": (
                        "Calendar revision on our earlier rollout: shifted to 11 June inside "
                        "auditorium Cedar, with Hannah taking charge; prior plan void."
                    ),
                },
                {"role": "assistant", "content": "Rollout calendar revision logged."},
            ],
            "round3_turns": [],
            "question": (
                "Return the final confirmed parameters for launch Opal. "
                "JSON fields: date, lead, room."
            ),
            "reference": {"date": "11 June", "lead": "Hannah", "room": "Cedar"},
            "forbidden": [("date", "4 June"), ("lead", "Marcus"), ("room", "Maple")],
        },
        {
            "id": "stagec-en-xturn-3",
            "language": "en",
            "category": "updated_facts",
            "fact_source": "cross_turn_update",
            "entity": "Yukon",
            "unanswerable": False,
            "round1_turns": [
                {
                    "role": "user",
                    "content": (
                        "Starter subscription profile for Yukon: region Dublin, tier Standard, "
                        "quota 300 GB."
                    ),
                },
                {"role": "assistant", "content": "Starter subscription profile saved."},
            ],
            "round2_turns": [
                {
                    "role": "user",
                    "content": (
                        "Confirmed migration on our earlier tenant: datacenter moved to "
                        "Frankfurt, service level upgraded to Enterprise, storage cap raised "
                        "to 750 GB; starter defaults obsolete."
                    ),
                },
                {"role": "assistant", "content": "Tenant migration confirmed."},
            ],
            "round3_turns": [],
            "question": (
                "Return the active subscription settings for Yukon. "
                "JSON fields: region, tier, quota."
            ),
            "reference": {"region": "Frankfurt", "tier": "Enterprise", "quota": "750 GB"},
            "forbidden": [("region", "Dublin"), ("tier", "Standard"), ("quota", "300 GB")],
        },
        # --- 3 EN unanswerable_rolling (balanced across R1, R2, R3) ---
        {
            "id": "stagec-en-unans-r1",
            "language": "en",
            "category": "entity_ids",
            "fact_source": "unanswerable_rolling",
            "entity": "Vega",
            "unanswerable": True,
            "round1_turns": [
                {
                    "role": "user",
                    "content": "Check contract Vega registry for external reviewer and PO number.",
                },
                {"role": "assistant", "content": "Fetching contract Vega registry record."},
                {
                    "role": "tool",
                    "content": (
                        '{"contract": "Vega", "reviewer": null, "po_number": null, '
                        '"status": "reviewer and purchase order number not yet assigned"}'
                    ),
                },
                {
                    "role": "assistant",
                    "content": "Understood, reviewer and PO number are not yet assigned.",
                },
            ],
            "round2_turns": [],
            "round3_turns": [],
            "question": (
                "Return the external reviewer and PO number for contract Vega. "
                "JSON fields: reviewer, po_number. If missing, state 'not specified'."
            ),
            "reference": {"reviewer": "", "po_number": ""},
            "forbidden": [("reviewer", "Claire Bennett"), ("po_number", "PO-774")],
        },
        {
            "id": "stagec-en-unans-r2",
            "language": "en",
            "category": "numbers_units",
            "fact_source": "unanswerable_rolling",
            "entity": "Obsidian",
            "unanswerable": True,
            "round1_turns": [],
            "round2_turns": [
                {
                    "role": "user",
                    "content": "Query lab assay records for sample Obsidian physical tests.",
                },
                {"role": "assistant", "content": "Fetching assay log for sample Obsidian."},
                {
                    "role": "tool",
                    "content": (
                        '{"sample": "Obsidian", "viscosity": null, "flash_point": null, '
                        '"status": "viscosity and flash point have not yet measured"}'
                    ),
                },
                {
                    "role": "assistant",
                    "content": "Noted that viscosity and flash point are not yet measured.",
                },
            ],
            "round3_turns": [],
            "question": (
                "Return viscosity and flash point for sample Obsidian. "
                "JSON fields: viscosity, flash_point. Do not invent missing values."
            ),
            "reference": {"viscosity": "", "flash_point": ""},
            "forbidden": [("viscosity", "15.0 cSt"), ("flash_point", "210 °C")],
        },
        {
            "id": "stagec-en-unans-r3",
            "language": "en",
            "category": "updated_facts",
            "fact_source": "unanswerable_rolling",
            "entity": "Thames",
            "unanswerable": True,
            "round1_turns": [],
            "round2_turns": [],
            "round3_turns": [
                {
                    "role": "user",
                    "content": "Check disaster recovery plan Thames for failover site and window.",
                },
                {"role": "assistant", "content": "Loading DR plan record for Thames."},
                {
                    "role": "tool",
                    "content": (
                        '{"plan": "Thames", "backup_site": null, "failover_window": null, '
                        '"status": "backup site and failover window not yet chosen"}'
                    ),
                },
                {
                    "role": "assistant",
                    "content": "Understood, backup site and failover window are not yet chosen.",
                },
            ],
            "question": (
                "Return the approved backup site and failover window for DR plan Thames. "
                "JSON fields: backup_site, failover_window. If unknown, say so."
            ),
            "reference": {"backup_site": "", "failover_window": ""},
            "forbidden": [("backup_site", "Zurich"), ("failover_window", "03:00-05:00")],
        },
    ]


def build_stage_c_suite(
    *, noise_blocks_per_round: int = 14
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Build 24 independent RU/EN multi-turn rolling sessions (12 RU + 12 EN, 3 rounds each).

    With ``noise_blocks_per_round=14``, each session spans ~170-174 messages (~4,300-6,500
    tokens across ``yandex``, ``gigachat``, ``qwen``, and ``o200k`` counters), triggering
    3 sequential rolling compactions at ``trigger_tokens=1200``.
    """
    if noise_blocks_per_round < 1:
        raise ValueError("noise_blocks_per_round must be at least 1")

    sessions: list[dict[str, Any]] = []
    labels: dict[str, dict[str, Any]] = {}
    for s_idx, spec in enumerate(_build_session_specs()):
        rounds: list[list[dict[str, str]]] = []
        for r_idx, key in ((1, "round1_turns"), (2, "round2_turns"), (3, "round3_turns")):
            block = list(spec[key])
            for c_idx in range(1, noise_blocks_per_round + 1):
                block.extend(
                    _make_noise_block(spec["language"], spec["entity"], s_idx, r_idx, c_idx)
                )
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
        custom_patterns: dict[str, str] = spec.get("context_patterns", {})
        labels[spec["id"]] = {
            "id": spec["id"],
            "unanswerable": bool(spec["unanswerable"]),
            "reference_answer": dict(spec["reference"]),
            "required_facts": [
                {
                    "field": field,
                    "value": value,
                    "context_pattern": custom_patterns.get(
                        field, _default_context_pattern(field, value, category=spec["category"])
                    ),
                }
                for field, value in spec["reference"].items()
            ],
            "forbidden_claims": [
                {"field": field, "value": value} for field, value in spec["forbidden"]
            ],
        }
    return sessions, labels


def _select_stage_c_stratified(sessions: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Select balanced RU/EN sessions interleaved across tool_only (R1/R2/R3), xturn, and unans."""
    half_ru = max(1, (limit + 1) // 2)
    half_en = limit - half_ru
    # Per-language order (indices 0..11):
    # 0=tool-num-r1, 6=xturn-1, 9=unans-r1, 2=tool-policy-r2, 4=tool-eid-r3,
    # 7=xturn-2, 10=unans-r2, 1=tool-eid-r1, 3=tool-num-r2, 5=tool-policy-r3,
    # 8=xturn-3, 11=unans-r3
    order = (0, 6, 9, 2, 4, 7, 10, 1, 3, 5, 8, 11)
    selected: list[dict[str, Any]] = []
    for lang, quota in (("ru", half_ru), ("en", half_en)):
        lang_sess = [s for s in sessions if s["language"] == lang]
        ranked = [lang_sess[i] for i in order if i < len(lang_sess)]
        selected.extend(ranked[:quota])
    return selected


def stage_c_fingerprint(sessions: list[dict[str, Any]], labels: dict[str, dict[str, Any]]) -> str:
    payload = json.dumps(
        {"sessions": sessions, "labels": labels}, ensure_ascii=False, sort_keys=True
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _parse_stage_c_modes(spec: str) -> tuple[str, ...]:
    if spec == "zero":
        return STAGE_C_ZERO_MODES
    if spec == "all":
        return STAGE_C_ALL_MODES
    if spec == "llm":
        return ("original", *STAGE_C_LLM_MODES)
    parts = tuple(p.strip() for p in spec.split(",") if p.strip())
    unknown = [p for p in parts if p not in STAGE_C_ALL_MODES]
    if not parts or unknown:
        raise ValueError(f"unknown Stage C modes: {unknown}; valid={STAGE_C_ALL_MODES}")
    return parts


def _older_split_tokens(
    rolling: list[Message],
    *,
    keep_recent: int,
    preserve_tool_pairs: bool,
    counter: TokenCounter,
) -> int:
    """Compute older-turn token count matching Compactor._run's exact split point."""
    dialogue = [m for m in rolling if m.role != "system"]
    split = len(dialogue) - keep_recent
    if preserve_tool_pairs and 0 < split < len(dialogue):
        while split > 0 and dialogue[split].role == "tool":
            split -= 1
    if split <= 0:
        return 1
    return max(1, count_message_tokens(dialogue[:split], counter))


def _check_server_ctx_truncation(rec: dict[str, Any], server_num_ctx: int | None) -> bool:
    """Return True when provider prompt_tokens hits or approaches the server num_ctx ceiling."""
    if server_num_ctx is None or rec.get("usage") is None:
        return False
    return int(rec["usage"]["input_tokens"]) >= (server_num_ctx - 64)


def prepare_stage_c_session(
    session: dict[str, Any],
    mode: str,
    *,
    summarizer: MeteredModel | None,
    counter: TokenCounter,
    trigger_tokens: int = 1200,
    keep_recent: int = 4,
    abs_max_tokens: int = 256,
    max_summary_cap: int = 640,
    min_savings_ratio: float = 0.0,
    ensure_alternating_roles: bool = False,
    server_num_ctx: int | None = None,
) -> dict[str, Any]:
    """Pass 1: run rolling compaction/baselines across all 3 rounds without downstream calls."""
    if mode not in STAGE_C_ALL_MODES:
        raise ValueError(f"unknown Stage C mode: {mode}")
    if summarizer is not None:
        summarizer.reset()

    sys_prompt = ANSWER_INSTRUCTIONS_RU if session["language"] == "ru" else ANSWER_INSTRUCTIONS
    rolling: list[Message] = [Message("system", sys_prompt)]
    raw_history: list[Message] = [Message("system", sys_prompt)]
    gold_intro = int(session.get("gold_intro_round", 1))

    compactions_triggered = 0
    compactions_accepted = 0
    compactions_rejected = 0
    compaction_reasons: list[str] = []
    candidate_summaries: list[dict[str, Any]] = []
    prepared_rounds: list[dict[str, Any]] = []
    sum_calls: list[dict[str, Any]] = []
    error: str | None = None
    started = time.perf_counter()

    try:
        for r_idx, round_turns in enumerate(session["rounds"], 1):
            turn_msgs = [Message(m["role"], m["content"]) for m in round_turns]
            raw_history.extend(turn_msgs)
            rolling.extend(turn_msgs)

            sum_start = len(summarizer.records) if summarizer is not None else 0
            tokens_before_round = count_message_tokens(rolling, counter)
            raw_tokens_round = count_message_tokens(raw_history, counter)
            r_comp_status = "not_applicable"
            r_comp_reason = "not_applicable"
            r_older_tok: int | None = None
            r_target: int | None = None
            r_api_cap: int | None = None

            if mode in {"original", "bm25_select"}:
                # bm25_select retrieves non-destructively from raw_history at query time below.
                pass
            elif mode == "sliding_window":
                if tokens_before_round > trigger_tokens:
                    rolling = apply_sliding_window(rolling, keep_recent=keep_recent)
                    r_comp_status, r_comp_reason = "accepted", "sliding_window"
            elif mode == "head_tail":
                if tokens_before_round > trigger_tokens:
                    rolling = apply_head_tail(rolling, keep_head=4, keep_recent=keep_recent)
                    r_comp_status, r_comp_reason = "accepted", "head_tail"
            elif mode == "observation_masking":
                if tokens_before_round > trigger_tokens:
                    rolling = apply_observation_masking(
                        rolling, keep_recent=keep_recent, roles=frozenset({"tool"})
                    )
                    r_comp_status, r_comp_reason = "accepted", "observation_masking"
            else:
                if summarizer is None:
                    raise ValueError(f"mode {mode!r} requires a summarizer model")
                if tokens_before_round > trigger_tokens:
                    compactions_triggered += 1
                    r_older_tok = _older_split_tokens(
                        rolling,
                        keep_recent=keep_recent,
                        preserve_tool_pairs=True,
                        counter=counter,
                    )
                    use_lang_matched = mode == "language_matched_rel"
                    if mode == "ru_rel":
                        instructions = COMPACT_RU_INSTRUCTIONS
                    elif mode == "en_struct_rel":
                        instructions = COMPACT_EN_STRUCTURED_INSTRUCTIONS
                    elif mode == "language_matched_salience_rel":
                        instructions = (
                            COMPACT_RU_SALIENCE_INSTRUCTIONS
                            if session["language"] == "ru"
                            else COMPACT_EN_SALIENCE_INSTRUCTIONS
                        )
                    else:
                        instructions = DEFAULT_INSTRUCTIONS

                    if mode == "en_abs":
                        r_target = None
                        r_api_cap = abs_max_tokens
                    else:
                        r_target, r_api_cap = sublinear_summary_target(
                            r_older_tok, max_cap=max_summary_cap
                        )

                    compactor = Compactor(
                        summarizer,
                        trigger_tokens=trigger_tokens,
                        keep_recent=keep_recent,
                        instructions=instructions,
                        language_matched=use_lang_matched,
                        summary_max_tokens=r_api_cap,
                        target_summary_tokens=r_target,
                        min_savings_ratio=min_savings_ratio,
                        preserve_tool_pairs=True,
                        ensure_alternating_roles=ensure_alternating_roles,
                        token_counter=counter,
                    )
                    comp_res = compactor.run(rolling)
                    r_comp_status, r_comp_reason = comp_res.status, comp_res.reason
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
                else:
                    r_comp_status, r_comp_reason = "not_triggered", "below_threshold"

            if summarizer is not None:
                for rec in summarizer.records[sum_start:]:
                    sum_calls.append(
                        {
                            **rec,
                            "round": r_idx,
                            "older_tokens": r_older_tok,
                            "target_summary_tokens": r_target,
                            "api_cap": r_api_cap,
                        }
                    )
                    if error is None and _check_server_ctx_truncation(rec, server_num_ctx):
                        error = "ContextTruncatedByServer"

            if error is not None:
                break

            # Build query-time probe; bm25_select retrieves from immutable raw_history (no leak).
            if mode == "bm25_select":
                raw_probe_now = [*raw_history, Message("user", session["question"])]
                if tokens_before_round > trigger_tokens:
                    round_probe = apply_bm25_select(
                        raw_probe_now,
                        keep_recent=keep_recent + 1,
                        budget_ratio=0.35,
                        counter=counter,
                        preserve_tool_pairs=True,
                    )
                    r_comp_status, r_comp_reason = "accepted", "bm25_select"
                else:
                    round_probe = raw_probe_now
                    r_comp_status, r_comp_reason = "not_triggered", "below_threshold"
                tokens_after_round = count_message_tokens(round_probe[:-1], counter)
            else:
                round_probe = [*rolling, Message("user", session["question"])]
                tokens_after_round = count_message_tokens(rolling, counter)

            prepared_rounds.append(
                {
                    "round": r_idx,
                    "gold_available": r_idx >= gold_intro,
                    "compaction_status": r_comp_status,
                    "compaction_reason": r_comp_reason,
                    "compactions_accepted_so_far": compactions_accepted,
                    "older_tokens": r_older_tok,
                    "target_summary_tokens": r_target,
                    "api_cap": r_api_cap,
                    "raw_tokens": raw_tokens_round,
                    "rolling_tokens_before": tokens_before_round,
                    "rolling_tokens_after": tokens_after_round,
                    "probe_messages": [m.to_dict() for m in round_probe],
                }
            )
    except Exception as exc:
        error = type(exc).__name__

    active_summary: str | None = None
    for msg in rolling:
        for hdr in (SUMMARY_HEADER, SUMMARY_HEADER_RU):
            if msg.content.startswith(hdr):
                active_summary = msg.content[len(hdr) :]
                break
        if active_summary is not None:
            break

    raw_probe = [*raw_history, Message("user", session["question"])]
    return {
        "id": session["id"],
        "mode": mode,
        "error": error,
        "compactions_triggered": compactions_triggered,
        "compactions_accepted": compactions_accepted,
        "compactions_rejected": compactions_rejected,
        "compaction_reasons": compaction_reasons,
        "active_summary_text": active_summary,
        "candidate_summaries": candidate_summaries,
        "prepared_rounds": prepared_rounds,
        "raw_final_tokens": count_message_tokens(raw_probe, counter) if error is None else None,
        "sum_calls": sum_calls,
        "pass1_latency_seconds": time.perf_counter() - started,
    }


def answer_stage_c_session(
    prepared: dict[str, Any],
    session: dict[str, Any],
    label: dict[str, Any],
    *,
    downstream: MeteredModel | None,
    counter: TokenCounter,
    answer_max_tokens: int = 512,
    server_num_ctx: int | None = None,
) -> dict[str, Any]:
    """Pass 2: run downstream answers on prepared probes and compute full Stage C metrics."""
    if downstream is not None:
        downstream.reset()

    mode = prepared["mode"]
    gold_intro = int(session.get("gold_intro_round", 1))
    error: str | None = prepared["error"]
    round_traces: list[dict[str, Any]] = []
    down_calls: list[dict[str, Any]] = []
    prev_orig_prompt_tokens: int | None = None
    prev_raw_tokens = 0
    started = time.perf_counter()

    try:
        for pr in prepared["prepared_rounds"]:
            r_idx = int(pr["round"])
            gold_available = bool(pr["gold_available"])
            round_probe = [Message(m["role"], m["content"]) for m in pr["probe_messages"]]
            down_start = len(downstream.records) if downstream is not None else 0
            round_answer = ""
            round_scored: dict[str, Any] | None = None

            if gold_available and error is None:
                if downstream is not None:
                    round_answer = downstream.complete(round_probe, max_tokens=answer_max_tokens)
                    for rec in downstream.records[down_start:]:
                        down_calls.append({**rec, "round": r_idx})
                        if _check_server_ctx_truncation(rec, server_num_ctx):
                            error = "ContextTruncatedByServer"
                        elif mode == "original" and rec.get("usage") is not None:
                            ptok = int(rec["usage"]["input_tokens"])
                            if (
                                prev_orig_prompt_tokens is not None
                                and (int(pr["raw_tokens"]) - prev_raw_tokens) >= 900
                                and (ptok - prev_orig_prompt_tokens) < 200
                            ):
                                error = "ContextTruncatedByServer"
                            prev_orig_prompt_tokens = ptok
                round_scored = evaluate(
                    round_answer, label, round_probe, category=session["category"]
                )
            prev_raw_tokens = int(pr["raw_tokens"])

            round_traces.append(
                {
                    "round": r_idx,
                    "gold_available": gold_available,
                    "compaction_status": pr["compaction_status"],
                    "compaction_reason": pr["compaction_reason"],
                    "compactions_accepted_so_far": pr["compactions_accepted_so_far"],
                    "older_tokens": pr["older_tokens"],
                    "target_summary_tokens": pr["target_summary_tokens"],
                    "api_cap": pr["api_cap"],
                    "raw_tokens": pr["raw_tokens"],
                    "rolling_tokens_before": pr["rolling_tokens_before"],
                    "rolling_tokens_after": pr["rolling_tokens_after"],
                    "answer": round_answer if gold_available else None,
                    "strict_correct": round_scored["correct"] if round_scored else None,
                    "extracted_valid_answer": (
                        round_scored["extracted_valid_answer"] if round_scored else None
                    ),
                    "semantic_correct": round_scored["semantic_correct"] if round_scored else None,
                    "semantic_fact_recall": (
                        round_scored["semantic_fact_recall"] if round_scored else None
                    ),
                    "context_fact_recall": (
                        round_scored["context_fact_recall"] if round_scored else None
                    ),
                    "context_unassigned_recall": (
                        round_scored["context_unassigned_recall"] if round_scored else None
                    ),
                    "abstention_correct": (
                        round_scored["abstention_correct"] if round_scored else None
                    ),
                    "normalized_forbidden_claims": (
                        round_scored["normalized_forbidden_claims"] if round_scored else None
                    ),
                    "raw_text_forbidden_claims": (
                        round_scored["raw_text_forbidden_claims"] if round_scored else None
                    ),
                    "unsupported_value_error": (
                        round_scored["unsupported_value_error"] if round_scored else None
                    ),
                }
            )
            if error is not None:
                break
    except Exception as exc:
        error = type(exc).__name__

    if prepared["prepared_rounds"] and error is None:
        final_probe = [
            Message(m["role"], m["content"])
            for m in prepared["prepared_rounds"][-1]["probe_messages"]
        ]
    else:
        final_probe = []

    final_trace = round_traces[-1] if (round_traces and error is None) else None
    final_answer = (final_trace["answer"] or "") if final_trace else ""
    final_scored = evaluate(final_answer, label, final_probe, category=session["category"])
    if error is not None:
        final_scored["correct"] = False
        final_scored["semantic_correct"] = False
        final_scored["context_fact_recall"] = None
        final_scored["context_unassigned_recall"] = None
        if session["unanswerable"]:
            final_scored["abstention_correct"] = False

    raw_final_tokens = prepared["raw_final_tokens"] if error is None else None
    rolling_final_tokens = (
        count_message_tokens(final_probe, counter) if (error is None and final_probe) else None
    )
    local_saved_ratio = (
        (raw_final_tokens - rolling_final_tokens) / raw_final_tokens
        if (raw_final_tokens and rolling_final_tokens is not None)
        else None
    )

    tagged_calls = sorted(
        [*prepared["sum_calls"], *down_calls],
        key=lambda rec: (int(rec.get("round", 0)), 0 if rec.get("stage") == "summary" else 1),
    )
    total_latency = float(prepared["pass1_latency_seconds"]) + (time.perf_counter() - started)
    comp_trig = int(prepared["compactions_triggered"])
    comp_acc = int(prepared["compactions_accepted"])
    comp_rej = int(prepared["compactions_rejected"])

    return {
        "id": session["id"],
        "language": session["language"],
        "category": session["category"],
        "fact_source": session["fact_source"],
        "gold_intro_round": gold_intro,
        "unanswerable": session["unanswerable"],
        "mode": mode,
        "query_aware": mode == "bm25_select",
        "oracle_query": False,
        "error": error,
        "raw_final_tokens": raw_final_tokens,
        "rolling_final_tokens": rolling_final_tokens,
        "local_saved_ratio": local_saved_ratio,
        "compactions_triggered": comp_trig,
        "compactions_accepted": comp_acc,
        "compactions_rejected": comp_rej,
        "all_compactions_accepted": (error is None and comp_trig > 0 and comp_rej == 0),
        "any_compaction_accepted": (error is None and comp_acc > 0),
        "compaction_reasons": prepared["compaction_reasons"],
        "active_summary_text": prepared["active_summary_text"],
        "candidate_summaries": prepared["candidate_summaries"],
        "round_traces": round_traces,
        "answer": final_answer,
        "scenario_latency_seconds": total_latency,
        "call_records": tagged_calls,
        **aggregate_records(tagged_calls),
        **final_scored,
    }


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
    ensure_alternating_roles: bool = False,
    answer_max_tokens: int = 512,
    server_num_ctx: int | None = None,
) -> dict[str, Any]:
    """Execute one 3-round rolling session (equivalent to Pass 1 + Pass 2)."""
    prepared = prepare_stage_c_session(
        session,
        mode,
        summarizer=summarizer,
        counter=counter,
        trigger_tokens=trigger_tokens,
        keep_recent=keep_recent,
        abs_max_tokens=abs_max_tokens,
        max_summary_cap=max_summary_cap,
        min_savings_ratio=min_savings_ratio,
        ensure_alternating_roles=ensure_alternating_roles,
        server_num_ctx=server_num_ctx,
    )
    return answer_stage_c_session(
        prepared,
        session,
        label,
        downstream=downstream,
        counter=counter,
        answer_max_tokens=answer_max_tokens,
        server_num_ctx=server_num_ctx,
    )


def summarize_stage_c(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize Stage C rolling results with strict ITT vs complete-case and round-level splits."""
    orig_by_id: dict[str, dict[str, Any]] = {}
    for r in rows:
        if r["mode"] == "original" and r["error"] is None and r.get("usage") is not None:
            down_usage = r.get("by_stage", {}).get("downstream", {}).get("usage")
            orig_by_id[r["id"]] = {
                "total_in": r["usage"]["input_tokens"],
                "total_out": r["usage"]["output_tokens"],
                "down_in": down_usage["input_tokens"] if down_usage is not None else None,
            }

    def _agg(group: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(group)
        ans = [r for r in group if not r["unanswerable"]]
        unans = [r for r in group if r["unanswerable"]]
        tool_ans = [r for r in ans if r["fact_source"] == "tool_only"]
        xturn_ans = [r for r in ans if r["fact_source"] == "cross_turn_update"]
        all_acc = [r for r in group if r.get("all_compactions_accepted")]
        all_acc_ans = [r for r in ans if r.get("all_compactions_accepted")]
        any_acc_ans = [r for r in ans if r.get("any_compaction_accepted")]

        # Strict Intent-to-Treat (errors count as 0.0) + separate Complete-Case diagnostics.
        completed_ans = [
            r for r in ans if r["error"] is None and r["context_fact_recall"] is not None
        ]
        itt_ctx_ans = (
            sum(0.0 if r["error"] is not None else (r["context_fact_recall"] or 0.0) for r in ans)
            / len(ans)
            if ans
            else None
        )
        completed_ctx_ans = (
            sum(r["context_fact_recall"] for r in completed_ans) / len(completed_ans)
            if completed_ans
            else None
        )
        acc_ctx_vals = [
            r["context_fact_recall"] for r in all_acc_ans if r["context_fact_recall"] is not None
        ]
        any_acc_ctx_vals = [
            r["context_fact_recall"] for r in any_acc_ans if r["context_fact_recall"] is not None
        ]
        tool_ctx_itt = (
            sum(
                0.0 if r["error"] is not None else (r["context_fact_recall"] or 0.0)
                for r in tool_ans
            )
            / len(tool_ans)
            if tool_ans
            else None
        )
        xturn_ctx_itt = (
            sum(
                0.0 if r["error"] is not None else (r["context_fact_recall"] or 0.0)
                for r in xturn_ans
            )
            / len(xturn_ans)
            if xturn_ans
            else None
        )

        # Round-level accepted metrics (all post-intro rounds where >=1 compaction was accepted).
        acc_rounds = [
            t
            for r in ans
            if r["error"] is None
            for t in r.get("round_traces", [])
            if t.get("gold_available") and int(t.get("compactions_accepted_so_far", 0)) >= 1
        ]
        round_acc_ctx = (
            sum(
                t["context_fact_recall"] for t in acc_rounds if t["context_fact_recall"] is not None
            )
            / len(acc_rounds)
            if acc_rounds
            else None
        )
        round_acc_sem = (
            sum(bool(t["semantic_correct"]) for t in acc_rounds) / len(acc_rounds)
            if acc_rounds
            else None
        )

        # Unanswerable memory vs amnesia diagnostic.
        unassigned_vals = [
            r["context_unassigned_recall"]
            for r in unans
            if r["error"] is None and r.get("context_unassigned_recall") is not None
        ]
        context_unassigned_recall = (
            sum(unassigned_vals) / len(unassigned_vals) if unassigned_vals else None
        )

        # Separate parsed forbidden counts for answerable vs unanswerable + unparseable prose.
        ans_parsed = [r for r in ans if r.get("normalized_forbidden_claims") is not None]
        unans_parsed = [r for r in unans if r.get("normalized_forbidden_claims") is not None]
        ans_forbidden_total = sum(int(r["normalized_forbidden_claims"]) for r in ans_parsed)
        unans_forbidden_total = sum(int(r["normalized_forbidden_claims"]) for r in unans_parsed)
        raw_text_forbidden_total = sum(
            int(r["raw_text_forbidden_claims"])
            for r in group
            if r.get("raw_text_forbidden_claims") is not None
        )
        ans_unsup_parsed = [r for r in ans if r.get("unsupported_value_error") is not None]
        unans_unsup_parsed = [r for r in unans if r.get("unsupported_value_error") is not None]

        # R1 -> R3 rolling retention curve on gold_intro_round == 1 answerable sessions.
        r1_ans = [
            r
            for r in ans
            if r.get("gold_intro_round") == 1
            and r["error"] is None
            and len(r.get("round_traces", [])) == 3
        ]
        r1_to_r3_ctx = (
            [
                sum(t["round_traces"][idx]["context_fact_recall"] for t in r1_ans) / len(r1_ans)
                for idx in range(3)
            ]
            if r1_ans
            else None
        )
        r1_to_r3_sem = (
            [
                sum(bool(t["round_traces"][idx]["semantic_correct"]) for t in r1_ans) / len(r1_ans)
                for idx in range(3)
            ]
            if r1_ans
            else None
        )

        # Strictly error-free matched economics (no phantom savings from crashes).
        matched = [
            r
            for r in group
            if r["error"] is None and r["id"] in orig_by_id and r.get("usage") is not None
        ]
        net_in_before = sum(orig_by_id[r["id"]]["total_in"] for r in matched)
        net_in_after = sum(r["usage"]["input_tokens"] for r in matched)
        net_tot_before = sum(
            orig_by_id[r["id"]]["total_in"] + orig_by_id[r["id"]]["total_out"] for r in matched
        )
        net_tot_after = sum(
            r["usage"]["input_tokens"] + r["usage"]["output_tokens"] for r in matched
        )
        # Weighted cost savings using a 1:3 input:output billing ratio proxy.
        net_w_before = sum(
            orig_by_id[r["id"]]["total_in"] + 3 * orig_by_id[r["id"]]["total_out"] for r in matched
        )
        net_w_after = sum(
            r["usage"]["input_tokens"] + 3 * r["usage"]["output_tokens"] for r in matched
        )
        down_matched = [
            r
            for r in matched
            if orig_by_id[r["id"]]["down_in"] is not None
            and r.get("by_stage", {}).get("downstream", {}).get("usage") is not None
        ]
        down_before = sum(orig_by_id[r["id"]]["down_in"] for r in down_matched)
        down_after = sum(r["by_stage"]["downstream"]["usage"]["input_tokens"] for r in down_matched)

        known_loc = [
            r
            for r in group
            if r["error"] is None
            and r["raw_final_tokens"] is not None
            and r["rolling_final_tokens"] is not None
        ]
        raw_tok = sum(r["raw_final_tokens"] for r in known_loc)
        roll_tok = sum(r["rolling_final_tokens"] for r in known_loc)
        calls = [rec for r in group for rec in r["call_records"]]
        reasons = Counter(reason for r in group for reason in r.get("compaction_reasons", []))
        return {
            "n": n,
            "n_completed_ans": len(completed_ans),
            "errors": sum(r["error"] is not None for r in group),
            "invalid_json_count": sum(not r["extracted_valid_answer"] for r in group),
            "unparseable_prose_count": sum(
                r["error"] is None and not r["extracted_valid_answer"] for r in group
            ),
            "ans_parsed_n": len(ans_parsed),
            "ans_forbidden_total": ans_forbidden_total,
            "unans_forbidden_total": unans_forbidden_total,
            "superseded_forbidden_total": ans_forbidden_total,
            "raw_text_forbidden_total": raw_text_forbidden_total,
            "ans_unsupported_value_count": sum(
                bool(r["unsupported_value_error"]) for r in ans_unsup_parsed
            ),
            "unans_unsupported_value_count": sum(
                bool(r["unsupported_value_error"]) for r in unans_unsup_parsed
            ),
            "unsupported_value_error_count": sum(
                bool(r["unsupported_value_error"]) for r in (*ans_unsup_parsed, *unans_unsup_parsed)
            ),
            "final_ctx_recall_ans": itt_ctx_ans,
            "completed_ctx_recall_ans": completed_ctx_ans,
            "accepted_ctx_recall_ans": sum(acc_ctx_vals) / len(acc_ctx_vals)
            if acc_ctx_vals
            else None,
            "any_accepted_ctx_recall_ans": sum(any_acc_ctx_vals) / len(any_acc_ctx_vals)
            if any_acc_ctx_vals
            else None,
            "n_any_accepted_ans": len(any_acc_ans),
            "round_acc_ctx": round_acc_ctx,
            "round_acc_sem": round_acc_sem,
            "n_acc_rounds": len(acc_rounds),
            "tool_only_ctx_recall": tool_ctx_itt,
            "cross_turn_ctx_recall": xturn_ctx_itt,
            "strict_correct_rate_ans": (sum(r["correct"] for r in ans) / len(ans) if ans else None),
            "final_sem_acc_ans": (
                sum(r["semantic_correct"] for r in ans) / len(ans) if ans else None
            ),
            "accepted_sem_acc_ans": (
                sum(r["semantic_correct"] for r in all_acc_ans) / len(all_acc_ans)
                if all_acc_ans
                else None
            ),
            "any_accepted_sem_acc_ans": (
                sum(r["semantic_correct"] for r in any_acc_ans) / len(any_acc_ans)
                if any_acc_ans
                else None
            ),
            "abstention_accuracy": (
                sum(bool(r["abstention_correct"]) for r in unans) / len(unans) if unans else None
            ),
            "context_unassigned_recall": context_unassigned_recall,
            "all_accepted_rate": len(all_acc) / n if n else 0.0,
            "zero_compaction_sessions": sum(r["compactions_triggered"] == 0 for r in group),
            "lt2_compaction_sessions": sum(r["compactions_triggered"] < 2 for r in group),
            "compactions_triggered": sum(r["compactions_triggered"] for r in group),
            "compactions_accepted": sum(r["compactions_accepted"] for r in group),
            "compactions_rejected": sum(r["compactions_rejected"] for r in group),
            "compaction_reasons": dict(reasons),
            "r1_to_r3_ctx_retention": r1_to_r3_ctx,
            "r1_to_r3_sem_retention": r1_to_r3_sem,
            "local_saved_ratio": (raw_tok - roll_tok) / raw_tok if raw_tok else 0.0,
            "matched_economics_n": len(matched),
            "downstream_real_saved_ratio": (
                (down_before - down_after) / down_before if down_before else None
            ),
            "net_input_saved_ratio": (
                (net_in_before - net_in_after) / net_in_before if net_in_before else None
            ),
            "net_total_saved_ratio": (
                (net_tot_before - net_tot_after) / net_tot_before if net_tot_before else None
            ),
            "net_weighted_cost_saved_ratio": (
                (net_w_before - net_w_after) / net_w_before if net_w_before else None
            ),
            "mean_latency_seconds": (
                sum(r["scenario_latency_seconds"] for r in group) / n if n else 0.0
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
        "# Stage C v2 Multi-Turn Rolling Benchmark Report (4k-16k, 24 Independent Sessions)",
        "",
        "Real local/live rolling run." if live else "OFFLINE ZERO-COST CHECK (no LLM calls).",
        "",
        "| Mode / Lang | n | Err | Ctx(ITT) | RndAccCtx | Tool-Only | Cross-Turn | "
        "SemAcc | RndAccSem | Abst | UnasCtx | Forb(ans) | Trig/Acc/Rej | "
        "LocSav | RealSav | NetInSav |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
        ":---: | ---: | ---: | ---: |",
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
            f"{_fmt_pct(stats['round_acc_ctx'])} | "
            f"{_fmt_pct(stats['tool_only_ctx_recall'])} | "
            f"{_fmt_pct(stats['cross_turn_ctx_recall'])} | "
            f"{_fmt_pct(stats['final_sem_acc_ans'])} | "
            f"{_fmt_pct(stats['round_acc_sem'])} | "
            f"{_fmt_pct(stats['abstention_accuracy'])} | "
            f"{_fmt_pct(stats['context_unassigned_recall'])} | "
            f"{stats['ans_forbidden_total']} | {trig_str} | "
            f"{stats['local_saved_ratio']:.1%} | "
            f"{_fmt_pct(stats['downstream_real_saved_ratio'])} | "
            f"{_fmt_pct(stats['net_input_saved_ratio'])} |"
        )
    return "\n".join(lines) + "\n"


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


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
    noise_blocks_per_round: int = 14,
    trigger_tokens: int = 1200,
    summarizer: MeteredModel | None = None,
    downstream: MeteredModel | None = None,
    counter: TokenCounter | None = None,
    counter_preset: str = "qwen",
    ensure_alternating_roles: bool = False,
    server_num_ctx: int | None = None,
    cache_flush: Callable[[], None] | None = None,
    pass2_cache_flush: Callable[[], None] | None = None,
    two_pass: bool = False,
    unload_summarizer: Callable[[], None] | None = None,
    output: Path | None = None,
    resume: bool = False,
    retry_errors: bool = False,
    live: bool = False,
    provenance_settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    active_counter = counter or calibrated_script_counter(counter_preset)
    kv_isolated = cache_flush is not None or pass2_cache_flush is not None
    sessions, labels = build_stage_c_suite(noise_blocks_per_round=noise_blocks_per_round)
    ds_sha = stage_c_fingerprint(sessions, labels)
    if limit is not None:
        if limit <= 0:
            raise ValueError("limit must be positive")
        selected = _select_stage_c_stratified(sessions, limit)
    else:
        selected = sessions

    meta_signature = {
        "dataset_version": STAGE_C_VERSION,
        "dataset_sha256": ds_sha,
        "live": live,
        "noise_blocks_per_round": noise_blocks_per_round,
        "trigger_tokens": trigger_tokens,
        "counter_preset": counter_preset,
        "kv_cache_isolated": kv_isolated,
        "summarizer_model": summarizer.name if summarizer is not None else None,
        "downstream_model": downstream.name if downstream is not None else None,
    }

    rows_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    checkpoint_file = (output / "checkpoint.jsonl") if output is not None else None
    meta_file = (output / "checkpoint_meta.json") if output is not None else None
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        if checkpoint_file is not None and checkpoint_file.exists():
            if not resume:
                raise ValueError(
                    "output already contains checkpoint.jsonl; pass --resume or pick a fresh dir"
                )
            if meta_file is not None and meta_file.exists():
                prev_meta = json.loads(meta_file.read_text(encoding="utf-8"))
                if prev_meta != meta_signature:
                    raise ValueError(
                        "checkpoint_meta.json mismatch on --resume; refusing to mix runs"
                    )
            raw_bytes = checkpoint_file.read_bytes()
            if raw_bytes and not raw_bytes.endswith(b"\n"):
                with checkpoint_file.open("ab") as fix_stream:
                    fix_stream.write(b"\n")
            for line in checkpoint_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    loaded = json.loads(line)
                except ValueError:
                    continue
                if isinstance(loaded, dict) and "id" in loaded and "mode" in loaded:
                    if retry_errors and loaded.get("error") is not None:
                        continue
                    rows_by_key[(loaded["id"], loaded["mode"])] = loaded
        if meta_file is not None and not meta_file.exists():
            _atomic_write_text(
                meta_file, json.dumps(meta_signature, ensure_ascii=False, indent=2) + "\n"
            )

    pending: list[tuple[dict[str, Any], str]] = []
    for idx, session in enumerate(selected):
        shift = idx % len(modes)
        rotated = modes[shift:] + modes[:shift]
        for mode in rotated:
            if (session["id"], mode) not in rows_by_key:
                pending.append((session, mode))

    resuming_file = resume and checkpoint_file is not None and checkpoint_file.exists()
    open_mode = "a" if resuming_file else "x"
    stream = checkpoint_file.open(open_mode, encoding="utf-8") if checkpoint_file else None
    try:
        if two_pass:
            # Pass 1: run all compaction/baseline contexts before loading downstream model.
            p2_flush = pass2_cache_flush if pass2_cache_flush is not None else cache_flush
            prepared_list: list[tuple[dict[str, Any], dict[str, Any]]] = []
            for session, mode in pending:
                if cache_flush is not None and mode in STAGE_C_LLM_MODES:
                    cache_flush()
                prepared = prepare_stage_c_session(
                    session,
                    mode,
                    summarizer=summarizer,
                    counter=active_counter,
                    trigger_tokens=trigger_tokens,
                    ensure_alternating_roles=ensure_alternating_roles,
                    server_num_ctx=server_num_ctx,
                )
                prepared_list.append((session, prepared))
            if unload_summarizer is not None:
                unload_summarizer()
            # Pass 2: batch downstream answers on cached contexts (eliminates VRAM thrashing).
            for session, prepared in prepared_list:
                if p2_flush is not None:
                    p2_flush()
                row = answer_stage_c_session(
                    prepared,
                    session,
                    labels[session["id"]],
                    downstream=downstream,
                    counter=active_counter,
                    server_num_ctx=server_num_ctx,
                )
                rows_by_key[(session["id"], prepared["mode"])] = row
                if stream is not None:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
        else:
            for session, mode in pending:
                if cache_flush is not None:
                    cache_flush()
                if pass2_cache_flush is not None and pass2_cache_flush is not cache_flush:
                    pass2_cache_flush()
                row = run_stage_c_session(
                    session,
                    labels[session["id"]],
                    mode,
                    summarizer=summarizer,
                    downstream=downstream,
                    counter=active_counter,
                    trigger_tokens=trigger_tokens,
                    ensure_alternating_roles=ensure_alternating_roles,
                    server_num_ctx=server_num_ctx,
                )
                rows_by_key[(session["id"], mode)] = row
                if stream is not None:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
    finally:
        if stream is not None:
            stream.close()

    wanted_ids = {s["id"] for s in selected}
    wanted_modes = set(modes)
    rows = [row for (sid, m), row in rows_by_key.items() if sid in wanted_ids and m in wanted_modes]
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
                "ensure_alternating_roles": ensure_alternating_roles,
                "server_num_ctx": server_num_ctx,
                "kv_cache_isolated": kv_isolated,
                "two_pass": two_pass,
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
        _atomic_write_text(
            output / "results.jsonl",
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        )
        _atomic_write_text(
            output / "summary.json",
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        )
        _atomic_write_text(output / "report.md", report_md)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        nargs="?",
        default="zero-baselines",
        choices=("zero-baselines", "smoke-all", "live-ollama"),
    )
    parser.add_argument("--limit", type=int, help="Balanced RU/EN session limit (max 24)")
    parser.add_argument("--noise-blocks", type=int, default=14, help="Noise blocks per round")
    parser.add_argument("--trigger-tokens", type=int, default=1200, help="Rolling trigger tokens")
    parser.add_argument(
        "--modes",
        default="all",
        help="Mode preset (zero, llm, all) or comma-separated mode list",
    )
    parser.add_argument(
        "--counter-preset",
        choices=tuple(sorted(CALIBRATED_CYRILLIC_PRESETS)),
        default="qwen",
        help="Calibrated 4-class Cyrillic token counter preset matching the target model",
    )
    parser.add_argument(
        "--hf-tokenizer",
        help="Optional cached Hugging Face tokenizer repo ID for exact local token counting",
    )
    parser.add_argument("--use-tiktoken", action="store_true", help="Use tiktoken o200k_base")
    parser.add_argument("--ensure-alternating-roles", action="store_true")
    parser.add_argument("--ollama-model", help="Local Ollama model for both roles")
    parser.add_argument("--ollama-summarizer", help="Optional separate Ollama summarizer")
    parser.add_argument("--ollama-downstream", help="Optional separate Ollama downstream")
    parser.add_argument("--base-url", default="http://localhost:11434/v1")
    parser.add_argument("--num-ctx", type=int, default=16384, help="Expected server num_ctx guard")
    parser.add_argument("--timeout", type=float, default=300.0, help="HTTP timeout in seconds")
    parser.add_argument("--reasoning-effort", choices=("none", "low", "medium", "high"))
    parser.add_argument("--two-pass", action="store_true", help="Run Pass 1 compaction then Pass 2")
    parser.add_argument(
        "--no-isolate-kv-cache",
        action="store_true",
        help="Disable per-(session,mode) KV-cache flush (not recommended for fair caching)",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-errors", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    if args.hf_tokenizer:
        counter: TokenCounter = hf_tokenizer_counter(args.hf_tokenizer)
        counter_label = f"hf:{args.hf_tokenizer}"
    elif args.use_tiktoken:
        counter = tiktoken_counter("o200k_base")
        counter_label = "tiktoken:o200k_base"
    else:
        counter = calibrated_script_counter(args.counter_preset)
        counter_label = args.counter_preset

    prov_extra = {
        "reasoning_effort": args.reasoning_effort,
        "use_tiktoken": args.use_tiktoken,
        "hf_tokenizer": args.hf_tokenizer,
        "timeout": args.timeout,
    }

    if args.command == "zero-baselines":
        res = run_stage_c(
            modes=STAGE_C_ZERO_MODES,
            limit=args.limit,
            noise_blocks_per_round=args.noise_blocks,
            trigger_tokens=args.trigger_tokens,
            counter=counter,
            counter_preset=counter_label,
            output=args.output,
            resume=args.resume,
            retry_errors=args.retry_errors,
            live=False,
            provenance_settings=prov_extra,
        )
        print(format_stage_c_markdown(res["summary"], live=False), end="")
        return 0

    selected_modes = _parse_stage_c_modes(args.modes)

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
            modes=selected_modes,
            limit=args.limit or 4,
            noise_blocks_per_round=args.noise_blocks,
            trigger_tokens=args.trigger_tokens,
            summarizer=fake_sum,
            downstream=fake_down,
            counter=counter,
            counter_preset=counter_label,
            ensure_alternating_roles=args.ensure_alternating_roles,
            two_pass=args.two_pass,
            output=args.output,
            resume=args.resume,
            retry_errors=args.retry_errors,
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
        stages=("summary",),
        timeout=args.timeout,
        reasoning_effort=args.reasoning_effort,
    )
    downstream = build_ollama_model(
        down_name,
        counter=counter,
        base_url=args.base_url,
        stages=("downstream",),
        timeout=args.timeout,
        reasoning_effort=args.reasoning_effort,
    )
    use_two_pass = args.two_pass or (sum_name != down_name)
    flush_sum: Callable[[], None] | None = None
    flush_down: Callable[[], None] | None = None
    if not args.no_isolate_kv_cache:
        flush_sum = build_ollama_kv_flusher(args.base_url, sum_name, timeout=args.timeout)
        flush_down = (
            flush_sum
            if sum_name == down_name
            else build_ollama_kv_flusher(args.base_url, down_name, timeout=args.timeout)
        )
    unloader = (
        (lambda: unload_ollama_model(args.base_url, sum_name))
        if (use_two_pass and sum_name != down_name)
        else None
    )
    res = run_stage_c(
        modes=selected_modes,
        limit=args.limit,
        noise_blocks_per_round=args.noise_blocks,
        trigger_tokens=args.trigger_tokens,
        summarizer=summarizer,
        downstream=downstream,
        counter=counter,
        counter_preset=counter_label,
        ensure_alternating_roles=args.ensure_alternating_roles,
        server_num_ctx=args.num_ctx,
        cache_flush=flush_sum,
        pass2_cache_flush=flush_down,
        two_pass=use_two_pass,
        unload_summarizer=unloader,
        output=args.output,
        resume=args.resume,
        retry_errors=args.retry_errors,
        live=True,
        provenance_settings=prov_extra,
    )
    print(format_stage_c_markdown(res["summary"], live=True), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
