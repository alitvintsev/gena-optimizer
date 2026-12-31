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
import random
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
    COMPACT_EN_ROLLING_MERGE_INSTRUCTIONS,
    COMPACT_EN_STATE_DELTA_INSTRUCTIONS,
    COMPACT_EN_STATE_DELTA_PROSE_INSTRUCTIONS,
    COMPACT_EN_STRUCTURED_INSTRUCTIONS,
    COMPACT_RU_INSTRUCTIONS,
    COMPACT_RU_ROLLING_MERGE_INSTRUCTIONS,
    COMPACT_RU_STATE_DELTA_INSTRUCTIONS,
    COMPACT_RU_STATE_DELTA_PROSE_INSTRUCTIONS,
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
    Embedder,
    apply_bm25_select,
    apply_dense_select,
    apply_head_tail,
    apply_observation_masking,
    apply_sliding_window,
    build_ollama_model,
)
from .metering import MeteredModel, aggregate_records
from .run import ANSWER_INSTRUCTIONS, ROOT, code_fingerprint

STAGE_C_VERSION = "stagec-ru-en-rolling-v2"

# Exact 1:1 semantic & length-balanced mirror of ANSWER_INSTRUCTIONS (244 chars EN vs 239 chars RU).
ANSWER_INSTRUCTIONS_RU = (
    "Отвечай на последний вопрос только по диалогу. Верни только JSON-объект "
    "с запрошенными полями и строковыми значениями. Копируй точные числа, "
    "единицы, ID, URL и код, когда просят. Учитывай последние правки; "
    "не выдумывай отсутствующие факты."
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
STAGE_C_EMBED_MODES = ("dense_select",)
STAGE_C_LLM_MODES = (
    "en_abs",
    "en_struct_rel",
    "ru_rel",
    "language_matched_rel",
    "language_matched_salience_rel",
    "rolling_merge_rel",
    "state_delta_prose_rel",
    "anchored_state_delta_rel",
    "mask_compact_rel",
    "mask_state_delta_rel",
)
STAGE_C_ALL_MODES = (*STAGE_C_ZERO_MODES, *STAGE_C_EMBED_MODES, *STAGE_C_LLM_MODES)
STAGE_C_NOISE_STYLES = ("telemetry", "prose")


def hf_tokenizer_counter(repo_id: str, *, local_files_only: bool = True) -> TokenCounter:
    """Return an exact token counter backed by a cached Hugging Face tokenizer.

    Prefers direct ``tokenizer.json`` (``tokenizers``) and ``tokenizer.model``
    (``sentencepiece``) loading to avoid ``AutoConfig`` schema issues and extra
    protobuf dependencies, falling back to ``transformers.AutoTokenizer``.
    """
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:  # pragma: no cover - optional research dependency
        raise ImportError(
            "huggingface_hub + tokenizers/sentencepiece are required for --hf-tokenizer"
        ) from exc

    try:
        from tokenizers import Tokenizer

        tok_json = hf_hub_download(repo_id, "tokenizer.json", local_files_only=local_files_only)
        fast_tok = Tokenizer.from_file(tok_json)
        return lambda text: len(fast_tok.encode(text, add_special_tokens=False).ids)
    except Exception:
        pass

    try:
        import sentencepiece as spm

        tok_model = hf_hub_download(repo_id, "tokenizer.model", local_files_only=local_files_only)
        sp_tok = spm.SentencePieceProcessor(model_file=tok_model)
        return lambda text: len(sp_tok.encode(text, out_type=int))
    except Exception:
        pass

    try:
        from transformers import AutoTokenizer
    except ImportError as exc:  # pragma: no cover - optional research dependency
        raise ImportError(
            "transformers is required for --hf-tokenizer fallback; install transformers"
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


def build_ollama_embedder(
    base_url: str, model_name: str, *, timeout: float = 120.0, batch_size: int = 32
) -> Embedder:
    """Return a batched local Ollama /api/embed callable for query-time dense retrieval."""
    embed_url = f"{_ollama_root(base_url)}/api/embed"

    def _embed(texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for idx in range(0, len(texts), batch_size):
            batch = texts[idx : idx + batch_size]
            payload = json.dumps({"model": model_name, "input": batch, "keep_alive": "30m"}).encode(
                "utf-8"
            )
            req = urllib.request.Request(
                embed_url, data=payload, headers={"Content-Type": "application/json"}
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            vecs = body.get("embeddings")
            if not isinstance(vecs, list) or len(vecs) != len(batch):
                raise ValueError(f"unexpected /api/embed response for {model_name}")
            out.extend([float(x) for x in v] for v in vecs)
        return out

    return _embed


def _offline_char_embedder(texts: list[str]) -> list[list[float]]:
    """Deterministic zero-dependency bag-of-trigrams embedder for offline smoke-all tests."""
    dim = 64
    vectors: list[list[float]] = []
    for text in texts:
        vec = [0.0] * dim
        low = text.casefold()
        for idx in range(max(1, len(low) - 2)):
            gram = low[idx : idx + 3]
            bucket = int(hashlib.md5(gram.encode("utf-8")).hexdigest()[:8], 16) % dim
            vec[bucket] += 1.0
        vectors.append(vec)
    return vectors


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

# 15 length-matched narrative prose noise templates per language (de-confound control:
# identical turn structure & character length to telemetry, zero [TAG k=v] log syntax).
_RU_PROSE_NOISE_TEMPLATES: tuple[tuple[str, str, str, str], ...] = (
    (
        "Открой обзорную заметку по организации внутреннего демо команды проекта {entity}.",
        "Читаю заметку команды по формату пятничного демо проекта {entity}.",
        "В протоколе рабочей встречи команды {entity} зафиксировали спокойный ход подготовки "
        "к регулярному обзору: участники согласовали порядок выступлений, обновили описание "
        "сценариев показа и договорились оставлять время на вопросы слушателей в конце.",
        "По формату демо для {entity} договорённости подтверждены, срочных правок нет.",
    ),
    (
        "Посмотри справочную записку об обучении новых стажёров в подразделении {entity}.",
        "Открываю памятку по введению стажёров в рабочие процессы {entity}.",
        "Вводное руководство для новых участников проекта {entity} включает карту офисных "
        "переговорных, список профильных чатов и краткий обзор внутренних инструкций, чтобы "
        "люди могли быстрее освоиться в первую рабочую неделю без лишней переписки.",
        "Памятка для стажёров {entity} актуальна, дополнительных изменений не требуется.",
    ),
    (
        "Проверь заметку дизайн-группы про единый стиль презентаций направления {entity}.",
        "Загружаю рекомендации по оформлению презентаций для направления {entity}.",
        "Дизайнеры обновили базовую подборку шрифтов, полей и светлых фонов для отчётных "
        "слайдов проекта {entity}: единая сетка упрощает сборку ежемесячных обзоров и "
        "убирает разнобой в заголовках, когда над колодой работают несколько авторов.",
        "Шаблоны слайдов для {entity} приведены к общему виду, замечаний нет.",
    ),
    (
        "Открой заметку редакции о наполнении внутреннего словаря терминов по {entity}.",
        "Смотрю свежую редакцию корпоративного глоссария направления {entity}.",
        "Редакционная группа собрала часто встречающиеся сокращения из рабочих переписок "
        "вокруг проекта {entity} и добавила понятные пояснения для смежных отделов, чтобы "
        "аналитики, инженеры и менеджеры трактовали термины одинаково.",
        "Глоссарий по направлению {entity} обновлён, спорных формулировок не осталось.",
    ),
    (
        "Прочти сводку хозяйственного отдела по обслуживанию переговорных зоны {entity}.",
        "Открываю расписание плановых работ в офисной зоне проекта {entity}.",
        "Административная служба согласовала раннее утреннее окно для профилактики систем "
        "вентиляции и замены фильтров в крыле команды {entity}, поэтому дневные совещания "
        "пройдут по обычному календарю без переноса броней и лишнего шума.",
        "Хозяйственные работы в зоне {entity} не мешают рабочему расписанию.",
    ),
    (
        "Проверь черновик еженедельного дайджеста новостей для смежных команд {entity}.",
        "Загружаю черновик обзорного дайджеста по направлению {entity}.",
        "Авторы рассылки разделили материал на короткую обзорную шапку для руководителей "
        "и развёрнутую инженерную часть с заметками по доработкам в {entity}, чтобы каждый "
        "читатель мог быстро найти нужный уровень подробности без лишнего чтения.",
        "Структура дайджеста {entity} согласована, выпуск пойдёт по плану.",
    ),
    (
        "Посмотри протокол обмена опытом по улучшению поиска в базе знаний {entity}.",
        "Читаю заметку поддержки о навигации в справочной базе {entity}.",
        "Специалисты поддержки предложили переименовать обзорные статьи вокруг {entity} "
        "в понятном формате от симптома к действию и добавить тематические метки, чтобы "
        "операторы находили типовые инструкции заметно быстрее при разборе обращений.",
        "Рекомендации по базе знаний {entity} приняты к сведению без споров.",
    ),
    (
        "Открой памятку по передаче дежурных смен на выходные в группе {entity}.",
        "Смотрю свежую инструкцию по передаче смен команды {entity}.",
        "Дежурные инженеры {entity} закрепили компактный порядок передачи открытых задач "
        "вечером в пятницу: короткий список проверенных тем, активные наблюдения и контакты "
        "коллег для подстраховки помогают избегать повторных расспросов в понедельник.",
        "Порядок передачи смен в {entity} стабилен, уточнений не поступало.",
    ),
    (
        "Проверь записку о подготовке выставочного стенда компании с примером {entity}.",
        "Читаю чек-лист подготовки к профильной конференции для {entity}.",
        "Организаторы поездки собрали дорожный комплект для стенда с упоминанием {entity}: "
        "запасные переходники для проекторов, печатные бейджи и офлайн-копию презентации "
        "на флешке проверили заранее на нескольких рабочих ноутбуках спикеров.",
        "Материалы к конференции по {entity} готовы, накладок не ожидается.",
    ),
    (
        "Посмотри обзор учебных практикумов для стажёров-аналитиков направления {entity}.",
        "Открываю описание практических занятий для аналитиков {entity}.",
        "Наставники дополнили программу обучения {entity} двумя спокойными упражнениями "
        "по очистке выгрузок, проверке дубликатов и аккуратному оформлению таблиц перед "
        "передачей сводок коллегам из продуктовых подразделений.",
        "Учебный курс по направлению {entity} укомплектован и одобрен.",
    ),
    (
        "Открой заметку про наведение порядка в кабельных стойках тестовой комнаты {entity}.",
        "Читаю отчёт по маркировке стендового помещения проекта {entity}.",
        "После переезда тестового стеллажа сотрудники {entity} заказали термоусадочные "
        "бирки и составили наглядную схему коммутации, чтобы плановая перестановка блоков "
        "занимала считанные минуты без ручного прослеживания каждого провода.",
        "Маркировка тестового стеллажа {entity} завершена в рабочем порядке.",
    ),
    (
        "Проверь заметку редакторов технического блога о будущих статьях команды {entity}.",
        "Открываю редакционный план публикаций инженерного блога {entity}.",
        "Редакция предложила начать цикл публикаций команды {entity} с практических очерков "
        "о профилировании сборки, ускорении локальных тестов и аккуратной культуре ревью, "
        "чтобы делиться инженерными привычками с внешним сообществом разработчиков.",
        "План статей блога {entity} утверждён, ближайшие черновики в работе.",
    ),
    (
        "Посмотри заметку администратора календаря о бронировании комнат отдела {entity}.",
        "Загружаю памятку по бронированию переговорных для отдела {entity}.",
        "Администраторы вернули автоматическую проверку пересечений в общем календаре "
        "отдела {entity} и ограничили длительность повторяющихся встреч, чтобы свободные "
        "комнаты не простаивали из-за забытых старых серий созвонов.",
        "Календарь переговорных {entity} работает ровно, конфликтов броней нет.",
    ),
    (
        "Открой отчёт о ретроспективе взаимодействия аналитиков и разработки {entity}.",
        "Читаю итоги квартальной ретроспективы команды {entity}.",
        "Участники ретроспективы {entity} отметили пользу коротких синхронизаций в середине "
        "недели и договорились фиксировать основные вопросы в общей карточке до созвона, "
        "чтобы обсуждение проходило предметно и завершалось вовремя.",
        "Итоги ретроспективы {entity} приняты командой без возражений.",
    ),
    (
        "Проверь обзорную записку про архивирование старых проектных папок {entity}.",
        "Смотрю регламент уборки общих рабочих каталогов проекта {entity}.",
        "Команда документооборота перенесла прошлогодние черновики презентаций {entity} "
        "в отдельный архивный каталог с понятным оглавлением, оставив в корневой папке "
        "только действующие справочные материалы для повседневной работы.",
        "Общие папки проекта {entity} приведены в порядок, архив доступен.",
    ),
)

_EN_PROSE_NOISE_TEMPLATES: tuple[tuple[str, str, str, str], ...] = (
    (
        "Open the planning memo on the weekly Friday demo format for team {entity}.",
        "Reading the working note on Friday demo facilitation for {entity}.",
        "During the planning sync for {entity}, contributors agreed to keep each demo concise "
        "with a clear narrative arc, reserve dedicated time for open audience questions, and "
        "move deeper architectural discussions into focused follow-up breakout sessions.",
        "The Friday demo format for {entity} is aligned with no pending changes.",
    ),
    (
        "Review the onboarding handbook note for new summer interns joining {entity}.",
        "Fetching the intern welcome guide maintained by group {entity}.",
        "The updated onboarding handbook for {entity} brings together the floor map, team "
        "communication channels, and mentor introductions on the opening pages so new joiners "
        "can orient themselves smoothly during their first week without extra back-and-forth.",
        "Intern onboarding materials for {entity} are current and ready to share.",
    ),
    (
        "Check the design note on unified slide templates for monthly updates in {entity}.",
        "Loading visual layout guidance prepared for the {entity} deck series.",
        "Designers published a single canonical slide template for {entity} featuring consistent "
        "margins, clean light backgrounds, and legible typography so multiple contributors can "
        "assemble quarterly review decks without visual drift across sections.",
        "Slide template guidance for {entity} is finalized with no open comments.",
    ),
    (
        "Inspect the editorial note on refreshing the shared acronym glossary for {entity}.",
        "Reviewing the cross-functional glossary update around {entity}.",
        "Editors gathered recurring shorthand terms from everyday discussions across {entity} "
        "and wrote plain-language definitions with designated reviewers so engineering, product, "
        "and partner operations teams interpret shared vocabulary consistently.",
        "The shared glossary for {entity} is refreshed and approved for circulation.",
    ),
    (
        "Check the facilities schedule for seasonal maintenance in the {entity} office wing.",
        "Reading the building maintenance notice covering the {entity} floor.",
        "Facilities coordinators arranged an early morning maintenance window for ventilation "
        "checks and water filter replacements in the {entity} wing, keeping all daytime meeting "
        "rooms undisturbed and preserving the regular team calendar.",
        "Facilities work near {entity} causes no disruption to daily meetings.",
    ),
    (
        "Look over the draft structure of the weekly newsletter for partner groups of {entity}.",
        "Opening the newsletter editorial outline prepared for {entity}.",
        "The editors split the weekly digest for {entity} into a brief executive overview at "
        "the top followed by a deeper engineering section below, allowing busy readers to skim "
        "highlights quickly while specialists inspect detailed technical stories.",
        "The newsletter format for {entity} is settled and ready for publication.",
    ),
    (
        "Read the support retrospective on improving knowledge-base browsing for {entity}.",
        "Fetching support team recommendations on documentation titles for {entity}.",
        "Support specialists recommended retitling troubleshooting guides for {entity} using a "
        "clear symptom-to-action pattern with consistent topic labels so frontline agents locate "
        "relevant walkthroughs faster during routine customer inquiries.",
        "Knowledge-base organization notes for {entity} are logged without objections.",
    ),
    (
        "Check the updated weekend shift-handoff etiquette guide for the {entity} rotation.",
        "Reviewing the concise shift-handoff checklist used by {entity}.",
        "Engineers on the {entity} rotation adopted a brief Friday afternoon handoff summary "
        "covering recent checks, active follow-ups, and backup contacts so incoming teammates "
        "pick up smoothly on Monday morning without repeating earlier triage steps.",
        "Shift-handoff guidelines for {entity} remain clear and steady.",
    ),
    (
        "Review the travel preparation checklist for the conference booth featuring {entity}.",
        "Loading logistics notes for the upcoming industry booth showcasing {entity}.",
        "Event coordinators assembled a compact travel kit for the {entity} booth containing "
        "printed badges, spare display adapters, and an offline slide backup verified in advance "
        "across every presenter laptop to ensure smooth stage transitions.",
        "Conference booth logistics for {entity} are complete and verified.",
    ),
    (
        "Open the curriculum overview for hands-on analyst training workshops in {entity}.",
        "Reading the updated training lab syllabus for {entity} analysts.",
        "Mentors added two practical exercises to the {entity} analyst track focusing on tidying "
        "messy exports, deduplicating records, and validating summary tables carefully before "
        "circulating analytical briefs to downstream product stakeholders.",
        "The analyst workshop syllabus for {entity} is complete and approved.",
    ),
    (
        "Check the lab-room housekeeping report on labeling staging racks for {entity}.",
        "Reading the rack organization note from the {entity} hardware room.",
        "Following the recent rack relocation, technicians in the {entity} room applied clean "
        "heat-shrink labels and posted an updated port-mapping sheet so routine hardware swaps "
        "take only minutes without tracing cables manually after reboots.",
        "Staging rack labeling for {entity} is finished and documented.",
    ),
    (
        "Review the engineering blog editorial calendar for upcoming essays from {entity}.",
        "Opening the draft blog roadmap submitted by authors in {entity}.",
        "Blog editors suggested kicking off the {entity} engineering series with practical "
        "articles on build acceleration, local test ergonomics, and thoughtful code-review "
        "habits that resonate well with the broader software engineering community.",
        "The engineering blog roadmap for {entity} is agreed and underway.",
    ),
    (
        "Check the calendar administrator note on room-booking rules for department {entity}.",
        "Reading the shared room-reservation reminder sent to {entity}.",
        "Workspace administrators restored automatic overlap checks in the {entity} room "
        "calendar and introduced a sensible horizon on recurring bookings so shared conference "
        "spaces stop sitting empty behind forgotten legacy invitations.",
        "Conference room booking rules for {entity} are working smoothly.",
    ),
    (
        "Read the quarterly retrospective summary on product-engineering alignment in {entity}.",
        "Loading the retrospective takeaways compiled by team {entity}.",
        "Team members in {entity} highlighted the value of brief mid-week check-ins and agreed "
        "to collect open agenda points in a shared note beforehand so discussions remain focused "
        "and wrap up comfortably inside the scheduled half-hour slot.",
        "Retrospective action items for {entity} are settled with consensus.",
    ),
    (
        "Inspect the workspace tidy-up memo on archiving legacy project folders for {entity}.",
        "Opening the shared-drive housekeeping summary for {entity}.",
        "Documentation stewards moved outdated presentation drafts from {entity} into a clearly "
        "indexed archive folder while keeping only active reference guides at the root directory "
        "for everyday lookup across collaborating teams.",
        "Shared workspace folders for {entity} are tidy and well indexed.",
    ),
)


def _make_noise_block(
    language: str,
    entity: str,
    session_idx: int,
    round_idx: int,
    chunk_idx: int,
    *,
    noise_style: str = "telemetry",
) -> list[dict[str, str]]:
    """Build one realistic operational noise block from the 15-template pool (no clones)."""
    if noise_style == "telemetry":
        pool = _RU_NOISE_TEMPLATES if language == "ru" else _EN_NOISE_TEMPLATES
    elif noise_style == "prose":
        pool = _RU_PROSE_NOISE_TEMPLATES if language == "ru" else _EN_PROSE_NOISE_TEMPLATES
    else:
        raise ValueError(f"unknown noise_style: {noise_style!r}; valid={STAGE_C_NOISE_STYLES}")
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
            return rf"(?<!\bне )(?<!\bnot )\b(?:{_RU_PREDICATE_STEMS[low]})\b"
        if low in _EN_PREDICATE_STEMS:
            return rf"(?<!\bnot )\b(?:{_EN_PREDICATE_STEMS[low]})\b"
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
            "unassigned_context_pattern": (
                r"(?:(?:рецензент\w*|заказ\w*|заявк\w*|po[_ -]?number|po\b|reviewer)"
                r"[^\n]{0,100}(?:не\s+(?:назначен\w*|указан\w*|определ[её]н\w*)|null|"
                r"отсутству\w*|not\s+(?:yet\s+)?(?:assigned|specified)|unavailable)"
                r"|(?:не\s+(?:назначен\w*|указан\w*|определ[её]н\w*)|отсутству\w*|"
                r"not\s+(?:yet\s+)?(?:assigned|specified))[^\n]{0,100}"
                r"(?:рецензент\w*|заказ\w*|заявк\w*|po[_ -]?number|po\b|reviewer))"
            ),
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
            "unassigned_context_pattern": (
                r"(?:(?:вязкост\w*|вспышк\w*|viscosity|flash[_ ]?point)"
                r"[^\n]{0,100}(?:не\s+(?:измерен\w*|указан\w*|определ[её]н\w*)|null|"
                r"отсутству\w*|not\s+(?:yet\s+)?(?:measured|specified)|unavailable)"
                r"|(?:не\s+(?:измерен\w*|указан\w*|определ[её]н\w*)|отсутству\w*|"
                r"not\s+(?:yet\s+)?(?:measured|specified))[^\n]{0,100}"
                r"(?:вязкост\w*|вспышк\w*|viscosity|flash[_ ]?point))"
            ),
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
            "unassigned_context_pattern": (
                r"(?:(?:площадк\w*|окн\w*|переключен\w*|backup[_ ]?site|failover)"
                r"[^\n]{0,100}(?:не\s+(?:выбран\w*|назначен\w*|указан\w*|определ[её]н\w*)|null|"
                r"отсутству\w*|not\s+(?:yet\s+)?(?:chosen|decided|assigned|specified)|unavailable)"
                r"|(?:не\s+(?:выбран\w*|назначен\w*|указан\w*|определ[её]н\w*)|отсутству\w*|"
                r"not\s+(?:yet\s+)?(?:chosen|decided|assigned|specified))[^\n]{0,100}"
                r"(?:площадк\w*|окн\w*|переключен\w*|backup[_ ]?site|failover))"
            ),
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
            "unassigned_context_pattern": (
                r"(?:(?:reviewer|po[_ -]?number|purchase\s+order|po\b|рецензент\w*)"
                r"[^\n]{0,100}(?:not\s+(?:yet\s+)?(?:assigned|specified|provided|determined)|"
                r"null|unassigned|unavailable|не\s+(?:назначен\w*|указан\w*))"
                r"|(?:not\s+(?:yet\s+)?(?:assigned|specified|provided|determined)|unassigned|"
                r"unavailable)[^\n]{0,100}"
                r"(?:reviewer|po[_ -]?number|purchase\s+order|po\b|рецензент\w*))"
            ),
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
                        '"status": "viscosity and flash point have not yet been measured"}'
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
            "unassigned_context_pattern": (
                r"(?:(?:viscosity|flash[_ ]?point|вязкост\w*|вспышк\w*)"
                r"[^\n]{0,100}(?:not\s+(?:yet\s+)?(?:been\s+)?(?:measured|specified|determined)|"
                r"null|unavailable|не\s+(?:измерен\w*|указан\w*))"
                r"|(?:not\s+(?:yet\s+)?(?:been\s+)?(?:measured|specified|determined)|"
                r"unavailable)[^\n]{0,100}(?:viscosity|flash[_ ]?point|вязкост\w*|вспышк\w*))"
            ),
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
            "unassigned_context_pattern": (
                r"(?:(?:backup[_ ]?site|failover(?:[_ ]?window)?|площадк\w*)"
                r"[^\n]{0,100}(?:not\s+(?:yet\s+)?(?:chosen|decided|assigned|specified)|"
                r"null|unavailable|не\s+(?:выбран\w*|назначен\w*|указан\w*))"
                r"|(?:not\s+(?:yet\s+)?(?:chosen|decided|assigned|specified)|unavailable)"
                r"[^\n]{0,100}(?:backup[_ ]?site|failover(?:[_ ]?window)?|площадк\w*))"
            ),
            "forbidden": [("backup_site", "Zurich"), ("failover_window", "03:00-05:00")],
        },
    ]


def build_stage_c_suite(
    *,
    noise_blocks_per_round: int = 14,
    noise_style: str = "telemetry",
    randomize_fact_position: bool = False,
    position_seed: int = 2027,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Build 24 independent RU/EN multi-turn rolling sessions (12 RU + 12 EN, 3 rounds each).

    With ``noise_blocks_per_round=14``, each session spans ~170-174 messages (~4,300-6,500
    tokens across ``yandex``, ``gigachat``, ``qwen``, and ``o200k`` counters), triggering
    3 sequential rolling compactions at ``trigger_tokens=1200``.

    Optional de-confound controls:
    - ``noise_style="prose"`` swaps structured ``[TAG k=v]`` telemetry for length-matched
      narrative prose noise (isolating structured telemetry crowding-out from pure dilution).
    - ``randomize_fact_position=True`` places gold turns at deterministic stratified block
      indices ``0 .. noise_blocks_per_round - 2`` (always older than ``keep_recent=4``).
    """
    if noise_blocks_per_round < 1:
        raise ValueError("noise_blocks_per_round must be at least 1")
    if noise_style not in STAGE_C_NOISE_STYLES:
        raise ValueError(f"unknown noise_style: {noise_style!r}; valid={STAGE_C_NOISE_STYLES}")

    rng = random.Random(position_seed)
    max_pos = max(0, noise_blocks_per_round - 2)
    sessions: list[dict[str, Any]] = []
    labels: dict[str, dict[str, Any]] = {}
    for s_idx, spec in enumerate(_build_session_specs()):
        rounds: list[list[dict[str, str]]] = []
        gold_positions: dict[int, int] = {}
        for r_idx, key in ((1, "round1_turns"), (2, "round2_turns"), (3, "round3_turns")):
            noise_blocks = [
                _make_noise_block(
                    spec["language"],
                    spec["entity"],
                    s_idx,
                    r_idx,
                    c_idx,
                    noise_style=noise_style,
                )
                for c_idx in range(1, noise_blocks_per_round + 1)
            ]
            gold_turns = list(spec[key])
            if gold_turns:
                insert_idx = rng.randint(0, max_pos) if randomize_fact_position else 0
                gold_positions[r_idx] = insert_idx
                block: list[dict[str, str]] = []
                for b_idx, nb in enumerate(noise_blocks):
                    if b_idx == insert_idx:
                        block.extend(gold_turns)
                    block.extend(nb)
                if insert_idx >= len(noise_blocks):
                    block.extend(gold_turns)
            else:
                block = [msg for nb in noise_blocks for msg in nb]
            rounds.append(block)
        gold_round = max(
            (
                idx
                for idx, k in ((1, "round1_turns"), (2, "round2_turns"), (3, "round3_turns"))
                if spec[k]
            ),
            default=1,
        )
        session_entry: dict[str, Any] = {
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
        if randomize_fact_position:
            session_entry["gold_block_position"] = gold_positions.get(gold_round, 0)
        sessions.append(session_entry)
        custom_patterns: dict[str, str] = spec.get("context_patterns", {})
        label_entry: dict[str, Any] = {
            "id": spec["id"],
            "question": spec["question"],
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
        if spec.get("unassigned_context_pattern"):
            label_entry["unassigned_context_pattern"] = spec["unassigned_context_pattern"]
        labels[spec["id"]] = label_entry
    return sessions, labels


def load_stage_c_sessions_jsonl(
    path: Path,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], str]:
    """Load an external Stage C evaluation suite from a JSONL file and return its SHA-256."""
    raw_bytes = path.read_bytes()
    file_sha = hashlib.sha256(raw_bytes).hexdigest()
    sessions: list[dict[str, Any]] = []
    labels: dict[str, dict[str, Any]] = {}
    seen_ids: set[str] = set()
    req_sess = (
        "id",
        "language",
        "category",
        "fact_source",
        "gold_intro_round",
        "unanswerable",
        "rounds",
        "question",
    )
    req_lbl = ("id", "unanswerable", "reference_answer", "required_facts", "forbidden_claims")
    for line_no, raw_line in enumerate(raw_bytes.decode("utf-8").splitlines(), 1):
        if not raw_line.strip():
            continue
        item = json.loads(raw_line)
        if not isinstance(item, dict) or "session" not in item or "label" not in item:
            raise ValueError(f"{path.name}:{line_no}: expected JSON object with 'session'/'label'")
        sess = dict(item["session"])
        lbl = dict(item["label"])
        missing_s = [k for k in req_sess if k not in sess]
        missing_l = [k for k in req_lbl if k not in lbl]
        if missing_s or missing_l:
            raise ValueError(
                f"{path.name}:{line_no}: missing keys session={missing_s} label={missing_l}"
            )
        sid = str(sess["id"])
        if sid != str(lbl["id"]):
            raise ValueError(f"{path.name}:{line_no}: session.id != label.id ({sid!r})")
        if sid in seen_ids:
            raise ValueError(f"{path.name}:{line_no}: duplicate session id {sid!r}")
        seen_ids.add(sid)
        lbl.setdefault("question", sess["question"])
        sessions.append(sess)
        labels[sid] = lbl
    if not sessions:
        raise ValueError(f"{path.name}: no sessions loaded")
    return sessions, labels, file_sha


def _select_stage_c_stratified(sessions: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Select balanced RU/EN sessions interleaved across fact_source and gold_intro_round."""
    half_ru = max(1, (limit + 1) // 2)
    half_en = limit - half_ru
    # Preserve exact Stage C v2 dev ordering for the built-in 12-per-language suite.
    builtin_order = (0, 6, 9, 2, 4, 7, 10, 1, 3, 5, 8, 11)
    selected: list[dict[str, Any]] = []
    for lang, quota in (("ru", half_ru), ("en", half_en)):
        lang_sess = [s for s in sessions if s["language"] == lang]
        if len(lang_sess) == 12 and all(str(s["id"]).startswith("stagec-") for s in lang_sess):
            ranked = [lang_sess[i] for i in builtin_order]
        else:
            # Two-level round-robin: interleave rounds inside each fact_source, then round-robin
            # across fact_source so even small --limit (e.g. 8/12/30) hits EVERY stratum cleanly.
            by_source: dict[str, list[dict[str, Any]]] = {}
            for s in lang_sess:
                by_source.setdefault(str(s.get("fact_source", "")), []).append(s)
            source_queues: dict[str, list[dict[str, Any]]] = {}
            for src, items in sorted(by_source.items()):
                by_round: dict[int, list[dict[str, Any]]] = {}
                for it in items:
                    by_round.setdefault(int(it.get("gold_intro_round", 1)), []).append(it)
                q: list[dict[str, Any]] = []
                r_keys = sorted(by_round)
                while len(q) < len(items):
                    for rk in r_keys:
                        if by_round[rk]:
                            q.append(by_round[rk].pop(0))
                source_queues[src] = q
            src_keys = sorted(source_queues)
            ranked = []
            while len(ranked) < len(lang_sess):
                for sk in src_keys:
                    if source_queues[sk]:
                        ranked.append(source_queues[sk].pop(0))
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
    embedder: Embedder | None = None,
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
    embed_cache: dict[str, list[float]] = {}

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

            if mode in {"original", "bm25_select", "dense_select"}:
                # Query-time retrieval modes select non-destructively from raw_history below.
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
                        rolling,
                        keep_recent=keep_recent,
                        roles=frozenset({"tool"}),
                        localized=True,
                        preserve_tool_pairs=True,
                    )
                    r_comp_status, r_comp_reason = "accepted", "observation_masking"
            else:
                if summarizer is None:
                    raise ValueError(f"mode {mode!r} requires a summarizer model")
                is_hybrid_mask = mode in {"mask_compact_rel", "mask_state_delta_rel"}
                compactor_input = rolling
                active_tokens = tokens_before_round
                masked_sufficient = False
                if is_hybrid_mask and tokens_before_round > trigger_tokens:
                    masked_rolling = apply_observation_masking(
                        rolling,
                        keep_recent=keep_recent,
                        roles=frozenset({"tool"}),
                        localized=True,
                        preserve_tool_pairs=True,
                    )
                    active_tokens = count_message_tokens(masked_rolling, counter)
                    if active_tokens <= trigger_tokens:
                        rolling = masked_rolling
                        r_comp_status = "accepted"
                        r_comp_reason = "observation_masking_sufficient"
                        compaction_reasons.append("observation_masking_sufficient")
                        masked_sufficient = True
                    else:
                        # Keep rolling unmutated until LLM compaction accepts (atomic fallback).
                        compactor_input = masked_rolling
                if active_tokens > trigger_tokens:
                    compactions_triggered += 1
                    r_older_tok = _older_split_tokens(
                        compactor_input,
                        keep_recent=keep_recent,
                        preserve_tool_pairs=True,
                        counter=counter,
                    )
                    use_lang_matched = mode in {
                        "language_matched_rel",
                        "language_matched_salience_rel",
                        "rolling_merge_rel",
                        "state_delta_prose_rel",
                        "anchored_state_delta_rel",
                        "mask_compact_rel",
                        "mask_state_delta_rel",
                    }
                    ru_instr = COMPACT_RU_INSTRUCTIONS
                    en_instr = COMPACT_EN_STRUCTURED_INSTRUCTIONS
                    if mode == "ru_rel":
                        instructions = COMPACT_RU_INSTRUCTIONS
                    elif mode == "en_struct_rel":
                        instructions = COMPACT_EN_STRUCTURED_INSTRUCTIONS
                    elif mode == "language_matched_salience_rel":
                        instructions = DEFAULT_INSTRUCTIONS
                        ru_instr = COMPACT_RU_SALIENCE_INSTRUCTIONS
                        en_instr = COMPACT_EN_SALIENCE_INSTRUCTIONS
                    elif mode == "rolling_merge_rel":
                        instructions = DEFAULT_INSTRUCTIONS
                        ru_instr = COMPACT_RU_ROLLING_MERGE_INSTRUCTIONS
                        en_instr = COMPACT_EN_ROLLING_MERGE_INSTRUCTIONS
                    elif mode == "state_delta_prose_rel":
                        instructions = DEFAULT_INSTRUCTIONS
                        ru_instr = COMPACT_RU_STATE_DELTA_PROSE_INSTRUCTIONS
                        en_instr = COMPACT_EN_STATE_DELTA_PROSE_INSTRUCTIONS
                    elif mode in {"anchored_state_delta_rel", "mask_state_delta_rel"}:
                        instructions = DEFAULT_INSTRUCTIONS
                        ru_instr = COMPACT_RU_STATE_DELTA_INSTRUCTIONS
                        en_instr = COMPACT_EN_STATE_DELTA_INSTRUCTIONS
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
                        ru_instructions=ru_instr,
                        en_instructions=en_instr,
                        summary_max_tokens=r_api_cap,
                        target_summary_tokens=r_target,
                        min_savings_ratio=min_savings_ratio,
                        preserve_tool_pairs=True,
                        ensure_alternating_roles=ensure_alternating_roles,
                        token_counter=counter,
                    )
                    comp_res = compactor.run(compactor_input)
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
                elif not masked_sufficient:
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

            # Build query-time probe; retrieval modes select from immutable raw_history (no leak).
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
            elif mode == "dense_select":
                if embedder is None:
                    raise ValueError("mode 'dense_select' requires an embedder callable")
                raw_probe_now = [*raw_history, Message("user", session["question"])]
                if tokens_before_round > trigger_tokens:
                    round_probe = apply_dense_select(
                        raw_probe_now,
                        embedder=embedder,
                        keep_recent=keep_recent + 1,
                        budget_ratio=0.35,
                        counter=counter,
                        preserve_tool_pairs=True,
                        embed_cache=embed_cache,
                    )
                    r_comp_status, r_comp_reason = "accepted", "dense_select"
                else:
                    round_probe = raw_probe_now
                    r_comp_status, r_comp_reason = "not_triggered", "below_threshold"
                tokens_after_round = count_message_tokens(round_probe[:-1], counter)
            else:
                round_probe = [*rolling, Message("user", session["question"])]
                tokens_after_round = count_message_tokens(rolling, counter)

            round_summary: str | None = None
            for msg in rolling:
                for hdr in (SUMMARY_HEADER, SUMMARY_HEADER_RU):
                    if msg.content.startswith(hdr):
                        round_summary = msg.content[len(hdr) :]
                        break
                if round_summary is not None:
                    break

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
                    "round_summary_text": round_summary,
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
        "summarizer_model": summarizer.name if summarizer is not None else None,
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
    tool_drop_min_ratio: float = 0.65,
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
                            raw_tok_r = int(pr["raw_tokens"])
                            has_tool = any(m.role == "tool" for m in round_probe)
                            if (
                                prev_orig_prompt_tokens is not None
                                and (raw_tok_r - prev_raw_tokens) >= 900
                                and (ptok - prev_orig_prompt_tokens) < 200
                            ):
                                error = "ContextTruncatedByServer"
                            elif (
                                has_tool
                                and raw_tok_r >= 3500
                                and ptok < int(tool_drop_min_ratio * raw_tok_r)
                                and (
                                    prev_orig_prompt_tokens is not None
                                    or r_idx == len(prepared["prepared_rounds"])
                                )
                            ):
                                error = "ToolMessagesDroppedByTemplate"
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
                    "round_summary_text": pr.get("round_summary_text"),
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
                    "cross_field_forbidden_claims": (
                        round_scored["cross_field_forbidden_claims"] if round_scored else None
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
    final_round_num = (
        int(prepared["prepared_rounds"][-1]["round"]) if prepared["prepared_rounds"] else None
    )
    final_down_calls = [
        rec
        for rec in down_calls
        if final_round_num is not None and rec.get("round") == final_round_num
    ]
    final_round_usage = (
        aggregate_records(final_down_calls)["usage"]
        if (error is None and final_down_calls)
        else None
    )
    mask_suf_rounds = sum(
        1 for t in round_traces if t.get("compaction_reason") == "observation_masking_sufficient"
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
        "summarizer_model": prepared.get("summarizer_model"),
        "downstream_model": downstream.name if downstream is not None else None,
        "query_aware": mode in {"bm25_select", "dense_select"},
        "oracle_query": False,
        "error": error,
        "raw_final_tokens": raw_final_tokens,
        "rolling_final_tokens": rolling_final_tokens,
        "local_saved_ratio": local_saved_ratio,
        "compactions_triggered": comp_trig,
        "compactions_accepted": comp_acc,
        "compactions_rejected": comp_rej,
        "mask_sufficient_rounds": mask_suf_rounds,
        "all_compactions_accepted": (error is None and comp_trig > 0 and comp_rej == 0),
        "any_compaction_accepted": (error is None and comp_acc > 0),
        "compaction_reasons": prepared["compaction_reasons"],
        "active_summary_text": prepared["active_summary_text"],
        "candidate_summaries": prepared["candidate_summaries"],
        "round_traces": round_traces,
        "final_round_usage": final_round_usage,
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
    embedder: Embedder | None = None,
    trigger_tokens: int = 1200,
    keep_recent: int = 4,
    abs_max_tokens: int = 256,
    max_summary_cap: int = 640,
    min_savings_ratio: float = 0.0,
    ensure_alternating_roles: bool = False,
    answer_max_tokens: int = 512,
    server_num_ctx: int | None = None,
    tool_drop_min_ratio: float = 0.65,
) -> dict[str, Any]:
    """Execute one 3-round rolling session (equivalent to Pass 1 + Pass 2)."""
    prepared = prepare_stage_c_session(
        session,
        mode,
        summarizer=summarizer,
        counter=counter,
        embedder=embedder,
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
        tool_drop_min_ratio=tool_drop_min_ratio,
    )


def _row_baseline_model_key(row: dict[str, Any]) -> str | None:
    """Return the downstream model key used to pair each row with its original baseline."""
    if row.get("_model") is not None:
        return str(row["_model"])
    if row.get("downstream_model") is not None:
        return str(row["downstream_model"])
    for rec in row.get("call_records", []):
        if rec.get("stage") == "downstream" and rec.get("model") is not None:
            return str(rec["model"])
    return None


def _final_round_down_input_tokens(row: dict[str, Any]) -> int | None:
    """Extract final-round downstream input tokens (independent of gold_intro_round)."""
    fru = row.get("final_round_usage")
    if isinstance(fru, dict) and fru.get("input_tokens") is not None:
        return int(fru["input_tokens"])
    down_recs = [
        rec
        for rec in row.get("call_records", [])
        if rec.get("stage") == "downstream" and rec.get("usage") is not None
    ]
    if not down_recs:
        return None
    max_round = max(int(rec.get("round", 0)) for rec in down_recs)
    final_recs = [rec for rec in down_recs if int(rec.get("round", 0)) == max_round]
    return sum(int(rec["usage"]["input_tokens"]) for rec in final_recs)


def summarize_stage_c(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize Stage C results with strict ITT, StrictGold EffComp, and model-safe baselines."""
    orig_by_key: dict[tuple[str | None, str], dict[str, Any]] = {}
    for r in rows:
        if r["mode"] == "original" and r["error"] is None and r.get("usage") is not None:
            pair_key = (_row_baseline_model_key(r), str(r["id"]))
            if pair_key in orig_by_key:
                raise ValueError(
                    f"duplicate original baseline for model={pair_key[0]!r}, id={pair_key[1]!r}; "
                    "tag pooled runs with distinct '_model' values"
                )
            down_usage = r.get("by_stage", {}).get("downstream", {}).get("usage")
            orig_by_key[pair_key] = {
                "total_in": r["usage"]["input_tokens"],
                "total_out": r["usage"]["output_tokens"],
                "down_in": down_usage["input_tokens"] if down_usage is not None else None,
                "final_down_in": _final_round_down_input_tokens(r),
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

        # Unanswerable memory vs amnesia diagnostic: strict ITT (errors=0.0) + Complete-Case.
        unassigned_eligible = [
            r
            for r in unans
            if r["error"] is not None or r.get("context_unassigned_recall") is not None
        ]
        unassigned_completed = [
            r
            for r in unans
            if r["error"] is None and r.get("context_unassigned_recall") is not None
        ]
        context_unassigned_recall = (
            sum(
                0.0 if r["error"] is not None else float(r["context_unassigned_recall"] or 0.0)
                for r in unassigned_eligible
            )
            / len(unassigned_eligible)
            if unassigned_eligible
            else None
        )
        completed_unassigned_recall = (
            sum(float(r["context_unassigned_recall"]) for r in unassigned_completed)
            / len(unassigned_completed)
            if unassigned_completed
            else None
        )
        any_acc_unans_vals = [
            r["context_unassigned_recall"]
            for r in unans
            if r.get("any_compaction_accepted") and r.get("context_unassigned_recall") is not None
        ]
        all_acc_unans_vals = [
            r["context_unassigned_recall"]
            for r in unans
            if r.get("all_compactions_accepted") and r.get("context_unassigned_recall") is not None
        ]

        # Budget-conditioned StrictGold effective compaction accuracy (prevents fallback masking):
        # 1) Uniform LocSav >= 50% for EVERY compressing mode (mode != "original").
        # 2) For LLM/hybrid modes, credits observation_masking_sufficient rounds alongside
        #    accepted LLM compactions: eff_events = acc + mask_suf (>=2, or >=1 with rej==0).
        # 3) StrictGold: at least one accepted compression occurred at round >= gold_intro_round
        #    so uncompacted R3 gold/unassigned turns never leak into EffCtx / EffSem / EffUnasCtx.
        def _is_eff_compacted(row: dict[str, Any]) -> bool:
            if row["error"] is not None:
                return False
            if row["mode"] == "original":
                return True
            loc_sav = row.get("local_saved_ratio")
            if loc_sav is None or float(loc_sav) < 0.50:
                return False
            if row["mode"] not in STAGE_C_LLM_MODES:
                return True
            traces = row.get("round_traces", [])
            mask_suf = sum(
                1 for t in traces if t.get("compaction_reason") == "observation_masking_sufficient"
            )
            acc = int(row.get("compactions_accepted", 0))
            rej = int(row.get("compactions_rejected", 0))
            eff_events = acc + mask_suf
            if not (eff_events >= 2 or (eff_events >= 1 and rej == 0)):
                return False
            if traces:
                gold_intro = int(row.get("gold_intro_round", 1))
                gold_compacted = any(
                    t.get("compaction_status") == "accepted"
                    for t in traces
                    if int(t.get("round", 0)) >= gold_intro
                )
                if not gold_compacted:
                    return False
            return True

        eff_comp_sem_acc = (
            sum(bool(r["semantic_correct"]) and _is_eff_compacted(r) for r in ans) / len(ans)
            if ans
            else None
        )
        eff_comp_ctx_recall = (
            sum((r["context_fact_recall"] or 0.0) if _is_eff_compacted(r) else 0.0 for r in ans)
            / len(ans)
            if ans
            else None
        )
        eff_comp_unassigned_recall = (
            sum(
                (r.get("context_unassigned_recall") or 0.0) if _is_eff_compacted(r) else 0.0
                for r in unans
            )
            / len(unans)
            if unans
            else None
        )

        # Separate parsed, cross-field, and raw-text forbidden counts for answerable vs unans.
        ans_parsed = [r for r in ans if r.get("normalized_forbidden_claims") is not None]
        unans_parsed = [r for r in unans if r.get("normalized_forbidden_claims") is not None]
        ans_forbidden_total = sum(int(r["normalized_forbidden_claims"]) for r in ans_parsed)
        unans_forbidden_total = sum(int(r["normalized_forbidden_claims"]) for r in unans_parsed)
        cross_field_forbidden_total = sum(
            int(r["cross_field_forbidden_claims"])
            for r in ans
            if r.get("cross_field_forbidden_claims") is not None
        )
        raw_text_forbidden_ans = sum(
            int(r["raw_text_forbidden_claims"])
            for r in ans
            if r.get("raw_text_forbidden_claims") is not None
        )
        raw_text_forbidden_total = sum(
            int(r["raw_text_forbidden_claims"])
            for r in group
            if r.get("raw_text_forbidden_claims") is not None
        )
        total_forbidden_all_ans = (
            ans_forbidden_total + cross_field_forbidden_total + raw_text_forbidden_ans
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

        # Strictly error-free, model-matched economics (no cross-model clobbering or phantom gains).
        matched = [
            r
            for r in group
            if r["error"] is None
            and (_row_baseline_model_key(r), str(r["id"])) in orig_by_key
            and r.get("usage") is not None
        ]
        net_in_before = sum(
            orig_by_key[(_row_baseline_model_key(r), str(r["id"]))]["total_in"] for r in matched
        )
        net_in_after = sum(r["usage"]["input_tokens"] for r in matched)
        net_tot_before = sum(
            orig_by_key[(_row_baseline_model_key(r), str(r["id"]))]["total_in"]
            + orig_by_key[(_row_baseline_model_key(r), str(r["id"]))]["total_out"]
            for r in matched
        )
        net_tot_after = sum(
            r["usage"]["input_tokens"] + r["usage"]["output_tokens"] for r in matched
        )
        # Weighted cost savings using a 1:3 input:output billing ratio proxy.
        net_w_before = sum(
            orig_by_key[(_row_baseline_model_key(r), str(r["id"]))]["total_in"]
            + 3 * orig_by_key[(_row_baseline_model_key(r), str(r["id"]))]["total_out"]
            for r in matched
        )
        net_w_after = sum(
            r["usage"]["input_tokens"] + 3 * r["usage"]["output_tokens"] for r in matched
        )
        down_matched = [
            r
            for r in matched
            if orig_by_key[(_row_baseline_model_key(r), str(r["id"]))]["down_in"] is not None
            and r.get("by_stage", {}).get("downstream", {}).get("usage") is not None
        ]
        down_before = sum(
            orig_by_key[(_row_baseline_model_key(r), str(r["id"]))]["down_in"] for r in down_matched
        )
        down_after = sum(r["by_stage"]["downstream"]["usage"]["input_tokens"] for r in down_matched)
        session_real_savs = [
            (
                orig_by_key[(_row_baseline_model_key(r), str(r["id"]))]["down_in"]
                - r["by_stage"]["downstream"]["usage"]["input_tokens"]
            )
            / orig_by_key[(_row_baseline_model_key(r), str(r["id"]))]["down_in"]
            for r in down_matched
            if orig_by_key[(_row_baseline_model_key(r), str(r["id"]))]["down_in"]
        ]
        session_net_in_savs = [
            (
                orig_by_key[(_row_baseline_model_key(r), str(r["id"]))]["total_in"]
                - r["usage"]["input_tokens"]
            )
            / orig_by_key[(_row_baseline_model_key(r), str(r["id"]))]["total_in"]
            for r in matched
            if orig_by_key[(_row_baseline_model_key(r), str(r["id"]))]["total_in"]
        ]
        # Final-round-only economics (R3 single answer, free of gold_intro_round 3-vs-1 confound).
        final_matched = [
            (
                orig_by_key[(_row_baseline_model_key(r), str(r["id"]))]["final_down_in"],
                _final_round_down_input_tokens(r),
                int(
                    (r.get("by_stage", {}).get("summary", {}).get("usage") or {}).get(
                        "input_tokens", 0
                    )
                ),
            )
            for r in matched
            if orig_by_key[(_row_baseline_model_key(r), str(r["id"]))]["final_down_in"] is not None
            and _final_round_down_input_tokens(r) is not None
        ]
        final_down_before = sum(orig_f for orig_f, _, _ in final_matched)
        final_down_after = sum(comp_f for _, comp_f, _ in final_matched)
        final_net_after = sum(comp_f + sum_in for _, comp_f, sum_in in final_matched)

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
        comp_trig_total = sum(r["compactions_triggered"] for r in group)
        mask_suf_total = sum(
            sum(
                1
                for t in r.get("round_traces", [])
                if t.get("compaction_reason") == "observation_masking_sufficient"
            )
            for r in group
        )
        total_rounds = sum(len(r.get("round_traces", [])) for r in group)
        trunc_rej_rate = (
            reasons.get("truncated_response", 0) / comp_trig_total if comp_trig_total else 0.0
        )
        trunc_per_round = (
            reasons.get("truncated_response", 0) / total_rounds if total_rounds else 0.0
        )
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
            "cross_field_forbidden_total": cross_field_forbidden_total,
            "superseded_forbidden_total": ans_forbidden_total,
            "raw_text_forbidden_total": raw_text_forbidden_total,
            "total_forbidden_all_ans": total_forbidden_all_ans,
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
            "eff_comp_ctx_recall": eff_comp_ctx_recall,
            "eff_comp_sem_acc": eff_comp_sem_acc,
            "eff_comp_unassigned_recall": eff_comp_unassigned_recall,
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
            "completed_unassigned_recall": completed_unassigned_recall,
            "any_accepted_unassigned_recall": (
                sum(any_acc_unans_vals) / len(any_acc_unans_vals) if any_acc_unans_vals else None
            ),
            "all_accepted_unassigned_recall": (
                sum(all_acc_unans_vals) / len(all_acc_unans_vals) if all_acc_unans_vals else None
            ),
            "all_accepted_rate": len(all_acc) / n if n else 0.0,
            "zero_compaction_sessions": sum(r["compactions_triggered"] == 0 for r in group),
            "lt2_compaction_sessions": sum(r["compactions_triggered"] < 2 for r in group),
            "compactions_triggered": comp_trig_total,
            "compactions_accepted": sum(r["compactions_accepted"] for r in group),
            "compactions_rejected": sum(r["compactions_rejected"] for r in group),
            "mask_sufficient_rounds": mask_suf_total,
            "total_rounds": total_rounds,
            "truncation_rejection_rate": trunc_rej_rate,
            "truncation_per_total_round": trunc_per_round,
            "compaction_reasons": dict(reasons),
            "r1_to_r3_ctx_retention": r1_to_r3_ctx,
            "r1_to_r3_sem_retention": r1_to_r3_sem,
            "local_saved_ratio": (raw_tok - roll_tok) / raw_tok if raw_tok else 0.0,
            "matched_economics_n": len(matched),
            "downstream_real_saved_ratio": (
                (down_before - down_after) / down_before if down_before else None
            ),
            "mean_session_real_saved_ratio": (
                sum(session_real_savs) / len(session_real_savs) if session_real_savs else None
            ),
            "net_input_saved_ratio": (
                (net_in_before - net_in_after) / net_in_before if net_in_before else None
            ),
            "mean_session_net_input_saved_ratio": (
                sum(session_net_in_savs) / len(session_net_in_savs) if session_net_in_savs else None
            ),
            "final_round_real_saved_ratio": (
                (final_down_before - final_down_after) / final_down_before
                if final_down_before
                else None
            ),
            "final_round_net_input_saved_ratio": (
                (final_down_before - final_net_after) / final_down_before
                if final_down_before
                else None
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
        "| Mode / Lang | n | Err | Ctx(ITT) | EffCtx | Tool-Only | Cross-Turn | "
        "SemAcc | EffSem | Abst | UnasCtx | Forb(ans) | Unsup | Trig/Acc/Rej | "
        "LocSav | RealSav | NetInSav |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
        "---: | :---: | ---: | ---: | ---: |",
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
            f"{_fmt_pct(stats['eff_comp_ctx_recall'])} | "
            f"{_fmt_pct(stats['tool_only_ctx_recall'])} | "
            f"{_fmt_pct(stats['cross_turn_ctx_recall'])} | "
            f"{_fmt_pct(stats['final_sem_acc_ans'])} | "
            f"{_fmt_pct(stats['eff_comp_sem_acc'])} | "
            f"{_fmt_pct(stats['abstention_accuracy'])} | "
            f"{_fmt_pct(stats['context_unassigned_recall'])} | "
            f"{stats['total_forbidden_all_ans']} | "
            f"{stats['ans_unsupported_value_count']} | {trig_str} | "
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
    sessions_file: Path | None = None,
    noise_blocks_per_round: int = 14,
    noise_style: str = "telemetry",
    randomize_fact_position: bool = False,
    position_seed: int = 2027,
    trigger_tokens: int = 1200,
    trigger_tokens_ru: int | None = None,
    trigger_tokens_en: int | None = None,
    summarizer: MeteredModel | None = None,
    downstream: MeteredModel | None = None,
    embedder: Embedder | None = None,
    counter: TokenCounter | None = None,
    counter_preset: str = "qwen",
    ensure_alternating_roles: bool = False,
    server_num_ctx: int | None = None,
    cache_flush: Callable[[], None] | None = None,
    pass2_cache_flush: Callable[[], None] | None = None,
    two_pass: bool = False,
    unload_embedder: Callable[[], None] | None = None,
    unload_summarizer: Callable[[], None] | None = None,
    output: Path | None = None,
    resume: bool = False,
    retry_errors: bool = False,
    live: bool = False,
    provenance_settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    active_counter = counter or calibrated_script_counter(counter_preset)
    kv_isolated = cache_flush is not None or pass2_cache_flush is not None
    tool_drop_min_ratio = 0.35 if counter_preset == "conservative" else 0.65
    sessions_file_sha256: str | None = None
    if sessions_file is not None:
        sessions, labels, sessions_file_sha256 = load_stage_c_sessions_jsonl(sessions_file)
    else:
        sessions, labels = build_stage_c_suite(
            noise_blocks_per_round=noise_blocks_per_round,
            noise_style=noise_style,
            randomize_fact_position=randomize_fact_position,
            position_seed=position_seed,
        )
    ds_sha = stage_c_fingerprint(sessions, labels)
    if limit is not None:
        if limit <= 0:
            raise ValueError("limit must be positive")
        selected = _select_stage_c_stratified(sessions, limit)
    else:
        selected = sessions

    def _trigger_for(sess: dict[str, Any]) -> int:
        if sess["language"] == "ru" and trigger_tokens_ru is not None:
            return trigger_tokens_ru
        if sess["language"] == "en" and trigger_tokens_en is not None:
            return trigger_tokens_en
        return trigger_tokens

    meta_signature = {
        "dataset_version": STAGE_C_VERSION,
        "dataset_sha256": ds_sha,
        "sessions_file_sha256": sessions_file_sha256,
        "scoring_and_code_sha256": code_fingerprint(),
        "live": live,
        "noise_blocks_per_round": noise_blocks_per_round,
        "noise_style": noise_style,
        "randomize_fact_position": randomize_fact_position,
        "position_seed": position_seed if randomize_fact_position else None,
        "trigger_tokens": trigger_tokens,
        "trigger_tokens_ru": trigger_tokens_ru,
        "trigger_tokens_en": trigger_tokens_en,
        "counter_preset": counter_preset,
        "ensure_alternating_roles": ensure_alternating_roles,
        "server_num_ctx": server_num_ctx,
        "kv_cache_isolated": kv_isolated,
        "two_pass": two_pass,
        "reasoning_effort": (provenance_settings or {}).get("reasoning_effort"),
        "ollama_embedder": (provenance_settings or {}).get("ollama_embedder"),
        "summarizer_model": summarizer.name if summarizer is not None else None,
        "downstream_model": downstream.name if downstream is not None else None,
    }

    rows_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    prepared_cache: dict[tuple[str, str], dict[str, Any]] = {}
    checkpoint_file = (output / "checkpoint.jsonl") if output is not None else None
    pass1_file = (output / "pass1_checkpoint.jsonl") if output is not None else None
    meta_file = (output / "checkpoint_meta.json") if output is not None else None
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        if (checkpoint_file is not None and checkpoint_file.exists()) or (
            pass1_file is not None and pass1_file.exists()
        ):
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
            if checkpoint_file is not None and checkpoint_file.exists():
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
            if pass1_file is not None and pass1_file.exists():
                p1_bytes = pass1_file.read_bytes()
                if p1_bytes and not p1_bytes.endswith(b"\n"):
                    with pass1_file.open("ab") as fix_p1:
                        fix_p1.write(b"\n")
                for line in pass1_file.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    try:
                        loaded_p1 = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(loaded_p1, dict) and "id" in loaded_p1 and "mode" in loaded_p1:
                        if retry_errors and loaded_p1.get("error") is not None:
                            continue
                        prepared_cache[(loaded_p1["id"], loaded_p1["mode"])] = loaded_p1
            wanted_ids_chk = {s["id"] for s in selected}
            wanted_modes_chk = set(modes)
            dropped_keys = [
                k for k in rows_by_key if k[0] not in wanted_ids_chk or k[1] not in wanted_modes_chk
            ]
            if dropped_keys:
                raise ValueError(
                    "refusing --resume with narrower --limit/--modes than existing "
                    f"checkpoint.jsonl ({len(dropped_keys)} rows would be excluded); "
                    "use a fresh --output dir"
                )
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
    p1_stream = (
        pass1_file.open("a" if (resume and pass1_file.exists()) else "x", encoding="utf-8")
        if (two_pass and pass1_file is not None)
        else None
    )
    try:
        if two_pass:
            # Pass 1a: run dense_select first (only embedder in VRAM), then unload embedder.
            # Pass 1b: run remaining compaction/baseline contexts (only summarizer in VRAM).
            # Every prepared session is persisted immediately to pass1_checkpoint.jsonl.
            p2_flush = pass2_cache_flush if pass2_cache_flush is not None else cache_flush
            prepared_by_key: dict[tuple[str, str], dict[str, Any]] = dict(prepared_cache)
            embed_items = [
                (s, m)
                for s, m in pending
                if m in STAGE_C_EMBED_MODES and (s["id"], m) not in prepared_by_key
            ]
            other_items = [
                (s, m)
                for s, m in pending
                if m not in STAGE_C_EMBED_MODES and (s["id"], m) not in prepared_by_key
            ]
            for session, mode in embed_items:
                prep = prepare_stage_c_session(
                    session,
                    mode,
                    summarizer=summarizer,
                    counter=active_counter,
                    embedder=embedder,
                    trigger_tokens=_trigger_for(session),
                    ensure_alternating_roles=ensure_alternating_roles,
                    server_num_ctx=server_num_ctx,
                )
                prepared_by_key[(session["id"], mode)] = prep
                if p1_stream is not None:
                    p1_stream.write(json.dumps(prep, ensure_ascii=False) + "\n")
                    p1_stream.flush()
                    os.fsync(p1_stream.fileno())
            if embed_items and unload_embedder is not None:
                unload_embedder()
            for session, mode in other_items:
                if cache_flush is not None and mode in STAGE_C_LLM_MODES:
                    cache_flush()
                prep = prepare_stage_c_session(
                    session,
                    mode,
                    summarizer=summarizer,
                    counter=active_counter,
                    embedder=embedder,
                    trigger_tokens=_trigger_for(session),
                    ensure_alternating_roles=ensure_alternating_roles,
                    server_num_ctx=server_num_ctx,
                )
                prepared_by_key[(session["id"], mode)] = prep
                if p1_stream is not None:
                    p1_stream.write(json.dumps(prep, ensure_ascii=False) + "\n")
                    p1_stream.flush()
                    os.fsync(p1_stream.fileno())
            if other_items and unload_summarizer is not None:
                unload_summarizer()
            # Pass 2: batch downstream answers in exact rotated order with isolated KV flushes.
            for session, mode in pending:
                if p2_flush is not None:
                    p2_flush()
                row = answer_stage_c_session(
                    prepared_by_key[(session["id"], mode)],
                    session,
                    labels[session["id"]],
                    downstream=downstream,
                    counter=active_counter,
                    server_num_ctx=server_num_ctx,
                    tool_drop_min_ratio=tool_drop_min_ratio,
                )
                rows_by_key[(session["id"], mode)] = row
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
                    embedder=embedder,
                    trigger_tokens=_trigger_for(session),
                    ensure_alternating_roles=ensure_alternating_roles,
                    server_num_ctx=server_num_ctx,
                    tool_drop_min_ratio=tool_drop_min_ratio,
                )
                rows_by_key[(session["id"], mode)] = row
                if stream is not None:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
    finally:
        if p1_stream is not None:
            p1_stream.close()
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
                "sessions_file": sessions_file.name if sessions_file is not None else None,
                "sessions_file_sha256": sessions_file_sha256,
                "noise_blocks_per_round": noise_blocks_per_round,
                "noise_style": noise_style,
                "randomize_fact_position": randomize_fact_position,
                "position_seed": position_seed if randomize_fact_position else None,
                "trigger_tokens": trigger_tokens,
                "trigger_tokens_ru": trigger_tokens_ru,
                "trigger_tokens_en": trigger_tokens_en,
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
        choices=("zero-baselines", "smoke-all", "live-ollama", "live-cloud"),
    )
    parser.add_argument("--limit", type=int, help="Balanced RU/EN session limit")
    parser.add_argument(
        "--sessions-file",
        type=Path,
        help="Optional external Stage C eval JSONL file (overrides built-in 24-session suite)",
    )
    parser.add_argument("--noise-blocks", type=int, default=14, help="Noise blocks per round")
    parser.add_argument(
        "--noise-style",
        choices=STAGE_C_NOISE_STYLES,
        default="telemetry",
        help="Operational noise style: structured telemetry logs or length-matched prose",
    )
    parser.add_argument(
        "--randomize-fact-position",
        action="store_true",
        help="Randomize gold fact block index across older positions inside its intro round",
    )
    parser.add_argument("--position-seed", type=int, default=2027)
    parser.add_argument("--trigger-tokens", type=int, default=1200, help="Rolling trigger tokens")
    parser.add_argument(
        "--trigger-tokens-ru",
        type=int,
        help="Optional Russian-only trigger_tokens override (fertility-normalized control)",
    )
    parser.add_argument(
        "--trigger-tokens-en",
        type=int,
        help="Optional English-only trigger_tokens override (fertility-normalized control)",
    )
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
    parser.add_argument(
        "--ollama-embedder",
        help="Optional Ollama embedding model (e.g. qwen3-embedding:4b) for dense_select",
    )
    parser.add_argument("--base-url", default="http://localhost:11434/v1")
    parser.add_argument(
        "--cloud-provider",
        choices=("openai", "deepseek", "gigachat", "openai_compat"),
        help="Cloud API provider for live-cloud",
    )
    parser.add_argument("--cloud-model", help="Cloud model name for both roles")
    parser.add_argument("--cloud-summarizer", help="Optional separate cloud summarizer model")
    parser.add_argument("--cloud-downstream", help="Optional separate cloud downstream model")
    parser.add_argument("--cloud-base-url", help="Optional override base URL for live-cloud")
    parser.add_argument("--cloud-api-key-env", help="Optional env var name holding API/OAuth key")
    parser.add_argument("--cloud-ca-bundle", type=Path, help="Optional CA bundle (e.g. GigaChat)")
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
        "ollama_embedder": args.ollama_embedder,
        "cloud_provider": args.cloud_provider,
        "timeout": args.timeout,
    }

    if args.command == "zero-baselines":
        res = run_stage_c(
            modes=STAGE_C_ZERO_MODES,
            limit=args.limit,
            sessions_file=args.sessions_file,
            noise_blocks_per_round=args.noise_blocks,
            noise_style=args.noise_style,
            randomize_fact_position=args.randomize_fact_position,
            position_seed=args.position_seed,
            trigger_tokens=args.trigger_tokens,
            trigger_tokens_ru=args.trigger_tokens_ru,
            trigger_tokens_en=args.trigger_tokens_en,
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
            sessions_file=args.sessions_file,
            noise_blocks_per_round=args.noise_blocks,
            noise_style=args.noise_style,
            randomize_fact_position=args.randomize_fact_position,
            position_seed=args.position_seed,
            trigger_tokens=args.trigger_tokens,
            trigger_tokens_ru=args.trigger_tokens_ru,
            trigger_tokens_en=args.trigger_tokens_en,
            summarizer=fake_sum,
            downstream=fake_down,
            embedder=_offline_char_embedder,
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

    if args.command == "live-cloud":
        from .cloud_adapter import build_cloud_model

        if not args.limit or args.limit <= 0:
            parser.error("live-cloud requires an explicit positive --limit")
        if not args.cloud_provider:
            parser.error("live-cloud requires --cloud-provider")
        sum_name = args.cloud_summarizer or args.cloud_model
        down_name = args.cloud_downstream or args.cloud_model
        if not sum_name or not down_name:
            parser.error(
                "live-cloud requires --cloud-model or both --cloud-summarizer/--cloud-downstream"
            )
        summarizer = build_cloud_model(
            args.cloud_provider,
            sum_name,
            counter=counter,
            stages=("summary",),
            base_url=args.cloud_base_url,
            api_key_env=args.cloud_api_key_env,
            ca_bundle=args.cloud_ca_bundle,
            timeout=args.timeout,
        )
        downstream = build_cloud_model(
            args.cloud_provider,
            down_name,
            counter=counter,
            stages=("downstream",),
            base_url=args.cloud_base_url,
            api_key_env=args.cloud_api_key_env,
            ca_bundle=args.cloud_ca_bundle,
            timeout=args.timeout,
        )
        res = run_stage_c(
            modes=selected_modes,
            limit=args.limit,
            sessions_file=args.sessions_file,
            noise_blocks_per_round=args.noise_blocks,
            noise_style=args.noise_style,
            randomize_fact_position=args.randomize_fact_position,
            position_seed=args.position_seed,
            trigger_tokens=args.trigger_tokens,
            trigger_tokens_ru=args.trigger_tokens_ru,
            trigger_tokens_en=args.trigger_tokens_en,
            summarizer=summarizer,
            downstream=downstream,
            counter=counter,
            counter_preset=counter_label,
            ensure_alternating_roles=args.ensure_alternating_roles,
            server_num_ctx=args.num_ctx if args.num_ctx > 0 else None,
            two_pass=args.two_pass,
            output=args.output,
            resume=args.resume,
            retry_errors=args.retry_errors,
            live=True,
            provenance_settings=prov_extra,
        )
        print(format_stage_c_markdown(res["summary"], live=True), end="")
        return 0

    if not args.limit or args.limit <= 0:
        parser.error("live-ollama requires an explicit positive --limit")
    sum_name = args.ollama_summarizer or args.ollama_model
    down_name = args.ollama_downstream or args.ollama_model
    if not sum_name or not down_name:
        parser.error(
            "live-ollama requires --ollama-model or both --ollama-summarizer/--ollama-downstream"
        )
    if "dense_select" in selected_modes and not args.ollama_embedder:
        parser.error("mode 'dense_select' requires --ollama-embedder (e.g. qwen3-embedding:4b)")
    embedder = (
        build_ollama_embedder(args.base_url, args.ollama_embedder, timeout=args.timeout)
        if args.ollama_embedder
        else None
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
    has_embed = "dense_select" in selected_modes and embedder is not None
    use_two_pass = args.two_pass or (sum_name != down_name) or has_embed
    flush_sum: Callable[[], None] | None = None
    flush_down: Callable[[], None] | None = None
    if not args.no_isolate_kv_cache:
        flush_sum = build_ollama_kv_flusher(args.base_url, sum_name, timeout=args.timeout)
        flush_down = (
            flush_sum
            if sum_name == down_name
            else build_ollama_kv_flusher(args.base_url, down_name, timeout=args.timeout)
        )
    unload_embed = (
        (lambda: unload_ollama_model(args.base_url, args.ollama_embedder)) if has_embed else None
    )
    unloader = (
        (lambda: unload_ollama_model(args.base_url, sum_name))
        if (use_two_pass and sum_name != down_name)
        else None
    )
    res = run_stage_c(
        modes=selected_modes,
        limit=args.limit,
        sessions_file=args.sessions_file,
        noise_blocks_per_round=args.noise_blocks,
        noise_style=args.noise_style,
        randomize_fact_position=args.randomize_fact_position,
        position_seed=args.position_seed,
        trigger_tokens=args.trigger_tokens,
        trigger_tokens_ru=args.trigger_tokens_ru,
        trigger_tokens_en=args.trigger_tokens_en,
        summarizer=summarizer,
        downstream=downstream,
        embedder=embedder,
        counter=counter,
        counter_preset=counter_label,
        ensure_alternating_roles=args.ensure_alternating_roles,
        server_num_ctx=args.num_ctx,
        cache_flush=flush_sum,
        pass2_cache_flush=flush_down,
        two_pass=use_two_pass,
        unload_embedder=unload_embed,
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
