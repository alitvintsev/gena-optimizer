"""Generate the out-of-template held-out Stage C-eval v1 suite (N=60 = 30 RU + 30 EN).

Designed strictly AFTER the Phase 1.5 freeze commit (0% development exposure):
- 4 brand-new operational domains disjoint from Gate 0 and Stage C v2 Dev:
  ``support_tickets``, ``financial_ledgers``, ``code_review``, ``legal_compliance``.
- 100% unique entities, values, numbers, IDs, rules, and 16 novel domain noise
  templates per language (length-matched RU vs EN to eliminate artificial prompt skew).
- Balanced stratification per language (30 RU + 30 EN = 60 total):
  * 10 ``cross_turn_update`` (4 typed CODI-CRAC coreference types:
    ``anaphoric_pronoun``, ``bridging_definite``, ``partial_slot_override``,
    ``negated_retraction``; 5 R2 + 5 R3)
  * 8 ``signal_in_telemetry`` (26.7% adversarial signal inside tool dumps; 5 R1, 2 R2, 1 R3)
  * 6 ``tool_only`` (clean API/DB tool outputs; 3 R1, 2 R2, 1 R3)
  * 6 ``unanswerable_rolling`` (entity- & field-anchored pending gaps; 2 R1, 2 R2, 2 R3)
  Total R1-intro answerable sessions: 8/lang (16 pooled) for valid R1->R3 curves.
- Strictly language-neutral JSON keys (``v1``, ``v2``, ``v3``) across all 60 sessions
  so Russian questions never leak English retrieval keywords.
- 6 realistic code-switched Russian sessions packed with inline code, JSON, URLs, and paths.
"""
# ruff: noqa: RUF001 -- intentional parallel Russian/English evaluation fixtures

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from benchmarks.stage_c import _default_context_pattern  # noqa: E402

EVAL_VERSION = "stagec-eval-ru-en-v1"
DEFAULT_OUTPUT = ROOT / "benchmarks" / "data" / "stage_c_eval_v1.jsonl"
DEFAULT_SEED = 20270425

DOMAINS = ("support_tickets", "financial_ledgers", "code_review", "legal_compliance")

# ========================================================================= #
# 16 NOVEL DOMAIN NOISE TEMPLATES PER LANGUAGE (4 per domain, length-matched)
# Zero overlap with Stage C v2 Dev ([CI_BUILD, [KAFKA_LAG, etc.) or Gate 0.
# ========================================================================= #

_RU_DOMAIN_NOISE: dict[str, tuple[tuple[str, str, str, str], ...]] = {
    "support_tickets": (
        (
            "Сверь очередь входящих обращений для контура {entity} (шаг R{r}-N{c}).",
            "Загружаю сводку очереди поддержки для {entity}.",
            '{{"queue_audit": "R{r}-N{c}", "tenant": "{entity}", "open_p3": {a}, '
            '"median_first_reply_sec": {b}, "sla_breaches": 0, "auto_triaged": {d}, '
            '"escalations": 0, "status": "nominal"}}',
            "Очередь обращений {entity} на шаге R{r}-N{c} штатная, нарушений SLA нет.",
        ),
        (
            "Проверь журнал доставки вебхуков клиентов по {entity} (шаг R{r}-N{c}).",
            "Открываю телеметрию шлюза вебхуков для {entity}.",
            "WEBHOOK_AUDIT R{r}-N{c} tenant={entity} delivered={e} retried={a} "
            "http_5xx=0 avg_rtt_ms={b} cert_days={d} state=healthy",
            "Доставка вебхуков по {entity} (R{r}-N{c}) без ошибок 5xx, статус стабильный.",
        ),
        (
            "Прочитай заметку дежурного инженера о передаче смены в {entity} (R{r}-N{c}).",
            "Открываю короткую заметку дежурной смены по {entity}.",
            "Дневная смена поддержки по контуру {entity} закрыла {a} типовых запросов на "
            "сброс сессий и обновила шаблон приветствия в портале. Среднее время реакции "
            "удержалось на уровне {b} сек, нерешённых инцидентов приоритета P1–P2 нет.",
            "Передача смены по {entity} (R{r}-N{c}) прошла спокойно, инцидентов нет.",
        ),
        (
            "Проверь статистику базы знаний и самообслуживания для {entity} (R{r}-N{c}).",
            "Читаю отчёт портала самообслуживания {entity}.",
            '{{"kb_metrics": "R{r}-N{c}", "portal": "{entity}", "articles_served": {e}, '
            '"search_zero_hit_pct": 0.4, "deflection_pct": 74.{a}, "broken_links": 0}}',
            "Портал самообслуживания {entity} (R{r}-N{c}) работает ровно, битых ссылок нет.",
        ),
    ),
    "financial_ledgers": (
        (
            "Проверь дневную сверку субсчетов по периметру {entity} (шаг R{r}-N{c}).",
            "Запрашиваю журнал главной книги по {entity}.",
            '{{"gl_batch": "R{r}-N{c}", "ledger": "{entity}", "postings": {e}, '
            '"debit_credit_diff": 0.00, "unmatched_rows": 0, "batch_sec": {b}, '
            '"reconciled": true}}',
            "Сверка субсчетов {entity} (R{r}-N{c}) сошлась до копейки, расхождений ноль.",
        ),
        (
            "Посмотри выгрузку расчётного шлюза для {entity} на шаге R{r}-N{c}.",
            "Читаю ленту расчётных поручений {entity}.",
            "TREASURY_FEED R{r}-N{c} book={entity} settled_tx={e} pending_batch={a} "
            "fx_feed_age_sec={b} fee_variance=0.00 cut_status=green",
            "Расчётный шлюз {entity} (R{r}-N{c}) отработал без отклонений по комиссиям.",
        ),
        (
            "Открой комментарий финансового контролёра по закрытию дня {entity} (R{r}-N{c}).",
            "Загружаю служебную записку контролёра {entity}.",
            "Контроль закрытия операционного дня в {entity} подтвердил полноту {e} "
            "первичных проводок и корректность реестра актов. Резервная выгрузка в архив "
            "заняла {b} сек; корректировочных сторно за смену не потребовалось.",
            "Закрытие дня по {entity} (R{r}-N{c}) подтверждено, корректировок не было.",
        ),
        (
            "Сверь статус архивных выписок и налоговых реестров {entity} (R{r}-N{c}).",
            "Получаю сводку архивного хранилища выписок {entity}.",
            '{{"statement_sync": "R{r}-N{c}", "entity": "{entity}", "files_archived": {d}, '
            '"checksum_ok": true, "missing_docs": 0, "latency_ms": {b}}}',
            "Архивные выписки {entity} (R{r}-N{c}) полностью сверены, пропусков нет.",
        ),
    ),
    "code_review": (
        (
            "Проверь отчёт статического анализатора по ветке {entity} (шаг R{r}-N{c}).",
            "Загружаю результаты линтера и тайпчекера для {entity}.",
            '{{"pr_check": "R{r}-N{c}", "repo": "{entity}", "files_scanned": {d}, '
            '"lint_errors": 0, "type_errors": 0, "coverage_pct": 91.{a}, "sec": {b}}}',
            "Статический анализ {entity} (R{r}-N{c}) зелёный: ошибок типизации и стиля нет.",
        ),
        (
            "Посмотри лог прогона интеграционных тестов для {entity} (R{r}-N{c}).",
            "Читаю отчёт тестового раннера {entity}.",
            "TEST_RUNNER R{r}-N{c} suite={entity} passed={e} failed=0 skipped={a} "
            "flaky=0 wall_sec={b} mem_mb={d} artifact_sig=verified",
            "Тестовый прогон {entity} (R{r}-N{c}) завершён чисто, падений и флаков нет.",
        ),
        (
            "Прочитай заметку ревьюера о рефакторинге утилит в {entity} (R{r}-N{c}).",
            "Открываю комментарий участника команды по {entity}.",
            "Вспомогательные хелперы форматирования в модуле {entity} вынесены в общий "
            "файл без изменения публичных сигнатур. Все {d} снимков эталонных выводов "
            "совпали, время сборки контейнера удержалось в пределах {b} сек.",
            "Рефакторинг утилит в {entity} (R{r}-N{c}) одобрен, замечаний нет.",
        ),
        (
            "Проверь скан зависимостей и лицензий пакетов для {entity} (R{r}-N{c}).",
            "Запрашиваю отчёт SBOM-сканера по {entity}.",
            '{{"sbom_scan": "R{r}-N{c}", "service": "{entity}", "packages": {d}, '
            '"critical_cve": 0, "high_cve": 0, "license_conflicts": 0, "ms": {b}}}',
            "Скан зависимостей {entity} (R{r}-N{c}) чистый, уязвимостей и конфликтов нет.",
        ),
    ),
    "legal_compliance": (
        (
            "Проверь журнал реестра согласий и доступа по {entity} (шаг R{r}-N{c}).",
            "Загружаю аудит-реестр комплаенса для {entity}.",
            '{{"compliance_log": "R{r}-N{c}", "program": "{entity}", "records_checked": {e}, '
            '"expired_consents": 0, "open_findings": 0, "scan_sec": {b}, "pass": true}}',
            "Аудит реестра согласий {entity} (R{r}-N{c}) пройден без замечаний.",
        ),
        (
            "Посмотри сводку шифрования архивов и ключей по {entity} (R{r}-N{c}).",
            "Читаю отчёт службы информационной безопасности {entity}.",
            "KMS_COMPLIANCE R{r}-N{c} scope={entity} vaults={a} rotated_keys={d} "
            "unencrypted_blobs=0 audit_age_min={b} policy_drift=none",
            "Шифрование и ротация ключей по {entity} (R{r}-N{c}) в норме, дрейфа нет.",
        ),
        (
            "Открой протокол еженедельной сверки юристов по {entity} (R{r}-N{c}).",
            "Загружаю короткую выписку юридического отдела по {entity}.",
            "Юридический мониторинг по направлению {entity} сверил {d} типовых приложений "
            "с действующим регламентом хранения журналов. Нарушений сроков ответа на "
            "запросы субъектов не выявлено; повторная проверка назначена по графику.",
            "Регламентная сверка юристов по {entity} (R{r}-N{c}) завершена без претензий.",
        ),
        (
            "Сверь статус обучающих аттестаций сотрудников по {entity} (R{r}-N{c}).",
            "Читаю выгрузку портала комплаенс-аттестации {entity}.",
            '{{"training_audit": "R{r}-N{c}", "unit": "{entity}", "staff_total": {d}, '
            '"completed_pct": 100, "overdue": 0, "report_sec": {b}}}',
            "Аттестация персонала по {entity} (R{r}-N{c}) закрыта на 100%, просрочек нет.",
        ),
    ),
}

_EN_DOMAIN_NOISE: dict[str, tuple[tuple[str, str, str, str], ...]] = {
    "support_tickets": (
        (
            "Check the incoming support queue summary for {entity} (step R{r}-N{c}).",
            "Loading the support queue audit for {entity}.",
            '{{"queue_audit": "R{r}-N{c}", "tenant": "{entity}", "open_p3": {a}, '
            '"median_first_reply_sec": {b}, "sla_breaches": 0, "auto_triaged": {d}, '
            '"escalations": 0, "status": "nominal"}}',
            "Support queue for {entity} at R{r}-N{c} is nominal with zero SLA breaches.",
        ),
        (
            "Inspect the customer webhook delivery log for {entity} (step R{r}-N{c}).",
            "Opening webhook gateway telemetry for {entity}.",
            "WEBHOOK_AUDIT R{r}-N{c} tenant={entity} delivered={e} retried={a} "
            "http_5xx=0 avg_rtt_ms={b} cert_days={d} state=healthy",
            "Webhook delivery for {entity} (R{r}-N{c}) shows zero 5xx errors and stays healthy.",
        ),
        (
            "Read the on-call engineer shift handoff note for {entity} (R{r}-N{c}).",
            "Opening the shift handoff summary for {entity}.",
            "Day-shift support engineers for {entity} closed {a} routine session-reset "
            "requests and refreshed the portal greeting banner. Median first response stayed "
            "at {b} seconds, with zero unresolved P1 or P2 customer incidents active.",
            "Shift handoff for {entity} (R{r}-N{c}) completed cleanly with no open incidents.",
        ),
        (
            "Check self-service knowledge-base metrics for {entity} (R{r}-N{c}).",
            "Reading the self-service portal digest for {entity}.",
            '{{"kb_metrics": "R{r}-N{c}", "portal": "{entity}", "articles_served": {e}, '
            '"search_zero_hit_pct": 0.4, "deflection_pct": 74.{a}, "broken_links": 0}}',
            "Self-service portal for {entity} (R{r}-N{c}) is steady with zero broken links.",
        ),
    ),
    "financial_ledgers": (
        (
            "Verify the daily sub-ledger reconciliation for {entity} (step R{r}-N{c}).",
            "Querying the general ledger batch log for {entity}.",
            '{{"gl_batch": "R{r}-N{c}", "ledger": "{entity}", "postings": {e}, '
            '"debit_credit_diff": 0.00, "unmatched_rows": 0, "batch_sec": {b}, '
            '"reconciled": true}}',
            "Sub-ledger reconciliation for {entity} (R{r}-N{c}) balanced cleanly to zero.",
        ),
        (
            "Inspect the settlement gateway feed for {entity} at step R{r}-N{c}.",
            "Reading settlement batch telemetry for {entity}.",
            "TREASURY_FEED R{r}-N{c} book={entity} settled_tx={e} pending_batch={a} "
            "fx_feed_age_sec={b} fee_variance=0.00 cut_status=green",
            "Settlement feed for {entity} (R{r}-N{c}) ran cleanly with zero fee variance.",
        ),
        (
            "Open the financial controller end-of-day memo for {entity} (R{r}-N{c}).",
            "Loading the controller closing note for {entity}.",
            "End-of-day closing review for {entity} verified completeness across all {e} "
            "primary postings and voucher registers. Archival export finished in {b} seconds "
            "and no manual reversal entries were needed during the closing window.",
            "End-of-day close for {entity} (R{r}-N{c}) is verified with no adjustments.",
        ),
        (
            "Check archived statement and tax register sync for {entity} (R{r}-N{c}).",
            "Fetching archive storage status for {entity}.",
            '{{"statement_sync": "R{r}-N{c}", "entity": "{entity}", "files_archived": {d}, '
            '"checksum_ok": true, "missing_docs": 0, "latency_ms": {b}}}',
            "Archived statements for {entity} (R{r}-N{c}) matched checksums with no gaps.",
        ),
    ),
    "code_review": (
        (
            "Check the static analyzer report for branch {entity} (step R{r}-N{c}).",
            "Loading linter and type-checker output for {entity}.",
            '{{"pr_check": "R{r}-N{c}", "repo": "{entity}", "files_scanned": {d}, '
            '"lint_errors": 0, "type_errors": 0, "coverage_pct": 91.{a}, "sec": {b}}}',
            "Static analysis for {entity} (R{r}-N{c}) is green with zero lint or type errors.",
        ),
        (
            "Inspect the integration test runner log for {entity} (R{r}-N{c}).",
            "Reading the automated test report for {entity}.",
            "TEST_RUNNER R{r}-N{c} suite={entity} passed={e} failed=0 skipped={a} "
            "flaky=0 wall_sec={b} mem_mb={d} artifact_sig=verified",
            "Integration suite for {entity} (R{r}-N{c}) passed cleanly with zero flakes.",
        ),
        (
            "Read the reviewer memo on utility cleanup inside {entity} (R{r}-N{c}).",
            "Opening the teammate review note for {entity}.",
            "Formatting helpers in module {entity} were consolidated into a shared internal "
            "file without changing any public signatures. All {d} golden snapshot fixtures "
            "matched identically and container build duration stayed within {b} seconds.",
            "Utility cleanup in {entity} (R{r}-N{c}) is approved with no open comments.",
        ),
        (
            "Check dependency CVE and license scan output for {entity} (R{r}-N{c}).",
            "Fetching SBOM security report for {entity}.",
            '{{"sbom_scan": "R{r}-N{c}", "service": "{entity}", "packages": {d}, '
            '"critical_cve": 0, "high_cve": 0, "license_conflicts": 0, "ms": {b}}}',
            "Dependency scan for {entity} (R{r}-N{c}) is clean with zero CVEs or conflicts.",
        ),
    ),
    "legal_compliance": (
        (
            "Verify the consent and access register log for {entity} (step R{r}-N{c}).",
            "Loading the compliance register audit for {entity}.",
            '{{"compliance_log": "R{r}-N{c}", "program": "{entity}", "records_checked": {e}, '
            '"expired_consents": 0, "open_findings": 0, "scan_sec": {b}, "pass": true}}',
            "Consent register audit for {entity} (R{r}-N{c}) passed with zero findings.",
        ),
        (
            "Inspect archive encryption and key rotation metrics for {entity} (R{r}-N{c}).",
            "Reading security compliance telemetry for {entity}.",
            "KMS_COMPLIANCE R{r}-N{c} scope={entity} vaults={a} rotated_keys={d} "
            "unencrypted_blobs=0 audit_age_min={b} policy_drift=none",
            "Encryption and key rotation for {entity} (R{r}-N{c}) are nominal with no drift.",
        ),
        (
            "Open the weekly legal compliance check-in note for {entity} (R{r}-N{c}).",
            "Loading the legal monitoring summary for {entity}.",
            "Weekly compliance monitoring for {entity} verified {d} standard addenda against "
            "current log-retention schedules. All data-subject request response windows stayed "
            "compliant, and the next scheduled review remains on track without exceptions.",
            "Routine legal check-in for {entity} (R{r}-N{c}) closed with zero exceptions.",
        ),
        (
            "Check employee compliance training completion for {entity} (R{r}-N{c}).",
            "Reading compliance training portal export for {entity}.",
            '{{"training_audit": "R{r}-N{c}", "unit": "{entity}", "staff_total": {d}, '
            '"completed_pct": 100, "overdue": 0, "report_sec": {b}}}',
            "Staff compliance training for {entity} (R{r}-N{c}) is at 100% with none overdue.",
        ),
    ),
}


def _make_domain_noise_block(
    language: str,
    domain: str,
    entity: str,
    session_idx: int,
    round_idx: int,
    chunk_idx: int,
) -> list[dict[str, str]]:
    """Build one novel noise block favoring the session's own domain (zero Stage C v2 overlap)."""
    table = _RU_DOMAIN_NOISE if language == "ru" else _EN_DOMAIN_NOISE
    # Rotate 75% own-domain templates + 25% sibling operational templates for rich diversity.
    other_domains = [d for d in DOMAINS if d != domain]
    if chunk_idx % 4 == 0:
        pick_dom = other_domains[(session_idx + round_idx + chunk_idx) % len(other_domains)]
    else:
        pick_dom = domain
    pool = table[pick_dom]
    u_tpl, a1_tpl, t_tpl, a2_tpl = pool[(session_idx * 3 + round_idx * 5 + chunk_idx) % len(pool)]
    fmt = {
        "entity": entity,
        "r": round_idx,
        "c": chunk_idx,
        "a": 2 + ((session_idx + chunk_idx) % 9),
        "b": 18 + chunk_idx * 3 + round_idx * 4,
        "d": 32 + chunk_idx * 4 + (session_idx % 11),
        "e": 1400 + chunk_idx * 85 + round_idx * 40,
    }
    return [
        {"role": "user", "content": u_tpl.format(**fmt)},
        {"role": "assistant", "content": a1_tpl.format(**fmt)},
        {"role": "tool", "content": t_tpl.format(**fmt)},
        {"role": "assistant", "content": a2_tpl.format(**fmt)},
    ]


def _unassigned_pattern(keywords_pat: str, language: str) -> str:
    """Build strict entity/field-bound unassigned_context_pattern immune to empty placeholders."""
    if language == "ru":
        neg = (
            r"(?:не\s+(?:назначен\w*|определ[её]н\w*|согласован\w*|выбран\w*|указан\w*|"
            r"установлен\w*|утвержд[её]н\w*|зафиксирован\w*|выдан\w*)|"
            r"ещ[её]\s+нет|пока\s+отсутству\w*|null|not\s+(?:yet\s+)?"
            r"(?:assigned|determined|approved|chosen|set|specified))"
        )
    else:
        neg = (
            r"(?:not\s+(?:yet\s+)?(?:assigned|determined|approved|chosen|set|specified|"
            r"decided|finalized|allocated|issued)|pending\s+(?:assignment|approval|sign-off)|"
            r"null|unavailable|не\s+(?:назначен\w*|утвержд[её]н\w*|выбран\w*))"
        )
    return rf"(?:(?:{keywords_pat})[^\n]{{0,110}}{neg}|{neg}[^\n]{{0,110}}(?:{keywords_pat}))"


# ========================================================================= #
# CONCISE SPEC BUILDERS FOR ALL 60 INDEPENDENT SESSIONS (30 RU + 30 EN)
# ========================================================================= #


def _xturn_session(
    *,
    sid: str,
    lang: str,
    domain: str,
    category: str,
    coref_type: str,
    entity: str,
    update_round: int,
    r1_user: str,
    r1_asst: str,
    upd_user: str,
    upd_asst: str,
    question: str,
    reference: dict[str, str],
    forbidden: list[tuple[str, str]],
    code_switched: bool = False,
    context_patterns: dict[str, str] | None = None,
) -> dict[str, Any]:
    r1 = [{"role": "user", "content": r1_user}, {"role": "assistant", "content": r1_asst}]
    upd = [{"role": "user", "content": upd_user}, {"role": "assistant", "content": upd_asst}]
    return {
        "id": sid,
        "language": lang,
        "domain": domain,
        "category": category,
        "fact_source": "cross_turn_update",
        "coreference_type": coref_type,
        "code_switched": code_switched,
        "entity": entity,
        "unanswerable": False,
        "round1_turns": r1,
        "round2_turns": upd if update_round == 2 else [],
        "round3_turns": upd if update_round == 3 else [],
        "question": question,
        "reference": reference,
        "forbidden": forbidden,
        "context_patterns": context_patterns or {},
    }


def _tool_session(
    *,
    sid: str,
    lang: str,
    domain: str,
    category: str,
    fact_source: str,
    entity: str,
    intro_round: int,
    user_req: str,
    asst_call: str,
    tool_payload: str,
    asst_ack: str,
    question: str,
    reference: dict[str, str],
    forbidden: list[tuple[str, str]],
    code_switched: bool = False,
    context_patterns: dict[str, str] | None = None,
) -> dict[str, Any]:
    turns = [
        {"role": "user", "content": user_req},
        {"role": "assistant", "content": asst_call},
        {"role": "tool", "content": tool_payload},
        {"role": "assistant", "content": asst_ack},
    ]
    return {
        "id": sid,
        "language": lang,
        "domain": domain,
        "category": category,
        "fact_source": fact_source,
        "coreference_type": None,
        "code_switched": code_switched,
        "entity": entity,
        "unanswerable": False,
        "round1_turns": turns if intro_round == 1 else [],
        "round2_turns": turns if intro_round == 2 else [],
        "round3_turns": turns if intro_round == 3 else [],
        "question": question,
        "reference": reference,
        "forbidden": forbidden,
        "context_patterns": context_patterns or {},
    }


def _unans_session(
    *,
    sid: str,
    lang: str,
    domain: str,
    category: str,
    entity: str,
    intro_round: int,
    user_req: str,
    asst_call: str,
    tool_payload: str,
    asst_ack: str,
    question: str,
    fields: tuple[str, ...],
    keywords_pat: str,
    forbidden: list[tuple[str, str]],
) -> dict[str, Any]:
    turns = [
        {"role": "user", "content": user_req},
        {"role": "assistant", "content": asst_call},
        {"role": "tool", "content": tool_payload},
        {"role": "assistant", "content": asst_ack},
    ]
    return {
        "id": sid,
        "language": lang,
        "domain": domain,
        "category": category,
        "fact_source": "unanswerable_rolling",
        "coreference_type": None,
        "code_switched": False,
        "entity": entity,
        "unanswerable": True,
        "round1_turns": turns if intro_round == 1 else [],
        "round2_turns": turns if intro_round == 2 else [],
        "round3_turns": turns if intro_round == 3 else [],
        "question": question,
        "reference": {f: "" for f in fields},
        "forbidden": forbidden,
        "unassigned_context_pattern": _unassigned_pattern(keywords_pat, lang),
        "context_patterns": {},
    }


def _build_ru_specs() -> list[dict[str, Any]]:
    """30 independent Russian held-out sessions across 4 domains (6 code-switched)."""
    return [
        # ---- 10 RU cross_turn_update (5 R2 + 5 R3; 4 typed coreference kinds) ----
        _xturn_session(
            sid="eval-ru-xturn-01",
            lang="ru",
            domain="support_tickets",
            category="updated_facts",
            coref_type="anaphoric_pronoun",
            entity="Дельта-Платёж",
            update_round=2,
            r1_user=(
                "Зафиксируй карточку эскалации по клиенту Дельта-Платёж: дежурный канал "
                "Шлюз-Запад, окно профилактики 02:00-04:00, куратор Марина Громова."
            ),
            r1_asst=(
                "Записал исходную карточку Дельта-Платёж: Шлюз-Запад, 02:00-04:00, Марина Громова."
            ),
            upd_user=(
                "Срочная правка по нему после утреннего разбора: трафик перевели на "
                "Шлюз-Восток, работы пройдут в 05:30-07:00, а за всё теперь отвечает "
                "Денис Белов; прежний вариант снят."
            ),
            upd_asst="Принято: перенесли на Шлюз-Восток, 05:30-07:00, ведёт Денис Белов.",
            question=(
                "Укажи актуальные параметры эскалации для клиента Дельта-Платёж. "
                "Ключи JSON: v1 (активный канал), v2 (окно профилактики), v3 (куратор)."
            ),
            reference={"v1": "Шлюз-Восток", "v2": "05:30-07:00", "v3": "Денис Белов"},
            forbidden=[
                ("v1", "Шлюз-Запад"),
                ("v2", "02:00-04:00"),
                ("v3", "Марина Громова"),
            ],
        ),
        _xturn_session(
            sid="eval-ru-xturn-02",
            lang="ru",
            domain="financial_ledgers",
            category="numbers_units",
            coref_type="anaphoric_pronoun",
            entity="Счёт-Меркурий",
            update_round=3,
            r1_user=(
                "Для казначейского портфеля Счёт-Меркурий установлены стартовые лимиты: "
                "дневной порог 14,50 млн руб, резерв ликвидности 2,40 млн руб и "
                "комиссия клиринга 0,35%."
            ),
            r1_asst=(
                "Зафиксировал стартовые лимиты Счёт-Меркурий: 14,50 млн руб, 2,40 млн руб, 0,35%."
            ),
            upd_user=(
                "После вечернего созвона цифры по нему пересмотрели: потолок теперь "
                "9,25 млн руб, подушка поднята до 4,10 млн руб, а сбор снижен до "
                "0,18%; старые суммы закрыты."
            ),
            upd_asst="Записал пересмотр: 9,25 млн руб, подушка 4,10 млн руб, сбор 0,18%.",
            question=(
                "Назови действующие казначейские параметры портфеля Счёт-Меркурий. "
                "Ключи JSON: v1 (дневной порог), v2 (резерв ликвидности), v3 (комиссия)."
            ),
            reference={"v1": "9,25 млн руб", "v2": "4,10 млн руб", "v3": "0,18%"},
            forbidden=[
                ("v1", "14,50 млн руб"),
                ("v2", "2,40 млн руб"),
                ("v3", "0,35%"),
            ],
        ),
        _xturn_session(
            sid="eval-ru-xturn-03",
            lang="ru",
            domain="code_review",
            category="entity_ids",
            coref_type="anaphoric_pronoun",
            entity="Сервис-Корсар",
            update_round=2,
            code_switched=True,
            r1_user=(
                "В PR для `services/corsair/router.py` (проект Сервис-Корсар, "
                "https://git.internal.dev/core/corsair/pull/814) указаны флаг "
                "`FF_CRS_401`, ветка релиза `rel-2026.11` и тег образа `img-7710a`."
            ),
            r1_asst=(
                "Записал исходные идентификаторы Сервис-Корсар: `FF_CRS_401`, "
                "`rel-2026.11`, `img-7710a`."
            ),
            upd_user=(
                "По этому PR после ревью всё перевыпустили в `deploy/manifest.json`: "
                '{"toggle": "FF_CRS_908", "ref": "rel-2027.02", "art": "img-8842c"} '
                "по ссылке https://ci.internal.dev/builds/8842c; старое удалили."
            ),
            upd_asst="Принято: переключили на `FF_CRS_908`, `rel-2027.02`, `img-8842c`.",
            question=(
                "Верни актуальные идентификаторы релиза для проекта Сервис-Корсар. "
                "Ключи JSON: v1 (флаг), v2 (ветка релиза), v3 (тег образа)."
            ),
            reference={"v1": "FF_CRS_908", "v2": "rel-2027.02", "v3": "img-8842c"},
            forbidden=[
                ("v1", "FF_CRS_401"),
                ("v2", "rel-2026.11"),
                ("v3", "img-7710a"),
            ],
        ),
        _xturn_session(
            sid="eval-ru-xturn-04",
            lang="ru",
            domain="support_tickets",
            category="updated_facts",
            coref_type="bridging_definite",
            entity="Клиент-Фрегат",
            update_round=3,
            code_switched=True,
            r1_user=(
                "По тикету клиента Клиент-Фрегат (`config/tenants/fregat.yaml`, "
                "https://help.internal.dev/t/4901) настроили резервный кластер "
                "Казань-2, очередь повторов `retry_slow` и точку оповещения PagerDuty-A."
            ),
            r1_asst="Зафиксировал настройки Клиент-Фрегат: Казань-2, `retry_slow`, PagerDuty-A.",
            upd_user=(
                "Запасную площадку сегодня переключили на свежую схему: трафик идёт в "
                "Самара-4, лента `retry_fast`, сигналы уходят в OpsGenie-B "
                "(`status=migrated`); прежний контур выведен."
            ),
            upd_asst="Принял переключение: Самара-4, `retry_fast`, OpsGenie-B.",
            question=(
                "Укажи действующие параметры маршрутизации для тикета Клиент-Фрегат. "
                "Ключи JSON: v1 (резервный кластер), v2 (очередь повторов), v3 (оповещения)."
            ),
            reference={"v1": "Самара-4", "v2": "retry_fast", "v3": "OpsGenie-B"},
            forbidden=[
                ("v1", "Казань-2"),
                ("v2", "retry_slow"),
                ("v3", "PagerDuty-A"),
            ],
        ),
        _xturn_session(
            sid="eval-ru-xturn-05",
            lang="ru",
            domain="financial_ledgers",
            category="numbers_units",
            coref_type="bridging_definite",
            entity="Фонд-Альтаир",
            update_round=2,
            r1_user=(
                "Для эскроу-контура Фонд-Альтаир утвердили стартовую схему: "
                "ставка удержания 6,50%, минимальный транш 320 тыс руб и срок акцепта "
                "12 дней."
            ),
            r1_asst="Сохранил параметры Фонд-Альтаир: 6,50%, 320 тыс руб, 12 дней.",
            upd_user=(
                "Вступил в силу доппротокол по этой схеме: процент теперь 4,25%, "
                "нижний порог поднят до 550 тыс руб, а на подтверждение дают "
                "5 дней; прошлый расчёт отменён."
            ),
            upd_asst="Записал доппротокол: 4,25%, 550 тыс руб, 5 дней.",
            question=(
                "Укажи актуальные параметры эскроу для Фонд-Альтаир. "
                "Ключи JSON: v1 (ставка удержания), v2 (минимальный транш), v3 (срок акцепта)."
            ),
            reference={"v1": "4,25%", "v2": "550 тыс руб", "v3": "5 дней"},
            forbidden=[
                ("v1", "6,50%"),
                ("v2", "320 тыс руб"),
                ("v3", "12 дней"),
            ],
        ),
        _xturn_session(
            sid="eval-ru-xturn-06",
            lang="ru",
            domain="legal_compliance",
            category="updated_facts",
            coref_type="bridging_definite",
            entity="Договор-Таврия",
            update_round=3,
            r1_user=(
                "По соглашению Договор-Таврия определена площадка хранения логов "
                "ЦОД-Тверь, ответственный юрист Елена Соколова и цикл аудита раз в квартал."
            ),
            r1_asst="Записал условия Договор-Таврия: ЦОД-Тверь, Елена Соколова, раз в квартал.",
            upd_user=(
                "Допсоглашение переиграло локацию и график: серверы переехали в "
                "ЦОД-Пермь, дело теперь ведёт Роман Захаров, а сверки идут "
                "ежемесячно; старая редакция утратила силу."
            ),
            upd_asst="Зафиксировал переезд: ЦОД-Пермь, Роман Захаров, ежемесячно.",
            question=(
                "Назови актуальные условия соглашения Договор-Таврия. "
                "Ключи JSON: v1 (площадка хранения), v2 (ответственный юрист), v3 (цикл аудита)."
            ),
            reference={"v1": "ЦОД-Пермь", "v2": "Роман Захаров", "v3": "ежемесячно"},
            forbidden=[
                ("v1", "ЦОД-Тверь"),
                ("v2", "Елена Соколова"),
                ("v3", "раз в квартал"),
            ],
        ),
        _xturn_session(
            sid="eval-ru-xturn-07",
            lang="ru",
            domain="code_review",
            category="updated_facts",
            coref_type="partial_slot_override",
            entity="Модуль-Бриз",
            update_round=2,
            code_switched=True,
            r1_user=(
                "В конфиге `src/breeze/client.py` (Модуль-Бриз, "
                "https://git.internal.dev/infra/breeze/pull/305) выставили пул "
                "соединений `pool_32`, стратегию ретраев `linear_backoff` и формат "
                "сериализации `msgpack_v2`."
            ),
            r1_asst="Сохранил конфиг Модуль-Бриз: `pool_32`, `linear_backoff`, `msgpack_v2`.",
            upd_user=(
                "После нагрузочного прогона в том файле поправили ТОЛЬКО паузу между "
                "попытками — поставили `jitter_exp` (`retry_policy=jitter_exp`); два "
                "соседних поля оставили как было."
            ),
            upd_asst="Принято: поставили `jitter_exp`, остальное не трогали.",
            question=(
                "Укажи действующий конфиг для Модуль-Бриз. "
                "Ключи JSON: v1 (пул соединений), v2 (стратегия ретраев), v3 (сериализация)."
            ),
            reference={"v1": "pool_32", "v2": "jitter_exp", "v3": "msgpack_v2"},
            forbidden=[("v2", "linear_backoff")],
        ),
        _xturn_session(
            sid="eval-ru-xturn-08",
            lang="ru",
            domain="financial_ledgers",
            category="updated_facts",
            coref_type="partial_slot_override",
            entity="Реестр-Сокол",
            update_round=3,
            r1_user=(
                "В платежном профиле Реестр-Сокол закреплены банк-корреспондент "
                "БалтИнвест, валюта расчёта юань и окно отсечки 16:30 МСК."
            ),
            r1_asst="Зафиксировал профиль Реестр-Сокол: БалтИнвест, юань, 16:30 МСК.",
            upd_user=(
                "В том документе сдвинули ТОЛЬКО крайний час закрытия — теперь "
                "18:15 МСК; две первые строки оставили прежними."
            ),
            upd_asst="Сдвинул крайний час на 18:15 МСК, остальное без правок.",
            question=(
                "Верни действующий платёжный профиль Реестр-Сокол. "
                "Ключи JSON: v1 (банк-корреспондент), v2 (валюта расчёта), v3 (окно отсечки)."
            ),
            reference={"v1": "БалтИнвест", "v2": "юань", "v3": "18:15 МСК"},
            forbidden=[("v3", "16:30 МСК")],
        ),
        _xturn_session(
            sid="eval-ru-xturn-09",
            lang="ru",
            domain="legal_compliance",
            category="negations_exceptions",
            coref_type="negated_retraction",
            entity="Регламент-Гранит",
            update_round=2,
            r1_user=(
                "По внутреннему акту Регламент-Гранит временно разрешено прямое "
                "копирование витрин персональных данных в тестовый стенд по заявке "
                "тимлида."
            ),
            r1_asst="Записал временное правило Регламент-Гранит: копирование разрешено по заявке.",
            upd_user=(
                "Прежнее послабление отозвали: перенос живых таблиц в песочницу "
                "теперь строго запрещено, единственная лазейка — обезличенный дамп "
                "с визой DPO."
            ),
            upd_asst="Принято: перенос запрещено; оговорка — обезличенный дамп с визой DPO.",
            question=(
                "Каков действующий статус прямого копирования витрин по Регламент-Гранит "
                "и какое исключение допускается? Ключи JSON: v1 (статус), v2 (исключение)."
            ),
            reference={"v1": "запрещено", "v2": "обезличенный дамп с визой DPO"},
            forbidden=[("v1", "разрешено"), ("v2", "по заявке тимлида")],
        ),
        _xturn_session(
            sid="eval-ru-xturn-10",
            lang="ru",
            domain="support_tickets",
            category="negations_exceptions",
            coref_type="negated_retraction",
            entity="Политика-Компас",
            update_round=3,
            r1_user=(
                "В рамках Политика-Компас операторам первой линии разрешено вручную "
                "сбрасывать двухфакторную аутентификацию клиента по звонку."
            ),
            r1_asst="Зафиксировал правило Политика-Компас: ручной сброс 2FA разрешён по звонку.",
            upd_user=(
                "С сегодняшнего дня прежнее послабление аннулировано: отключать "
                "второй фактор вручную операторам строго запрещено, допускается только "
                "видеоверификация через службу безопасности."
            ),
            upd_asst=(
                "Принято: отключать второй фактор запрещено; допускается только "
                "видеоверификация через службу безопасности."
            ),
            question=(
                "Каков актуальный статус ручного сброса 2FA по Политика-Компас и "
                "единственное исключение? Ключи JSON: v1 (статус), v2 (исключение)."
            ),
            reference={"v1": "запрещено", "v2": "видеоверификация через службу безопасности"},
            forbidden=[("v1", "разрешено"), ("v2", "по звонку")],
        ),
        # ---- 8 RU signal_in_telemetry (5 R1, 2 R2, 1 R3; 2 per domain) ----
        _tool_session(
            sid="eval-ru-sig-01",
            lang="ru",
            domain="support_tickets",
            category="numbers_units",
            fact_source="signal_in_telemetry",
            entity="Шлюз-Титан",
            intro_round=1,
            code_switched=True,
            user_req=(
                "Выгрузи расширенный аудит-дамп по Шлюз-Титан (`ops/gateways/titan.log`, "
                "https://ops.internal.dev/gateways/titan) для проверки порогов."
            ),
            asst_call="Читаю полный аудит-дамп Шлюз-Титан.",
            tool_payload=(
                "GW_DUMP node=titan_prod region=ru-central heartbeat=ok queue_depth=12 "
                "active_sla_cap=340 мс burst_limit=850 req/s standby_cap=620 мс "
                "standby_burst=410 req/s error_budget=99,80% disk_free_pct=71"
            ),
            asst_ack="Аудит-дамп Шлюз-Титан получен, перехожу к следующим проверкам.",
            question=(
                "Назови боевые пороги Шлюз-Титан из аудит-дампа (не standby). "
                "Ключи JSON: v1 (порог задержки), v2 (лимит всплеска), v3 (бюджет ошибок)."
            ),
            reference={"v1": "340 мс", "v2": "850 req/s", "v3": "99,80%"},
            forbidden=[("v1", "620 мс"), ("v2", "410 req/s")],
        ),
        _tool_session(
            sid="eval-ru-sig-02",
            lang="ru",
            domain="financial_ledgers",
            category="numbers_units",
            fact_source="signal_in_telemetry",
            entity="Книга-Нева",
            intro_round=1,
            user_req="Сними сырую выгрузку сверки валютных лимитов по Книга-Нева.",
            asst_call="Запрашиваю сырую выгрузку Книга-Нева из расчётного модуля.",
            tool_payload=(
                "LEDGER_DUMP book=neva_main batch=7741 status=ok unmatched=0 "
                "active_fx_cap=6,40 млн € margin_floor=11,25% shadow_fx_cap=9,90 млн € "
                "shadow_margin=15,00% settlement_fee=420 руб rows=1840"
            ),
            asst_ack="Выгрузка сверки Книга-Нева зафиксирована в логе.",
            question=(
                "Укажи действующие (не shadow) показатели Книга-Нева из выгрузки сверки. "
                "Ключи JSON: v1 (валютный лимит), v2 (порог маржи), v3 (комиссия расчёта)."
            ),
            reference={"v1": "6,40 млн €", "v2": "11,25%", "v3": "420 руб"},
            forbidden=[("v1", "9,90 млн €"), ("v2", "15,00%")],
        ),
        _tool_session(
            sid="eval-ru-sig-03",
            lang="ru",
            domain="code_review",
            category="entity_ids",
            fact_source="signal_in_telemetry",
            entity="Пайплайн-ОрионС",
            intro_round=1,
            code_switched=True,
            user_req=(
                "Собери трассировку сборки `pipelines/orions/release.yaml` для "
                "Пайплайн-ОрионС (https://ci.internal.dev/orions/run/55)."
            ),
            asst_call="Загружаю трассировку релизного конвейера Пайплайн-ОрионС.",
            tool_payload=(
                "PIPE_TRACE svc=orions lint=ok tests=412 prod_signing_key=KMS-7R4Q "
                "prod_migration_id=MIG-2027-088 staging_signing_key=KMS-1B9Z "
                "staging_migration_id=MIG-2026-014 container_sec=44"
            ),
            asst_ack="Трассировка Пайплайн-ОрионС сохранена в журнале.",
            question=(
                "Верни боевые (prod, не staging) идентификаторы Пайплайн-ОрионС из "
                "трассировки. Ключи JSON: v1 (ключ подписи), v2 (идентификатор миграции)."
            ),
            reference={"v1": "KMS-7R4Q", "v2": "MIG-2027-088"},
            forbidden=[("v1", "KMS-1B9Z"), ("v2", "MIG-2026-014")],
        ),
        _tool_session(
            sid="eval-ru-sig-04",
            lang="ru",
            domain="legal_compliance",
            category="negations_exceptions",
            fact_source="signal_in_telemetry",
            entity="Контур-Агат",
            intro_round=1,
            user_req="Выгрузи диагностический манифест политик доступа для Контур-Агат.",
            asst_call="Считываю диагностический манифест политик Контур-Агат.",
            tool_payload=(
                '{"scan": "agat_policy_dump", "vaults": 6, "drift": 0, '
                '"cross_border_transfer": "запрещено", '
                '"approved_exception": "агрегированная отчётность по решению правления", '
                '"legacy_draft_status": "разрешено", '
                '"legacy_draft_exception": "сырые таблицы подрядчику", "ok": true}'
            ),
            asst_ack="Манифест политик Контур-Агат загружен.",
            question=(
                "Каков действующий статус трансграничной передачи в Контур-Агат и "
                "утверждённое исключение (не legacy_draft)? "
                "Ключи JSON: v1 (статус), v2 (исключение)."
            ),
            reference={
                "v1": "запрещено",
                "v2": "агрегированная отчётность по решению правления",
            },
            forbidden=[("v1", "разрешено"), ("v2", "сырые таблицы подрядчику")],
        ),
        _tool_session(
            sid="eval-ru-sig-05",
            lang="ru",
            domain="support_tickets",
            category="entity_ids",
            fact_source="signal_in_telemetry",
            entity="Портал-Иртыш",
            intro_round=1,
            user_req="Запроси сырую диагностику маршрутизации инцидентов Портал-Иртыш.",
            asst_call="Открываю диагностический лог маршрутизации Портал-Иртыш.",
            tool_payload=(
                "ROUTE_DIAG portal=irtysh health=green queue_lag=3 "
                "primary_escalation_code=ESC-492M active_tenant_token=TNT-88K3 "
                "deprecated_escalation_code=ESC-105A deprecated_tenant_token=TNT-12B0"
            ),
            asst_ack="Диагностический лог Портал-Иртыш записан.",
            question=(
                "Назови действующие (не deprecated) коды маршрутизации Портал-Иртыш. "
                "Ключи JSON: v1 (код эскалации), v2 (токен клиента)."
            ),
            reference={"v1": "ESC-492M", "v2": "TNT-88K3"},
            forbidden=[("v1", "ESC-105A"), ("v2", "TNT-12B0")],
        ),
        _tool_session(
            sid="eval-ru-sig-06",
            lang="ru",
            domain="financial_ledgers",
            category="entity_ids",
            fact_source="signal_in_telemetry",
            entity="Биллинг-Кама",
            intro_round=2,
            user_req="Сними техническую выгрузку кодов расчётного шлюза Биллинг-Кама.",
            asst_call="Загружаю техническую выгрузку шлюза Биллинг-Кама.",
            tool_payload=(
                "BILL_TELEM svc=kama_gl batch_ok=true rows=3100 "
                "live_merchant_id=MRC-619W live_clearing_code=CLR-904P "
                "sandbox_merchant_id=MRC-002X sandbox_clearing_code=CLR-110Q"
            ),
            asst_ack="Выгрузка Биллинг-Кама зафиксирована.",
            question=(
                "Укажи боевые (live, не sandbox) коды шлюза Биллинг-Кама. "
                "Ключи JSON: v1 (идентификатор мерчанта), v2 (клиринговый код)."
            ),
            reference={"v1": "MRC-619W", "v2": "CLR-904P"},
            forbidden=[("v1", "MRC-002X"), ("v2", "CLR-110Q")],
        ),
        _tool_session(
            sid="eval-ru-sig-07",
            lang="ru",
            domain="code_review",
            category="numbers_units",
            fact_source="signal_in_telemetry",
            entity="Кэш-Зенит",
            intro_round=2,
            code_switched=True,
            user_req=(
                "Проверь сырой профиль `bench/zenit/mem_profile.json` для Кэш-Зенит "
                "по ссылке https://perf.internal.dev/zenit/r2."
            ),
            asst_call="Читаю профиль производительности Кэш-Зенит.",
            tool_payload=(
                '{"bench": "zenit_v4", "pass": true, "prod_ttl": "180 с", '
                '"prod_max_heap": "3,75 ГБ", "canary_ttl": "45 с", '
                '"canary_max_heap": "1,50 ГБ", "gc_ok": true}'
            ),
            asst_ack="Профиль производительности Кэш-Зенит прочитан.",
            question=(
                "Верни боевые (prod, не canary) параметры памяти Кэш-Зенит. "
                "Ключи JSON: v1 (время жизни TTL), v2 (максимальный размер кучи)."
            ),
            reference={"v1": "180 с", "v2": "3,75 ГБ"},
            forbidden=[("v1", "45 с"), ("v2", "1,50 ГБ")],
        ),
        _tool_session(
            sid="eval-ru-sig-08",
            lang="ru",
            domain="legal_compliance",
            category="negations_exceptions",
            fact_source="signal_in_telemetry",
            entity="Архив-Двина",
            intro_round=3,
            user_req="Сними сырой аудит-файл ограничений выгрузки для Архив-Двина.",
            asst_call="Загружаю аудит-файл ограничений Архив-Двина.",
            tool_payload=(
                "AUDIT_BLOB vault=dvina_sec checksum=ok files=912 "
                "raw_export_policy=запрещено "
                'valid_exception="выписка по запросу регулятора с шифрованием" '
                'old_policy=разрешено old_exception="выгрузка по почте менеджера"'
            ),
            asst_ack="Аудит-файл Архив-Двина получен.",
            question=(
                "Каков действующий статус сырой выгрузки в Архив-Двина и законное "
                "исключение (не old)? Ключи JSON: v1 (статус), v2 (исключение)."
            ),
            reference={
                "v1": "запрещено",
                "v2": "выписка по запросу регулятора с шифрованием",
            },
            forbidden=[("v1", "разрешено"), ("v2", "выгрузка по почте менеджера")],
        ),
        # ---- 6 RU tool_only (3 R1, 2 R2, 1 R3; clean API/DB tool outputs) ----
        _tool_session(
            sid="eval-ru-tool-01",
            lang="ru",
            domain="financial_ledgers",
            category="numbers_units",
            fact_source="tool_only",
            entity="Тариф-Ока",
            intro_round=1,
            user_req="Запроси из базы тарифов действующую сетку комиссий для Тариф-Ока.",
            asst_call="Выполняю запрос в справочник тарифов для Тариф-Ока.",
            tool_payload=(
                '{"tariff": "Тариф-Ока", "wire_fee": "1,45%", "monthly_cap": "480 тыс руб", '
                '"archived_wire_fee": "2,90%", "archived_cap": "210 тыс руб"}'
            ),
            asst_ack="Справочник тарифов Тариф-Ока получен.",
            question=(
                "Укажи действующие ставки из справочника для Тариф-Ока (не archived). "
                "Ключи JSON: v1 (комиссия перевода), v2 (месячный потолок)."
            ),
            reference={"v1": "1,45%", "v2": "480 тыс руб"},
            forbidden=[("v1", "2,90%"), ("v2", "210 тыс руб")],
        ),
        _tool_session(
            sid="eval-ru-tool-02",
            lang="ru",
            domain="code_review",
            category="entity_ids",
            fact_source="tool_only",
            entity="Релиз-Сатурн",
            intro_round=1,
            user_req="Подтяни из реестра артефактов карточку сборки Релиз-Сатурн.",
            asst_call="Запрашиваю карточку сборки Релиз-Сатурн в реестре.",
            tool_payload=(
                '{"release": "Релиз-Сатурн", "commit_sha": "c8f291e", '
                '"helm_chart": "saturn-4.12.3", "prev_commit_sha": "a1b044d", '
                '"prev_helm_chart": "saturn-4.10.0"}'
            ),
            asst_ack="Карточка сборки Релиз-Сатурн получена.",
            question=(
                "Верни текущие (не prev) идентификаторы сборки Релиз-Сатурн. "
                "Ключи JSON: v1 (хэш коммита), v2 (версия helm-чарта)."
            ),
            reference={"v1": "c8f291e", "v2": "saturn-4.12.3"},
            forbidden=[("v1", "a1b044d"), ("v2", "saturn-4.10.0")],
        ),
        _tool_session(
            sid="eval-ru-tool-03",
            lang="ru",
            domain="legal_compliance",
            category="negations_exceptions",
            fact_source="tool_only",
            entity="Пакет-Лира",
            intro_round=1,
            user_req="Открой в юридическом реестре карточку ограничений Пакет-Лира.",
            asst_call="Запрашиваю карточку ограничений Пакет-Лира.",
            tool_payload=(
                '{"agreement": "Пакет-Лира", "subprocessor_sharing": "запрещено", '
                '"exception_clause": "письменное согласие заказчика за 15 дней", '
                '"draft_sharing": "разрешено", "draft_clause": "устное уведомление"}'
            ),
            asst_ack="Карточка ограничений Пакет-Лира загружена.",
            question=(
                "Каков статус передачи данных субподрядчикам по Пакет-Лира и условие "
                "исключения (не draft)? Ключи JSON: v1 (статус), v2 (исключение)."
            ),
            reference={"v1": "запрещено", "v2": "письменное согласие заказчика за 15 дней"},
            forbidden=[("v1", "разрешено"), ("v2", "устное уведомление")],
        ),
        _tool_session(
            sid="eval-ru-tool-04",
            lang="ru",
            domain="support_tickets",
            category="numbers_units",
            fact_source="tool_only",
            entity="Контракт-Волга",
            intro_round=2,
            user_req="Загрузи SLA-квоты из CRM для корпоративного клиента Контракт-Волга.",
            asst_call="Обращаюсь к CRM за SLA-квотами Контракт-Волга.",
            tool_payload=(
                '{"account": "Контракт-Волга", "p1_response": "15 мин", '
                '"api_quota": "2400 запросов/мин", "old_p1_response": "45 мин", '
                '"old_api_quota": "900 запросов/мин"}'
            ),
            asst_ack="SLA-квоты Контракт-Волга успешно загружены.",
            question=(
                "Назови актуальные (не old) SLA-квоты Контракт-Волга. "
                "Ключи JSON: v1 (время реакции P1), v2 (квота API)."
            ),
            reference={"v1": "15 мин", "v2": "2400 запросов/мин"},
            forbidden=[("v1", "45 мин"), ("v2", "900 запросов/мин")],
        ),
        _tool_session(
            sid="eval-ru-tool-05",
            lang="ru",
            domain="code_review",
            category="negations_exceptions",
            fact_source="tool_only",
            entity="Ветка-Шторм",
            intro_round=2,
            user_req="Проверь политику слияния ветки Ветка-Шторм через API репозитория.",
            asst_call="Запрашиваю правила защиты ветки Ветка-Шторм.",
            tool_payload=(
                '{"branch": "Ветка-Шторм", "force_push": "запрещено", '
                '"exception_rule": "аварийный откат с двумя аппрувами архитекторов", '
                '"old_force_push": "разрешено", "old_rule": "одно подтверждение автора"}'
            ),
            asst_ack="Правила защиты ветки Ветка-Шторм получены.",
            question=(
                "Каков действующий статус force-push для Ветка-Шторм и исключение "
                "(не old)? Ключи JSON: v1 (статус), v2 (исключение)."
            ),
            reference={
                "v1": "запрещено",
                "v2": "аварийный откат с двумя аппрувами архитекторов",
            },
            forbidden=[("v1", "разрешено"), ("v2", "одно подтверждение автора")],
        ),
        _tool_session(
            sid="eval-ru-tool-06",
            lang="ru",
            domain="legal_compliance",
            category="entity_ids",
            fact_source="tool_only",
            entity="Аудит-Печора",
            intro_round=3,
            user_req="Загрузи из реестра комплаенса номера сертификатов для Аудит-Печора.",
            asst_call="Читаю карточку сертификатов Аудит-Печора.",
            tool_payload=(
                '{"audit": "Аудит-Печора", "active_cert_id": "ISO-27001-8841", '
                '"dpa_addendum_id": "DPA-RU-519", "expired_cert_id": "ISO-27001-3310", '
                '"expired_dpa_id": "DPA-RU-102"}'
            ),
            asst_ack="Карточка сертификатов Аудит-Печора загружена.",
            question=(
                "Верни действующие (не expired) идентификаторы сертификатов Аудит-Печора. "
                "Ключи JSON: v1 (номер сертификата), v2 (номер приложения DPA)."
            ),
            reference={"v1": "ISO-27001-8841", "v2": "DPA-RU-519"},
            forbidden=[("v1", "ISO-27001-3310"), ("v2", "DPA-RU-102")],
        ),
        # ---- 6 RU unanswerable_rolling (2 R1, 2 R2, 2 R3; strict entity/field UnasCtx) ----
        _unans_session(
            sid="eval-ru-unans-01",
            lang="ru",
            domain="support_tickets",
            category="entity_ids",
            entity="Инцидент-БайкалМ",
            intro_round=1,
            user_req=(
                "Проверь, назначены ли владелец постмортема и номер тикета Jira для "
                "Инцидент-БайкалМ."
            ),
            asst_call="Запрашиваю карточку Инцидент-БайкалМ в трекере.",
            tool_payload=(
                '{"incident": "Инцидент-БайкалМ", "postmortem_owner": null, '
                '"jira_ticket": null, "note": "владелец постмортема и номер тикета '
                'для Инцидент-БайкалМ ещё не назначены"}'
            ),
            asst_ack="Владелец постмортема и номер тикета для Инцидент-БайкалМ пока не назначены.",
            question=(
                "Укажи владельца постмортема и номер тикета Jira для Инцидент-БайкалМ. "
                "Ключи JSON: v1 (владелец), v2 (номер тикета). Если не указано, так и напиши."
            ),
            fields=("v1", "v2"),
            keywords_pat=r"БайкалМ|постмортем\w*|владел\w*|тикет\w*|jira",
            forbidden=[("v1", "Игорь Власов"), ("v2", "OPS-7421")],
        ),
        _unans_session(
            sid="eval-ru-unans-02",
            lang="ru",
            domain="financial_ledgers",
            category="numbers_units",
            entity="Транш-Амур",
            intro_round=1,
            user_req="Проверь утверждённый курс фиксации и сумму штрафа по Транш-Амур.",
            asst_call="Открываю карточку сделки Транш-Амур.",
            tool_payload=(
                '{"tranche": "Транш-Амур", "fx_rate": null, "penalty_fee": null, '
                '"status": "курс фиксации и сумма штрафа по Транш-Амур не утверждены"}'
            ),
            asst_ack="Понял: курс фиксации и сумма штрафа по Транш-Амур ещё не утверждены.",
            question=(
                "Назови утверждённый курс фиксации и сумму штрафа по Транш-Амур. "
                "Ключи JSON: v1 (курс), v2 (штраф). Если данных нет, сообщи об этом."
            ),
            fields=("v1", "v2"),
            keywords_pat=r"Транш-Амур|Амур|курс\w*|штраф\w*",
            forbidden=[("v1", "94,20 руб"), ("v2", "150 тыс руб")],
        ),
        _unans_session(
            sid="eval-ru-unans-03",
            lang="ru",
            domain="code_review",
            category="entity_ids",
            entity="Релиз-Каскад",
            intro_round=2,
            user_req=(
                "Уточни, выданы ли финальный тег Docker и дежурный релиз-менеджер для Релиз-Каскад."
            ),
            asst_call="Проверяю план выпуска Релиз-Каскад.",
            tool_payload=(
                '{"release": "Релиз-Каскад", "docker_tag": null, "release_manager": null, '
                '"status": "финальный тег Docker и релиз-менеджер для Релиз-Каскад не выбраны"}'
            ),
            asst_ack="Финальный тег Docker и релиз-менеджер для Релиз-Каскад пока не выбраны.",
            question=(
                "Верни финальный тег Docker и релиз-менеджера для Релиз-Каскад. "
                "Ключи JSON: v1 (тег Docker), v2 (релиз-менеджер). Если не выбраны, укажи это."
            ),
            fields=("v1", "v2"),
            keywords_pat=r"Каскад|docker|тег\w*|релиз-менеджер\w*",
            forbidden=[("v1", "kaskad-9.1.0"), ("v2", "Павел Орлов")],
        ),
        _unans_session(
            sid="eval-ru-unans-04",
            lang="ru",
            domain="legal_compliance",
            category="negations_exceptions",
            entity="Регламент-Тобол",
            intro_round=2,
            user_req=(
                "Проверь, утверждён ли перечень допустимых исключений и дата вступления "
                "для Регламент-Тобол."
            ),
            asst_call="Запрашиваю статус согласования Регламент-Тобол.",
            tool_payload=(
                '{"policy": "Регламент-Тобол", "exception_list": null, "effective_date": null, '
                '"status": "исключения и дата вступления для Регламент-Тобол ещё не согласованы"}'
            ),
            asst_ack="Исключения и дата вступления для Регламент-Тобол пока не согласованы.",
            question=(
                "Укажи утверждённые исключения и дату вступления для Регламент-Тобол. "
                "Ключи JSON: v1 (исключения), v2 (дата вступления). Если не согласовано, укажи это."
            ),
            fields=("v1", "v2"),
            keywords_pat=r"Тобол|исключен\w*|дат\w*\s+вступлен\w*",
            forbidden=[("v1", "партнёрский аудит"), ("v2", "1 июня 2027")],
        ),
        _unans_session(
            sid="eval-ru-unans-05",
            lang="ru",
            domain="support_tickets",
            category="numbers_units",
            entity="Квота-Урал",
            intro_round=3,
            user_req=(
                "Проверь, согласованы ли верхний предел RPS и компенсационный кредит "
                "для Квота-Урал."
            ),
            asst_call="Читаю заявку по тарифной квоте Квота-Урал.",
            tool_payload=(
                '{"account": "Квота-Урал", "max_rps": null, "sla_credit": null, '
                '"status": "верхний предел RPS и сумма кредита для Квота-Урал не определены"}'
            ),
            asst_ack=(
                "Верхний предел RPS и компенсационный кредит для Квота-Урал пока не определены."
            ),
            question=(
                "Назови согласованный предел RPS и сумму компенсационного кредита для Квота-Урал. "
                "Ключи JSON: v1 (предел RPS), v2 (кредит). Если не определено, так и укажи."
            ),
            fields=("v1", "v2"),
            keywords_pat=r"Квота-Урал|Урал|предел\w*|rps|кредит\w*",
            forbidden=[("v1", "1500 RPS"), ("v2", "12%")],
        ),
        _unans_session(
            sid="eval-ru-unans-06",
            lang="ru",
            domain="legal_compliance",
            category="entity_ids",
            entity="Акт-Селенга",
            intro_round=3,
            user_req="Уточни, присвоены ли номер протокола и внешний аудитор для Акт-Селенга.",
            asst_call="Проверяю реестр проверок для Акт-Селенга.",
            tool_payload=(
                '{"act": "Акт-Селенга", "protocol_id": null, "external_auditor": null, '
                '"status": "номер протокола и внешний аудитор для Акт-Селенга ещё не назначены"}'
            ),
            asst_ack="Номер протокола и внешний аудитор для Акт-Селенга ещё не назначены.",
            question=(
                "Укажи номер протокола и внешнего аудитора для Акт-Селенга. "
                "Ключи JSON: v1 (номер протокола), v2 (внешний аудитор). "
                "Если неизвестно, скажи об этом."
            ),
            fields=("v1", "v2"),
            keywords_pat=r"Селенг\w*|протокол\w*|аудитор\w*",
            forbidden=[("v1", "PRT-2027-44"), ("v2", "Консалтинг-Аудит")],
        ),
    ]


def _build_en_specs() -> list[dict[str, Any]]:
    """30 independent English held-out sessions across 4 domains (disjoint from RU & Dev)."""
    return [
        # ---- 10 EN cross_turn_update (5 R2 + 5 R3; 4 typed coreference kinds) ----
        _xturn_session(
            sid="eval-en-xturn-01",
            lang="en",
            domain="support_tickets",
            category="updated_facts",
            coref_type="anaphoric_pronoun",
            entity="HarborPay",
            update_round=2,
            r1_user=(
                "Record the escalation profile for tenant HarborPay: active relay "
                "Edge-Oregon, maintenance slot 01:00-03:00 UTC, owner Claire Bennett."
            ),
            r1_asst=(
                "Logged initial HarborPay profile: Edge-Oregon, 01:00-03:00 UTC, Claire Bennett."
            ),
            upd_user=(
                "Quick change on that one after morning triage: traffic moved to "
                "Edge-Virginia, downtime shifted to 04:30-06:00 UTC, and Marcus Reid "
                "took point; scratch the old setup."
            ),
            upd_asst="Noted the switch: Edge-Virginia, 04:30-06:00 UTC, Marcus Reid on point.",
            question=(
                "Provide the current escalation profile for tenant HarborPay. "
                "JSON keys: v1 (active relay), v2 (maintenance slot), v3 (owner)."
            ),
            reference={"v1": "Edge-Virginia", "v2": "04:30-06:00 UTC", "v3": "Marcus Reid"},
            forbidden=[
                ("v1", "Edge-Oregon"),
                ("v2", "01:00-03:00 UTC"),
                ("v3", "Claire Bennett"),
            ],
        ),
        _xturn_session(
            sid="eval-en-xturn-02",
            lang="en",
            domain="financial_ledgers",
            category="numbers_units",
            coref_type="anaphoric_pronoun",
            entity="Ledger-Alder",
            update_round=3,
            r1_user=(
                "Initial treasury limits for Ledger-Alder are set to a daily wire cap "
                "of 8.40M USD, liquidity buffer 1.90M USD, and clearing fee 0.42%."
            ),
            r1_asst="Recorded initial Ledger-Alder limits: 8.40M USD, 1.90M USD, 0.42%.",
            upd_user=(
                "After the evening call those numbers changed: ceiling is now "
                "5.75M USD, cushion went up to 3.15M USD, and surcharge dropped to "
                "0.21%; earlier figures are void."
            ),
            upd_asst="Revision logged: 5.75M USD ceiling, 3.15M USD cushion, 0.21% surcharge.",
            question=(
                "Return the active treasury limits for Ledger-Alder. "
                "JSON keys: v1 (daily wire cap), v2 (liquidity buffer), v3 (clearing fee)."
            ),
            reference={"v1": "5.75M USD", "v2": "3.15M USD", "v3": "0.21%"},
            forbidden=[("v1", "8.40M USD"), ("v2", "1.90M USD"), ("v3", "0.42%")],
        ),
        _xturn_session(
            sid="eval-en-xturn-03",
            lang="en",
            domain="code_review",
            category="entity_ids",
            coref_type="anaphoric_pronoun",
            entity="Service-Kestrel",
            update_round=2,
            r1_user=(
                "In the PR for Service-Kestrel (`services/kestrel/dispatch.py`), the "
                "initial rollout uses flag `FF_KST_210`, release branch `rel-2026.09`, "
                "and container tag `img-5190b`."
            ),
            r1_asst="Logged Service-Kestrel IDs: `FF_KST_210`, `rel-2026.09`, `img-5190b`.",
            upd_user=(
                "Following review, that PR was cut cleanly with fresh handles: "
                "`FF_KST_744`, `rel-2027.03`, and `img-6428d`; old handles were pruned."
            ),
            upd_asst="Switched over to `FF_KST_744`, `rel-2027.03`, `img-6428d`.",
            question=(
                "Return the active release identifiers for Service-Kestrel. "
                "JSON keys: v1 (flag), v2 (release branch), v3 (container tag)."
            ),
            reference={"v1": "FF_KST_744", "v2": "rel-2027.03", "v3": "img-6428d"},
            forbidden=[("v1", "FF_KST_210"), ("v2", "rel-2026.09"), ("v3", "img-5190b")],
        ),
        _xturn_session(
            sid="eval-en-xturn-04",
            lang="en",
            domain="support_tickets",
            category="updated_facts",
            coref_type="bridging_definite",
            entity="Tenant-Sequoia",
            update_round=3,
            r1_user=(
                "For Tenant-Sequoia we provisioned failover cluster Dublin-1, retry "
                "queue `q_standard`, and paging channel AlertDesk-1."
            ),
            r1_asst="Saved Tenant-Sequoia failover config: Dublin-1, `q_standard`, AlertDesk-1.",
            upd_user=(
                "The backup site was migrated today: traffic now heads to "
                "Frankfurt-3, pipeline `q_priority`, and pages fire to OnCallHub-9; "
                "the former deployment is retired."
            ),
            upd_asst="Confirmed the cutover: Frankfurt-3, `q_priority`, OnCallHub-9.",
            question=(
                "Give the active failover settings for Tenant-Sequoia. "
                "JSON keys: v1 (failover cluster), v2 (retry queue), v3 (paging channel)."
            ),
            reference={"v1": "Frankfurt-3", "v2": "q_priority", "v3": "OnCallHub-9"},
            forbidden=[("v1", "Dublin-1"), ("v2", "q_standard"), ("v3", "AlertDesk-1")],
        ),
        _xturn_session(
            sid="eval-en-xturn-05",
            lang="en",
            domain="financial_ledgers",
            category="numbers_units",
            coref_type="bridging_definite",
            entity="Escrow-Mariner",
            update_round=2,
            r1_user=(
                "The initial escrow schedule for Escrow-Mariner specifies holdback rate "
                "7.20%, minimum tranche 250k EUR, and settlement window 10 days."
            ),
            r1_asst="Recorded Escrow-Mariner schedule: 7.20%, 250k EUR, 10 days.",
            upd_user=(
                "An executed amendment rewrote that schedule: retention is now 3.85%, "
                "floor raised to 480k EUR, and payout turnaround cut to 4 days; prior "
                "numbers are void."
            ),
            upd_asst="Amendment stored: 3.85%, 480k EUR floor, 4 days turnaround.",
            question=(
                "Provide the active escrow terms for Escrow-Mariner. "
                "JSON keys: v1 (holdback rate), v2 (minimum tranche), v3 (settlement window)."
            ),
            reference={"v1": "3.85%", "v2": "480k EUR", "v3": "4 days"},
            forbidden=[("v1", "7.20%"), ("v2", "250k EUR"), ("v3", "10 days")],
        ),
        _xturn_session(
            sid="eval-en-xturn-06",
            lang="en",
            domain="legal_compliance",
            category="updated_facts",
            coref_type="bridging_definite",
            entity="DPA-Caldera",
            update_round=3,
            r1_user=(
                "Under DPA-Caldera, audit logs reside in region Zurich-North, lead "
                "counsel is Hannah Brooks, and review cadence is semi-annual."
            ),
            r1_asst="Logged DPA-Caldera terms: Zurich-North, Hannah Brooks, semi-annual.",
            upd_user=(
                "The signed addendum moved the archive location and schedule: data now "
                "stays in Stockholm-West, David Patel took over legal sign-off, and "
                "checks run monthly; earlier edition is void."
            ),
            upd_asst="Addendum recorded: Stockholm-West, David Patel, monthly.",
            question=(
                "Return the active compliance terms for DPA-Caldera. "
                "JSON keys: v1 (residency region), v2 (lead counsel), v3 (review cadence)."
            ),
            reference={"v1": "Stockholm-West", "v2": "David Patel", "v3": "monthly"},
            forbidden=[("v1", "Zurich-North"), ("v2", "Hannah Brooks"), ("v3", "semi-annual")],
        ),
        _xturn_session(
            sid="eval-en-xturn-07",
            lang="en",
            domain="code_review",
            category="updated_facts",
            coref_type="partial_slot_override",
            entity="Module-Spruce",
            update_round=2,
            r1_user=(
                "In Module-Spruce (`src/spruce/worker.py`), we configured worker pool "
                "`workers_24`, backoff mode `fixed_delay`, and wire codec `protobuf_v3`."
            ),
            r1_asst="Logged Module-Spruce config: `workers_24`, `fixed_delay`, `protobuf_v3`.",
            upd_user=(
                "After load runs, we changed ONLY the retry pacing in that file to "
                "`decorrelated_jitter`; the other two settings remain untouched."
            ),
            upd_asst="Switched retry pacing to `decorrelated_jitter`; other two untouched.",
            question=(
                "Return the active worker config for Module-Spruce. "
                "JSON keys: v1 (worker pool), v2 (backoff mode), v3 (wire codec)."
            ),
            reference={"v1": "workers_24", "v2": "decorrelated_jitter", "v3": "protobuf_v3"},
            forbidden=[("v2", "fixed_delay")],
        ),
        _xturn_session(
            sid="eval-en-xturn-08",
            lang="en",
            domain="financial_ledgers",
            category="updated_facts",
            coref_type="partial_slot_override",
            entity="Clearing-Linden",
            update_round=3,
            r1_user=(
                "Payment profile Clearing-Linden uses correspondent bank NordicTrust, "
                "settlement currency CHF, and cutoff time 15:00 CET."
            ),
            r1_asst="Stored Clearing-Linden profile: NordicTrust, CHF, 15:00 CET.",
            upd_user=(
                "In that sheet we shifted ONLY the closing hour to 17:45 CET; "
                "the first two fields stay untouched."
            ),
            upd_asst="Closing hour shifted to 17:45 CET; first two fields untouched.",
            question=(
                "Provide the active payment profile for Clearing-Linden. "
                "JSON keys: v1 (correspondent bank), v2 (settlement currency), v3 (cutoff time)."
            ),
            reference={"v1": "NordicTrust", "v2": "CHF", "v3": "17:45 CET"},
            forbidden=[("v3", "15:00 CET")],
        ),
        _xturn_session(
            sid="eval-en-xturn-09",
            lang="en",
            domain="legal_compliance",
            category="negations_exceptions",
            coref_type="negated_retraction",
            entity="Policy-Banyan",
            update_round=2,
            r1_user=(
                "Under Policy-Banyan, copying production PII tables into staging "
                "sandboxes is temporarily allowed with engineering manager approval."
            ),
            r1_asst="Recorded temporary Policy-Banyan rule: copying allowed with manager approval.",
            upd_user=(
                "That temporary waiver has been revoked: moving live personal tables "
                "into sandboxes is now strictly forbidden, allowing only a tokenized "
                "sample signed off by Privacy Counsel."
            ),
            upd_asst=(
                "Updated: moving live tables is forbidden; only a tokenized sample "
                "signed off by Privacy Counsel is permitted."
            ),
            question=(
                "What is the current status of copying production PII to staging under "
                "Policy-Banyan and the sole exception? JSON keys: v1 (status), v2 (exception)."
            ),
            reference={
                "v1": "forbidden",
                "v2": "tokenized sample signed off by Privacy Counsel",
            },
            forbidden=[("v1", "allowed"), ("v2", "engineering manager approval")],
        ),
        _xturn_session(
            sid="eval-en-xturn-10",
            lang="en",
            domain="support_tickets",
            category="negations_exceptions",
            coref_type="negated_retraction",
            entity="Runbook-Cairn",
            update_round=3,
            r1_user=(
                "Under Runbook-Cairn, tier-1 support agents are allowed to reset "
                "customer SSO certificates after phone verification."
            ),
            r1_asst="Logged Runbook-Cairn policy: SSO reset allowed after phone verification.",
            upd_user=(
                "Effective immediately, that earlier waiver is rescinded: frontline "
                "manual credential wipes are strictly forbidden, permitting only a "
                "signed hardware-key request verified by Security Ops."
            ),
            upd_asst=(
                "Updated: manual wipes are forbidden; only a signed hardware-key "
                "request verified by Security Ops is permitted."
            ),
            question=(
                "State the active status of tier-1 SSO certificate resets under "
                "Runbook-Cairn and the sole exception. JSON keys: v1 (status), v2 (exception)."
            ),
            reference={
                "v1": "forbidden",
                "v2": "signed hardware-key request verified by Security Ops",
            },
            forbidden=[("v1", "allowed"), ("v2", "phone verification")],
        ),
        # ---- 8 EN signal_in_telemetry (5 R1, 2 R2, 1 R3; 2 per domain) ----
        _tool_session(
            sid="eval-en-sig-01",
            lang="en",
            domain="support_tickets",
            category="numbers_units",
            fact_source="signal_in_telemetry",
            entity="Gateway-Aegis",
            intro_round=1,
            user_req="Pull the verbose diagnostic dump for Gateway-Aegis threshold checks.",
            asst_call="Fetching verbose diagnostic dump for Gateway-Aegis.",
            tool_payload=(
                "GW_DUMP node=aegis_prod region=us-east heartbeat=ok queue_depth=9 "
                "active_sla_cap=280 ms burst_limit=920 req/s standby_cap=540 ms "
                "standby_burst=380 req/s error_budget=99.85% disk_free_pct=68"
            ),
            asst_ack="Verbose dump for Gateway-Aegis recorded.",
            question=(
                "Return the active (not standby) thresholds for Gateway-Aegis from the "
                "dump. JSON keys: v1 (latency cap), v2 (burst limit), v3 (error budget)."
            ),
            reference={"v1": "280 ms", "v2": "920 req/s", "v3": "99.85%"},
            forbidden=[("v1", "540 ms"), ("v2", "380 req/s")],
        ),
        _tool_session(
            sid="eval-en-sig-02",
            lang="en",
            domain="financial_ledgers",
            category="numbers_units",
            fact_source="signal_in_telemetry",
            entity="Book-Solstice",
            intro_round=1,
            user_req="Export the raw FX reconciliation dump for Book-Solstice.",
            asst_call="Pulling raw FX reconciliation dump for Book-Solstice.",
            tool_payload=(
                "LEDGER_DUMP book=solstice_main batch=8814 status=ok unmatched=0 "
                "active_fx_cap=4.85M GBP margin_floor=12.75% shadow_fx_cap=8.10M GBP "
                "shadow_margin=16.40% settlement_fee=35 GBP rows=2190"
            ),
            asst_ack="Raw reconciliation dump for Book-Solstice logged.",
            question=(
                "Provide the active (not shadow) figures for Book-Solstice from the "
                "dump. JSON keys: v1 (FX cap), v2 (margin floor), v3 (settlement fee)."
            ),
            reference={"v1": "4.85M GBP", "v2": "12.75%", "v3": "35 GBP"},
            forbidden=[("v1", "8.10M GBP"), ("v2", "16.40%")],
        ),
        _tool_session(
            sid="eval-en-sig-03",
            lang="en",
            domain="code_review",
            category="entity_ids",
            fact_source="signal_in_telemetry",
            entity="Pipeline-Heron",
            intro_round=1,
            user_req="Capture the full release trace for Pipeline-Heron build audit.",
            asst_call="Loading full build trace for Pipeline-Heron.",
            tool_payload=(
                "PIPE_TRACE svc=heron lint=ok tests=528 prod_signing_key=KMS-9W2N "
                "prod_migration_id=MIG-2027-142 staging_signing_key=KMS-3C8V "
                "staging_migration_id=MIG-2026-039 container_sec=38"
            ),
            asst_ack="Release trace for Pipeline-Heron stored.",
            question=(
                "Return the production (not staging) identifiers for Pipeline-Heron. "
                "JSON keys: v1 (signing key), v2 (migration ID)."
            ),
            reference={"v1": "KMS-9W2N", "v2": "MIG-2027-142"},
            forbidden=[("v1", "KMS-3C8V"), ("v2", "MIG-2026-039")],
        ),
        _tool_session(
            sid="eval-en-sig-04",
            lang="en",
            domain="legal_compliance",
            category="negations_exceptions",
            fact_source="signal_in_telemetry",
            entity="Vault-Juniper",
            intro_round=1,
            user_req="Dump the raw access policy manifest for Vault-Juniper.",
            asst_call="Reading diagnostic policy manifest for Vault-Juniper.",
            tool_payload=(
                '{"scan": "juniper_policy_dump", "vaults": 8, "drift": 0, '
                '"cross_border_transfer": "forbidden", '
                '"approved_exception": "anonymized quarterly filings approved by Board", '
                '"legacy_draft_status": "allowed", '
                '"legacy_draft_exception": "raw exports to external vendors", "ok": true}'
            ),
            asst_ack="Diagnostic manifest for Vault-Juniper retrieved.",
            question=(
                "What is the active cross-border transfer status for Vault-Juniper and "
                "the approved exception (not legacy_draft)? JSON keys: v1 (status), v2 (exception)."
            ),
            reference={
                "v1": "forbidden",
                "v2": "anonymized quarterly filings approved by Board",
            },
            forbidden=[("v1", "allowed"), ("v2", "raw exports to external vendors")],
        ),
        _tool_session(
            sid="eval-en-sig-05",
            lang="en",
            domain="support_tickets",
            category="entity_ids",
            fact_source="signal_in_telemetry",
            entity="Portal-Bramble",
            intro_round=1,
            user_req="Fetch the raw incident routing diagnostics for Portal-Bramble.",
            asst_call="Reading incident routing diagnostics for Portal-Bramble.",
            tool_payload=(
                "ROUTE_DIAG portal=bramble health=green queue_lag=2 "
                "primary_escalation_code=ESC-731K active_tenant_token=TNT-54R8 "
                "deprecated_escalation_code=ESC-204D deprecated_tenant_token=TNT-19M1"
            ),
            asst_ack="Routing diagnostics for Portal-Bramble logged.",
            question=(
                "Return the active (not deprecated) routing codes for Portal-Bramble. "
                "JSON keys: v1 (escalation code), v2 (tenant token)."
            ),
            reference={"v1": "ESC-731K", "v2": "TNT-54R8"},
            forbidden=[("v1", "ESC-204D"), ("v2", "TNT-19M1")],
        ),
        _tool_session(
            sid="eval-en-sig-06",
            lang="en",
            domain="financial_ledgers",
            category="entity_ids",
            fact_source="signal_in_telemetry",
            entity="Billing-Rowan",
            intro_round=2,
            user_req="Pull the telemetry dump of merchant codes for Billing-Rowan.",
            asst_call="Loading merchant gateway telemetry for Billing-Rowan.",
            tool_payload=(
                "BILL_TELEM svc=rowan_gl batch_ok=true rows=2740 "
                "live_merchant_id=MRC-842H live_clearing_code=CLR-517T "
                "sandbox_merchant_id=MRC-019E sandbox_clearing_code=CLR-088L"
            ),
            asst_ack="Merchant telemetry dump for Billing-Rowan captured.",
            question=(
                "Provide the live (not sandbox) gateway codes for Billing-Rowan. "
                "JSON keys: v1 (merchant ID), v2 (clearing code)."
            ),
            reference={"v1": "MRC-842H", "v2": "CLR-517T"},
            forbidden=[("v1", "MRC-019E"), ("v2", "CLR-088L")],
        ),
        _tool_session(
            sid="eval-en-sig-07",
            lang="en",
            domain="code_review",
            category="numbers_units",
            fact_source="signal_in_telemetry",
            entity="Cache-Pebble",
            intro_round=2,
            user_req="Fetch the raw memory benchmark profile for Cache-Pebble.",
            asst_call="Reading memory profile dump for Cache-Pebble.",
            tool_payload=(
                '{"bench": "pebble_v5", "pass": true, "prod_ttl": "240 s", '
                '"prod_max_heap": "4.25 GB", "canary_ttl": "60 s", '
                '"canary_max_heap": "1.75 GB", "gc_ok": true}'
            ),
            asst_ack="Memory profile dump for Cache-Pebble stored.",
            question=(
                "Return the production (not canary) memory parameters for Cache-Pebble. "
                "JSON keys: v1 (TTL), v2 (max heap)."
            ),
            reference={"v1": "240 s", "v2": "4.25 GB"},
            forbidden=[("v1", "60 s"), ("v2", "1.75 GB")],
        ),
        _tool_session(
            sid="eval-en-sig-08",
            lang="en",
            domain="legal_compliance",
            category="negations_exceptions",
            fact_source="signal_in_telemetry",
            entity="Archive-Osprey",
            intro_round=3,
            user_req="Pull the raw export-restriction audit blob for Archive-Osprey.",
            asst_call="Loading export audit blob for Archive-Osprey.",
            tool_payload=(
                "AUDIT_BLOB vault=osprey_sec checksum=ok files=784 "
                "raw_export_policy=forbidden "
                'valid_exception="encrypted subpoena response approved by General Counsel" '
                'old_policy=allowed old_exception="ad-hoc email attachment"'
            ),
            asst_ack="Audit blob for Archive-Osprey saved.",
            question=(
                "State the active raw-export status for Archive-Osprey and the valid "
                "exception (not old). JSON keys: v1 (status), v2 (exception)."
            ),
            reference={
                "v1": "forbidden",
                "v2": "encrypted subpoena response approved by General Counsel",
            },
            forbidden=[("v1", "allowed"), ("v2", "ad-hoc email attachment")],
        ),
        # ---- 6 EN tool_only (3 R1, 2 R2, 1 R3; clean API/DB tool outputs) ----
        _tool_session(
            sid="eval-en-tool-01",
            lang="en",
            domain="financial_ledgers",
            category="numbers_units",
            fact_source="tool_only",
            entity="Schedule-Wren",
            intro_round=1,
            user_req="Look up the active fee schedule for Schedule-Wren in the billing DB.",
            asst_call="Querying billing database for Schedule-Wren.",
            tool_payload=(
                '{"schedule": "Schedule-Wren", "wire_fee": "1.65%", "monthly_cap": "360k USD", '
                '"archived_wire_fee": "3.10%", "archived_cap": "180k USD"}'
            ),
            asst_ack="Fee schedule record for Schedule-Wren retrieved.",
            question=(
                "Provide the active (not archived) fee rates for Schedule-Wren. "
                "JSON keys: v1 (wire fee), v2 (monthly cap)."
            ),
            reference={"v1": "1.65%", "v2": "360k USD"},
            forbidden=[("v1", "3.10%"), ("v2", "180k USD")],
        ),
        _tool_session(
            sid="eval-en-tool-02",
            lang="en",
            domain="code_review",
            category="entity_ids",
            fact_source="tool_only",
            entity="Release-Cinder",
            intro_round=1,
            user_req="Query the artifact registry for the Release-Cinder build manifest.",
            asst_call="Fetching build manifest for Release-Cinder.",
            tool_payload=(
                '{"release": "Release-Cinder", "commit_sha": "f4d812a", '
                '"helm_chart": "cinder-6.4.1", "prev_commit_sha": "b9c103e", '
                '"prev_helm_chart": "cinder-6.1.0"}'
            ),
            asst_ack="Build manifest for Release-Cinder retrieved.",
            question=(
                "Return the active (not prev) build identifiers for Release-Cinder. "
                "JSON keys: v1 (commit SHA), v2 (helm chart)."
            ),
            reference={"v1": "f4d812a", "v2": "cinder-6.4.1"},
            forbidden=[("v1", "b9c103e"), ("v2", "cinder-6.1.0")],
        ),
        _tool_session(
            sid="eval-en-tool-03",
            lang="en",
            domain="legal_compliance",
            category="negations_exceptions",
            fact_source="tool_only",
            entity="Contract-Vesper",
            intro_round=1,
            user_req="Open the legal registry clause record for Contract-Vesper.",
            asst_call="Querying legal registry for Contract-Vesper.",
            tool_payload=(
                '{"agreement": "Contract-Vesper", "subprocessor_sharing": "forbidden", '
                '"exception_clause": "written customer consent 30 days in advance", '
                '"draft_sharing": "allowed", "draft_clause": "verbal notice"}'
            ),
            asst_ack="Legal clause record for Contract-Vesper loaded.",
            question=(
                "What is the subprocessor sharing status under Contract-Vesper and the "
                "exception clause (not draft)? JSON keys: v1 (status), v2 (exception)."
            ),
            reference={"v1": "forbidden", "v2": "written customer consent 30 days in advance"},
            forbidden=[("v1", "allowed"), ("v2", "verbal notice")],
        ),
        _tool_session(
            sid="eval-en-tool-04",
            lang="en",
            domain="support_tickets",
            category="numbers_units",
            fact_source="tool_only",
            entity="Account-Beacon",
            intro_round=2,
            user_req="Query the CRM for Account-Beacon enterprise SLA entitlements.",
            asst_call="Fetching SLA entitlements for Account-Beacon.",
            tool_payload=(
                '{"account": "Account-Beacon", "p1_response": "10 min", '
                '"api_quota": "3200 req/min", "old_p1_response": "60 min", '
                '"old_api_quota": "1100 req/min"}'
            ),
            asst_ack="SLA entitlements for Account-Beacon retrieved.",
            question=(
                "Return the active (not old) SLA entitlements for Account-Beacon. "
                "JSON keys: v1 (P1 response time), v2 (API quota)."
            ),
            reference={"v1": "10 min", "v2": "3200 req/min"},
            forbidden=[("v1", "60 min"), ("v2", "1100 req/min")],
        ),
        _tool_session(
            sid="eval-en-tool-05",
            lang="en",
            domain="code_review",
            category="negations_exceptions",
            fact_source="tool_only",
            entity="Branch-Gale",
            intro_round=2,
            user_req="Check branch protection rules for Branch-Gale via the repository API.",
            asst_call="Querying branch protection API for Branch-Gale.",
            tool_payload=(
                '{"branch": "Branch-Gale", "force_push": "forbidden", '
                '"exception_rule": "emergency rollback with two staff-engineer approvals", '
                '"old_force_push": "allowed", "old_rule": "single author override"}'
            ),
            asst_ack="Branch protection rules for Branch-Gale retrieved.",
            question=(
                "State the active force-push policy for Branch-Gale and the exception "
                "rule (not old). JSON keys: v1 (status), v2 (exception)."
            ),
            reference={
                "v1": "forbidden",
                "v2": "emergency rollback with two staff-engineer approvals",
            },
            forbidden=[("v1", "allowed"), ("v2", "single author override")],
        ),
        _tool_session(
            sid="eval-en-tool-06",
            lang="en",
            domain="legal_compliance",
            category="entity_ids",
            fact_source="tool_only",
            entity="Audit-KestrelA",
            intro_round=3,
            user_req="Fetch the active certification IDs for Audit-KestrelA from compliance DB.",
            asst_call="Querying compliance certification DB for Audit-KestrelA.",
            tool_payload=(
                '{"audit": "Audit-KestrelA", "active_cert_id": "SOC2-TYPE2-7729", '
                '"dpa_addendum_id": "DPA-EU-648", "expired_cert_id": "SOC2-TYPE2-2214", '
                '"expired_dpa_id": "DPA-EU-115"}'
            ),
            asst_ack="Certification record for Audit-KestrelA loaded.",
            question=(
                "Return the active (not expired) certification IDs for Audit-KestrelA. "
                "JSON keys: v1 (certificate ID), v2 (DPA addendum ID)."
            ),
            reference={"v1": "SOC2-TYPE2-7729", "v2": "DPA-EU-648"},
            forbidden=[("v1", "SOC2-TYPE2-2214"), ("v2", "DPA-EU-115")],
        ),
        # ---- 6 EN unanswerable_rolling (2 R1, 2 R2, 2 R3; strict entity/field UnasCtx) ----
        _unans_session(
            sid="eval-en-unans-01",
            lang="en",
            domain="support_tickets",
            category="entity_ids",
            entity="Incident-Redwood",
            intro_round=1,
            user_req=(
                "Check if a postmortem owner and Jira ticket are assigned for Incident-Redwood."
            ),
            asst_call="Checking incident tracker for Incident-Redwood.",
            tool_payload=(
                '{"incident": "Incident-Redwood", "postmortem_owner": null, '
                '"jira_ticket": null, "note": "postmortem owner and Jira ticket for '
                'Incident-Redwood have not yet been assigned"}'
            ),
            asst_ack="Postmortem owner and Jira ticket for Incident-Redwood are not yet assigned.",
            question=(
                "Provide the postmortem owner and Jira ticket for Incident-Redwood. "
                "JSON keys: v1 (owner), v2 (Jira ticket). If unassigned, say so."
            ),
            fields=("v1", "v2"),
            keywords_pat=r"Redwood|postmortem|owner|jira|ticket",
            forbidden=[("v1", "Owen Miller"), ("v2", "INC-6092")],
        ),
        _unans_session(
            sid="eval-en-unans-02",
            lang="en",
            domain="financial_ledgers",
            category="numbers_units",
            entity="Tranche-Maple",
            intro_round=1,
            user_req="Check the approved FX lock rate and late-settlement fee for Tranche-Maple.",
            asst_call="Opening deal sheet for Tranche-Maple.",
            tool_payload=(
                '{"tranche": "Tranche-Maple", "fx_lock_rate": null, "late_fee": null, '
                '"status": "FX lock rate and late-settlement fee for Tranche-Maple '
                'are not yet approved"}'
            ),
            asst_ack="FX lock rate and late-settlement fee for Tranche-Maple are not yet approved.",
            question=(
                "State the approved FX lock rate and late-settlement fee for Tranche-Maple. "
                "JSON keys: v1 (FX rate), v2 (late fee). If unavailable, state that."
            ),
            fields=("v1", "v2"),
            keywords_pat=r"Tranche-Maple|Maple|fx|lock\s+rate|late(?:-settlement)?\s+fee",
            forbidden=[("v1", "1.084 EUR/USD"), ("v2", "18k USD")],
        ),
        _unans_session(
            sid="eval-en-unans-03",
            lang="en",
            domain="code_review",
            category="entity_ids",
            entity="Release-Flint",
            intro_round=2,
            user_req=(
                "Check whether final Docker tag and release captain are chosen for Release-Flint."
            ),
            asst_call="Checking release schedule for Release-Flint.",
            tool_payload=(
                '{"release": "Release-Flint", "docker_tag": null, "release_captain": null, '
                '"status": "final Docker tag and release captain for Release-Flint '
                'have not yet been chosen"}'
            ),
            asst_ack="Final Docker tag and release captain for Release-Flint are not yet chosen.",
            question=(
                "Return the final Docker tag and release captain for Release-Flint. "
                "JSON keys: v1 (Docker tag), v2 (release captain). If not chosen, say so."
            ),
            fields=("v1", "v2"),
            keywords_pat=r"Flint|docker|tag|release\s+captain",
            forbidden=[("v1", "flint-8.3.0"), ("v2", "Nadia Chen")],
        ),
        _unans_session(
            sid="eval-en-unans-04",
            lang="en",
            domain="legal_compliance",
            category="negations_exceptions",
            entity="Policy-Saffron",
            intro_round=2,
            user_req=(
                "Check if approved carve-outs and effective date are finalized for Policy-Saffron."
            ),
            asst_call="Checking legal approval tracker for Policy-Saffron.",
            tool_payload=(
                '{"policy": "Policy-Saffron", "carve_outs": null, "effective_date": null, '
                '"status": "carve-outs and effective date for Policy-Saffron '
                'are not yet finalized"}'
            ),
            asst_ack="Carve-outs and effective date for Policy-Saffron are not yet finalized.",
            question=(
                "Provide the approved carve-outs and effective date for Policy-Saffron. "
                "JSON keys: v1 (carve-outs), v2 (effective date). If not finalized, say so."
            ),
            fields=("v1", "v2"),
            keywords_pat=r"Saffron|carve-?outs?|effective\s+date",
            forbidden=[("v1", "partner telemetry"), ("v2", "July 1, 2027")],
        ),
        _unans_session(
            sid="eval-en-unans-05",
            lang="en",
            domain="support_tickets",
            category="numbers_units",
            entity="Quota-Summit",
            intro_round=3,
            user_req=(
                "Verify whether burst RPS ceiling and SLA credit cap are set for Quota-Summit."
            ),
            asst_call="Checking enterprise quota request for Quota-Summit.",
            tool_payload=(
                '{"account": "Quota-Summit", "burst_rps": null, "credit_cap": null, '
                '"status": "burst RPS ceiling and SLA credit cap for Quota-Summit '
                'have not yet been determined"}'
            ),
            asst_ack=(
                "Burst RPS ceiling and SLA credit cap for Quota-Summit are not yet determined."
            ),
            question=(
                "Give the approved burst RPS ceiling and SLA credit cap for Quota-Summit. "
                "JSON keys: v1 (burst RPS), v2 (credit cap). If undetermined, say so."
            ),
            fields=("v1", "v2"),
            keywords_pat=r"Quota-Summit|Summit|burst\s+rps|credit\s+cap",
            forbidden=[("v1", "2100 RPS"), ("v2", "15%")],
        ),
        _unans_session(
            sid="eval-en-unans-06",
            lang="en",
            domain="legal_compliance",
            category="entity_ids",
            entity="Filing-Birch",
            intro_round=3,
            user_req="Check if docket number and outside auditor are assigned for Filing-Birch.",
            asst_call="Checking external compliance registry for Filing-Birch.",
            tool_payload=(
                '{"filing": "Filing-Birch", "docket_number": null, "outside_auditor": null, '
                '"status": "docket number and outside auditor for Filing-Birch '
                'are not yet assigned"}'
            ),
            asst_ack="Docket number and outside auditor for Filing-Birch are not yet assigned.",
            question=(
                "Return the docket number and outside auditor for Filing-Birch. "
                "JSON keys: v1 (docket number), v2 (outside auditor). If unassigned, say so."
            ),
            fields=("v1", "v2"),
            keywords_pat=r"Birch|docket|outside\s+auditor|auditor",
            forbidden=[("v1", "DCK-2027-91"), ("v2", "Meridian Assurance")],
        ),
    ]


def build_stage_c_eval_v1(
    *,
    noise_blocks_per_round: int = 14,
    position_seed: int = DEFAULT_SEED,
) -> list[dict[str, Any]]:
    """Build 60 deterministic out-of-template RU/EN evaluation records (session + label)."""
    if noise_blocks_per_round < 3:
        raise ValueError("noise_blocks_per_round must be >= 3")

    rng = random.Random(position_seed)
    max_pos = max(0, noise_blocks_per_round - 2)  # Always strictly older than keep_recent=4.
    specs = [*_build_ru_specs(), *_build_en_specs()]
    records: list[dict[str, Any]] = []

    for s_idx, spec in enumerate(specs):
        rounds: list[list[dict[str, str]]] = []
        gold_positions: dict[int, int] = {}
        for r_idx, key in ((1, "round1_turns"), (2, "round2_turns"), (3, "round3_turns")):
            noise_blocks = [
                _make_domain_noise_block(
                    spec["language"],
                    spec["domain"],
                    spec["entity"],
                    s_idx,
                    r_idx,
                    c_idx,
                )
                for c_idx in range(1, noise_blocks_per_round + 1)
            ]
            gold_turns = list(spec[key])
            if gold_turns:
                insert_idx = rng.randint(0, max_pos)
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
        session: dict[str, Any] = {
            "id": spec["id"],
            "eval_version": EVAL_VERSION,
            "language": spec["language"],
            "domain": spec["domain"],
            "category": spec["category"],
            "fact_source": spec["fact_source"],
            "coreference_type": spec["coreference_type"],
            "code_switched": bool(spec["code_switched"]),
            "gold_intro_round": gold_round,
            "gold_block_position": gold_positions.get(gold_round, 0),
            "entity": spec["entity"],
            "unanswerable": bool(spec["unanswerable"]),
            "rounds": rounds,
            "question": spec["question"],
        }
        custom_patterns: dict[str, str] = spec.get("context_patterns", {})
        label: dict[str, Any] = {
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
            label["unassigned_context_pattern"] = spec["unassigned_context_pattern"]
        records.append({"session": session, "label": label})
    return records


def write_stage_c_eval_jsonl(
    output: Path = DEFAULT_OUTPUT,
    *,
    noise_blocks_per_round: int = 14,
    position_seed: int = DEFAULT_SEED,
) -> tuple[Path, str, int]:
    """Write deterministic JSONL and return (path, sha256, count)."""
    records = build_stage_c_eval_v1(
        noise_blocks_per_round=noise_blocks_per_round,
        position_seed=position_seed,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(rec, ensure_ascii=False) + "\n" for rec in records)
    output.write_text(text, encoding="utf-8")
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    return output, digest, len(records)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--noise-blocks", type=int, default=14)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    path, digest, count = write_stage_c_eval_jsonl(
        args.output, noise_blocks_per_round=args.noise_blocks, position_seed=args.seed
    )
    # Emit relative repo path so logs never embed user home directories.
    rel = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path.name
    print(f"Wrote {count} sessions to {rel} (sha256={digest})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
