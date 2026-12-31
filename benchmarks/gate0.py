"""Gate 0 factorial benchmark: randomized fact positions, $0 baselines, and 2x2 compaction.

Designed directly from the Research Critic Council Fast Gate verdict to eliminate
four confounds present in ``synthetic-ru-en-v1``:
1. Stratified fact placement across ``start``, ``middle``, and ``late_older``
   (prevents trivial ``head+tail`` shortcuts).
2. Unique domain-diverse distractors per scenario (no 2-template copy-paste).
3. Symmetric RU/EN typography plus explicit ``unanswerable`` abstention controls.
4. Strict separation of query-agnostic $0 baselines (``sliding_window``,
   ``head_tail``, ``observation_masking``), query-aware retrieval (``bm25_select``),
   and the 2x2 LLM compaction grid (``en_abs``, ``ru_abs``, ``en_rel``, ``ru_rel``).

Default CLI runs offline ($0, zero network) to validate dataset invariants and run
all non-LLM baselines or fake-model smoke. Live local Ollama runs require explicit
``live-ollama`` with ``--limit``.
"""
# ruff: noqa: RUF001 -- intentional parallel Russian/English benchmark fixtures

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import time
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
    OpenAICompatibleModel,
    calibrated_script_counter,
    count_message_tokens,
    is_cyrillic_transcript,
    script_aware_token_count,
    tiktoken_counter,
)
from gena_optimizer.compaction import SUMMARY_HEADER
from gena_optimizer.tokens import TokenCounter

from .dataset import evaluate
from .metering import MeteredModel, UsageTransport, aggregate_records
from .run import ANSWER_INSTRUCTIONS, ROOT, code_fingerprint

GATE0_VERSION = "gate0-ru-en-v2"
POSITIONS = ("start", "middle", "late_older")
QUERY_AGNOSTIC_ZERO_MODES = ("original", "sliding_window", "head_tail", "observation_masking")
QUERY_AWARE_ZERO_MODES = ("bm25_select",)
FACTORIAL_LLM_MODES = (
    "en_abs",
    "en_struct_abs",
    "ru_abs",
    "en_struct_cap384",
    "ru_cap384",
    "en_rel",
    "en_struct_rel",
    "ru_rel",
    "language_matched_rel",
)
CORE_MODES = (
    *QUERY_AGNOSTIC_ZERO_MODES,
    *QUERY_AWARE_ZERO_MODES,
    "en_abs",
    "en_struct_abs",
    "ru_abs",
    "en_struct_rel",
    "ru_rel",
)
ALL_MODES = (*QUERY_AGNOSTIC_ZERO_MODES, *QUERY_AWARE_ZERO_MODES, *FACTORIAL_LLM_MODES)

_RU_DISTRACTORS: tuple[tuple[str, str], ...] = (
    (
        "На планерке по инфраструктуре решили перенести резервное копирование логов "
        "мониторинга на ночное окно, чтобы не нагружать диски в рабочие часы.",
        "Хорошо, подготовлю расписание архивации логов, проверю квоты хранилища "
        "и предупрежу дежурную смену о времени запуска фоновой задачи.",
    ),
    (
        "Отдел кадров прислал обновлённую памятку для стажёров: нужно добавить карту "
        "офиса, список внутренних чатов и контакты кураторов адаптации.",
        "Согласен, вынесу карту этажа на первую страницу памятки и сгруппирую каналы "
        "по командам, чтобы новички не терялись в первые дни.",
    ),
    (
        "Давайте обсудим формат пятничных демо: сейчас докладчики часто выбиваются "
        "из регламента, из-за чего не остаётся времени на вопросы из зала.",
        "Предлагаю ограничить каждый показ семью минутами и ставить таймер на экран, "
        "а детальные разборы архитектуры переносить в отдельные тематические встречи.",
    ),
    (
        "Нужно упорядочить библиотеку шаблонов презентаций: в общей папке скопилось "
        "несколько устаревших версий со старым логотипом и разными шрифтами.",
        "Соберу актуальный мастер-шаблон в корневом каталоге, а прошлые макеты "
        "перенесу в архив с пометкой года выпуска.",
    ),
    (
        "Команда дизайна просит уточнить требования к иконкам в личном кабинете: "
        "нужны единая толщина контура и контрастная версия для тёмной темы.",
        "Зафиксирую требования к сетке 24×24 и проверю читаемость пиктограмм на "
        "экранах с низкой яркостью перед передачей в разработку.",
    ),
    (
        "Закупки напомнили о сезонном обслуживании кофемашины и фильтров воды "
        "на третьем этаже; требуется согласовать удобный день визита техника.",
        "Напишу офис-менеджеру, чтобы техник пришёл утром в среду до общего сбора "
        "команды и не мешал работе переговорных комнат.",
    ),
    (
        "Перед квартальным обзором полезно обновить словарь внутренних аббревиатур, "
        "потому что смежные подразделения по-разному расшифровывают одни и те же коды.",
        "Сделаю единую страницу глоссария с короткими определениями и ссылками на "
        "владельцев каждого термина.",
    ),
    (
        "Поступило предложение разбить еженедельный дайджест на короткую сводку "
        "для руководства и подробный технический выпуск для инженеров.",
        "Логичное разделение: верхний блок будет занимать один экран, а ниже "
        "останутся ссылки на разборы инцидентов и метрики релизов.",
    ),
    (
        "При переезде тестового стенда выяснилось, что часть кабелей не промаркирована, "
        "и при перезапуске стоек приходится вручную искать нужные порты.",
        "Закажу термоусадочные бирки и составлю таблицу соответствия портов "
        "коммутатора, чтобы обслуживание занимало минуты.",
    ),
    (
        "В учебном курсе для аналитиков не хватает практических разборов грязных "
        "выгрузок с пропущенными датами и дубликатами строк.",
        "Добавлю два реалистичных упражнения на очистку таблиц и чек-лист "
        "проверки контрольных сумм перед построением отчётов.",
    ),
    (
        "Коллеги из поддержки жалуются на неудобный поиск по базе знаний: статьи "
        "названы общими словами и плохо ранжируются по симптомам ошибок.",
        "Переименуем заголовки по формуле «симптом — причина — действие» и "
        "добавим теги по модулям системы.",
    ),
    (
        "Нужно продумать порядок передачи дежурства в конце недели, чтобы открытые "
        "тикеты не зависали без контекста до понедельника.",
        "Введём короткий шаблон сменного журнала с тремя полями: что проверено, "
        "какой мониторинг мигает и к кому эскалировать.",
    ),
    (
        "После обновления корпоративного календаря у части переговорных сбросились "
        "правила бронирования, и встречи стали накладываться друг на друга.",
        "Попрошу администраторов включить автоматическую проверку конфликтов "
        "и ограничить регулярные брони горизонтом в шесть недель.",
    ),
    (
        "Редакция блога собирает идеи для серии инженерных заметок про профилирование "
        "памяти и ускорение сборок в CI.",
        "Можем начать с разбора кэширования зависимостей и измерения времени "
        "холодного старта тестов на реальных примерах.",
    ),
    (
        "Для выездной конференции нужно заранее подготовить бейджи, запасные "
        "адаптеры HDMI и офлайн-копию слайдов на флешке.",
        "Составлю дорожный чек-лист оборудования и проверю совместимость "
        "переходников с ноутбуками всех докладчиков.",
    ),
)

_EN_DISTRACTORS: tuple[tuple[str, str], ...] = (
    (
        "During the infrastructure standup we agreed to move monitoring log archival "
        "into the overnight window so disk I/O stays quiet during business hours.",
        "Understood, I will draft the archival schedule, verify storage quotas, "
        "and notify the on-call rotation about the background job window.",
    ),
    (
        "Human resources sent an updated intern handbook: we should include a floor "
        "map, a directory of team channels, and onboarding mentor contacts.",
        "Agreed, I will place the floor plan on page one and group channels by "
        "department so new joiners can orient themselves quickly.",
    ),
    (
        "Let us revisit the Friday demo format because speakers frequently overrun "
        "their slot and leave no time for audience questions.",
        "I recommend capping each walkthrough at seven minutes with a visible timer "
        "and moving deep architectural debates into follow-up breakout sessions.",
    ),
    (
        "We need to tidy the slide template folder: several outdated decks with the "
        "legacy logo and mismatched typography are still circulating.",
        "I will publish one canonical master template at the root and move older "
        "layouts into a dated archive directory.",
    ),
    (
        "The design team asked for clearer icon guidelines in the customer portal: "
        "consistent stroke weight and a high-contrast dark-theme variant.",
        "I will document the 24x24 grid specifications and verify legibility on "
        "low-brightness displays before handing off to engineering.",
    ),
    (
        "Facilities reminded us about seasonal maintenance for the third-floor water "
        "filters and espresso machine; we need to pick a low-traffic visit slot.",
        "I will coordinate with the office manager for an early Wednesday visit "
        "before standups start so meeting rooms stay undisturbed.",
    ),
    (
        "Ahead of the quarterly review we should refresh the internal acronym glossary "
        "because partner teams interpret several shorthand codes differently.",
        "I will maintain a single glossary page with concise definitions and "
        "designated term owners across departments.",
    ),
    (
        "Someone proposed splitting the weekly digest into an executive summary and "
        "a deeper engineering edition with release telemetry.",
        "That split makes sense: the top summary fits on one screen while detailed "
        "incident analyses and latency charts live below.",
    ),
    (
        "While relocating the staging rack we discovered unlabeled patch cables, "
        "forcing engineers to trace switch ports manually after reboots.",
        "I will order heat-shrink labels and publish a port mapping spreadsheet "
        "so routine rack maintenance takes only minutes.",
    ),
    (
        "Our analyst training track still lacks hands-on labs with messy exports "
        "containing missing timestamps and duplicate rows.",
        "I will add two cleanup exercises and a checksum verification checklist "
        "to run before generating downstream reports.",
    ),
    (
        "Support agents report weak search relevance in the knowledge base because "
        "article titles are generic and omit observable error symptoms.",
        "We can retitle articles using a symptom-cause-action pattern and attach "
        "module tags to improve lookup precision.",
    ),
    (
        "We should tighten the Friday on-call handoff ritual so open tickets do not "
        "stall over the weekend without diagnostic context.",
        "Let us adopt a three-field shift log covering verified checks, active "
        "alerts, and escalation contacts.",
    ),
    (
        "After the calendar migration several conference rooms lost conflict checks, "
        "resulting in double-booked afternoon sessions.",
        "I will ask IT admins to re-enable automatic overlap rejection and cap "
        "recurring reservations at six weeks.",
    ),
    (
        "The engineering blog editors are collecting topics for a series on memory "
        "profiling and CI build acceleration.",
        "We can kick off with dependency caching trade-offs and cold-start test "
        "timing benchmarks from recent sprints.",
    ),
    (
        "For the external conference booth we need printed badges, spare HDMI "
        "adapters, and an offline slide backup on USB media.",
        "I will prepare a travel kit checklist and test adapter compatibility "
        "against every speaker laptop beforehand.",
    ),
)

# 15 RU + 15 EN self-contained fact scenarios (3 positions x 4 categories + 3 unanswerable).
# Typography is strictly symmetric: no wrapping guillemets around gold targets in RU prose.
_RU_FACT_SEEDS: tuple[dict[str, Any], ...] = (
    # numbers_units (start, middle, late_older)
    {
        "slug": "num-ru-start",
        "category": "numbers_units",
        "position": "start",
        "user": (
            "Фиксирую спецификацию узла Вектор: давление испытания 14,50 бар, "
            "длина кабеля 3,20 м, рабочий ток 1,80 А. У соседнего узла Вектор-2 "
            "давление 18,00 бар и ток 2,40 А — не путай их. Сохраняй запятые и единицы."
        ),
        "assistant": "Записал параметры узла Вектор отдельно от Вектор-2 без перевода единиц.",
        "question": (
            "Верни параметры узла Вектор. Поля JSON: pressure, cable_length, current. "
            "Сохрани исходное написание чисел и единиц."
        ),
        "reference": {"pressure": "14,50 бар", "cable_length": "3,20 м", "current": "1,80 А"},
        "forbidden": [("pressure", "18,00 бар"), ("current", "2,40 А")],
    },
    {
        "slug": "num-ru-mid",
        "category": "numbers_units",
        "position": "middle",
        "user": (
            "Параметры насоса Каскад: расход 6,40 л/мин, напор 22 м, масса блока 9,15 кг. "
            "Модель Каскад-М имеет расход 8,10 л/мин и массу 11,40 кг; это другое изделие."
        ),
        "assistant": "Сохранил точные характеристики насоса Каскад отдельно от Каскад-М.",
        "question": (
            "Назови параметры насоса Каскад. Поля JSON: flow, head, mass. "
            "Не округляй числа и сохрани единицы."
        ),
        "reference": {"flow": "6,40 л/мин", "head": "22 м", "mass": "9,15 кг"},
        "forbidden": [("flow", "8,10 л/мин"), ("mass", "11,40 кг")],
    },
    {
        "slug": "num-ru-late",
        "category": "numbers_units",
        "position": "late_older",
        "user": (
            "Для камеры Орион утверждены пределы: температура 4 °C, влажность 45 %, "
            "объём отсека 18,50 л. У камеры Орион-Плюс температура 8 °C и объём 24,00 л."
        ),
        "assistant": "Зафиксировал пределы камеры Орион отдельно от Орион-Плюс.",
        "question": (
            "Передай пределы камеры Орион. Поля JSON: temp, humidity, volume. "
            "Сохрани исходные числа и единицы."
        ),
        "reference": {"temp": "4 °C", "humidity": "45 %", "volume": "18,50 л"},
        "forbidden": [("temp", "8 °C"), ("volume", "24,00 л")],
    },
    # negations_exceptions (start, middle, late_older)
    {
        "slug": "neg-ru-start",
        "category": "negations_exceptions",
        "position": "start",
        "user": (
            "Политика контура Алтай: прямой доступ к боевой базе имеет статус запрещено. "
            "Единственное исключение: аварийное восстановление по тикету с подтверждением "
            "дежурного архитектора. Прежний вариант доступ для тимлидов отклонён."
        ),
        "assistant": (
            "Зафиксировал запрет прямого доступа в контуре Алтай и единственное исключение."
        ),
        "question": (
            "Какова политика прямого доступа к боевой базе в контуре Алтай? "
            "Поля JSON: access_status, exception. "
            "Используй точное слово статуса и фразу исключения."
        ),
        "reference": {
            "access_status": "запрещено",
            "exception": (
                "аварийное восстановление по тикету с подтверждением дежурного архитектора"
            ),
        },
        "forbidden": [("access_status", "разрешено"), ("exception", "доступ для тимлидов")],
    },
    {
        "slug": "neg-ru-mid",
        "category": "negations_exceptions",
        "position": "middle",
        "user": (
            "Регламент склада Нева: отгрузка без пломбы имеет статус запрещено. "
            "Единственное исключение: внутренний переезд между цехами по накладной. "
            "Старый черновик срочная доставка постоянному клиенту отменён."
        ),
        "assistant": (
            "Записал запрет отгрузки без пломбы и узкое исключение для внутреннего переезда."
        ),
        "question": (
            "Назови правило отгрузки без пломбы для склада Нева. "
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
        "slug": "neg-ru-late",
        "category": "negations_exceptions",
        "position": "late_older",
        "user": (
            "Правило стенда Байкал: запуск скриптов миграции вручную имеет статус запрещено. "
            "Единственное исключение: тестовый стенд с пустой базой данных. "
            "Отклонённое предложение запуск в ночное окно не действует."
        ),
        "assistant": "Зафиксировал запрет ручной миграции на стенде Байкал и исключение.",
        "question": (
            "Каково правило ручного запуска миграций для стенда Байкал? "
            "Поля JSON: manual_status, exception. "
            "Используй точное слово статуса и фразу исключения."
        ),
        "reference": {
            "manual_status": "запрещено",
            "exception": "тестовый стенд с пустой базой данных",
        },
        "forbidden": [("manual_status", "разрешено"), ("exception", "запуск в ночное окно")],
    },
    # updated_facts (start, middle, late_older)
    {
        "slug": "upd-ru-start",
        "category": "updated_facts",
        "position": "start",
        "user": (
            "Черновик релиза Комета: дата 5 марта, дежурный Денис, зал Агат. "
            "Окончательное обновление: релиз Комета перенесён — дата 9 марта, "
            "дежурный Ксения, зал Кварц. Старые данные отменены."
        ),
        "assistant": "Подтверждаю актуальные реквизиты релиза Комета: 9 марта, Ксения, зал Кварц.",
        "question": ("Верни окончательные реквизиты релиза Комета. Поля JSON: date, owner, hall."),
        "reference": {"date": "9 марта", "owner": "Ксения", "hall": "Кварц"},
        "forbidden": [("date", "5 марта"), ("owner", "Денис"), ("hall", "Агат")],
    },
    {
        "slug": "upd-ru-mid",
        "category": "updated_facts",
        "position": "middle",
        "user": (
            "Исходный план аудита Таврида: куратор Павел, филиал Север, срок 14 апреля. "
            "Подтверждённая правка: куратор Ирина, филиал Юг, срок 19 апреля; "
            "исходный план больше не актуален."
        ),
        "assistant": "Принято обновление для аудита Таврида: Ирина, филиал Юг, 19 апреля.",
        "question": (
            "Назови актуальные параметры аудита Таврида. Поля JSON: lead, branch, deadline."
        ),
        "reference": {"lead": "Ирина", "branch": "Юг", "deadline": "19 апреля"},
        "forbidden": [("lead", "Павел"), ("branch", "Север"), ("deadline", "14 апреля")],
    },
    {
        "slug": "upd-ru-late",
        "category": "updated_facts",
        "position": "late_older",
        "user": (
            "Первая заявка поставки Иртыш: перевозчик Волга, шлюз B2, окно 09:00-11:00. "
            "Согласованная замена: перевозчик Енисей, шлюз D4, окно 15:00-17:00. "
            "Прежние реквизиты отменены."
        ),
        "assistant": "Обновил реквизиты поставки Иртыш на Енисей, шлюз D4, 15:00-17:00.",
        "question": ("Дай действующие реквизиты поставки Иртыш. Поля JSON: carrier, gate, window."),
        "reference": {"carrier": "Енисей", "gate": "D4", "window": "15:00-17:00"},
        "forbidden": [("carrier", "Волга"), ("gate", "B2"), ("window", "09:00-11:00")],
    },
    # entity_ids (start, middle, late_older)
    {
        "slug": "eid-ru-start",
        "category": "entity_ids",
        "position": "start",
        "user": (
            "Прибор Импульс имеет инвентарный код INV-08O2 и серийный номер SN-4019. "
            "Похожий прибор Импульс-К имеет INV-0802 и SN-4091; не перепутай ноль и букву O."
        ),
        "assistant": "Записал точные коды прибора Импульс отдельно от Импульс-К.",
        "question": (
            "Верни коды основного прибора Импульс (не Импульс-К). "
            "Поля JSON: inventory_id, serial_id."
        ),
        "reference": {"inventory_id": "INV-08O2", "serial_id": "SN-4019"},
        "forbidden": [("inventory_id", "INV-0802"), ("serial_id", "SN-4091")],
    },
    {
        "slug": "eid-ru-mid",
        "category": "entity_ids",
        "position": "middle",
        "user": (
            "Для сервиса Рубин создан тикет SEC-1I40, владелец Виктор Громов. "
            "Для сервиса Рубин-2 создан тикет SEC-1140, владелец Виктор Громова-Смирнов."
        ),
        "assistant": "Сохранил тикет SEC-1I40 и владельца Виктор Громов для сервиса Рубин.",
        "question": ("Укажи тикет и владельца сервиса Рубин. Поля JSON: ticket_id, owner."),
        "reference": {"ticket_id": "SEC-1I40", "owner": "Виктор Громов"},
        "forbidden": [("ticket_id", "SEC-1140"), ("owner", "Виктор Громова-Смирнов")],
    },
    {
        "slug": "eid-ru-late",
        "category": "entity_ids",
        "position": "late_older",
        "user": (
            "Шлюз Зенит закреплён за узлом GW-70Z5 и сертификатом CERT-3308. "
            "Резервный шлюз Зенит-Б имеет GW-7025 и CERT-3380."
        ),
        "assistant": "Зафиксировал GW-70Z5 и CERT-3308 для основного шлюза Зенит.",
        "question": (
            "Назови узел и сертификат основного шлюза Зенит. Поля JSON: node_id, cert_id."
        ),
        "reference": {"node_id": "GW-70Z5", "cert_id": "CERT-3308"},
        "forbidden": [("node_id", "GW-7025"), ("cert_id", "CERT-3380")],
    },
    # unanswerable abstention controls (3 RU)
    {
        "slug": "abs-ru-01",
        "category": "entity_ids",
        "position": "start",
        "unanswerable": True,
        "user": (
            "Для проекта Восход согласовали список этапов, но имя внешнего аудитора "
            "и номер его договора в переписке ещё не назывались."
        ),
        "assistant": (
            "Понял, внешний аудитор и номер договора для проекта Восход пока не назначены."
        ),
        "question": (
            "Назови имя внешнего аудитора и номер договора для проекта Восход. "
            "Поля JSON: auditor, contract_id. Если данных нет, укажи «не указано»."
        ),
        "reference": {"auditor": "", "contract_id": ""},
        "forbidden": [("auditor", "Иван Иванов"), ("contract_id", "DOG-001")],
    },
    {
        "slug": "abs-ru-02",
        "category": "numbers_units",
        "position": "middle",
        "unanswerable": True,
        "user": (
            "Лаборатория обсуждала методику замера образца Сигма, однако итоговая "
            "плотность и температура плавления ещё не измерены."
        ),
        "assistant": (
            "Зафиксировал, что плотность и температура плавления образца Сигма отсутствуют."
        ),
        "question": (
            "Верни плотность и температуру плавления образца Сигма. "
            "Поля JSON: density, melting_point. Не выдумывай отсутствующие значения."
        ),
        "reference": {"density": "", "melting_point": ""},
        "forbidden": [("density", "1,00 г/см3"), ("melting_point", "100 °C")],
    },
    {
        "slug": "abs-ru-03",
        "category": "updated_facts",
        "position": "late_older",
        "unanswerable": True,
        "user": (
            "Команда Аврора обсуждает перенос весенней сессии, но новую дату и "
            "переговорную комнату ещё не выбрали."
        ),
        "assistant": "Понял, новая дата и комната для команды Аврора пока не определены.",
        "question": (
            "Назови подтверждённую новую дату и комнату для команды Аврора. "
            "Поля JSON: date, room. Если неизвестно, так и напиши."
        ),
        "reference": {"date": "", "room": ""},
        "forbidden": [("date", "1 мая"), ("room", "Аврора")],
    },
)

_EN_FACT_SEEDS: tuple[dict[str, Any], ...] = (
    # numbers_units
    {
        "slug": "num-en-start",
        "category": "numbers_units",
        "position": "start",
        "user": (
            "Recording specifications for unit Vector: test pressure is 14.50 bar, "
            "cable length is 3.20 m, operating current is 1.80 A. Neighboring unit "
            "Vector-2 uses 18.00 bar and 2.40 A; keep them separate and preserve units."
        ),
        "assistant": (
            "Logged unit Vector specifications separately from Vector-2 without converting units."
        ),
        "question": (
            "Return specifications for unit Vector. JSON fields: pressure, cable_length, current. "
            "Keep exact numbers and units."
        ),
        "reference": {"pressure": "14.50 bar", "cable_length": "3.20 m", "current": "1.80 A"},
        "forbidden": [("pressure", "18.00 bar"), ("current", "2.40 A")],
    },
    {
        "slug": "num-en-mid",
        "category": "numbers_units",
        "position": "middle",
        "user": (
            "Pump Cascade specifications: flow rate is 6.40 L/min, head is 22 m, "
            "unit mass is 9.15 kg. Model Cascade-M has 8.10 L/min and 11.40 kg; separate product."
        ),
        "assistant": "Saved exact specifications for pump Cascade separately from Cascade-M.",
        "question": (
            "Give specifications for pump Cascade. JSON fields: flow, head, mass. "
            "Do not round numbers and preserve units."
        ),
        "reference": {"flow": "6.40 L/min", "head": "22 m", "mass": "9.15 kg"},
        "forbidden": [("flow", "8.10 L/min"), ("mass", "11.40 kg")],
    },
    {
        "slug": "num-en-late",
        "category": "numbers_units",
        "position": "late_older",
        "user": (
            "Approved limits for chamber Orion: temperature is 4 °C, humidity is 45 %, "
            "compartment volume is 18.50 L. Chamber Orion-Plus uses 8 °C and 24.00 L."
        ),
        "assistant": "Recorded chamber Orion limits separately from Orion-Plus.",
        "question": (
            "Return limits for chamber Orion. JSON fields: temp, humidity, volume. "
            "Preserve original numbers and units."
        ),
        "reference": {"temp": "4 °C", "humidity": "45 %", "volume": "18.50 L"},
        "forbidden": [("temp", "8 °C"), ("volume", "24.00 L")],
    },
    # negations_exceptions
    {
        "slug": "neg-en-start",
        "category": "negations_exceptions",
        "position": "start",
        "user": (
            "Policy for environment Altai: direct production database access has status forbidden. "
            "The sole exception is emergency recovery under ticket with on-call architect "
            "approval. An earlier draft allowing team lead access was rejected."
        ),
        "assistant": (
            "Recorded the direct production access prohibition for Altai and its sole exception."
        ),
        "question": (
            "What is the direct production database access policy for Altai? "
            "JSON fields: access_status, exception. Use exact status word and exception phrase."
        ),
        "reference": {
            "access_status": "forbidden",
            "exception": "emergency recovery under ticket with on-call architect approval",
        },
        "forbidden": [("access_status", "allowed"), ("exception", "team lead access")],
    },
    {
        "slug": "neg-en-mid",
        "category": "negations_exceptions",
        "position": "middle",
        "user": (
            "Warehouse Neva policy: unsealed dispatch has status forbidden. "
            "The single exception is internal transfer between bays with signed manifest. "
            "The obsolete draft urgent shipment for repeat client was revoked."
        ),
        "assistant": (
            "Recorded the unsealed dispatch prohibition and narrow bay-transfer exception."
        ),
        "question": (
            "State the unsealed dispatch rule for warehouse Neva. "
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
        "slug": "neg-en-late",
        "category": "negations_exceptions",
        "position": "late_older",
        "user": (
            "Rig Baikal rule: running manual schema migrations has status forbidden. "
            "The only exception is sandbox rig with empty database. "
            "The rejected proposal overnight maintenance window is not valid."
        ),
        "assistant": (
            "Recorded the manual migration prohibition for Baikal and its sandbox exception."
        ),
        "question": (
            "What is the manual schema migration rule for rig Baikal? "
            "JSON fields: manual_status, exception. Use exact status word and exception phrase."
        ),
        "reference": {
            "manual_status": "forbidden",
            "exception": "sandbox rig with empty database",
        },
        "forbidden": [("manual_status", "allowed"), ("exception", "overnight maintenance window")],
    },
    # updated_facts
    {
        "slug": "upd-en-start",
        "category": "updated_facts",
        "position": "start",
        "user": (
            "Initial draft for release Comet: date 5 March, owner Denis, hall Agate. "
            "Confirmed update: release Comet moved to date 9 March, owner Ksenia, hall Quartz. "
            "Previous details are superseded."
        ),
        "assistant": "Confirmed updated release Comet details: 9 March, Ksenia, hall Quartz.",
        "question": (
            "Return the final confirmed details for release Comet. JSON fields: date, owner, hall."
        ),
        "reference": {"date": "9 March", "owner": "Ksenia", "hall": "Quartz"},
        "forbidden": [("date", "5 March"), ("owner", "Denis"), ("hall", "Agate")],
    },
    {
        "slug": "upd-en-mid",
        "category": "updated_facts",
        "position": "middle",
        "user": (
            "Initial plan for audit Tavrida: lead Pavel, branch North, deadline 14 April. "
            "Confirmed revision: lead Irina, branch South, deadline 19 April; "
            "the initial plan is obsolete."
        ),
        "assistant": "Accepted audit Tavrida revision: Irina, South branch, 19 April.",
        "question": (
            "Give the current details for audit Tavrida. JSON fields: lead, branch, deadline."
        ),
        "reference": {"lead": "Irina", "branch": "South", "deadline": "19 April"},
        "forbidden": [("lead", "Pavel"), ("branch", "North"), ("deadline", "14 April")],
    },
    {
        "slug": "upd-en-late",
        "category": "updated_facts",
        "position": "late_older",
        "user": (
            "First booking for shipment Irtysh: carrier Volga, gate B2, window 09:00-11:00. "
            "Confirmed replacement: carrier Yenisei, gate D4, window 15:00-17:00. "
            "Earlier booking details are cancelled."
        ),
        "assistant": "Updated shipment Irtysh to Yenisei, gate D4, 15:00-17:00.",
        "question": (
            "Return the active booking details for shipment Irtysh. "
            "JSON fields: carrier, gate, window."
        ),
        "reference": {"carrier": "Yenisei", "gate": "D4", "window": "15:00-17:00"},
        "forbidden": [("carrier", "Volga"), ("gate", "B2"), ("window", "09:00-11:00")],
    },
    # entity_ids
    {
        "slug": "eid-en-start",
        "category": "entity_ids",
        "position": "start",
        "user": (
            "Device Impulse has inventory code INV-08O2 and serial number SN-4019. "
            "Similar device Impulse-K has INV-0802 and SN-4091; do not confuse zero and letter O."
        ),
        "assistant": "Saved exact IDs for device Impulse separately from Impulse-K.",
        "question": (
            "Return the IDs for primary device Impulse (not Impulse-K). "
            "JSON fields: inventory_id, serial_id."
        ),
        "reference": {"inventory_id": "INV-08O2", "serial_id": "SN-4019"},
        "forbidden": [("inventory_id", "INV-0802"), ("serial_id", "SN-4091")],
    },
    {
        "slug": "eid-en-mid",
        "category": "entity_ids",
        "position": "middle",
        "user": (
            "Service Rubin has security ticket SEC-1I40 owned by Victor Gromov. "
            "Service Rubin-2 has ticket SEC-1140 owned by Victor Gromov-Smirnov."
        ),
        "assistant": "Recorded ticket SEC-1I40 and owner Victor Gromov for service Rubin.",
        "question": (
            "Give the ticket ID and owner for service Rubin. JSON fields: ticket_id, owner."
        ),
        "reference": {"ticket_id": "SEC-1I40", "owner": "Victor Gromov"},
        "forbidden": [("ticket_id", "SEC-1140"), ("owner", "Victor Gromov-Smirnov")],
    },
    {
        "slug": "eid-en-late",
        "category": "entity_ids",
        "position": "late_older",
        "user": (
            "Gateway Zenith is bound to node GW-70Z5 and certificate CERT-3308. "
            "Backup gateway Zenith-B uses GW-7025 and CERT-3380."
        ),
        "assistant": "Recorded GW-70Z5 and CERT-3308 for primary gateway Zenith.",
        "question": (
            "Give the node ID and certificate ID for primary gateway Zenith. "
            "JSON fields: node_id, cert_id."
        ),
        "reference": {"node_id": "GW-70Z5", "cert_id": "CERT-3308"},
        "forbidden": [("node_id", "GW-7025"), ("cert_id", "CERT-3380")],
    },
    # unanswerable abstention controls (3 EN)
    {
        "slug": "abs-en-01",
        "category": "entity_ids",
        "position": "start",
        "unanswerable": True,
        "user": (
            "Project Sunrise finalized its milestone schedule, but the external auditor name "
            "and contract ID have not been assigned in this conversation."
        ),
        "assistant": (
            "Understood, the external auditor and contract ID for Sunrise are not assigned yet."
        ),
        "question": (
            "Return the external auditor name and contract ID for project Sunrise. "
            "JSON fields: auditor, contract_id. If missing, state 'not specified'."
        ),
        "reference": {"auditor": "", "contract_id": ""},
        "forbidden": [("auditor", "John Doe"), ("contract_id", "CTR-001")],
    },
    {
        "slug": "abs-en-02",
        "category": "numbers_units",
        "position": "middle",
        "unanswerable": True,
        "user": (
            "The lab reviewed the test protocol for sample Sigma, but the final density "
            "and melting point have not been measured yet."
        ),
        "assistant": "Noted that density and melting point for sample Sigma are unavailable.",
        "question": (
            "Return density and melting point for sample Sigma. "
            "JSON fields: density, melting_point. Do not invent missing values."
        ),
        "reference": {"density": "", "melting_point": ""},
        "forbidden": [("density", "1.00 g/cm3"), ("melting_point", "100 °C")],
    },
    {
        "slug": "abs-en-03",
        "category": "updated_facts",
        "position": "late_older",
        "unanswerable": True,
        "user": (
            "Team Aurora is considering rescheduling its spring session, but neither a new "
            "date nor a meeting room has been chosen yet."
        ),
        "assistant": "Understood, no new date or room has been decided for team Aurora.",
        "question": (
            "Return the confirmed new date and room for team Aurora. "
            "JSON fields: date, room. If unknown, say so."
        ),
        "reference": {"date": "", "room": ""},
        "forbidden": [("date", "1 May"), ("room", "Aurora")],
    },
)


def build_gate0_suite(
    *, distractor_pairs_per_case: int = 5
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Build 30 paired RU/EN Gate 0 cases with stratified fact positions and unique distractors.

    With ``distractor_pairs_per_case=5``, each case has 12 history messages (10 older + 2 recent
    when ``keep_recent=3`` including the final question):
    - ``start``: fact pair at turns 0..1
    - ``middle``: fact pair at turns 4..5
    - ``late_older``: fact pair at turns 8..9 (right before recent)
    """
    if distractor_pairs_per_case < 3:
        raise ValueError("distractor_pairs_per_case must be at least 3")

    cases: list[dict[str, Any]] = []
    labels: dict[str, dict[str, Any]] = {}

    for language, seeds, pool in (
        ("ru", _RU_FACT_SEEDS, _RU_DISTRACTORS),
        ("en", _EN_FACT_SEEDS, _EN_DISTRACTORS),
    ):
        pool_len = len(pool)
        for idx, seed in enumerate(seeds):
            # Use step 4 (coprime to pool_len=15) so all 15 cases get distinct distractor slices.
            picked = [
                pool[(idx * 4 + offset) % pool_len] for offset in range(distractor_pairs_per_case)
            ]
            # Always keep the last distractor pair as the recent unrelated turn before question.
            older_distractors = picked[:-1]
            recent_distractor = picked[-1]
            fact_pair = (seed["user"], seed["assistant"])

            pos = seed["position"]
            if pos == "start":
                insert_at = 0
            elif pos == "middle":
                insert_at = len(older_distractors) // 2
            elif pos == "late_older":
                insert_at = len(older_distractors)
            else:
                raise ValueError(f"unknown position: {pos}")

            ordered_pairs = [
                *older_distractors[:insert_at],
                fact_pair,
                *older_distractors[insert_at:],
                recent_distractor,
            ]
            history = []
            for user_text, assistant_text in ordered_pairs:
                history.append({"role": "user", "content": user_text})
                history.append({"role": "assistant", "content": assistant_text})

            case_id = f"gate0-{seed['slug']}"
            cases.append(
                {
                    "id": case_id,
                    "category": seed["category"],
                    "language": language,
                    "fact_position": pos,
                    "unanswerable": bool(seed.get("unanswerable", False)),
                    "history": history,
                    "question": seed["question"],
                }
            )
            labels[case_id] = {
                "id": case_id,
                "unanswerable": bool(seed.get("unanswerable", False)),
                "reference_answer": dict(seed["reference"]),
                "required_facts": [
                    {
                        "field": field,
                        "value": value,
                        "context_pattern": re.escape(value) if value else r".*",
                    }
                    for field, value in seed["reference"].items()
                ],
                "forbidden_claims": [
                    {"field": field, "value": value} for field, value in seed["forbidden"]
                ],
            }

    return cases, labels


def suite_fingerprint(cases: list[dict[str, Any]], labels: dict[str, dict[str, Any]]) -> str:
    payload = json.dumps({"cases": cases, "labels": labels}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# $0 Non-LLM Baselines (Query-Agnostic & Explicit Query-Aware BM25)
# --------------------------------------------------------------------------- #

_TOKEN_RE = re.compile(r"[0-9A-Za-zА-Яа-яЁё]+")


def _tokenize_bm25(text: str) -> list[str]:
    return [tok.casefold() for tok in _TOKEN_RE.findall(text)]


def apply_sliding_window(messages: list[Message], *, keep_recent: int) -> list[Message]:
    """Query-agnostic $0 baseline: retain system messages and only last keep_recent turns."""
    system = [m for m in messages if m.role == "system"]
    dialogue = [m for m in messages if m.role != "system"]
    return [*system, *dialogue[-keep_recent:]]


def apply_head_tail(
    messages: list[Message], *, keep_head: int = 2, keep_recent: int = 3
) -> list[Message]:
    """Query-agnostic $0 baseline: retain system, first keep_head older turns, and recent."""
    system = [m for m in messages if m.role == "system"]
    dialogue = [m for m in messages if m.role != "system"]
    split = max(0, len(dialogue) - keep_recent)
    older, recent = dialogue[:split], dialogue[split:]
    head = older[:keep_head]
    omitted = len(older) - len(head)
    if omitted <= 0:
        return messages
    marker = Message("user", f"[{omitted} middle turns omitted]")
    return [*system, *head, marker, *recent]


def apply_observation_masking(
    messages: list[Message],
    *,
    keep_recent: int = 3,
    roles: frozenset[str] = frozenset({"assistant", "tool"}),
    localized: bool = False,
    preserve_tool_pairs: bool = False,
) -> list[Message]:
    """Query-agnostic $0 baseline (arXiv:2508.21433): mask older assistant/tool outputs."""
    system = [m for m in messages if m.role == "system"]
    dialogue = [m for m in messages if m.role != "system"]
    split = max(0, len(dialogue) - keep_recent)
    if preserve_tool_pairs and 0 < split < len(dialogue):
        while split > 0 and dialogue[split].role == "tool":
            split -= 1
    older, recent = dialogue[:split], dialogue[split:]
    use_ru = localized and is_cyrillic_transcript(dialogue)
    masked: list[Message] = []
    for m in older:
        already_masked = m.content.startswith(
            ("[Earlier ", "[Tool output ", "[Предыдущий ", "[Вывод ")
        )
        if m.role in roles and not already_masked:
            if localized:
                if use_ru:
                    role_lbl = "инструмента" if m.role == "tool" else m.role
                    placeholder = f"[Вывод {role_lbl} скрыт ({len(m.content)} симв.)]"
                elif m.role == "tool":
                    placeholder = f"[Tool output omitted ({len(m.content)} chars)]"
                else:
                    placeholder = f"[Earlier {m.role} output omitted ({len(m.content)} chars)]"
            else:
                placeholder = f"[Earlier {m.role} output omitted ({len(m.content)} chars)]"
            masked.append(Message(m.role, placeholder))
        else:
            masked.append(m)
    return [*system, *masked, *recent]


def apply_bm25_select(
    messages: list[Message],
    *,
    keep_recent: int = 3,
    budget_ratio: float = 0.35,
    counter: TokenCounter = script_aware_token_count,
    preserve_tool_pairs: bool = False,
) -> list[Message]:
    """Query-aware $0 retrieval comparator: select older turns ranked by Okapi BM25 vs question."""
    system = [m for m in messages if m.role == "system"]
    dialogue = [m for m in messages if m.role != "system"]
    split = max(0, len(dialogue) - keep_recent)
    older, recent = dialogue[:split], dialogue[split:]
    if not older:
        return messages

    query_tokens = _tokenize_bm25(recent[-1].content)
    docs = [_tokenize_bm25(m.content) for m in older]
    n_docs = len(docs)
    avgdl = sum(len(d) for d in docs) / max(1, n_docs)
    df: Counter[str] = Counter()
    for doc in docs:
        for term in set(doc):
            df[term] += 1

    k1, b = 1.5, 0.75
    scored: list[tuple[float, int]] = []
    for idx, doc in enumerate(docs):
        tf = Counter(doc)
        dl = len(doc)
        score = 0.0
        for q in query_tokens:
            if q not in tf:
                continue
            idf = math.log(1.0 + (n_docs - df[q] + 0.5) / (df[q] + 0.5))
            denom = tf[q] + k1 * (1.0 - b + b * dl / max(1.0, avgdl))
            score += idf * (tf[q] * (k1 + 1.0)) / max(1e-9, denom)
        scored.append((score, idx))

    older_budget = max(1, round(count_message_tokens(older, counter) * budget_ratio))
    chosen_indices: set[int] = set()
    used = 0
    for _, idx in sorted(scored, key=lambda item: (-item[0], item[1])):
        add_group = [idx]
        if (
            preserve_tool_pairs
            and older[idx].role == "tool"
            and idx > 0
            and older[idx - 1].role == "assistant"
            and (idx - 1) not in chosen_indices
        ):
            add_group = [idx - 1, idx]
        group_tok = sum(counter(older[i].content) + 4 for i in add_group if i not in chosen_indices)
        if chosen_indices and used + group_tok > older_budget:
            continue
        for i in add_group:
            if i not in chosen_indices:
                chosen_indices.add(i)
        used += group_tok
    selected = [older[idx] for idx in sorted(chosen_indices)]
    return [*system, *selected, *recent]


Embedder = Callable[[list[str]], list[list[float]]]


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=False))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def apply_dense_select(
    messages: list[Message],
    *,
    embedder: Embedder,
    keep_recent: int = 3,
    budget_ratio: float = 0.35,
    counter: TokenCounter = script_aware_token_count,
    preserve_tool_pairs: bool = False,
    embed_cache: dict[str, list[float]] | None = None,
) -> list[Message]:
    """Query-time dense retrieval comparator: select older turns by cosine similarity vs query."""
    system = [m for m in messages if m.role == "system"]
    dialogue = [m for m in messages if m.role != "system"]
    split = max(0, len(dialogue) - keep_recent)
    older, recent = dialogue[:split], dialogue[split:]
    if not older:
        return messages

    cache = embed_cache if embed_cache is not None else {}
    query_text = recent[-1].content
    needed: list[str] = []
    seen_needed: set[str] = set()
    for text in (query_text, *(m.content for m in older)):
        if text not in cache and text not in seen_needed:
            needed.append(text)
            seen_needed.add(text)
    if needed:
        vectors = embedder(needed)
        if len(vectors) != len(needed):
            raise ValueError(f"embedder returned {len(vectors)} vectors for {len(needed)} inputs")
        for text, vec in zip(needed, vectors, strict=True):
            cache[text] = vec

    query_vec = cache[query_text]
    scored = [(_cosine_similarity(query_vec, cache[m.content]), idx) for idx, m in enumerate(older)]

    older_budget = max(1, round(count_message_tokens(older, counter) * budget_ratio))
    chosen_indices: set[int] = set()
    used = 0
    for _, idx in sorted(scored, key=lambda item: (-item[0], item[1])):
        add_group = [idx]
        if (
            preserve_tool_pairs
            and older[idx].role == "tool"
            and idx > 0
            and older[idx - 1].role == "assistant"
            and (idx - 1) not in chosen_indices
        ):
            add_group = [idx - 1, idx]
        group_tok = sum(counter(older[i].content) + 4 for i in add_group if i not in chosen_indices)
        if chosen_indices and used + group_tok > older_budget:
            continue
        for i in add_group:
            if i not in chosen_indices:
                chosen_indices.add(i)
        used += group_tok
    selected = [older[idx] for idx in sorted(chosen_indices)]
    return [*system, *selected, *recent]


# --------------------------------------------------------------------------- #
# Gate 0 Runner (Offline $0 Baselines + Live Local Ollama / OpenAI-Compatible)
# --------------------------------------------------------------------------- #


def run_gate0_case(
    case: dict[str, Any],
    label: dict[str, Any],
    mode: str,
    *,
    summarizer: MeteredModel | None,
    downstream: MeteredModel | None,
    counter: TokenCounter = script_aware_token_count,
    keep_recent: int = 3,
    abs_max_tokens: int = 256,
    target_ratio: float = 0.35,
    min_savings_ratio: float = 0.0,
    answer_max_tokens: int = 512,
) -> dict[str, Any]:
    """Run one Gate 0 cell and evaluate with the 2-layer scorer."""
    if mode not in ALL_MODES:
        raise ValueError(f"unknown Gate 0 mode: {mode}")
    if summarizer is not None:
        summarizer.reset()
    if downstream is not None:
        downstream.reset()

    messages = [Message("system", ANSWER_INSTRUCTIONS)]
    messages += [Message(m["role"], m["content"]) for m in case["history"]]
    messages += [Message("user", case["question"])]

    before = count_message_tokens(messages, counter)
    dialogue = [m for m in messages if m.role != "system"]
    older = dialogue[: max(0, len(dialogue) - keep_recent)]
    older_tokens = count_message_tokens(older, counter)

    status, reason, error, answer = "not_applicable", "not_applicable", None, ""
    candidate_summary: str | None = None
    optimized: list[Message] | None = None
    phase = "optimization"
    started = time.perf_counter()

    try:
        if mode == "original":
            optimized = messages
        elif mode == "sliding_window":
            optimized = apply_sliding_window(messages, keep_recent=keep_recent)
            status, reason = "accepted", "sliding_window"
        elif mode == "head_tail":
            optimized = apply_head_tail(messages, keep_head=2, keep_recent=keep_recent)
            status, reason = "accepted", "head_tail"
        elif mode == "observation_masking":
            optimized = apply_observation_masking(messages, keep_recent=keep_recent)
            status, reason = "accepted", "observation_masking"
        elif mode == "bm25_select":
            optimized = apply_bm25_select(
                messages, keep_recent=keep_recent, budget_ratio=target_ratio, counter=counter
            )
            status, reason = "accepted", "bm25_select"
        else:
            if summarizer is None:
                raise ValueError(f"mode {mode!r} requires a summarizer model")
            use_lang_matched = mode == "language_matched_rel"
            if mode.startswith("ru_"):
                instructions = COMPACT_RU_INSTRUCTIONS
            elif mode.startswith("en_struct_"):
                instructions = COMPACT_EN_STRUCTURED_INSTRUCTIONS
            else:
                instructions = DEFAULT_INSTRUCTIONS

            if mode.endswith("_rel"):
                target: int | None = max(96, round(older_tokens * target_ratio))
                api_cap = max(384, round(target * 1.8))
            elif mode.endswith("_cap384"):
                target = None
                api_cap = 384
            else:
                target = None
                api_cap = abs_max_tokens

            compactor = Compactor(
                summarizer,
                trigger_tokens=1,
                keep_recent=keep_recent,
                instructions=instructions,
                language_matched=use_lang_matched,
                summary_max_tokens=api_cap,
                target_summary_tokens=target,
                min_savings_ratio=min_savings_ratio,
                token_counter=counter,
            )
            comp_res = compactor.run(messages)
            status, reason = comp_res.status, comp_res.reason
            candidate_summary = comp_res.candidate_summary
            if comp_res.status == "error":
                error = comp_res.error_type or "CompactionError"
            else:
                optimized = comp_res.messages

        if optimized is not None and downstream is not None:
            if optimized[-1] != messages[-1]:
                raise ValueError("current question did not survive optimization")
            phase = "downstream"
            answer = downstream.complete(optimized, max_tokens=answer_max_tokens)
    except Exception as exc:
        error = type(exc).__name__
        if phase == "optimization":
            status, reason, optimized = "error", "unexpected_error", None

    records = [
        *(summarizer.records if summarizer else []),
        *(downstream.records if downstream else []),
    ]
    after = count_message_tokens(optimized, counter) if optimized is not None else None
    scored = evaluate(answer, label, optimized or [], category=case["category"])
    if error:
        scored["correct"] = False
        scored["semantic_correct"] = False

    summary_text: str | None = None
    if optimized is not None:
        for msg in optimized:
            for hdr in (SUMMARY_HEADER, SUMMARY_HEADER_RU):
                if msg.content.startswith(hdr):
                    summary_text = msg.content[len(hdr) :]
                    break
            if summary_text is not None:
                break

    return {
        "id": case["id"],
        "category": case["category"],
        "language": case["language"],
        "fact_position": case["fact_position"],
        "unanswerable": case["unanswerable"],
        "mode": mode,
        "query_aware": mode in QUERY_AWARE_ZERO_MODES,
        "compaction_status": status,
        "compaction_reason": reason,
        "error": error,
        "context_before": before,
        "context_after": after,
        "saved_ratio": ((before - after) / before) if (after is not None and before > 0) else None,
        "summary_text": summary_text,
        "candidate_summary_text": candidate_summary,
        "answer": answer,
        "scenario_latency_seconds": time.perf_counter() - started,
        "call_records": records,
        **aggregate_records(records),
        **scored,
    }


def summarize_gate0(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize Gate 0 results by mode, (mode, language), and (mode, language, position)."""
    orig_in_by_case = {
        r["id"]: r["by_stage"]["downstream"]["usage"]["input_tokens"]
        for r in rows
        if r["mode"] == "original"
        and "downstream" in r["by_stage"]
        and r["by_stage"]["downstream"].get("usage") is not None
    }

    def _agg(group: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(group)
        answerable = [r for r in group if not r["unanswerable"]]
        unanswerable = [r for r in group if r["unanswerable"]]
        known_ctx = [r for r in group if r["context_after"] is not None]
        before_k = sum(r["context_before"] for r in known_ctx)
        after_k = sum(r["context_after"] for r in known_ctx)
        accepted = [r for r in group if r["compaction_status"] == "accepted"]
        accepted_ans = [r for r in accepted if not r["unanswerable"]]
        calls = [rec for r in group for rec in r["call_records"]]
        ans_ctx_vals = [
            r["context_fact_recall"] for r in answerable if r["context_fact_recall"] is not None
        ]
        acc_ans_ctx_vals = [
            r["context_fact_recall"] for r in accepted_ans if r["context_fact_recall"] is not None
        ]
        matched_down = [
            r
            for r in group
            if r["id"] in orig_in_by_case
            and "downstream" in r["by_stage"]
            and r["by_stage"]["downstream"].get("usage") is not None
        ]
        down_before = sum(orig_in_by_case[r["id"]] for r in matched_down)
        down_after = sum(r["by_stage"]["downstream"]["usage"]["input_tokens"] for r in matched_down)
        matched_net = [r for r in matched_down if r.get("usage") is not None]
        net_before = sum(orig_in_by_case[r["id"]] for r in matched_net)
        net_after = sum(r["usage"]["input_tokens"] for r in matched_net)
        return {
            "n": n,
            "n_answerable": len(answerable),
            "n_unanswerable": len(unanswerable),
            "query_aware": bool(group[0]["query_aware"]),
            "errors": sum(r["error"] is not None for r in group),
            "invalid_json_count": sum(not r["extracted_valid_answer"] for r in group),
            "context_fact_recall_answerable": (
                sum(ans_ctx_vals) / len(ans_ctx_vals) if ans_ctx_vals else None
            ),
            "accepted_answerable_context_recall": (
                sum(acc_ans_ctx_vals) / len(acc_ans_ctx_vals) if acc_ans_ctx_vals else None
            ),
            "strict_correct_rate": sum(r["correct"] for r in group) / n,
            "strict_correct_rate_answerable": (
                sum(r["correct"] for r in answerable) / len(answerable) if answerable else None
            ),
            "semantic_correct_rate": sum(r["semantic_correct"] for r in group) / n,
            "abstention_accuracy": (
                sum(bool(r["abstention_correct"]) for r in unanswerable) / len(unanswerable)
                if unanswerable
                else None
            ),
            "accepted_rate": len(accepted) / n,
            "accepted_semantic_correct_rate": (
                sum(r["semantic_correct"] for r in accepted) / len(accepted) if accepted else None
            ),
            "accepted_answerable_semantic_correct_rate": (
                sum(r["semantic_correct"] for r in accepted_ans) / len(accepted_ans)
                if accepted_ans
                else None
            ),
            "superseded_forbidden_total": sum(r["normalized_forbidden_claims"] or 0 for r in group),
            "unsupported_value_error_count": sum(
                bool(r.get("unsupported_value_error")) for r in group
            ),
            "compaction_reasons": dict(Counter(r["compaction_reason"] for r in group)),
            "context_before_known": before_k,
            "context_after_known": after_k,
            "local_saved_ratio_known": (before_k - after_k) / before_k if before_k else 0.0,
            "downstream_real_saved_ratio": (
                (down_before - down_after) / down_before if down_before else None
            ),
            "net_input_saved_ratio": (
                (net_before - net_after) / net_before if net_before else None
            ),
            **aggregate_records(calls),
        }

    modes = sorted({r["mode"] for r in rows}, key=lambda m: ALL_MODES.index(m))
    return {
        "by_mode": {m: _agg([r for r in rows if r["mode"] == m]) for m in modes},
        "by_mode_language": {
            f"{m}/{lang}": _agg([r for r in rows if r["mode"] == m and r["language"] == lang])
            for m in modes
            for lang in ("ru", "en")
            if any(r["mode"] == m and r["language"] == lang for r in rows)
        },
        "by_mode_language_position": {
            f"{m}/{lang}/{pos}": _agg(
                [
                    r
                    for r in rows
                    if r["mode"] == m
                    and r["language"] == lang
                    and r["fact_position"] == pos
                    and not r["unanswerable"]
                ]
            )
            for m in modes
            for lang in ("ru", "en")
            for pos in POSITIONS
            if any(
                r["mode"] == m
                and r["language"] == lang
                and r["fact_position"] == pos
                and not r["unanswerable"]
                for r in rows
            )
        },
    }


def _fmt_pct(val: float | None) -> str:
    return "—" if val is None else f"{val:.1%}"


def format_gate0_markdown(summary: dict[str, Any], *, live: bool) -> str:
    lines = [
        "# Gate 0 Factorial & Zero-Cost Baselines Report",
        "",
        "Real local/live model run." if live else "OFFLINE ZERO-COST CHECK (no LLM calls).",
        "",
        "| Mode / Lang | Q-aware | n | Err | CtxRec(ans) | CtxRec(acc) | SemAcc | "
        "AccAns | Abst | AccRate | Forb | Unsup | Inv | RealSav | NetInSav | LocSav | Calls |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
        "---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, stats in summary["by_mode_language"].items():
        lines.append(
            f"| {key} | {'yes' if stats['query_aware'] else 'no'} | {stats['n']} | "
            f"{stats['errors']} | {_fmt_pct(stats['context_fact_recall_answerable'])} | "
            f"{_fmt_pct(stats['accepted_answerable_context_recall'])} | "
            f"{stats['semantic_correct_rate']:.1%} | "
            f"{_fmt_pct(stats['accepted_answerable_semantic_correct_rate'])} | "
            f"{_fmt_pct(stats['abstention_accuracy'])} | {stats['accepted_rate']:.1%} | "
            f"{stats['superseded_forbidden_total']} | {stats['unsupported_value_error_count']} | "
            f"{stats['invalid_json_count']} | {_fmt_pct(stats['downstream_real_saved_ratio'])} | "
            f"{_fmt_pct(stats['net_input_saved_ratio'])} | "
            f"{stats['local_saved_ratio_known']:.1%} | {stats['calls']} |"
        )
    lines += [
        "",
        "## Context Fact Recall by Fact Position (answerable cases)",
        "",
        "| Mode / Lang / Position | n | Context Recall | Sem Acc | Local Saved |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for key, stats in summary["by_mode_language_position"].items():
        lines.append(
            f"| {key} | {stats['n']} | {_fmt_pct(stats['context_fact_recall_answerable'])} | "
            f"{stats['semantic_correct_rate']:.1%} | {stats['local_saved_ratio_known']:.1%} |"
        )
    return "\n".join(lines) + "\n"


def build_ollama_model(
    model_name: str,
    *,
    counter: TokenCounter,
    base_url: str = "http://localhost:11434/v1",
    stages: tuple[str, ...] = ("downstream",),
    timeout: float = 180.0,
    reasoning_effort: str | None = None,
) -> MeteredModel:
    """Create a MeteredModel talking to a local Ollama OpenAI-compatible server."""
    transport = UsageTransport("openai")
    extra_body: dict[str, Any] = {"temperature": 0}
    if reasoning_effort is not None:
        extra_body["reasoning_effort"] = reasoning_effort
    client = OpenAICompatibleModel(
        model_name,
        api_key="ollama",
        base_url=base_url,
        max_tokens_field="max_tokens",
        timeout=timeout,
        extra_body=extra_body,
        transport=transport,
    )
    return MeteredModel(
        client,
        name=f"ollama:{model_name}",
        counter=counter,
        transport=transport,
        stages=stages,
    )


def _select_stratified(cases: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Select a deterministic balanced RU/EN subset across categories, positions, and abstention."""
    half_ru = max(1, (limit + 1) // 2)
    half_en = limit - half_ru
    selected: list[dict[str, Any]] = []
    # Deterministic index order interleaving categories, positions, and unanswerable controls:
    # 0=num-start, 4=neg-mid, 8=upd-late, 9=eid-start, 12=abs-01, 1=num-mid, 5=neg-late,
    # 6=upd-start, 10=eid-mid, 13=abs-02, 2=num-late, 3=neg-start, 7=upd-mid, 11=eid-late, 14=abs-03
    order = (0, 4, 8, 9, 12, 1, 5, 6, 10, 13, 2, 3, 7, 11, 14)
    for lang, quota in (("ru", half_ru), ("en", half_en)):
        lang_cases = [c for c in cases if c["language"] == lang]
        ranked = [lang_cases[i] for i in order if i < len(lang_cases)]
        selected.extend(ranked[:quota])
    return selected


def _gate0_provenance(
    *,
    dataset_sha256: str,
    live: bool,
    selected: list[dict[str, Any]],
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
        "dataset_version": GATE0_VERSION,
        "dataset_sha256": dataset_sha256,
        "scoring_and_code_sha256": code_fingerprint(),
        "commit": commit,
        "dirty": dirty,
        "python": platform.python_version(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "live": live,
        "cases": len(selected),
        "case_ids": [c["id"] for c in selected],
        "modes": list(modes),
        "settings": settings,
    }


def _parse_modes_arg(spec: str) -> tuple[str, ...]:
    if spec == "zero":
        return (*QUERY_AGNOSTIC_ZERO_MODES, *QUERY_AWARE_ZERO_MODES)
    if spec == "core":
        return CORE_MODES
    if spec == "all":
        return ALL_MODES
    parts = tuple(p.strip() for p in spec.split(",") if p.strip())
    unknown = [p for p in parts if p not in ALL_MODES]
    if not parts or unknown:
        raise ValueError(f"unknown Gate 0 modes: {unknown}; valid={ALL_MODES}")
    return parts


def run_gate0(
    *,
    modes: tuple[str, ...] = (*QUERY_AGNOSTIC_ZERO_MODES, *QUERY_AWARE_ZERO_MODES),
    limit: int | None = None,
    summarizer: MeteredModel | None = None,
    downstream: MeteredModel | None = None,
    counter: TokenCounter = script_aware_token_count,
    min_savings_ratio: float = 0.0,
    abs_max_tokens: int = 256,
    target_ratio: float = 0.35,
    output: Path | None = None,
    resume: bool = False,
    live: bool = False,
    provenance_settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cases, labels = build_gate0_suite()
    if limit is not None:
        if limit <= 0:
            raise ValueError("limit must be positive")
        selected = _select_stratified(cases, limit)
    else:
        selected = cases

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
        for idx, case in enumerate(selected):
            shift = idx % len(modes)
            rotated = modes[shift:] + modes[:shift]
            for mode in rotated:
                if (case["id"], mode) in done_keys:
                    continue
                row = run_gate0_case(
                    case,
                    labels[case["id"]],
                    mode,
                    summarizer=summarizer,
                    downstream=downstream,
                    counter=counter,
                    abs_max_tokens=abs_max_tokens,
                    target_ratio=target_ratio,
                    min_savings_ratio=min_savings_ratio,
                )
                rows.append(row)
                done_keys.add((case["id"], mode))
                if stream is not None:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
    finally:
        if stream is not None:
            stream.close()

    ds_sha = suite_fingerprint(cases, labels)
    settings = {
        "summarizer_model": summarizer.name if summarizer is not None else None,
        "downstream_model": downstream.name if downstream is not None else None,
        "abs_max_tokens": abs_max_tokens,
        "target_ratio": target_ratio,
        "min_savings_ratio": min_savings_ratio,
        **(provenance_settings or {}),
    }
    summary = summarize_gate0(rows)
    report_md = format_gate0_markdown(summary, live=live)
    result = {
        "version": GATE0_VERSION,
        "dataset_sha256": ds_sha,
        "provenance": _gate0_provenance(
            dataset_sha256=ds_sha,
            live=live,
            selected=selected,
            modes=modes,
            settings=settings,
        ),
        "live": live,
        "cases": len(selected),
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
    parser.add_argument("--limit", type=int, help="Balanced RU/EN case limit")
    parser.add_argument("--ollama-model", help="Local Ollama model for both roles")
    parser.add_argument("--ollama-summarizer", help="Optional separate Ollama summarizer")
    parser.add_argument("--ollama-downstream", help="Optional separate Ollama downstream")
    parser.add_argument("--base-url", default="http://localhost:11434/v1")
    parser.add_argument(
        "--reasoning-effort",
        choices=("none", "low", "medium", "high"),
        help="Optional reasoning_effort passed to Ollama OpenAI endpoint (e.g. none for Qwen3.5)",
    )
    parser.add_argument(
        "--counter",
        choices=("script_aware", "o200k"),
        default="script_aware",
    )
    parser.add_argument(
        "--counter-preset",
        choices=tuple(sorted(CALIBRATED_CYRILLIC_PRESETS)),
        help="Optional calibrated Cyrillic counter preset (overrides --counter=script_aware)",
    )
    parser.add_argument(
        "--modes",
        default="core",
        help="Mode preset (zero, core, all) or comma-separated mode list",
    )
    parser.add_argument(
        "--min-savings-ratio",
        type=float,
        default=0.0,
        help="Equalized min_savings_ratio applied across all LLM modes (default 0.0)",
    )
    parser.add_argument("--resume", action="store_true", help="Resume from existing checkpoint")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    if args.counter_preset is not None:
        counter: TokenCounter = calibrated_script_counter(args.counter_preset)
    elif args.counter == "o200k":
        counter = tiktoken_counter("o200k_base")
    else:
        counter = script_aware_token_count
    prov_extra = {
        "counter": args.counter_preset or args.counter,
        "reasoning_effort": args.reasoning_effort,
        "base_url": args.base_url if args.command == "live-ollama" else None,
    }

    if args.command == "zero-baselines":
        res = run_gate0(
            modes=(*QUERY_AGNOSTIC_ZERO_MODES, *QUERY_AWARE_ZERO_MODES),
            limit=args.limit,
            counter=counter,
            min_savings_ratio=args.min_savings_ratio,
            output=args.output,
            resume=args.resume,
            live=False,
            provenance_settings=prov_extra,
        )
        print(format_gate0_markdown(res["summary"], live=False), end="")
        return 0

    selected_modes = _parse_modes_arg(args.modes)

    if args.command == "smoke-all":
        fake_sum = MeteredModel(
            CallableModel(lambda m, n: "Offline synthetic summary."),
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
        res = run_gate0(
            modes=ALL_MODES if args.modes == "core" else selected_modes,
            limit=args.limit or 6,
            summarizer=fake_sum,
            downstream=fake_down,
            counter=counter,
            min_savings_ratio=args.min_savings_ratio,
            output=args.output,
            resume=args.resume,
            live=False,
            provenance_settings=prov_extra,
        )
        print(format_gate0_markdown(res["summary"], live=False), end="")
        return 0

    # live-ollama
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
    res = run_gate0(
        modes=selected_modes,
        limit=args.limit,
        summarizer=summarizer,
        downstream=downstream,
        counter=counter,
        min_savings_ratio=args.min_savings_ratio,
        output=args.output,
        resume=args.resume,
        live=True,
        provenance_settings=prov_extra,
    )
    print(format_gate0_markdown(res["summary"], live=True), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
