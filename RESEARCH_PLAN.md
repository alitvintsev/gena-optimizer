# Research Master Plan 2027 (`gena-optimizer`)

> **Living document (vetted by 3-stage Full LLM Council + `research-rigor-playbook`).**
> Updated at every Decision Gate. Every phase enforces strict Git commit provenance,
> zero dev→test leakage, deterministic Python statistics, and full-cost accounting.

**Status as of 2026-12-31:** Stage A, Stage B (`c452c8e`, 1,080 rows), **Phase 0 (`8701fb0`)**, **Phase 1 P1.1 (`aca3ef2`, 216 rows)**, **P1.2 + Blind Fast Gate (`b6151a7`)**, **Stage D Dev (`180/180` rows, `0` errors)**, and **Variant B JetBrains Hybrid Dev (`36b4f57`, `108/108` rows, `0` errors)** **ALL DONE (`1,584` live Dev rows at `$0` API)**. **Decision Gate 1 HARD-LOCKED at `36b4f57`** — entering **Phase 2 (`Stage C-eval N=60` out-of-template held-out suite + `RUMBA` + `WildChat-1M` + `K*` probe)**.

---

## 1. One-Page Research Passport (Single Unified RQ)

- **Primary Research Question (method-free):**
  *How do cross-lingual tokenizer fertility variance (`2.25×` on Cyrillic vs `5.8%` on English), bidirectional prompt-language gravity, and structured tool noise interact during multi-turn stateful context compaction (RU vs EN)—producing hidden failure modes (counter-induced informative censoring, truncation cascades, language drift, coreferent state/rule loss, and cross-lingual prefix-cache break-even shifts `K*`)—and what minimal calibrated protocol reliably eliminates this cross-lingual degradation?*
- **Contribution Type:** Empirical Diagnosis + Minimal Calibrated Protocol + Reproducible RU/EN Multi-Turn Benchmark & Evaluation Harness.
- **Unoccupied Niche (verified against 2025–2026 literature):**
  All major agentic compaction and prefix-caching studies of 2025–2026 (`The Complexity Trap` arXiv:2508.21433, `ACON` arXiv:2510.00615, `Scaling Paradox` arXiv:2602.09789, `CAPC` arXiv:2607.15516, `KEEP-Bench` arXiv:2610.26827, `ARCBench` arXiv:2611.03223, `Context Has a Price` arXiv:2611.22238, `PORTAL` arXiv:2612.19499, `EMNLP 2026 Survey` 2026.emnlp-main.2396) are **100% English-only**. Conversely, multilingual/Russian benchmarks (`XProvence` arXiv:2601.18886, `LIBRA` CODI 2025, `OneRuler` arXiv:2503.01996, `Li et al.` AAAI 2026 arXiv:2511.09984) do not study stateful rolling compaction, counter censoring, or cross-lingual `K*` shifts.
- **Target Venue & Hard Deadlines:**
  - **Primary:** **CODI & CRAC 2027** (ACL 2027 Workshop, Kyoto) — submission deadline **2027-04-25 (AoE)** (notification 2027-05-22; workshop 2027-08-18/19). Direct scope match: multi-turn context management, coreference/entity tracking, discourse-aware summarization/QA, multilingual evaluation, applied use cases.
  - **Secondary / Backup:** **GEM 2027** (ACL 2027 Workshop, Kyoto; expected April 2027 — either Main Track if human-eval validation leads, or **Non-Archival Extended Abstract**).
  - **Out of Scope for Spring 2027:** EMNLP 2027 ARR deadline is **2027-04-05** (20 days *earlier* than CODI–CRAC) and is removed from the primary spring path to prevent scope dilution.
- **Explicit Scope Cuts (keep in repo/Appendix, cut from main paper narrative):**
  `PromptHygiene` (`minify_json`/`strip_base64`/etc.), `verify=True`, `benchmarks/rolling.py`, `benchmarks/study.py`, bespoke ML policy router, domain-specific "Nominal-Log Hygiene" (circular benchmarking risk), `XProvence` (redundant with query-time `qwen3-embedding`), local `ministral-3:14b` (swap/OOM cliff on 18 GB RAM), and single-turn book tasks (`OneRuler`, `LongBench`, `LIBRA` books).

---

## 2. Completed & Verified Baseline Assets

- [x] **Stage A (Core Safety, 2-Layer Scorer, `K*` Simulator):** zero-dep library (`src/gena_optimizer/`), `TruncatedResponseError`, `Compactor.run()`, `candidate_summary`, `calibrated_script_counter`, `language_matched=True`, 2-layer scorer passing 7 contrasts, analytical `K*` simulator (`benchmarks/economics.py`), 263/263 unit tests, `ruff`/`mypy` clean.
- [x] **Stage B (14-Tokenizer Audit & Gate 0 v2 — `c452c8e`, 1,080/1,080 live scenarios, Fast Gate `CONDITIONAL GO`):**
  - 14-tokenizer audit: `5.8%` EN band vs `2.25×` RU spread (`2.31`–`5.20 chars/tok`).
  - Live template-free 10-turn RU/EN token premium: `YandexGPT-5-Lite` `+5.1%`, `GigaChat3.1` `+14.9%`, `Qwen3.5-9B` `+38.0%` (`1.38×` on uncensored summaries).
  - Bidirectional prompt-language gravity (`Qwen3.5` `14/14 vs 0/14`, `p_holm_global(24)=0.0029`; `GigaChat3.1` `9/15 vs 0/15`, `p_holm_model(8)=0.0312`; reverse `EN→RU` on `Qwen3.5` `8/14` and `YandexGPT` `6/15`). `Language-Matched Compaction` achieves `0/30` (0%) drift across all 3 families at 100% acceptance.
  - Forensic proof of counter-induced informative censoring: `2.5 chars/tok` Cyrillic heuristic falsely rejected 4/4 real token-saving Russian summaries on `YandexGPT-5-Lite` (`est/real = 1.72–1.94`).
- [x] **Stage C v2 Preflight (`d6ddb3c`):** 16k Ollama aliases (`gigachat31-10b-16k`, `yandexgpt-5-lite-8b-16k`, `qwen35-9b-16k`) verified with `real_prompt_tok = 6.9k–8.8k` and `ok=True` on Probe A/B/C.

---

## 3. Execution Roadmap & Decision Gates (2026-12-30 → 2027-04-25)

### Phase 0: Blocking Harness, Scorer & Cache-Isolation Fixes (2026-12-30 – 2027-01-05) — DONE
*Zero new GPU hours until all items pass unit tests (`pytest`, `ruff`, `mypy`) and clean commit is tagged.*

- [x] **P0.1 Scorer & aggregator fixes (`benchmarks/dataset.py`, `benchmarks/stage_c.py`):**
  - Normalize `\u202f` (NNBSP) and `\u00a0` (NBSP) in `context_fact_recall` (fixes false `0.0` observed in `11/29` live GigaChat summaries).
  - Restore RU/EN symmetry in `_matches_forbidden` (add English predicate matching `(?<!\bnot )\ballowed\b`) and guard `negations_exceptions` `context_pattern` with negative lookbehind `(?<!\bне )(?<!\bnot )` (so `"не запрещено"` never scores `1.0`).
  - Align `final_ctx_recall_ans` to Intent-to-Treat (`0.0` on error) while reporting `completed_ctx_recall_ans` + `n_completed_ans` separately.
  - Add round-level `round_acc_ctx` / `round_acc_sem` + `n_acc_rounds` (alongside `all_compactions_accepted` and `any_compaction_accepted`).
  - Stop coercing `None -> 0` in `superseded_forbidden_total` / `unsupported_value_error_count`; split `ans_forbidden_total` vs `unans_forbidden_total` and add `unparseable_prose_count` + `raw_text_forbidden_total`.
  - Add `context_unassigned_recall` (dialogue-only, excluding system prompt & question) for `unanswerable` items to separate genuine null-state retention from amnesic `Abst=100%`.
  - Gate `final_probe` `bm25_select` by `trigger_tokens`; check `ContextTruncatedByServer` (`ptok >= num_ctx - 64`) on **every** `summary` and `downstream` call (including `gold_intro == 3`).
- [x] **P0.2 Exact token counting & 4-class heuristic (`src/gena_optimizer/tokens.py`, `benchmarks/stage_c.py`):**
  - Add 4th character class `symbol_digit_chars_per_token=1.0` in `script_aware_token_count` / `calibrated_script_counter` to eliminate the `1.65×–1.93×` undercount on JSON/telemetry logs (`est/actual ∈ [0.90, 1.12]` across all 3 models while keeping `src/gena_optimizer` zero-dependency).
  - Support exact cached HF tokenizer counters (`--hf-tokenizer`) as default for Stage C/D core runs (keeping heuristics as an explicit ablation!).
- [x] **P0.3 KV-cache isolation & 2-pass execution (`benchmarks/stage_c.py`, `benchmarks/economics.py`):**
  - Enforce strict per-`(session, mode)` KV-cache isolation by default (`build_ollama_kv_flusher`, separate Pass 1 / Pass 2 flushers, `kv_cache_isolated` guarded in `checkpoint_meta.json`); omit redundant `ru_rel` via explicit `--modes` in Phase 1/2 core runs.
  - Implement mathematically equivalent **2-pass mode** (`prepare_stage_c_session` → `unload_ollama_model` → `answer_stage_c_session`, auto-enabled for asymmetric pairs) to eliminate VRAM/SSD thrashing on 18 GB RAM; added `language_matched_salience_rel` prompt-only control mode.
  - Add `summarizer_fertility_multiplier` to `economics.py:simulate_session` and first-turn write-cost savings to `pre_cache_pruning=True`.

### Phase 1: Diagnostic Dev Run, Crowding-Out De-Confound & Local-First Scaling (2027-01-06 – 2027-01-22)
*Freeze current `Stage C v2` (`n=24`) strictly as **Dev / Diagnostic Suite** (never report as final held-out test). **Budget order:** maximize all `$0` local runs first across Phases 1–2, then run targeted paid frontier API strengthening (`~$3–$5` on `DeepSeek-V3` / `GPT-4o-mini`) after local protocols are locked to eliminate scale-only limitations.*

- [x] **P1.1 Local De-Confound Preflight (`$0`, 216 clean live rows, `0` errors, Ollama `0.40.25`, exact HF tokenizers, 3 local 16k models + `qwen3-embedding:4b`):**
  - Completed paired telemetry (`gigachat31-10b-16k` `n=12`, `yandexgpt-5-lite-8b-16k` `n=6`, `qwen35-9b-16k` `n=6`) + paired length-matched narrative prose with randomized fact positions (`n=4` each) across `original`, `observation_masking`, `bm25_select`, `dense_select`, `en_struct_rel`, `language_matched_rel`, and `language_matched_salience_rel`, plus `ToolMessagesDroppedByTemplate` server guard (`aeb4c4b`) and initial `aca3ef2` scorer calibration (`Ohm ↔ Ω`, decimal-drift forbidden claims, `not disclosed`).
  - **Key verified findings (uniform `aca3ef2` re-scoring):** (1) live RU/EN token premium scales from `+2.5%/+4.3%` (`YandexGPT-5-Lite`) and `+11.6%/+12.2%` (`GigaChat3.1`) to `+25.2%/+39.3%` (`Qwen3.5-9B`, driving `60%` RU truncation rejections vs `0%` on EN prose salience); (2) `en_struct_rel/ru` drifted to English on `11/12` (`91.7%`) `GigaChat3.1` summaries; (3) `prompt-only` salience boosted EN across 3/3 models (`YandexGPT 50→100% SemAcc, +14.5% NetInSav`; `Qwen3.5 +1.8% NetInSav` on prose) yet degraded or stalled RU on 3/3 models; (4) `qwen3-embedding:4b` `dense_select` replicated `100% EN vs 0% RU` `cross_turn_update` asymmetry on 3/3 models; (5) live traces revealed partial coreference state blending (`YandexGPT`) and amnesic abstention (`UnasCtx=0%` at `Abst=100%`).
- [x] **P1.2 Early Scorer Calibration Pilot (`$0`, `n=20` stratified RU/EN summaries & answers from P1.1 traces):**
  Completed deterministic + manual trace audit across `n=20` stratified rows spanning all 3 model families and 4 categories. Closed 5 additional blind spots identified by P1.2 + Blind Fast Gate Seat 2: (1) `_EN_PREDICATE_STEMS` alternation precedence bug, (2) removed bare `отсутству\w*` fallback and added entity/field-bound `unassigned_context_pattern` across all 6 `unanswerable` Stage C sessions (closing the Goodhart hole against empty Stage D gap headings), (3) expanded `Ohm ↔ Ω` matching to Markdown/quoted/attached forms (`**8.75 Ω**`, `8.75Ω`), (4) fixed comma↔dot decimal drift in `raw_text_forbidden` on `numbers_units` and excluded `system`/trailing `question` from answerable `context_fact_recall`, (5) added `cross_field_forbidden_claims` to catch cross-field slot spill (`"dock": "СДЭК-Север"`).
- [ ] **P1.3 Frontier / Large-Model Scale Strengthening (deferred until local Phase 1/2 held-out protocol is frozen; freemium `GigaChat 4 / 3.5 Ultra` + `~$3–$5` `DeepSeek-V3` / `GPT-4o-mini`):**
  Run on final held-out `Stage C-eval` / `RUMBA` slices (4 core modes) to verify persistence beyond local ≤10B models without wasting freemium/API quota on dev iterations.
- [x] **DECISION GATE 1 (2026-12-31) — 3-Family Stage D Dev Readout Complete (`180/180` rows, `0` errors, `b6151a7`):**
  1. **Primary venue locked:** **CODI & CRAC 2027** (2027-04-25 AoE), unified cross-lingual stateful rolling compaction RQ (*Language × Fertility × Rolling Depth × Schema*).
  2. **Stage D 3-step causal ablation completed across all 3 local 16k families (`$0`) + 4 domain-agnostic sanity traces (`RUMBA` 86.4% saved, `WildChat` 84.2% saved):**
     - **Result = `NO-GO` on `anchored_state_delta_rel` as a universal prompt-only fix, revealing a sharp 3-way `Model × Schema` divergence (`state_delta_prose_rel` vs `anchored_state_delta_rel`):**
       - `GigaChat3.1-10B` (RU MoE): strictly monotonic RU gain (`EffCtx 20.0% → 53.3% → 60.0% → 70.0%`, `EffSem 20.0% → 60.0%`, `EffUnasCtx 0% → 100%`, `Forb=0`, `RealSav=64.1%`, low placeholder violations `2/14`).
       - `YandexGPT-5-Lite-8B` (RU dense): eliminated stale-slot leakage (`Forb=0` RU & EN), yet adding 4 headings triggered **100% empty-section placeholder self-poisoning (`14/14` RU, `15/15` EN vs `0/86` in all non-anchored modes)** and **rolling state ossification (`sim >= 0.90`: `5/8 = 62.5%` RU, `8/9 = 88.9%` EN)**, pulling `EffCtx` to `40.0%` vs `46.7%` baseline.
       - `Qwen3.5-9B` (global high-fertility dense): adding 4 headings triggered a **77.8% truncation rejection cascade (`14/18` rejected on both RU & EN)**, collapsing `EffCtx`/`EffSem` to `20%/20%` RU and `0%/0%` EN (`NetInSav -91.5% / -96.7%`), while naive raw `Ctx=100%/Sem=80%` masked the failure!
     - **Variant B JetBrains Hybrid Dev (`36b4f57`, `108/108` rows, `0` errors, localized zero-oracle `mask_compact_rel` & `mask_state_delta_rel`) completed across all 3 families:**
       - Eliminated residual language drift completely (**`0/152 = 0.0%`** across all 3 families once raw English-key JSON tool outputs were masked with localized placeholders).
       - Flipped macro `NetInSav` from `-40.7..-52.3%` to **positive `+14.8% .. +29.5%`** (up to `+41.9%` on `YandexGPT`, `+40.1%` on `Qwen3.5`) and halved `TrRej` (`33–41% → 11–20%`).
       - Replicated **fertility-driven trigger asymmetry 3/3**: `54` RU triggers vs `37` EN triggers (`+45.9%` extra LLM compaction calls on Russian at fixed `trigger_tokens=1200`), costing `-8.3 .. -8.6 pp` macro `NetInSav` on RU.
       - Proved two irreducible structural limits: `Tool-Only = 0.0%` under blind masking (Complexity Trap), and `YandexGPT-5-Lite` STILL produced `82.8%` placeholder self-poisoning (`24/29` vs `0/30`) & `63.6%` RU ossification even with zero raw JSON tool logs.
     - **HARD LOCK (`36b4f57`):** Freeze all prompts and library protocols now; enter **Phase 2** (`Stage C-eval N=60`, `RUMBA`, `WildChat-1M`, `K*` Probe, and final held-out frontier strengthening).

### Phase 2: Held-Out OOD Evaluation, Real Multi-Turn Benchmarks & `K*` Probe (2027-01-26 – 2027-02-22)

- [ ] **P2.1 Out-of-Template Held-Out Suite (`Stage C-eval`, `N = 60 = 30 RU + 30 EN`, pre-registered `m ≤ 6` → `88.6%` McNemar power at `+30 pp`):**
  - Generated **after** Git-freezing Phase 1/Stage D prompts & code (`0%` development exposure).
  - Zero overlap in noise templates/domains (support tickets, financial ledgers, code-review diffs, legal/compliance logs), randomized in-round fact position, **≥25–30% adversarial `signal-inside-telemetry`** cases (measures false-positive over-pruning), `≥8` R1-intro sessions/lang (valid R1→R3 survival curve), `≥10` `cross_turn_update`/lang (valid CODI–CRAC discourse power).
  - Run **4–5 core modes** (saving ~50% GPU hours vs 9-mode grid) across local 16k models + frontier model(s).
- [ ] **P2.2 Clean Two-Tier Baseline Matrix (no oracle/protocol mixing):**
  - *Online query-agnostic:* `Sliding Window`, `Observation Masking` (arXiv:2508.21433), `JetBrains Hybrid (Mask + Summary)`, `LLMLingua-2 (XLM-R)` (arXiv:2403.12968), `Factory-style Anchored Summary`, `CAPC-style` (arXiv:2607.15516), `en_struct_rel`, `language_matched_rel` (+ minimal Stage D with `same-content` control if activated at Gate 1) + **1 asymmetric pair** via 2-pass execution.
  - *Query-time retrieval upper bound (reported in separate table block):* `BM25`, `qwen3-embedding:4b` dense retrieval.
- [ ] **P2.3 External Open Multi-Turn Validation (zero fake single-turn chunking):**
  1. **`RUMBA` (`ai-forever/RUMBA`, arXiv:2607.21447):** aligned RU + EN multi-session memory benchmark (`N = 60–80` questions/lang across `UpdatingInfo`, `StaticUser`, `DeleteInfo`, `Abstention`); validate its LLM-as-a-Judge in Phase 3 human eval.
  2. **`WildChat-1M` (RU & EN long-tail dialogues `≥8` turns, `N = 60–80`/lang):** strictly **label-free** external metrics (real-world fertility, counter censoring rate, `RU↔EN` drift, truncation, `RealSav`).
- [ ] **P2.4 Isolated Trajectory Economics Probe (`K = 1, 2, 5, 10, 20, 40`):**
  Cold-flushed isolated runs subtracting fixed `DEVSYSTEM` floor to measure true cache invalidation vs reuse and cross-lingual `K*` shift (RU vs EN), mapped onto verified API pricing in `benchmarks/economics.py` (directly positioned against arXiv:2607.15516 & arXiv:2611.22238).
- [ ] **DECISION GATE 2 (2027-02-20 – 2027-02-24):**
  Run **Full LLM Council** on complete cross-benchmark tables (`Stage B` + `Stage C-eval` + `RUMBA` + `WildChat-1M` + `K* Probe`); lock all claim boundaries and narrow any unsupported generalizations.

### Phase 3: Blind Dual Human Validation, Error Taxonomy & Result Freeze (2027-02-25 – 2027-03-22)

- [ ] **P3.1 Blind Dual Human Validation (`N = 120` stratified):**
  - `60` summaries + `60` answers (`50/50` RU/EN, balanced `~50/50` pass/fail, oversampling `negations_exceptions`, `cross_turn_update`, `unanswerable`, plus a `RUMBA` judge calibration slice).
  - 2 independent annotators (at least 1 external colleague not involved in scorer coding), blind to model/mode/automated verdict; codebook frozen on 15 Gate 0 calibration items.
  - Report **Krippendorff's α** (target `≥ 0.80`) + **Gwet's AC1** + separate **FP/FN rates with 95% Wilson CIs** + full disagreement taxonomy.
- [ ] **P3.2 Discourse & Coreference Error Analysis (for CODI–CRAC):**
  Paired `gains / losses / unchanged / invalid` breakdown with concrete RU/EN failure traces (coreferent override drops, rolling echo, amnesic abstention, over-pruning).
- [ ] **DECISION GATE 3 (2027-03-22) — Hard Freeze:**
  Zero new models or benchmarks after March 22. One single script rebuilds every paper table and figure directly from frozen `results.jsonl` artifacts (zero manual copy-paste).

### Phase 4: Paper Writing, Deep Audit & Submission (2027-03-23 – 2027-04-25)

- [ ] **2027-03-23 – 2027-04-05:** Draft 8-page ACL paper (1-page Introduction: problem → stakes → gap → insight; Fig. 1 scannable in 5 minutes; Related Work grounding all 2024–2026 citations; Hardware & Aggregate Compute table).
- [ ] **2027-04-06 – 2027-04-14:** Run 8-agent **`Tough Reviewer Deep Audit`** → targeted fixes + 4-color `Revision-Diff` → **Zero-Tolerance Anonymity Audit** (0 personal paths, usernames, git remotes, or XMP leaks across PDF and companion repo).
- [ ] **2027-04-15 – 2027-04-18:** Mandatory **`Readability & Presentation Gate + Rigor Guard`** (eliminate "tax-form prose", verify chart scales, verify 0 lost rigor red lines and 100% table sync).
- [ ] **2027-04-19 – 2027-04-23:** External human colleague sanity check on core claims (respecting the `Wei et al., 2026` LLM-critic floor).
- [ ] **2027-04-25 (AoE):** Submit to **CODI & CRAC 2027** (and optionally a Non-Archival Extended Abstract to **GEM 2027**).

---

## 4. Mandatory Related Work Anchor List (Verified Live, 2023–2026)

- **Prefix Caching & Context Economics:** Yang et al. (2026, `arXiv:2611.22238`, *Context Has a Price*); Song (2026, `arXiv:2607.15516`, *CAPC*); Qi et al. (2026, `arXiv:2612.19499`, *PORTAL*).
- **Agent Context Compaction & Failure Modes:** Lindenbauer et al. (2025, `arXiv:2508.21433`, *The Complexity Trap*); Kang et al. (2025, `arXiv:2510.00615`, *ACON*); Guo et al. (2026, `arXiv:2602.09789`, *Scaling Paradox*); Man et al. (2026, `arXiv:2610.26827`, *KEEP-Bench*); Zha et al. (2026, `arXiv:2611.03223`, *ARCBench*); Wang et al. (EMNLP 2026, `2026.emnlp-main.2396`, *Context Compression Survey*).
- **Multilingual Tokenization, Drift & Pruning:** Petrov et al. (2023, `arXiv:2305.15425`); Ahia et al. (2023, `arXiv:2305.13707`); Marchisio et al. (EMNLP 2024, `arXiv:2406.20052`); Pan et al. (ACL 2024, `arXiv:2403.12968`, *LLMLingua-2*); Li et al. (AAAI 2026, `arXiv:2511.09984`, *Language Drift in Multilingual RAG*); Zhang et al. (2025, `arXiv:2512.02841`, *Cross-Lingual Prompt Steerability*); Mohamed et al. (2026, `arXiv:2601.18886`, *XProvence*).
- **Multi-Turn & Russian Long-Context Benchmarks:** `RUMBA` (`arXiv:2607.21447`, `ai-forever/RUMBA`); `LongMemEval` (`arXiv:2410.10813`); `Multi-IF` (`arXiv:2410.15553`); `LIBRA` (CODI 2025, `arXiv:2408.02439`); `Laban et al.` (`arXiv:2505.06120`, *LLMs Get Lost in Multi-Turn Conversation*); `WildChat` (`arXiv:2405.01470`).
