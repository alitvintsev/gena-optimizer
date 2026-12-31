# Research Master Plan 2027 (`gena-optimizer`)

> **Living document (vetted by 3-stage Full LLM Council + `research-rigor-playbook`).**
> Updated at every Decision Gate. Every phase enforces strict Git commit provenance,
> zero dev→test leakage, deterministic Python statistics (`benchmarks/paper_tables.py`),
> and full-cost accounting.

**Status as of 2026-12-31:** Stage A, Stage B (`c452c8e`, 1,080 rows), **Phase 0 (`8701fb0`)**, **Phase 1 P1.1 (`aca3ef2`, 216 rows)**, **P1.2 + Blind Fast Gate (`b6151a7`)**, **Stage D Dev (`180/180` rows, `0` errors)**, **Variant B JetBrains Hybrid Dev (`36b4f57`, `108/108` rows, `0` errors)** (`1,584` live Dev rows at `$0` API), and **Phase 1.5 Pre-Freeze Patch** (Full Council audit fixes: `StrictGold` + `observation_masking_sufficient` `EffComp`, `TruncatedResponseError.partial_text`, technical-ASCII-stripped `is_cyrillic_transcript`, compound `_matches_forbidden`, balanced RU/EN system prompt & masking placeholders, model-safe `orig_by_key`, Pass-1 disk checkpointing, `--sessions-file`, `benchmarks/cloud_adapter.py`, `benchmarks/paper_tables.py`, updated `benchmarks/economics.py`, `281` unit tests) **ALL DONE**. **Clean Phase 1.5 Freeze LOCKED** — ready for **Phase 2 (`Stage C-eval N=60` + `WildChat-1M` + Cloud Scale `GigaChat-Ultra` / `DeepSeek-V4-Pro` / `GPT-4o-mini` + `RUMBA 128k` + live `DeepSeek-Flash K*` probe)**.

---

## 1. One-Page Research Passport (Single Unified RQ)

- **Primary Research Question (diagnostic + boundary-mapping, method-free):**
  *How do cross-lingual tokenizer fertility variance (`2.25×` on Cyrillic vs `5.8%` on English), bidirectional prompt-language gravity, and structured tool noise interact during multi-turn stateful context compaction (RU vs EN)—producing hidden failure modes (counter-induced informative censoring, truncation cascades, language drift, coreferent state/rule loss, `Model × Schema` divergence, and cross-lingual prefix-cache ROI shifts driven by rejection overhead `1/(1 - TrRej)`, asymmetric fertility `f_sum ≠ f_down`, and fixed-threshold trigger frequency)—which failure modes are eliminated by calibrated safety invariants (`language_matched=True`, calibrated counters, `StrictGold EffComp`), and which Pareto boundaries remain irreducible?*
- **Contribution Type:** Empirical Failure Taxonomy + Calibrated Truncation-/Censoring-/Drift-Safe Invariants + Reproducible RU/EN Multi-Turn Benchmark & Evaluation Harness. *(Security scope note: consistent with `arXiv:2611.32194`, injecting summaries as `role="user"` does not provide authorization/injection security; library safety is explicitly scoped to truncation-, censoring-, and drift-safety.)*
- **Unoccupied Niche (verified against 2025–2026 literature):**
  Major agentic compaction, side-constraint loss, and prefix-caching studies of 2025–2026 (`The Complexity Trap` arXiv:2508.21433, `ACON` arXiv:2510.00615, `Focus` arXiv:2601.07190, `Scaling Paradox` arXiv:2602.09789, `TokenPilot` arXiv:2606.17016, `SelfCompact` arXiv:2606.23525, `CAPC` arXiv:2607.15516, `Context Compaction Theory` arXiv:2608.01326, `Lost in Context Compaction` arXiv:2608.11242, `KEEP-Bench` arXiv:2610.26827, `ARCBench` arXiv:2611.03223, `Agent Authorization` arXiv:2611.32194, `Context Has a Price` arXiv:2611.22238, `PORTAL` arXiv:2612.19499, `State in Plain Words` arXiv:2612.40097, `EMNLP 2026 Survey` 2026.emnlp-main.2396) are **100% English-only**. Conversely, multilingual/Russian studies (`LLMLingua-2` arXiv:2403.12968, `XProvence` arXiv:2601.18886, `LIBRA` CODI 2025, `OneRuler` arXiv:2503.01996, `Li et al.` AAAI 2026 arXiv:2511.09984, `Mohamed & Weinberger` MRL @ EMNLP 2026 arXiv:2612.13913) do not study stateful multi-turn rolling compaction, counter-induced informative censoring, `Model × Schema` failure divergence, or cross-lingual prefix-cache ROI mechanics.
- **Target Venue & Hard Deadlines:**
  - **Primary:** **CODI & CRAC 2027** (ACL 2027 Workshop, Kyoto) — submission deadline **2027-04-25 (AoE)** (notification 2027-05-22; workshop 2027-08-18/19). Direct scope match: multi-turn discourse state, coreference/entity tracking, discourse-aware summarization/QA, multilingual evaluation. *(Verify final CFP at `codi-crac.github.io/2027/` before relying on any non-archival track, which traditionally targets presentation-only papers already accepted at \*ACL/ARR.)*
  - **Secondary / Backup:** **GEM 2027** (ACL 2027 Workshop, Kyoto; expected April 2027 — evaluation methodology, censoring/fallback metrics, human-scorer agreement).
  - **Out of Scope for Spring 2027:** EMNLP 2027 ARR deadline (**2027-04-05**, 20 days earlier than CODI–CRAC) is excluded from the primary spring path to prevent scope dilution.
- **Explicit Scope Cuts (keep in repo/Appendix, cut from main paper & Phase 2 GPU grid):**
  `PromptHygiene`, `verify=True`, `benchmarks/rolling.py`, `benchmarks/study.py`, bespoke ML policy router, domain-specific "Nominal-Log Hygiene", `XProvence`, `LLMLingua-2` from the local rolling grid (single-turn extractive pruner; discussed in Related Work), fake local `CAPC` (`arXiv:2607.15516` belongs in P2.4 cache economics, not local summarization), duplicate `Factory-style` (identical structure to `anchored_state_delta_rel`), `sliding_window` and `mask_state_delta_rel` from Phase 2 live grid, local 16k `RUMBA` (65k–106k tok/dialogue incompatible with 16k local ctx), local `K=40` probe, `ministral-3:14b`, and single-turn book tasks (`OneRuler`, `LongBench`, `LIBRA` books).

---

## 2. Completed & Verified Phase 1 + Phase 1.5 Assets (`1,584` Live Dev Rows at `$0` API)

- [x] **Stage A (Core Safety, 2-Layer Scorer, `K*` Simulator):** zero-dep library (`src/gena_optimizer/`), `TruncatedResponseError` (now with `partial_text`), `Compactor.run()`, uncensored `candidate_summary`, `calibrated_script_counter`, `language_matched=True`, 2-layer scorer passing 7 contrasts, analytical `K*` simulator (`benchmarks/economics.py`).
- [x] **Stage B (14-Tokenizer Audit & Gate 0 v2 — `c452c8e`, 1,080/1,080 live scenarios, Fast Gate `CONDITIONAL GO`):**
  - 14-tokenizer audit: `5.8%` EN band vs `2.25×` RU spread (`2.31`–`5.20 chars/tok`).
  - Live template-free 10-turn RU/EN token premium: `YandexGPT-5-Lite` `+5.1%`, `GigaChat3.1` `+14.9%`, `Qwen3.5-9B` `+38.0%` (`1.38×` on uncensored summaries).
  - Bidirectional prompt-language gravity (`Qwen3.5` `14/14 vs 0/14`, `p_holm_global(24)=0.0029`; `GigaChat3.1` `9/15 vs 0/15`, `p_holm_model(8)=0.0312`; reverse `EN→RU` on `Qwen3.5` `8/14` and `YandexGPT` `6/15`). `Language-Matched Compaction` achieves `0/30` (0%) drift across all 3 families at 100% acceptance.
  - Forensic proof of counter-induced informative censoring: `2.5 chars/tok` Cyrillic heuristic falsely rejected 4/4 real token-saving Russian summaries on `YandexGPT-5-Lite` (`est/real = 1.72–1.94`).
- [x] **Phase 0 (`8701fb0`) + P1.1 (`aca3ef2`, 216 rows) + P1.2 (`b6151a7`):** 4-class token counter, exact HF counters, KV-cache isolation, 2-pass execution, `ToolMessagesDroppedByTemplate` server guard, Goodhart-hardened `UnasCtx`, `cross_field_forbidden_claims`, `qwen3-embedding:4b` `dense_select` (`100% EN vs 0% RU` cross-turn asymmetry across 3/3 models), and prompt-only salience divergence (`3/3` EN gain vs `0/3` RU gain).
- [x] **DECISION GATE 1 + Phase 1.5 Pre-Freeze Patch (recomputed via `benchmarks/paper_tables.py` under `StrictGold` + `mask_suf`):**
  1. **Stage D Dev (`b6151a7`, `180/180` rows, `0` errors) — `NO-GO` as universal prompt-only fix; 3-way `Model × Schema` divergence confirmed under `StrictGold`:**
     - `GigaChat3.1-10B` (RU MoE): improves RU `EffCtx` (`20.0% → 53.3% rolling_merge → 40.0% prose → 50.0% anchored`) and `EffSem` (`20.0% → 40.0% → 0.0% → 40.0%`, `UnasCtx 0% → 100%`, `Forb=0`) — **non-monotonic** once the `6`-row uncompacted R3 leak is closed by `StrictGold`!
     - `YandexGPT-5-Lite-8B` (RU dense): `Forb=0` RU & EN, yet 4-section headings trigger **100% empty-section placeholder self-poisoning (`14/14` RU, `15/15` EN vs `0/86` non-anchored)** and **rolling ossification (`sim >= 0.90`: `62.5%` RU, `88.9%` EN)** (`EffCtx 40.0%` vs `46.7%` base).
     - `Qwen3.5-9B` (high-fertility dense): 4 headings trigger a **77.8% truncation cascade (`14/18` rejected RU & EN)**, collapsing `EffCtx`/`EffSem` to `20%/20%` RU and `0%/0%` EN (`MeanNetIn -91.5% / -100.1%`), masked by naive raw `Ctx=100%/Sem=80%`.
     - **Prose-only drift audit (`paper_tables.py`):** `0/141` accepted Stage D Dev RU summaries drifted into English prose (all `44` raw `Latin>Cyr` hits were Russian prose retaining ASCII telemetry metric names), with `75` Phase-1 truncated calls censored prior to the `partial_text` fix.
  2. **Variant B JetBrains Hybrid Dev (`36b4f57`, `108/108` rows, `0` errors — recomputed under fixed `_is_eff_compacted()`):**
     - **Corrected `RU vs EN` EffComp:** crediting `observation_masking_sufficient` rounds restores 7 unfairly zeroed EN sessions, flipping `mask_compact_rel/en` (`EffCtx 35.6% / EffSem 26.7%`) **above** `mask_compact_rel/ru` (`26.7% / 6.7%`); `mask_state_delta_rel/ru` scores `35.6% / 20.0%` vs `en` `33.3% / 6.7%`.
     - **Positive `MeanNetIn` in `11/12` per-model cells** (macro `+14.8% .. +29.5%`, up to `+41.9%` `YandexGPT` / `+40.1%` `Qwen3.5`; single negative cell is `GigaChat mask_state_delta_rel/ru = -1.7%`, pooled positive), halving `TrRej` (`33–41% → 11–20%`) with `0/88` prose drift (`20` Phase-1 truncated calls censored prior to `partial_text`).
     - **Deconfounded R1 trigger asymmetry (`54 vs 37`):** Stage 2 forensic audit showed `30–42.5%` (`+49.7` tok on `YandexGPT`) came from unpatched `ANSWER_INSTRUCTIONS_RU` (`335 vs 244` chars) and longer RU placeholders (`53 vs 41` chars) sitting across the `1200` R1 boundary; Phase 1.5 balanced both (`239 vs 244` chars; `36 vs 33` chars) and added `--trigger-tokens-ru`/`--trigger-tokens-en` for clean Phase 2 fertility sweeps.
     - **Irreducible limits confirmed:** `Tool-Only = 0.0%` under blind masking (Complexity Trap), and `YandexGPT` retained `82.8%` placeholder self-poisoning (`24/29`) + `63.6%` RU ossification even with zero raw JSON logs.
  3. **Phase 1.5 Pre-Freeze Patch (`281/281` unit tests, `ruff`/`mypy` spotless, 0 absolute-path leaks):**
     Closed all 6 Full Council `[FATAL]` blockers: `StrictGold` + `mask_suf` `_is_eff_compacted`, `TruncatedResponseError.partial_text`, technical-ASCII-stripped `is_cyrillic_transcript`, compound `_matches_forbidden` + `°С↔°C` + `_EN_PREDICATE_STEMS` + question stripping, atomic hybrid masking + `preserve_tool_pairs`, model-safe `orig_by_key`, `final_round_usage`, `conservative` tool-drop ratio `0.35`, `ollama_embedder` in `meta_signature`, Pass-1 disk checkpointing (`pass1_checkpoint.jsonl`), external `--sessions-file`, `benchmarks/cloud_adapter.py` (OpenAI/DeepSeek `tool_call_id` synthesis, GigaChat OAuth2 + `role="function"`, retry backoff), `benchmarks/paper_tables.py` (Markdown/JSON/LaTeX/CSV), and updated `benchmarks/economics.py` (`rejection_rate`, signed `upfront_cost_usd`, `output_fertility_exponent`, `DeepSeek-Flash 50×` & `DeepSeek-V4-Pro 30×`).

---

## 3. Trimmed Phase 2–4 Execution Roadmap (`~37` Net GPU-h + `\$3.50` API)

### Phase 2: Held-Out OOD Evaluation, Real Multi-Turn Benchmarks & Cloud Scale (2027-01-02 – 2027-02-20)
*Zero changes to library compaction code/prompts after Phase 1.5 freeze commit. Total local budget: **~37 net GPU-hours (~50h wall with buffer, 4–5 overnight M3 Pro runs)** + **\$3.50 paid API** (\$1.50 reserve) + **\$0 GigaChat freemium**.*

- [ ] **P2.1 Out-of-Template Held-Out Suite (`benchmarks/data/stage_c_eval_v1.jsonl`, `N = 60 = 30 RU + 30 EN`):**
  - Loaded via `--sessions-file` with SHA-256 locked in `checkpoint_meta.json`.
  - **4 completely new domains** (IT support tickets, financial ledgers, code-review diffs, legal/compliance audits), **language-neutral JSON keys** decoupled from retrieval query strings, randomized in-round fact position, typed coreference updates (`CODI–CRAC` entity/anaphora/override chains), `4–6` realistic RU+code-switched sessions, `≥25%` adversarial `signal-inside-telemetry` cases, `≥8` R1-intro sessions/lang, `≥10` `cross_turn_update`/lang.
  - **Honest Statistical Power Pre-Registration:** per-language `N=30` (`N_ans=24`) yields `42.8%` McNemar power at `p_lose=0.05` (`28.4%` on `N_ans=24`) and `19.8%` unpaired Fisher `RU vs EN` power. Therefore **primary hypothesis tests are pre-registered on pooled `N_ans=48` (and `RUMBA N=60`) with `m ≤ 6` Holm-Bonferroni contrasts** (using session-clustered bootstrap when pooling across models); all per-language and sub-stratum breakdowns (`tool_only`, `signal_in_telemetry`, `cross_turn`, `unanswerable`, `r1_to_r3`) are reported **strictly stratified** as descriptive effects with 95% Wilson/bootstrap CIs (never one arbitrary weighted `p_tool` average).
  - **Core local grid (`~30` net GPU-h on 3 local 16k families):**
    - *Online query-agnostic (6 modes):* `original`, `observation_masking`, `en_struct_rel`, `language_matched_rel`, `anchored_state_delta_rel`, `mask_compact_rel` + fertility-normalized trigger sweep (`--trigger-tokens-ru` / `--trigger-tokens-en`).
    - *Query-time retrieval upper bound (separate table, Pass-1 context recall only):* `bm25_select`, `dense_select` (`qwen3-embedding:4b`), and `dense_select` (`bge-m3`).
    - *Asymmetric 2-pass pairing (2 modes):* `GigaChat3.1-10B → Qwen3.5-9B` (`language_matched_rel`, `mask_compact_rel`).
- [ ] **P2.2 Real Long-Tail Dialogues — `WildChat-1M` (`N = 60 = 30 RU + 30 EN`, `~7` net GPU-h):**
  - Filtered real `≥8`-turn dialogues, length-matched across RU↔EN; Pass-1 only comparing `en_struct_rel` vs `language_matched_rel` on strictly label-free metrics (real fertility, counter censoring, prose-only drift, `TrRej`, `LocSav`).
- [ ] **P2.3 Mandatory Cloud Frontier Scale + `RUMBA` 128k (`\$3.20` API + `\$0` GigaChat freemium, after `\$0.05` 2-session smoke test):**
  1. **`Stage C-eval` Cloud Scale (eliminates `≤10B` small-model artifact risk):** `GigaChat 4 / 3.5 Ultra` (`N=60`, `$0` freemium), **`DeepSeek-V4-Pro` off-peak** (`N=30`, `\$1.55`), and `GPT-4o-mini` (`N=60`, `\$0.75`) across 4 core modes (`original`, `en_struct_rel`, `language_matched_rel`, `anchored_state_delta_rel`).
  2. **`RUMBA` (`ai-forever/RUMBA`, `arXiv:2607.21447`, 128k+ cloud ONLY — zero 16k truncation, zero pseudo-replication):** strictly **`1` question = `1` unique dialogue** (`N = 60 = 30 RU + 30 EN` drawn from the `85` unique dialogues across `UpdatingInfo`, `StaticUser`, `DeleteInfo`, `Abstention`), on non-`mask` modes (`RUMBA` has `0` `role="tool"`), run on `GigaChat-Ultra` + `GPT-4o-mini` (`\$0.90`) with an **external-family LLM judge** (calibrated separately in Phase 3 human eval).
- [ ] **P2.4 Live Cloud Prefix-Cache `K*` Probe (`\$0.30` API):**
  `6` sessions (`3 RU + 3 EN`) × `K = 1..20` turns on `DeepSeek-Flash` off-peak (`50×` cache discount) measuring live provider `prompt_cache_hit_tokens` before/after compaction and validating `benchmarks/economics.py` (`1/(1 - TrRej)`, `f_sum ≠ f_down`, fixed-threshold trigger frequency, positioned against `CAPC` `arXiv:2607.15516`, `TokenPilot` `arXiv:2606.17016`, and `Context Has a Price` `arXiv:2611.22238`).
- [ ] **DECISION GATE 2 (2027-02-20 – 2027-02-24):**
  Run **Full LLM Council** on complete cross-benchmark tables (`Stage B` + `Stage C-eval` + `RUMBA` + `WildChat-1M` + live `K*` probe); lock all claim boundaries.

### Phase 3: Blind Dual Human Validation, Error Taxonomy & Result Freeze (2027-01-15 recruit → 2027-03-22 freeze)

- [ ] **P3.0 Early Annotator Recruitment (January 2027):** Confirm external human colleague and freeze the annotation codebook on 15 Gate 0 calibration items in January so Phase 3 is never blocked.
- [ ] **P3.1 Blind Dual Human Validation (`N = 120` Stage C-eval + separate `N = 40` `RUMBA` judge calibration slice):**
  - `60` summaries + `60` answers (`50/50` RU/EN, balanced pass/fail, oversampling `negations_exceptions`, `cross_turn_update`, `unanswerable`), plus `40` `RUMBA` items validating the external-family LLM judge independently.
  - 2 blind independent annotators (≥1 external); report **Krippendorff's α** (target `≥ 0.80`), **Gwet's AC1**, **FP/FN rates with 95% Wilson CIs**, and disagreement taxonomy.
- [ ] **P3.2 Discourse & Coreference Error Analysis (CODI–CRAC):** Paired `gains / losses / unchanged / invalid` breakdown with concrete RU/EN traces.
- [ ] **DECISION GATE 3 (2027-03-22) — Hard Freeze:** All paper tables, LaTeX macros, and CSVs generated strictly by `benchmarks/paper_tables.py` from frozen `results.jsonl`.

### Phase 4: Paper Writing, Deep Audit & Submission (2027-03-23 – 2027-04-25)

- [ ] **2027-03-23 – 2027-04-05:** Draft 8-page ACL paper (1-page Introduction; Fig. 1 scannable in 5 min; full 2024–2026 Related Work; Limitations citing `arXiv:2611.32194` role-`user` injection; Hardware & Aggregate Compute table).
- [ ] **2027-04-06 – 2027-04-14:** 8-agent **`Tough Reviewer Deep Audit`** → targeted fixes + 4-color `Revision-Diff` → **Zero-Tolerance Anonymity Audit** (0 personal paths, usernames, remotes, XMP leaks).
- [ ] **2027-04-15 – 2027-04-18:** Mandatory **`Readability & Presentation Gate + Rigor Guard`**.
- [ ] **2027-04-19 – 2027-04-23:** External human colleague sanity check on core claims (`Wei et al., 2026`).
- [ ] **2027-04-25 (AoE):** Submit to **CODI & CRAC 2027** (backup: **GEM 2027**).

---

## 4. Mandatory Related Work Anchor List (Verified Live, 2023–2026)

- **Prefix Caching & Context Economics:** Yang et al. (2026, `arXiv:2611.22238`, *Context Has a Price*); Song (2026, `arXiv:2607.15516`, *CAPC*); Qi et al. (2026, `arXiv:2612.19499`, *PORTAL*); `TokenPilot` (EMNLP 2026 Findings, `arXiv:2606.17016`).
- **Agent Context Compaction, Side-Constraint Loss & Theory:** Lindenbauer et al. (2025, `arXiv:2508.21433`, *The Complexity Trap*); Kang et al. (2025, `arXiv:2510.00615`, *ACON*); `Focus` (2026, `arXiv:2601.07190`); Guo et al. (2026, `arXiv:2602.09789`, *Scaling Paradox*); `SelfCompact` (NeurIPS 2026, `arXiv:2606.23525`); *Context Compaction Theory* (2026, `arXiv:2608.01326`); *Lost in Context Compaction: When LLM Systems Drop Side Constraints* (2026, `arXiv:2608.11242`); Man et al. (2026, `arXiv:2610.26827`, *KEEP-Bench*); Zha et al. (2026, `arXiv:2611.03223`, *ARCBench*); *LLM Agent Authorization Across Context Compaction* (2026, `arXiv:2611.32194`); *State in Plain Words* (2026, `arXiv:2612.40097`); Wang et al. (EMNLP 2026, `2026.emnlp-main.2396`, *Context Compression Survey*).
- **Multilingual Tokenization, Drift & Pruning:** Petrov et al. (2023, `arXiv:2305.15425`); Ahia et al. (2023, `arXiv:2305.13707`); Marchisio et al. (EMNLP 2024, `arXiv:2406.20052`); Pan et al. (ACL 2024, `arXiv:2403.12968`, *LLMLingua-2*); Li et al. (AAAI 2026, `arXiv:2511.09984`, *Language Drift in Multilingual RAG*); Zhang et al. (2025, `arXiv:2512.02841`, *Cross-Lingual Prompt Steerability*); Mohamed et al. (2026, `arXiv:2601.18886`, *XProvence*); Mohamed & Weinberger (MRL @ EMNLP 2026, `arXiv:2612.13913`, *High-Fertility Compressed Chains*).
- **Multi-Turn & Russian Long-Context Benchmarks:** `RUMBA` (`arXiv:2607.21447`, `ai-forever/RUMBA`); `LongMemEval` (`arXiv:2410.10813`); `Multi-IF` (`arXiv:2410.15553`); `LIBRA` (CODI 2025, `arXiv:2408.02439`); `Laban et al.` (`arXiv:2505.06120`, *LLMs Get Lost in Multi-Turn Conversation*); `WildChat` (`arXiv:2405.01470`).
