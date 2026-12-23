# Changelog

## Unreleased

- Reject explicitly truncated model replies with `TruncatedResponseError`.
  Compactor preserves the original history when summary or verification is
  truncated; direct model and `summarize()` calls propagate the error.
- Add `Compactor.run()` and `CompactionResult` for per-call status, reason and
  local size diagnostics. Ordinary `optimize()` errors continue to propagate.
- Add script-aware token estimation (`script_aware_token_count`,
  `script_aware_counter`) and Compactor safety controls: `target_summary_tokens`,
  `COMPACT_RU_INSTRUCTIONS`, `min_savings_ratio` anti-thrashing threshold,
  `preserve_tool_pairs`, `ensure_alternating_roles`, and `"NONE."` verification
  punctuation handling.
- Fix `PromptHygiene` edge cases: CRLF fenced JSON minification, URL/path
  preservation in `strip_base64`, non-inflating `dedupe_lines`, and JSON
  lowercase booleans in `json_rows_to_csv`.
- Add two-layer benchmark scoring with 7 unit-tested contrasts (strict JSON vs.
  surface-normalized semantic accuracy, abstention, Russian morphology/polarity
  forbidden-claim checks) and fix metering/denominator aggregation bugs.
- Add deterministic research harnesses: five-stage rolling compaction smoke
  (`benchmarks.rolling`), prefix-cache & Cyrillic fertility `K*` economics
  simulator (`benchmarks.economics`), 14-tokenizer fertility audit
  (`benchmarks.fertility`), and Gate 0 stratified factorial benchmark
  (`benchmarks.gate0`).

## 0.1.0

Initial release.

- `PromptHygiene` with text transforms: `collapse_whitespace`, `minify_json`,
  `strip_base64`, `dedupe_lines`, `strip_html`, `json_rows_to_csv`.
- `Compactor` for recall-first conversation summarization, with an optional
  verification pass.
- `Pipeline` for chaining optimizers and reporting token savings.
- `ChatModel` protocol with `OpenAICompatibleModel`, `AnthropicModel`, and
  `CallableModel`.
