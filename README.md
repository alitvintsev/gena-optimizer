# gena-optimizer

Small, composable tools for shrinking LLM prompts and context.

- **Prompt hygiene**: model-free clean-ups such as JSON minification, whitespace
  collapsing, base64 and HTML stripping, and log de-duplication.
- **Compaction**: replaces older conversation turns with a recall-first summary
  written by a model of your choice, keeping recent turns verbatim.
- **Any model**: a one-method `ChatModel` interface with built-in clients for
  OpenAI-compatible APIs and the Anthropic API.

No runtime dependencies. Python 3.10+. Fully typed.

## Install

```bash
pip install gena-optimizer
```

## Quick start

```python
from gena_optimizer import AnthropicModel, Compactor, Pipeline, PromptHygiene

pipeline = Pipeline(
    PromptHygiene(),
    Compactor(AnthropicModel("claude-haiku-5-5"), trigger_tokens=50_000),
)

result = pipeline.run(messages)  # messages: list of {"role": ..., "content": ...}
print(result.tokens_before, "->", result.tokens_after)
send_to_your_model([m.to_dict() for m in result.messages])
```

Every optimizer has one method, `optimize(messages) -> list[Message]`. It accepts
`Message` objects or plain role/content dicts and never mutates its input.
`Pipeline.run` does the same and also reports token counts.

## Prompt hygiene

`PromptHygiene` applies text transforms to each message. The defaults are
`minify_json`, then `collapse_whitespace`. Their preservation guarantees depend
on the input format; they are not universally lossless for arbitrary text.

| Transform | What it does | Lossless | In defaults |
| --- | --- | --- | --- |
| `minify_json` | Removes JSON whitespace outside strings in documents and top-level triple-backtick `json` blocks | JSON tokens preserved | Yes |
| `collapse_whitespace` | Normalizes prose whitespace; preserves fences and Markdown hard breaks | Conditional | Yes |
| `strip_base64` | Replaces data URIs and long base64 runs with a placeholder | No | No |
| `dedupe_lines` | Collapses consecutive identical lines into `line [repeated Nx]` | No | No |
| `strip_html` | Reduces an HTML document to its visible text | No | No |
| `json_rows_to_csv` | Rewrites a JSON array of flat, same-shaped objects as CSV | Nearly (`null` becomes empty) | No |

`collapse_whitespace` preserves fenced blocks literally, including trailing
spaces, blank lines, fence lines, and their original line endings. A fence starts
with at least three backticks or tildes after optional spaces/tabs. It closes
only on the same marker, at least as long, followed by spaces/tabs only. Shorter
or mismatched markers and closing lines with other text remain content; an
unclosed fence protects everything through the end of the message. This is a
conservative fence scan, not a full Markdown parser (for example, blockquote
container prefixes are not recognized).

Outside fences, it converts CRLF/CR to LF, removes trailing spaces/tabs except
Markdown hard breaks (two or more trailing spaces on a nonblank line), reduces
runs of blank lines to one blank line, and removes outer blank lines. A newline
needed by a final hard break is retained. Indentation and spacing within lines
are kept. Immediately after a fence ending in CR, the first prose newline stays
CR when needed to avoid merging two line breaks into CRLF.

JSON minification is a separate transform: `collapse_whitespace` leaves even
fenced JSON unchanged, while `PromptHygiene()` still minifies valid top-level
triple-backtick `json` blocks. JSON examples inside other fences, invalid JSON,
and unclosed fences are left unchanged by `minify_json`. Supported JSON fences
have an unindented opening line and LF newlines; the `json` label is
case-insensitive. After strict JSON validation, it removes only spaces, tabs,
CR and LF outside strings. Number spellings (including long decimals, `1e400`,
`-0` and `1.2300`), duplicate keys, string whitespace and escape sequences are
kept literally. Nonstandard constants such as `NaN` and `Infinity` are left
unchanged rather than treated as valid JSON. JSON scalars are not minified.

Whitespace in unfenced code, indented code blocks, literals, tables, or other
formats may be significant. No programming-language heuristics protect it.
Omit `collapse_whitespace` for such messages, or disable all transforms for exact
text preservation:

```python
from gena_optimizer import PromptHygiene, collapse_whitespace, minify_json

PromptHygiene([minify_json])  # No prose whitespace normalization
PromptHygiene([collapse_whitespace])  # No JSON minification; all fences stay literal
PromptHygiene([])  # Keep all message text exactly as supplied
```

Compatibility: the default transform list and order are unchanged. Compared with
earlier releases, fenced content and hard breaks retain whitespace that used to
be removed, so token savings can be smaller. Nested JSON examples are no longer
minified.

Choose transforms explicitly, and limit them to certain roles if you wish:

```python
from gena_optimizer import (
    PromptHygiene,
    collapse_whitespace,
    dedupe_lines,
    json_rows_to_csv,
    strip_base64,
)

hygiene = PromptHygiene(
    [strip_base64, json_rows_to_csv, dedupe_lines, collapse_whitespace],
    roles={"user", "tool"},
)
clean = hygiene.optimize(messages)
```

A transform is any `Callable[[str], str]`, so your own are one function away:

```python
def drop_signature(text: str) -> str:
    return text.split("\n-- \n")[0]


PromptHygiene([drop_signature, collapse_whitespace])
```

Transforms are also plain functions you can call directly: `minify_json(text)`.

## Compaction

`Compactor` does nothing until the conversation exceeds `trigger_tokens`. Then it
summarizes every non-system message except the last `keep_recent`, and returns
`[system messages..., summary, recent messages...]`.

```python
from gena_optimizer import Compactor, OpenAICompatibleModel

compactor = Compactor(
    OpenAICompatibleModel("your-model-name"),
    trigger_tokens=100_000,
    keep_recent=6,
    verify=True,
)
messages = compactor.optimize(messages)
```

**On quality.** No summary is guaranteed lossless. `Compactor` is designed to lose
as little as a summary can:

- The default instructions favour completeness and list what must survive: goals,
  decisions, exact values, relevant code, current state, and open questions.
- Recent turns and system messages are kept word for word.
- `verify=True` adds a second call that lists what the summary missed and appends
  it. Only a reply equal to `NONE` after trimming and case normalization means
  no corrections; longer replies beginning with `NONE` are retained. It costs
  one more pass over the transcript.
- If the result is not smaller than the input, the original is returned.
- If the model explicitly reports truncation during summary or verification,
  the entire compaction is rejected and the original history is returned,
  without retrying.

Pass `instructions=...` to say what matters in your domain. Measure quality on
your own evaluation set before relying on it.

Limits to know: the older turns are summarized in one call, so they must fit the
summarizer's context window. Message content must be text. `summary_max_tokens`
must be positive and applies to both summarization and verification.

### Optional compaction diagnostics

`optimize()` continues to return `list[Message]`. Use `run()` when you also need
the outcome and sizes:

```python
result = compactor.run(messages)
print(result.status, result.reason, result.tokens_before, result.tokens_after)
messages = result.messages
```

`CompactionResult` has the same local size measures as `Pipeline.run()`
(`tokens_before`, `tokens_after`, `tokens_saved`, `ratio`), plus:

| Status | Reason | Returned messages |
| --- | --- | --- |
| `not_triggered` | `below_threshold` or `nothing_to_summarize` | Original |
| `accepted` | `smaller` | Summary plus preserved messages |
| `rejected` | `not_smaller` or `truncated_response` | Original |
| `error` | `model_error` or `compaction_error` | Original |

`run()` reports other declared `ModelError` and `CompactionError` failures with
`error_type` containing only the exception class name. `optimize()` still raises
these ordinary failures; unexpected exceptions propagate from both methods.
Each result is independent, and the library does not log prompts, response text
or exception messages. Returned `messages` still contain your conversation.
Sizes are local counter estimates, not provider usage, cost, or a quality score.

The built-in clients raise `TruncatedResponseError`, a `ModelError` subclass,
for OpenAI-compatible `finish_reason="length"` and Anthropic
`stop_reason="max_tokens"` or `"model_context_window_exceeded"`. Direct
`complete()` and `summarize()` calls propagate it instead of returning partial
text. `Compactor.optimize()` and `run()` catch this specific signal and preserve
the input, including when verification is cut off. See the provider references
for [OpenAI Chat Completions](https://developers.openai.com/api/reference/resources/chat)
and [Anthropic stop reasons](https://platform.claude.com/docs/en/build-with-claude/handling-stop-reasons).

Compatibility: public call signatures and the `ChatModel.complete() -> str`
protocol are unchanged. Explicit truncation now causes an exception from a
built-in client, and conservative fallback from Compactor. Missing or unknown
stop metadata keeps the previous valid-text behavior. A custom `ChatModel`
must raise `TruncatedResponseError` to signal truncation; plain strings carry
no reliable completion status. A normally completed summary can still omit or
alter facts, so this guard is not a losslessness guarantee.

## Models

`ChatModel` is a protocol with one method:

```python
def complete(self, messages: Sequence[Message], *, max_tokens: int = 1024) -> str: ...
```

Built-in clients use only the standard library:

```python
from gena_optimizer import AnthropicModel, OpenAICompatibleModel

AnthropicModel("claude-haiku-5-5")  # reads ANTHROPIC_API_KEY
OpenAICompatibleModel("your-model-name")  # reads OPENAI_API_KEY
OpenAICompatibleModel(  # any compatible server
    "local-model",
    base_url="http://localhost:11434/v1",
    max_tokens_field="max_tokens",
)
```

`OpenAICompatibleModel` works with any endpoint that speaks the Chat Completions
format. To use another SDK, wrap a function or write a small class:

```python
from gena_optimizer import CallableModel

model = CallableModel(lambda messages, max_tokens: my_client.chat(messages, max_tokens))
```

API failures raise `ModelError`. The clients do not retry; pass your own
`transport` function to add retries or custom HTTP behaviour.

## Token counting

Counts default to a rough estimate of four characters per token (an English rule
of thumb). For Cyrillic/CJK conversations without external dependencies, use the
calibrated script-aware presets (`yandex`, `gigachat`, `tpro`, `o200k`,
`deepseek`, `qwen`, `cl100k`, `conservative`), or pass any exact
`Callable[[str], int]`:

```python
from gena_optimizer import (
    Compactor,
    calibrated_script_counter,
    tiktoken_counter,  # pip install "gena-optimizer[tiktoken]"
)

Compactor(
    model,
    language_matched=True,  # auto-match RU/EN instructions, closing, and summary header
    token_counter=calibrated_script_counter("qwen"),
)
Compactor(model, token_counter=tiktoken_counter())
```

## Writing an optimizer

Subclass `Optimizer` and implement `_optimize`. It then works anywhere, including
inside a `Pipeline`:

```python
from gena_optimizer import Message, Optimizer


class SlidingWindow(Optimizer):
    def __init__(self, keep: int) -> None:
        self.keep = keep

    def _optimize(self, messages: list[Message]) -> list[Message]:
        system = [m for m in messages if m.role == "system"]
        rest = [m for m in messages if m.role != "system"]
        return [*system, *rest[-self.keep :]]
```

## Research Direction & Open Questions (Russian Context Compression)

Single-turn multilingual RAG pruning is already well-served by encoder models
such as `XProvence` and multilingual `LLMLingua-2`. The open research and
engineering gap targeted by `gena-optimizer` is **stateful, multi-turn Russian
context compaction** under real tokenizer fertility variance and modern
prefix-caching economics.

### Empirical motivation (verified offline & on 14 public tokenizers)

- **21× wider tokenizer variance on Russian than English (`benchmarks/fertility.py`):**
  across 14 production tokenizers on paired RU/EN dialogues, English token
  density stays within a **5.8%** band (`5.30–5.61 chars/token`), whereas
  Russian spans **2.25×** (`2.31 chars/token` on `cl100k_base`, `2.64` on
  `MiniMax-M3.1-Flash`, `3.22` on `Qwen3/2.5`, `3.60` on `DeepSeek-V3`, versus
  `4.78–4.80` on `GigaChat`/`T-pro-it-2.0` and `5.20` on `YandexGPT-5-Lite-8B`).
  Model-agnostic heuristics (`chars/4` or `o200k_base`) either over-trigger
  compaction on RU-adapted models or silently overflow/truncate on global models.
- **Prefix-caching economics (`benchmarks/economics.py`):** under 50–90%
  prefix-cache read discounts, naive same-model compaction on warm dialogues
  invalidates the cached prefix and requires **K* ≈ 48–87 subsequent turns**
  without re-compaction just to break even (and thrashing without
  `min_savings_ratio` hysteresis yields strongly negative ROI). Positive ROI
  concentrates in asymmetric *cheap compressor → flagship downstream* pairs,
  cold-cache/inter-session TTL workloads, and pre-cache pruning.

### Core Research Questions

1. **RQ1 (Fertility-driven truncation vs. language degradation):** Does the
   RU–EN factual retention gap observed in fixed-cap LLM compaction disappear
   once (a) relative provider-token budgets, (b) prompt language and explicit
   length targets, and (c) language-symmetric typography normalization (such as
   Russian guillemets `«...»`) are controlled?
2. **RQ2 (RU-adapted vs. global tokenizers & models):** How does the 2.25× spread
   in Russian tokenization density between global models (`Qwen`, `DeepSeek`,
   `MiniMax`) and Russian-adapted models (`YandexGPT-5-Lite`, `GigaChat3`,
   `T-pro`) alter truncation rates, factual retention, and compaction break-even
   point `K*`?
3. **RQ3 (Cache- and fertility-aware routing frontier):** Across warm-cache vs.
   cold-cache billing and multi-turn reuse, where is the exact quality–cost
   Pareto frontier comparing *warm-prefix retention*, *zero-API baselines*
   (`Sliding Window`, `Head+Tail`, `Observation Masking`), *multilingual
   extractive pruners* (`XProvence`, `LLMLingua-2 XLM-R`), and *asymmetric
   cheap-to-flagship compaction* with hysteresis?
4. **RQ4 (Multi-turn Russian rolling drift & abstention):** Over 5–10 successive
   compactions on realistic Russian multi-turn histories (4k–32k tokens), how do
   fact updates, negations/exceptions, exact identifiers, and unanswerable
   abstention degrade relative to full history and retrieval comparators?

### Roadmap

For the full Council-vetted 2027 execution plan, Decision Gates, blocking checklists,
and target venue schedule (**CODI & CRAC 2027**, April 25, 2027), see
[RESEARCH_PLAN.md](RESEARCH_PLAN.md).

- **Stage A (Completed — Core safety, 2-layer scorer, K* simulator):**
  explicit `TruncatedResponseError` fallback and `Compactor.run()` diagnostics,
  `script_aware_token_count`, `target_summary_tokens`, `COMPACT_RU_INSTRUCTIONS`,
  `min_savings_ratio` anti-thrashing guard, tool-pair and role-alternation
  safety, hygiene fixes (CRLF JSON, URL-safe base64 stripping, non-inflating
  line deduplication, JSON boolean CSV formatting), 2-layer evaluation passing
  all 7 scorer contrasts (`benchmarks/dataset.py`), and deterministic `K*`
  prefix-cache/fertility simulator (`benchmarks/economics.py`).
- **Stage B (Completed — 14-tokenizer audit & Gate 0 v2 3-model de-confounded
  evaluation, 1,080 live scenarios):**
  reproducible Cyrillic fertility benchmark (`benchmarks/fertility.py`) and
  full 3-family Gate 0 v2 evaluation (`benchmarks/gate0.py`, commit `c452c8e`)
  across `YandexGPT-5-Lite-8B` (with fixed chat template), `GigaChat3.1-10B-A1.8B`,
  and `Qwen3.5-9B`. Key verified findings:
  1. *Live template-free Cyrillic token premium* matches HF tokenization:
     `+5.1%` (`1.051×`) on `YandexGPT-5-Lite`, `+14.9%` (`1.149×`) on `GigaChat3.1`,
     and `+38.0%` (`1.380×`) on `Qwen3.5-9B` (also `1.38×` on uncensored summaries).
  2. *Model-dependent bidirectional prompt-language gravity*: English system
     directives (*"in the original language"*) still drifted Russian dialogues
     into English on `Qwen3.5-9B` (`14/14`, globally Holm-significant) and
     `GigaChat3.1` (`9/15`), while Russian prompts drifted English dialogues into
     Russian on `Qwen3.5-9B` (`8/14`) and `YandexGPT-5-Lite` (`6/15`).
     **Language-Matched Compaction** (`Compactor(..., language_matched=True)`)
     is the only tested policy achieving **0/30 (0%) cross-lingual drift across
     all 3 model families** at 100% acceptance.
  3. *Per-model counter calibration matters*: hardcoded global-BPE heuristics
     (`2.5 chars/tok` Cyrillic) over-estimate Russian tokens on RU-adapted
     `YandexGPT-5-Lite` (`5.2 chars/tok`) and falsely reject real token savings,
     motivating `calibrated_script_counter(preset)` and uncensored
     `CompactionResult.candidate_summary`.
- **Stage C (In Progress — 4k–16k multi-turn rolling benchmark v2):**
  24-session independent rolling benchmark (`benchmarks/stage_c.py`, `12 RU + 12 EN`
  disjoint from Gate 0, 15 diverse operational noise templates, 3 guaranteed sequential
  compactions across `yandex`/`gigachat`/`qwen`/`o200k`, balanced `tool_only` across
  R1–R3 breaking `observation_masking`/`head_tail`, `cross_turn_update` breaking
  query-time `bm25_select`, `num_ctx` silent-truncation guard, localized 1:1 RU/EN
  prompts, and calibrated counters), ready for live local & asymmetric
  (`GigaChat3.1 -> Qwen3.5-9B`) runs alongside open Russian benchmarks (`LIBRA Mini`,
  `OneRuler-ru`) and extractive pruners (`XProvence`, `LLMLingua-2`).
- **Stage D (Policy router & publication):**
  implement and validate a lightweight, dependency-free **cache- and
  fertility-aware compaction router** (`keep-cache` vs. `pre-cache prune/mask`
  vs. `asymmetric compact`) targeting **ACL/EMNLP Findings (Evaluation /
  Efficiency / Resources)** or **LREC** (with early community validation at
  **Dialogue / AINL**).

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md) for the PR checks and an isolated
installed-wheel smoke test. CI tests Python 3.10–3.13 and never publishes packages.
The [compression benchmark](benchmarks/README.md) validates synthetic data and
runs fake models offline by default; real model runs require explicit commands.

```bash
pip install -e ".[dev]"
pytest
ruff check . && ruff format --check .
mypy
python -m build && twine check dist/*
```

## License

MIT
