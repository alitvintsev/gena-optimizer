"""Versioned paper-table aggregator reading directly from saved results.jsonl files.

Replaces ad-hoc external audit scripts so every paper table, LaTeX macro, and CSV
is deterministically derived from committed/archived JSONL artifacts with:
- model-safe baseline pairing (never clobbering across pooled models),
- StrictGold + observation_masking_sufficient EffCtx / EffSem metrics,
- prose-only cross-lingual drift detection (stripping code/JSON/URLs/key=val)
  plus explicit truncation-censoring denominators.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
from pathlib import Path
from typing import Any

from gena_optimizer.compaction import _strip_technical_ascii

from .stage_c import STAGE_C_ALL_MODES, summarize_stage_c

_CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_TECH_IDENT_RE = re.compile(
    r"\b(?:[A-Za-z]+_[A-Za-z0-9_]+|[A-Za-z0-9]+-[A-Za-z0-9-]+|"
    r"[A-Z][A-Z0-9_]{1,}|p\d{2}|[A-Za-z]+(?=\s+\d))\b"
)
_EN_PROSE_STOP_RE = re.compile(
    r"\b(?:the|is|are|was|were|have|has|had|with|from|for|that|this|which|their|"
    r"there|been|will|would|should|could|into|about|between|during|without|because|"
    r"however|therefore|summary|conversation|discussion|previous|current|updated|"
    r"confirmed|remains|changed|replaced|forbidden|allowed|agreed|measured|checked|"
    r"restored|limited|reserved|project|team|rooms|meeting|system|failed|due)\b",
    re.IGNORECASE,
)


def _count_scripts(text: str) -> tuple[int, int]:
    return len(_CYRILLIC_RE.findall(text)), len(_LATIN_RE.findall(text))


def is_prose_english_drift(text: str, *, min_latin: int = 20, min_en_stops: int = 3) -> bool:
    """Return True only when natural-language prose (excluding tech ASCII) drifts to EN."""
    cleaned = _TECH_IDENT_RE.sub(" ", _strip_technical_ascii(text))
    cyr, lat = _count_scripts(cleaned)
    en_stops = len(_EN_PROSE_STOP_RE.findall(cleaned))
    return lat >= min_latin and lat > cyr and en_stops >= min_en_stops


def analyze_summary_drift(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Measure raw-ASCII vs prose-only EN drift on RU summaries and censoring counts."""
    out: dict[str, dict[str, int]] = {}
    for row in rows:
        if row.get("language") != "ru":
            continue
        mode = str(row["mode"])
        stats = out.setdefault(
            mode,
            {
                "accepted_summaries": 0,
                "raw_latin_dominant": 0,
                "prose_drift": 0,
                "truncated_calls": 0,
                "truncated_with_partial": 0,
                "truncated_censored": 0,
                "truncated_prose_drift": 0,
            },
        )
        # Inspect accepted round summaries (falling back to active_summary_text).
        seen_texts: list[str] = []
        for tr in row.get("round_traces", []):
            txt = tr.get("round_summary_text")
            if (
                isinstance(txt, str)
                and txt.strip()
                and tr.get("compaction_status") == "accepted"
                and tr.get("compaction_reason") != "observation_masking_sufficient"
            ):
                seen_texts.append(txt)
        if not seen_texts and isinstance(row.get("active_summary_text"), str):
            active_txt = row["active_summary_text"]
            if active_txt.strip():
                seen_texts.append(active_txt)

        for txt in seen_texts:
            stats["accepted_summaries"] += 1
            cyr_raw, lat_raw = _count_scripts(txt)
            if lat_raw > cyr_raw:
                stats["raw_latin_dominant"] += 1
            if is_prose_english_drift(txt):
                stats["prose_drift"] += 1

        # Track truncation censoring separately from prose drift on partial summaries.
        cand_trunc = [
            c
            for c in row.get("candidate_summaries", [])
            if c.get("reason") == "truncated_response" and isinstance(c.get("text"), str)
        ]
        total_trunc = sum(
            1 for rsn in row.get("compaction_reasons", []) if rsn == "truncated_response"
        )
        stats["truncated_calls"] += total_trunc
        stats["truncated_with_partial"] += len(cand_trunc)
        stats["truncated_censored"] += max(0, total_trunc - len(cand_trunc))
        for cand in cand_trunc:
            if is_prose_english_drift(cand["text"]):
                stats["truncated_prose_drift"] += 1
    return out


def load_tagged_jsonl(model_label: str, path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        row["_model"] = model_label
        rows.append(row)
    return rows


def aggregate_run_specs(specs: list[tuple[str, Path]]) -> dict[str, Any]:
    """Aggregate per-model and macro-averaged Stage C tables from (model_label, jsonl) pairs."""
    per_model: dict[str, dict[str, Any]] = {}
    per_model_drift: dict[str, dict[str, dict[str, int]]] = {}
    all_rows: list[dict[str, Any]] = []

    for label, path in specs:
        rows = load_tagged_jsonl(label, path)
        all_rows.extend(rows)
        per_model[label] = summarize_stage_c(rows)["by_mode_language"]
        per_model_drift[label] = analyze_summary_drift(rows)

    pooled_summary = summarize_stage_c(all_rows)["by_mode_language"]
    pooled_drift = analyze_summary_drift(all_rows)

    # Compute exact macro-averages across models for every (mode/lang) present in all models.
    all_keys = sorted(
        pooled_summary.keys(),
        key=lambda k: (STAGE_C_ALL_MODES.index(k.split("/")[0]), k.split("/")[1]),
    )
    metric_keys = (
        "final_ctx_recall_ans",
        "eff_comp_ctx_recall",
        "final_sem_acc_ans",
        "eff_comp_sem_acc",
        "abstention_accuracy",
        "context_unassigned_recall",
        "eff_comp_unassigned_recall",
        "truncation_rejection_rate",
        "truncation_per_total_round",
        "local_saved_ratio",
        "downstream_real_saved_ratio",
        "mean_session_real_saved_ratio",
        "net_input_saved_ratio",
        "mean_session_net_input_saved_ratio",
        "final_round_real_saved_ratio",
        "final_round_net_input_saved_ratio",
    )
    macro: dict[str, dict[str, Any]] = {}
    for key in all_keys:
        model_cells = [per_model[lbl][key] for lbl, _ in specs if key in per_model[lbl]]
        entry: dict[str, Any] = {
            "models_n": len(model_cells),
            "total_n": sum(c["n"] for c in model_cells),
            "total_errors": sum(c["errors"] for c in model_cells),
            "total_forb_ans": sum(c["total_forbidden_all_ans"] for c in model_cells),
            "total_comp_trig": sum(c["compactions_triggered"] for c in model_cells),
            "total_comp_acc": sum(c["compactions_accepted"] for c in model_cells),
            "total_comp_rej": sum(c["compactions_rejected"] for c in model_cells),
            "total_mask_suf": sum(c["mask_sufficient_rounds"] for c in model_cells),
        }
        for mk in metric_keys:
            vals = [float(c[mk]) for c in model_cells if c.get(mk) is not None]
            entry[mk] = (sum(vals) / len(vals)) if vals else None
        # Count positive mean_session_net_input_saved_ratio cells across models.
        pos_net = sum(
            1
            for c in model_cells
            if c.get("mean_session_net_input_saved_ratio") is not None
            and float(c["mean_session_net_input_saved_ratio"]) > 0.0
        )
        entry["positive_mean_net_in_models"] = pos_net
        macro[key] = entry

    return {
        "models": [lbl for lbl, _ in specs],
        "per_model": per_model,
        "macro_by_mode_language": macro,
        "pooled_by_mode_language": pooled_summary,
        "drift_per_model": per_model_drift,
        "drift_pooled": pooled_drift,
    }


def _pct(val: float | None) -> str:
    return "—" if val is None else f"{val:.1%}"


def format_markdown(agg: dict[str, Any]) -> str:
    lines = [
        "# Paper Tables (Deterministic JSONL Aggregation, StrictGold EffComp)",
        "",
        f"Models: {', '.join(agg['models'])}",
        "",
        "## 1. Macro-Averaged Across Models",
        "",
        "| Mode / Lang | N | EffCtx | EffSem | Ctx(ITT) | SemAcc | Abst | UnasCtx | "
        "Forb(ans) | Trig/Acc/Rej(+MaskSuf) | TrRej | LocSav | RealSav | MeanNetIn | R3RealSav |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | "
        "---: | ---: | ---: | ---: | ---: |",
    ]
    for key, m in agg["macro_by_mode_language"].items():
        trig = (
            f"{m['total_comp_trig']}/{m['total_comp_acc']}/{m['total_comp_rej']}"
            f"(+{m['total_mask_suf']})"
        )
        lines.append(
            f"| {key} | {m['total_n']} | {_pct(m['eff_comp_ctx_recall'])} | "
            f"{_pct(m['eff_comp_sem_acc'])} | {_pct(m['final_ctx_recall_ans'])} | "
            f"{_pct(m['final_sem_acc_ans'])} | {_pct(m['abstention_accuracy'])} | "
            f"{_pct(m['context_unassigned_recall'])} | {m['total_forb_ans']} | {trig} | "
            f"{_pct(m['truncation_rejection_rate'])} | {_pct(m['local_saved_ratio'])} | "
            f"{_pct(m['downstream_real_saved_ratio'])} | "
            f"{_pct(m['mean_session_net_input_saved_ratio'])} | "
            f"{_pct(m['final_round_real_saved_ratio'])} |"
        )

    lines += [
        "",
        "## 2. Per-Model Breakdown",
        "",
        "| Model | Mode / Lang | n | EffCtx | EffSem | Ctx(ITT) | SemAcc | UnasCtx | "
        "Forb(ans) | Trig/Acc/Rej(+Mask) | LocSav | RealSav | MeanNetIn | R3NetIn |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | "
        "---: | ---: | ---: | ---: |",
    ]
    for model_lbl in agg["models"]:
        for key, c in agg["per_model"][model_lbl].items():
            trig = (
                f"{c['compactions_triggered']}/{c['compactions_accepted']}/"
                f"{c['compactions_rejected']}(+{c['mask_sufficient_rounds']})"
            )
            lines.append(
                f"| {model_lbl} | {key} | {c['n']} | {_pct(c['eff_comp_ctx_recall'])} | "
                f"{_pct(c['eff_comp_sem_acc'])} | {_pct(c['final_ctx_recall_ans'])} | "
                f"{_pct(c['final_sem_acc_ans'])} | {_pct(c['context_unassigned_recall'])} | "
                f"{c['total_forbidden_all_ans']} | {trig} | {_pct(c['local_saved_ratio'])} | "
                f"{_pct(c['downstream_real_saved_ratio'])} | "
                f"{_pct(c['mean_session_net_input_saved_ratio'])} | "
                f"{_pct(c['final_round_net_input_saved_ratio'])} |"
            )

    if agg["drift_pooled"]:
        lines += [
            "",
            "## 3. Russian Summary Drift & Truncation Censoring Audit",
            "",
            "| Mode (RU) | Accepted | Raw Latin>Cyr | Prose EN Drift | Truncated | "
            "With Partial | Censored (None) | Partial Prose Drift |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for mode, d in sorted(agg["drift_pooled"].items()):
            lines.append(
                f"| {mode} | {d['accepted_summaries']} | {d['raw_latin_dominant']} | "
                f"{d['prose_drift']} | {d['truncated_calls']} | {d['truncated_with_partial']} | "
                f"{d['truncated_censored']} | {d['truncated_prose_drift']} |"
            )
    return "\n".join(lines) + "\n"


def _latex_cmd_name(text: str) -> str:
    tokens = re.findall(r"[A-Za-z]+", text)
    return "".join(t.capitalize() for t in tokens)


def format_latex_macros(agg: dict[str, Any]) -> str:
    lines = ["% Auto-generated by benchmarks/paper_tables.py — do not hand-edit"]
    for key, m in agg["macro_by_mode_language"].items():
        prefix = f"Macro{_latex_cmd_name(key)}"
        for field, suffix in (
            ("eff_comp_ctx_recall", "EffCtx"),
            ("eff_comp_sem_acc", "EffSem"),
            ("final_ctx_recall_ans", "CtxItt"),
            ("final_sem_acc_ans", "SemAcc"),
            ("local_saved_ratio", "LocSav"),
            ("mean_session_net_input_saved_ratio", "MeanNetIn"),
        ):
            val = m.get(field)
            rendered = "--" if val is None else f"{val * 100:.1f}\\%"
            lines.append(f"\\newcommand{{\\{prefix}{suffix}}}{{{rendered}}}")
    return "\n".join(lines) + "\n"


def format_csv(agg: dict[str, Any]) -> str:
    buf = io.StringIO()
    fields = [
        "model",
        "mode",
        "language",
        "n",
        "errors",
        "eff_comp_ctx_recall",
        "eff_comp_sem_acc",
        "final_ctx_recall_ans",
        "final_sem_acc_ans",
        "abstention_accuracy",
        "context_unassigned_recall",
        "total_forbidden_all_ans",
        "compactions_triggered",
        "compactions_accepted",
        "compactions_rejected",
        "mask_sufficient_rounds",
        "truncation_rejection_rate",
        "local_saved_ratio",
        "downstream_real_saved_ratio",
        "mean_session_net_input_saved_ratio",
        "final_round_real_saved_ratio",
        "final_round_net_input_saved_ratio",
    ]
    writer = csv.DictWriter(buf, fieldnames=fields)
    writer.writeheader()
    for model_lbl in agg["models"]:
        for key, c in agg["per_model"][model_lbl].items():
            mode, lang = key.split("/", 1)
            writer.writerow(
                {
                    "model": model_lbl,
                    "mode": mode,
                    "language": lang,
                    **{k: c.get(k) for k in fields[3:]},
                }
            )
    return buf.getvalue()


def _parse_spec(spec: str) -> tuple[str, Path]:
    if "=" in spec:
        label, raw_path = spec.split("=", 1)
        path = Path(raw_path)
    else:
        path = Path(spec)
        label = path.parent.name if path.is_file() else path.name
    if path.is_dir():
        path = path / "results.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"results.jsonl not found: {path}")
    return label, path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "runs",
        nargs="+",
        help="Run specs as 'label=path/to/results.jsonl' or run directory paths",
    )
    parser.add_argument(
        "--format", choices=("markdown", "json", "latex", "csv"), default="markdown"
    )
    args = parser.parse_args(argv)
    specs = [_parse_spec(s) for s in args.runs]
    agg = aggregate_run_specs(specs)
    if args.format == "json":
        print(json.dumps(agg, ensure_ascii=False, indent=2))
    elif args.format == "latex":
        print(format_latex_macros(agg), end="")
    elif args.format == "csv":
        print(format_csv(agg), end="")
    else:
        print(format_markdown(agg), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
