"""Five-stage offline smoke for repeated conversation compaction, not model quality."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

from gena_optimizer import CallableModel, Compactor, Message, ModelError
from gena_optimizer.models import ChatModel
from gena_optimizer.tokens import TokenCounter, approximate_token_count, count_message_tokens

from .dataset import evaluate
from .metering import MeteredModel, aggregate_records
from .run import ANSWER_INSTRUCTIONS


def _turn(text):
    return [
        Message("user", text),
        Message(
            "assistant",
            "Acknowledged. "
            + "The team discussed the meeting room layout and the wording of the agenda. " * 8,
        ),
    ]


# Inputs are separate from annotations. Later stages append actual new turns;
# they never reintroduce the earlier full history into the rolling path.
STAGES = (
    (
        _turn(
            "Shipment: SHP-204.\nSeal: SEAL-91.\nMass: 12.50 kg from LAB-7.\n"
            "Maximum temperature: 4 °C from SPEC-4.\nAir rule: prohibited except EX-2.\n"
            "Calibration: done.\nPackaging: pending."
        ),
        "Return shipment, seal, mass_source, max_temp, air_rule, calibration and packaging.",
    ),
    (
        _turn(
            "Correction: the previous mass from LAB-7 is superseded.\nMass: 12.75 kg from CERT-9."
        ),
        "Return shipment, seal, mass_source, max_temp, air_rule, calibration and packaging.",
    ),
    (
        _turn("Deadline: 2027-02-18T16:00Z."),
        "Return shipment, seal, mass_source, max_temp, air_rule, calibration, packaging "
        "and deadline.",
    ),
    (
        _turn("Packaging: done.\nDispatch: pending. The dispatch task is not completed."),
        "Return shipment, seal, mass_source, max_temp, air_rule, calibration, packaging, "
        "deadline and dispatch.",
    ),
    (
        _turn(
            "Correction: SPEC-4 is superseded by TEMP-6.\n"
            "Maximum temperature: 3 °C from TEMP-6.\nVolume: 31 L for SHP-204.\n"
            "Other shipment: SHP-205 has seal SEAL-92 and volume 45 L; do not merge the records."
        ),
        "For SHP-204 return shipment, seal, mass_source, max_temp, air_rule, calibration, "
        "packaging, deadline, dispatch and volume.",
    ),
)


def _label(reference, forbidden):
    return {
        "reference_answer": reference,
        "required_facts": [
            {"field": field, "value": value, "context_pattern": re.escape(value)}
            for field, value in reference.items()
        ],
        "forbidden_claims": [{"field": field, "value": value} for field, value in forbidden],
    }


# Gold values are used only after model calls, never by the offline models.
_INITIAL = {
    "shipment": "SHP-204",
    "seal": "SEAL-91",
    "mass_source": "12.50 kg from LAB-7",
    "max_temp": "4 °C from SPEC-4",
    "air_rule": "prohibited except EX-2",
    "calibration": "done",
    "packaging": "pending",
}
_CORRECTED = {**_INITIAL, "mass_source": "12.75 kg from CERT-9"}
_DEADLINE = {**_CORRECTED, "deadline": "2027-02-18T16:00Z"}
_PACKED = {**_DEADLINE, "packaging": "done", "dispatch": "pending"}
LABELS = (
    _label(_INITIAL, [("air_rule", "permitted"), ("calibration", "pending")]),
    _label(_CORRECTED, [("mass_source", "12.50 kg from LAB-7")]),
    _label(_DEADLINE, [("mass_source", "12.50 kg from LAB-7")]),
    _label(_PACKED, [("packaging", "pending"), ("dispatch", "done")]),
    _label(
        {**_PACKED, "max_temp": "3 °C from TEMP-6", "volume": "31 L for SHP-204"},
        [("max_temp", "4 °C from SPEC-4"), ("seal", "SEAL-92"), ("volume", "45 L for SHP-204")],
    ),
)


def _meter(model, counter, name, reply):
    if isinstance(model, MeteredModel):
        if model.counter is not counter:
            raise ValueError("injected MeteredModel must use the shared counter")
        return model
    return MeteredModel(
        model if model is not None else CallableModel(lambda messages, max_tokens: reply),
        name=name if model is None else type(model).__name__,
        counter=counter,
    )


def run(
    *,
    summarizer: ChatModel | None = None,
    downstream: ChatModel | None = None,
    counter: TokenCounter = approximate_token_count,
    trigger_tokens: int = 1,
    keep_recent: int = 1,
    summary_max_tokens: int = 256,
    answer_max_tokens: int = 512,
    output: Path | None = None,
) -> list[dict]:
    """Run both paths; injected models may be metered to retain provider usage/prices."""
    if keep_recent < 1:
        raise ValueError("keep_recent must retain the current question (at least 1)")
    if answer_max_tokens <= 0:
        raise ValueError("answer_max_tokens must be positive")
    summary = _meter(summarizer, counter, "offline-summary", "Offline summary; no quality claims.")
    answerer = _meter(downstream, counter, "offline-answer", "{}")
    compactor = Compactor(
        summary,
        trigger_tokens=trigger_tokens,
        keep_recent=keep_recent,
        summary_max_tokens=summary_max_tokens,
        token_counter=counter,
    )
    states = {
        path: [Message("system", ANSWER_INSTRUCTIONS)] for path in ("full_history", "rolling")
    }
    cumulative = {path: [] for path in states}
    rows = []
    for stage, ((turns, question), label) in enumerate(zip(STAGES, LABELS, strict=True), 1):
        for path in states:
            messages = [*states[path], *turns, Message("user", question)]
            before = count_message_tokens(messages, counter)
            summary_start = len(summary.records)
            result = compactor.run(messages) if path == "rolling" else None
            context = result.messages if result is not None else messages
            records = [dict(record, stage="summary") for record in summary.records[summary_start:]]
            answer_start = len(answerer.records)
            answer, answer_error = "", None
            try:
                answer = answerer.complete(context, max_tokens=answer_max_tokens)
            except ModelError as exc:
                answer_error = type(exc).__name__
            records += [dict(record, stage="answer") for record in answerer.records[answer_start:]]
            cumulative[path].extend(records)
            states[path] = [*context, *([Message("assistant", answer)] if answer else [])]
            rows.append(
                {
                    "stage": stage,
                    "path": path,
                    "status": result.status if result is not None else "not_applicable",
                    "reason": result.reason if result is not None else "full_history",
                    "error_type": result.error_type if result is not None else None,
                    "answer_error_type": answer_error,
                    "context_before": before,
                    "context_after": count_message_tokens(context, counter),
                    "tokens_before": result.tokens_before if result is not None else before,
                    "tokens_after": result.tokens_after if result is not None else before,
                    "answer": answer,
                    "reference_answer": label["reference_answer"],
                    "context": [message.to_dict() for message in context],
                    "call_records": records,
                    **evaluate(answer, label, context),
                    **aggregate_records(records),
                    "cumulative": aggregate_records(cumulative[path]),
                }
            )
    if output is not None:
        _save(
            Path(output),
            rows,
            {
                "dataset": "rolling-shipment-v1",
                "stages": len(STAGES),
                "counter": getattr(counter, "__qualname__", type(counter).__name__),
                "trigger_tokens": trigger_tokens,
                "keep_recent": keep_recent,
                "summary_max_tokens": summary_max_tokens,
                "answer_max_tokens": answer_max_tokens,
            },
        )
    return rows


def _save(output, rows, settings):
    output.mkdir(parents=True, exist_ok=True)
    (output / "results.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    with (output / "results.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(
            {
                key: json.dumps(value, ensure_ascii=False)
                if isinstance(value, (dict, list))
                else value
                for key, value in row.items()
            }
            for row in rows
        )
    totals = {"settings": settings}
    lines = [
        "# Repeated-compaction smoke",
        "",
        "Offline fake models support no model-quality conclusions. Injected models require "
        "separate interpretation. Context recall is only a lexical proxy; forbidden claims "
        "are exact annotated answer checks. Unknown usage/cost remains unknown.",
        "",
        "| Path | Calls | Correct | Context recall | Statuses | Cost USD |",
        "| --- | ---: | ---: | ---: | --- | ---: |",
    ]
    for path in ("full_history", "rolling"):
        selected = [row for row in rows if row["path"] == path]
        totals[path] = {
            **selected[-1]["cumulative"],
            "correct": sum(row["correct"] for row in selected),
            "context_fact_recall": (
                sum(row["context_fact_recall"] for row in selected) / len(selected)
            ),
            "required_fact_recall": (
                sum(row["required_fact_recall"] for row in selected) / len(selected)
            ),
            "statuses": dict(Counter(row["status"] for row in selected)),
        }
        total = totals[path]
        lines.append(
            f"| {path} | {total['calls']} | {total['correct']}/{len(selected)} | "
            f"{total['context_fact_recall']:.3f} | {total['statuses']} | "
            f"{total['cost_usd']} |"
        )
    lines += [
        "",
        f"Shared counter/settings: `{json.dumps(settings)}`.",
        "",
        "| Stage/path | Status/reason | Size before/after | Context/answer recall | "
        "Forbidden | Correct | Calls | Latency s | Cost USD |",
        "| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['stage']}/{row['path']} | {row['status']}/{row['reason']} | "
            f"{row['context_before']}/{row['context_after']} | "
            f"{row['context_fact_recall']:.3f}/{row['required_fact_recall']:.3f} | "
            f"{row['forbidden_claims']} | {row['correct']} | {row['calls']} | "
            f"{row['latency_seconds']:.4f} | {row['cost_usd']} |"
        )
    (output / "summary.json").write_text(
        json.dumps(totals, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/rolling"))
    args = parser.parse_args(argv)
    run(output=args.output)
    print(f"Offline rolling smoke: 5 stages, no model-quality claims; artifacts: {args.output}")


if __name__ == "__main__":
    main()
