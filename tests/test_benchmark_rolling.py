import csv
import json
import re

import pytest

from gena_optimizer import CallableModel, ModelError, OpenAICompatibleModel


def test_rolling_keeps_prior_summary_and_corrections_but_does_not_restore_lost_fact():
    from benchmarks.rolling import run

    transcripts = []

    def summarize(messages, max_tokens):
        transcript = messages[-1].content
        transcripts.append(transcript)
        lines = re.findall(r"^[A-Z][^<\n]*: .+$", transcript, re.MULTILINE)
        if len(transcripts) == 2:
            lines = [line for line in lines if not line.startswith("Seal:")]
        return "\n".join(lines)

    rows = run(
        summarizer=CallableModel(summarize),
        downstream=CallableModel(lambda messages, max_tokens: "{}"),
        counter=len,
        trigger_tokens=1,
    )
    rolling = [row for row in rows if row["path"] == "rolling"]
    baseline = [row for row in rows if row["path"] == "full_history"]

    assert len(transcripts) == 5
    assert "SEAL-91" in transcripts[1]
    assert "12.75 kg from CERT-9" in transcripts[1]
    assert all("SEAL-91" not in text for text in transcripts[2:])
    assert rolling[0]["context_fact_recall"] == 1
    assert all(row["context_fact_recall"] < 1 for row in rolling[1:])
    assert all(row["context_fact_recall"] == 1 for row in baseline)
    assert all(row["status"] == "accepted" for row in rolling)
    for full, compact in zip(baseline, rolling, strict=True):
        assert compact["context"][-1] == full["context"][-1]
        assert compact["context"][-1]["role"] == "user"
        assert compact["context"][0] == full["context"][0]
        assert compact["context_before"] == compact["tokens_before"]
        assert compact["context_after"] == compact["tokens_after"]
        assert compact["tokens_after"] < compact["tokens_before"]
    assert "reference_answer" not in "\n".join(transcripts)


def test_rolling_counts_rejected_summaries_and_both_cumulative_paths():
    from benchmarks.rolling import run

    rows = run(
        summarizer=CallableModel(lambda messages, max_tokens: "oversized " * 10000),
        counter=len,
        trigger_tokens=1,
    )
    rolling = [row for row in rows if row["path"] == "rolling"]
    baseline = [row for row in rows if row["path"] == "full_history"]
    assert [row["status"] for row in rolling] == ["rejected"] * 5
    assert [row["reason"] for row in rolling] == ["not_smaller"] * 5
    assert rolling[-1]["cumulative"]["calls"] == 10
    assert baseline[-1]["cumulative"]["calls"] == 5
    assert rolling[-1]["cumulative"]["unknown_usage_calls"] == 10
    assert rolling[-1]["cumulative"]["usage"] is None
    assert rolling[-1]["cumulative"]["cost_usd"] is None
    assert all(row["calls"] == 2 for row in rolling)
    assert all(row["context_before"] == row["context_after"] for row in rolling)


def test_rolling_honors_threshold_and_requires_current_question_to_be_recent():
    from benchmarks.rolling import run

    def unexpected_summary(messages, max_tokens):
        pytest.fail("below-threshold conversation must not call summarizer")

    rows = run(summarizer=CallableModel(unexpected_summary), trigger_tokens=10**9)
    rolling = [row for row in rows if row["path"] == "rolling"]
    assert [row["status"] for row in rolling] == ["not_triggered"] * 5
    assert [row["reason"] for row in rolling] == ["below_threshold"] * 5
    assert rolling[-1]["cumulative"]["calls"] == 5
    with pytest.raises(ValueError, match="keep_recent"):
        run(keep_recent=0)


def test_rolling_records_failed_summary_and_retains_fallback_without_provider_error_text():
    from benchmarks.rolling import run

    def failing_summary(messages, max_tokens):
        raise ModelError("private provider diagnostic must not be logged")

    rows = run(summarizer=CallableModel(failing_summary))
    rolling = [row for row in rows if row["path"] == "rolling"]
    assert all(row["status"] == "error" for row in rolling)
    assert all(row["reason"] == "model_error" for row in rolling)
    assert all(row["error_type"] == "ModelError" for row in rolling)
    assert all(row["context_before"] == row["context_after"] for row in rolling)
    assert rolling[-1]["cumulative"]["calls"] == 10
    assert "private provider diagnostic" not in json.dumps(rows)


def test_rolling_preserves_provider_usage_and_cost_for_rejected_summaries():
    from benchmarks.metering import MeteredModel, UsageTransport
    from benchmarks.rolling import run

    def model(reply):
        def transport(*args):
            return {
                "choices": [{"message": {"content": reply}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }

        usage = UsageTransport("openai", transport=transport)
        return MeteredModel(
            OpenAICompatibleModel("local-fake", api_key="local-test", transport=usage),
            name="local-fake",
            counter=len,
            transport=usage,
            prices={"input_per_million": 1, "output_per_million": 2},
        )

    rows = run(summarizer=model("oversized " * 10000), downstream=model("{}"), counter=len)
    rolling = [row for row in rows if row["path"] == "rolling"]
    baseline = [row for row in rows if row["path"] == "full_history"]
    assert all(row["status"] == "rejected" for row in rolling)
    assert rolling[-1]["cumulative"]["usage"]["input_tokens"] == 100
    assert baseline[-1]["cumulative"]["usage"]["input_tokens"] == 50
    assert rolling[-1]["cumulative"]["cost_usd"] == pytest.approx(0.0002)
    assert baseline[-1]["cumulative"]["cost_usd"] == pytest.approx(0.0001)


def test_offline_rolling_cli_writes_complete_five_stage_artifacts(tmp_path, monkeypatch):
    from benchmarks.rolling import main

    def no_network(*args, **kwargs):
        pytest.fail("offline rolling smoke must not access network")

    monkeypatch.setattr("urllib.request.urlopen", no_network)
    main(["--output", str(tmp_path)])

    rows = [json.loads(line) for line in (tmp_path / "results.jsonl").read_text().splitlines()]
    assert len(rows) == 10
    with (tmp_path / "results.csv").open() as handle:
        assert len(list(csv.DictReader(handle))) == 10
    assert {row["stage"] for row in rows} == {1, 2, 3, 4, 5}
    assert not any(row["correct"] for row in rows)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["full_history"]["calls"] == 5
    assert summary["rolling"]["calls"] == 10
    assert summary["rolling"]["cost_usd"] is None
    assert "no model-quality" in (tmp_path / "report.md").read_text().lower()
