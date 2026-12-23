import copy
from dataclasses import FrozenInstanceError

import pytest

from gena_optimizer import CallableModel, CompactionError, Compactor, Message, ModelError
from gena_optimizer.models import OpenAICompatibleModel


def history():
    return [
        Message("system", "Copy exact values from the conversation."),
        Message("user", "Thickness: 0,75 мм; width: 1,20 м; box mass: 12,50 кг."),
        Message("assistant", "Unrelated seminar planning. " * 150),
        Message("user", "Give the three original measurements."),
    ]


def test_explicitly_truncated_summary_cannot_replace_exact_measurements():
    def transport(*args):
        return {
            "choices": [
                {
                    "finish_reason": "length",
                    "message": {"content": "Seminar planning.\n\n## entity:"},
                }
            ]
        }

    model = OpenAICompatibleModel("fake", transport=transport)
    original = history()
    result = Compactor(model, trigger_tokens=1, keep_recent=1).optimize(original)
    assert result == original
    assert "0,75 мм" in result[1].content
    assert "1,20 м" in result[1].content
    assert "12,50 кг" in result[1].content


@pytest.mark.parametrize("verification", [False, True])
def test_truncation_in_either_stage_rejects_the_entire_compaction(verification):
    from gena_optimizer.errors import TruncatedResponseError

    calls = []

    def complete(messages, max_tokens):
        calls.append(messages)
        if not verification or len(calls) == 2:
            raise TruncatedResponseError("partial response")
        return "Measurements are 0,75 мм; 1,20 м; 12,50 кг."

    compactor = Compactor(CallableModel(complete), trigger_tokens=1, keep_recent=1, verify=True)
    assert compactor.optimize(history()) == history()
    assert len(calls) == (2 if verification else 1)


@pytest.mark.parametrize(
    "trigger,keep,reply,status,reason",
    [
        (100000, 1, "summary", "not_triggered", "below_threshold"),
        (1, 20, "summary", "not_triggered", "nothing_to_summarize"),
        (1, 1, "Measurements: 0,75 мм; 1,20 м; 12,50 кг.", "accepted", "smaller"),
        (1, 1, "long " * 10000, "rejected", "not_smaller"),
    ],
)
def test_run_reports_per_call_status_and_sizes(trigger, keep, reply, status, reason):
    from gena_optimizer import CompactionResult, count_message_tokens

    calls = []

    def complete(messages, max_tokens):
        calls.append(messages)
        return reply

    original = history()
    untouched = copy.deepcopy(original)
    compactor = Compactor(
        CallableModel(complete), trigger_tokens=trigger, keep_recent=keep, token_counter=len
    )
    report = compactor.run(m.to_dict() for m in original)
    assert isinstance(report, CompactionResult)
    assert report.status == status
    assert report.reason == reason
    assert report.error_type is None
    assert report.tokens_before == count_message_tokens(original, len)
    assert report.tokens_after == count_message_tokens(report.messages, len)
    assert report.tokens_saved == report.tokens_before - report.tokens_after
    assert report.ratio == report.tokens_after / report.tokens_before
    assert original == untouched
    assert report.messages[-1] == original[-1]
    assert len(calls) == (0 if status == "not_triggered" else 1)
    if status != "accepted":
        assert report.messages == original
    with pytest.raises(FrozenInstanceError):
        report.status = "accepted"


def test_run_handles_empty_history_without_a_model_call():
    def fail(messages, max_tokens):
        raise AssertionError("must not call the model")

    result = Compactor(CallableModel(fail), token_counter=len).run([])
    assert result.messages == []
    assert result.status == "not_triggered"
    assert result.tokens_before == result.tokens_after == result.tokens_saved == 0
    assert result.ratio == 1


def test_run_reports_truncation_and_direct_summarize_still_raises():
    from gena_optimizer import TruncatedResponseError

    def fail(messages, max_tokens):
        raise TruncatedResponseError("private partial content")

    compactor = Compactor(CallableModel(fail), trigger_tokens=1, keep_recent=1)
    result = compactor.run(history())
    assert result.messages == history()
    assert result.status == "rejected"
    assert result.reason == "truncated_response"
    assert result.error_type == "TruncatedResponseError"
    with pytest.raises(TruncatedResponseError):
        compactor.summarize(history())


@pytest.mark.parametrize(
    "failure,reason",
    [
        (ModelError("Bearer private-key; private provider response"), "model_error"),
        (CompactionError("private transcript"), "compaction_error"),
    ],
)
def test_diagnostic_errors_keep_input_without_logging_or_changing_optimize(
    failure,
    reason,
    capsys,
    caplog,
):
    def fail(messages, max_tokens):
        raise failure

    compactor = Compactor(CallableModel(fail), trigger_tokens=1, keep_recent=1)
    result = compactor.run(history())
    assert result.messages == history()
    assert result.status == "error"
    assert result.reason == reason
    assert result.error_type == type(failure).__name__
    assert result.tokens_before == result.tokens_after
    assert "private" not in result.reason
    assert capsys.readouterr() == ("", "")
    assert caplog.records == []
    with pytest.raises(type(failure)) as caught:
        compactor.optimize(history())
    assert caught.value is failure


def test_unexpected_programming_errors_are_not_converted_to_model_failures():
    def fail(messages, max_tokens):
        raise TypeError("unexpected model implementation bug")

    compactor = Compactor(CallableModel(fail), trigger_tokens=1, keep_recent=1)
    with pytest.raises(TypeError):
        compactor.run(history())


def test_empty_summary_is_reported_as_a_compaction_error():
    compactor = Compactor(CallableModel(lambda m, n: "  "), trigger_tokens=1, keep_recent=1)
    result = compactor.run(history())
    assert result.status == "error"
    assert result.reason == "compaction_error"
    assert result.error_type == "CompactionError"


def test_diagnostics_do_not_reuse_a_previous_success():
    replies = iter(["short summary", ModelError("failed")])

    def complete(messages, max_tokens):
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return reply

    compactor = Compactor(CallableModel(complete), trigger_tokens=1, keep_recent=1)
    assert compactor.run(history()).status == "accepted"
    failed = compactor.run(history())
    assert failed.status == "error"
    assert failed.messages == history()
