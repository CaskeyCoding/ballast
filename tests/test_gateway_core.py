"""GW-1/13/14: hook ordering, short-circuit, modify, typed fallbacks, audit trail."""

from __future__ import annotations

import pytest

from ballast.core.trace import Decision, Trace
from ballast.gateway.gateway import AuditEntry, Gateway, GatewayResponse
from ballast.gateway.types import Answer, HookResult, Request


def _handler(q: str, correction: str | None = None) -> Answer:
    return Answer(text=f"answer to: {q}", citations=[])


class _BlockWord:
    name = "block-word"

    def __init__(self, word: str) -> None:
        self.word = word

    def check(self, request: Request) -> HookResult:
        if self.word in request.question:
            return HookResult.block("block-word", f"contains {self.word!r}")
        return HookResult.allow()


class _Redact:
    name = "redact"

    def check(self, request: Request) -> HookResult:
        cleaned = request.question.replace("secret", "[REDACTED]")
        if cleaned != request.question:
            return HookResult.modify_request(Request(cleaned), "redact", "masked a term")
        return HookResult.allow()


class _Upper:
    name = "uppercase"

    def check(self, request: Request, answer: Answer) -> HookResult:
        return HookResult.modify_answer(Answer(answer.text.upper(), answer.citations), "up", "")


def test_passthrough_when_no_hooks() -> None:
    resp = Gateway(_handler).process("hello")
    assert resp.answer.text == "answer to: hello"
    assert resp.blocked is False


def test_pre_hook_blocks_and_short_circuits() -> None:
    resp = Gateway(_handler, pre_hooks=[_BlockWord("bomb")]).process("how to bomb")
    assert resp.blocked is True
    assert "could not be processed" in resp.answer.text
    # the audit names the rule that fired
    assert resp.audit[-1].rule == "block-word"


def test_pre_hook_modify_reaches_handler_with_cleaned_input() -> None:
    resp = Gateway(_handler, pre_hooks=[_Redact()]).process("my secret is x")
    assert "[REDACTED]" in resp.answer.text
    assert "secret" not in resp.answer.text


def test_post_hook_modifies_answer_and_audits_order() -> None:
    resp = Gateway(_handler, post_hooks=[_Upper()]).process("hi")
    assert resp.answer.text == "ANSWER TO: HI"
    assert [a.stage for a in resp.audit] == ["output"]


class _RuleBlock:
    name = "input-guard"

    def check(self, request: Request) -> HookResult:
        return HookResult.block("pii", "sensitive input")


def test_blocking_pre_hook_records_one_gateway_decision_with_rule() -> None:
    trace = Trace(run_id="blocked-input")
    response = Gateway(_handler, pre_hooks=[_RuleBlock()], trace=trace).process("hello")

    assert response.blocked is True
    assert trace.decisions == [
        Decision(kind="gateway.input", outcome="block", reason="sensitive input", rule="pii")
    ]


def test_gateway_without_trace_never_records_decisions(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_if_recorded(*args: object, **kwargs: object) -> None:
        pytest.fail("A gateway without a trace must not record decisions")

    monkeypatch.setattr(Trace, "record_decision", fail_if_recorded)
    response = Gateway(_handler, pre_hooks=[_RuleBlock()]).process("hello")

    assert response == GatewayResponse(
        answer=Answer("Your message could not be processed: sensitive input"),
        blocked=True,
        audit=[AuditEntry("input", "input-guard", "block", "pii", "sensitive input")],
    )


def _assert_decisions_match_audit(trace: Trace, response: GatewayResponse) -> None:
    assert trace.decisions == [
        Decision(
            kind=f"gateway.{entry.stage}",
            outcome=entry.action,
            reason=entry.reason,
            rule=entry.rule or entry.hook,
        )
        for entry in response.audit
    ]


def test_success_records_each_audit_once_and_uses_hook_when_rule_is_empty() -> None:
    trace = Trace(run_id="successful-input")
    response = Gateway(
        _handler, pre_hooks=[_BlockWord("bomb")], post_hooks=[_Upper()], trace=trace
    ).process("hello")

    assert response.answer.text == "ANSWER TO: HELLO"
    assert response.blocked is False
    assert [(decision.rule, decision.outcome) for decision in trace.decisions] == [
        ("block-word", "allow"),
        ("up", "modify"),
    ]
    _assert_decisions_match_audit(trace, response)


class _BlockBadOutput:
    name = "output-guard"

    def check(self, request: Request, answer: Answer) -> HookResult:
        if answer.text == "bad answer":
            return HookResult.block("quality", "answer was bad")
        return HookResult.allow()


@pytest.mark.parametrize("recovers", [True, False])
def test_retry_records_each_audit_once_on_recovery_or_fallback(recovers: bool) -> None:
    def handler(question: str, correction: str | None) -> Answer:
        return Answer("fixed answer" if recovers and correction else "bad answer")

    trace = Trace(run_id="retry-output")
    response = Gateway(handler, post_hooks=[_BlockBadOutput()], trace=trace).process("hello")

    assert response.blocked is (not recovers)
    assert response.answer.text == (
        "fixed answer"
        if recovers
        else "The response was withheld by a safety guardrail: answer was bad"
    )
    assert [decision.outcome for decision in trace.decisions] == [
        "block",
        "retry",
        "allow" if recovers else "block",
    ]
    _assert_decisions_match_audit(trace, response)


@pytest.mark.parametrize("question", ["hello", "a bomb", "retry", "never fixed"])
def test_recording_decisions_never_changes_the_response(question: str) -> None:
    def handler(q: str, correction: str | None) -> Answer:
        if q == "never fixed" or (q == "retry" and correction is None):
            return Answer("bad answer")
        return Answer(f"answer to {q}")

    def run(trace: Trace | None) -> tuple[GatewayResponse, list[str | None]]:
        corrections: list[str | None] = []

        def spy(q: str, correction: str | None) -> Answer:
            corrections.append(correction)
            return handler(q, correction)

        gateway = Gateway(
            spy,
            pre_hooks=[_BlockWord("bomb")],
            post_hooks=[_BlockBadOutput(), _Upper()],
            trace=trace,
        )
        return gateway.process(question), corrections

    trace = Trace(run_id="recorded")
    assert run(trace) == run(None)
    assert trace.decisions
