"""Offline acceptance checks for the OpenAI Responses adapter."""

from __future__ import annotations

import io
import json
import traceback
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request

import pytest

from ballast.core.llm import LLMClient, LLMError

MODEL = "gpt-5.4-mini"
DATED = "gpt-5.4-mini-2026-03-17"


def response() -> dict[str, Any]:
    return {
        "status": "completed",
        "model": DATED,
        "output": [
            {"type": "reasoning"},
            {"type": "message", "content": [{"type": "output_text", "text": "one"}]},
            {"type": "message", "content": [{"type": "output_text", "text": "two"}]},
        ],
        "usage": {"input_tokens": 100, "output_tokens": 20},
    }


def test_payload_and_aggregation() -> None:
    from ballast.core.openai_client import OpenAIClient

    calls = []

    def request(req: Request, *, timeout: float) -> io.BytesIO:
        calls.append((req, timeout))
        return io.BytesIO(json.dumps(response()).encode())

    client = OpenAIClient("test-key", request=request)
    assert isinstance(client, LLMClient)
    messages = [{"role": "user", "content": "question"}, {"role": "assistant", "content": "prior"}]
    result = client.complete(messages, model=MODEL, system="rules", max_tokens=1, temperature=0.7)
    req, timeout = calls[0]
    assert req.full_url == "https://api.openai.com/v1/responses"
    assert req.get_method() == "POST"
    assert req.get_header("Authorization") == "Bearer test-key"
    assert 0 < timeout <= 120
    assert json.loads(req.data) == {
        "model": MODEL,
        "input": messages,
        "instructions": "rules",
        "max_output_tokens": 16,
        "store": False,
        "reasoning": {"effort": "none"},
    }
    assert (result.text, result.model, result.input_tokens, result.output_tokens) == (
        "onetwo",
        DATED,
        100,
        20,
    )


@pytest.mark.parametrize("failure", [429, 500, 503, "connection", "timeout"])
def test_transient_retry_bound(failure: int | str) -> None:
    from ballast.core.openai_client import OpenAIClient

    calls = []
    sleeps = []

    def request(req: Request, **kwargs: Any) -> Any:
        calls.append(req)
        if isinstance(failure, int):
            raise HTTPError(req.full_url, failure, "private-key", {}, None)
        if failure == "connection":
            raise URLError("private-key")
        raise TimeoutError("private-key")

    client = OpenAIClient("private-key", request=request, sleep=sleeps.append, max_retries=2)
    with pytest.raises(LLMError) as caught:
        client.complete([], model=MODEL)
    assert caught.value.__context__ is None
    assert len(calls) == 3
    assert sleeps == [0.5, 1.0]
    assert "private-key" not in "".join(traceback.format_exception(caught.value))


@pytest.mark.parametrize("status", [400, 401, 403, 302])
def test_terminal_no_retry(status: int) -> None:
    from ballast.core.openai_client import OpenAIClient

    calls = []

    def request(req: Request, **kwargs: Any) -> Any:
        calls.append(req)
        raise HTTPError(req.full_url, status, "private-key", {}, None)

    with pytest.raises(LLMError):
        OpenAIClient("private-key", request=request).complete([], model=MODEL)
    assert len(calls) == 1


@pytest.mark.parametrize(
    "change",
    [
        {"status": "incomplete"},
        {"output": []},
        {"usage": None},
        {"usage": {"input_tokens": -1, "output_tokens": 2}},
        {"usage": {"input_tokens": True, "output_tokens": 2}},
        {"usage": {"input_tokens": 1}},
        {"model": "unexpected"},
        {
            "output": [
                {"type": "message", "content": [{"type": "refusal", "refusal": "private-key"}]}
            ]
        },
        {"output": [{"type": "message", "content": [{"type": "output_text", "text": " "}]}]},
    ],
)
def test_invalid_response_no_retry(change: dict[str, Any]) -> None:
    from ballast.core.openai_client import OpenAIClient

    raw = response() | change
    calls = []

    def request(*args: Any, **kwargs: Any) -> io.BytesIO:
        calls.append(1)
        return io.BytesIO(json.dumps(raw).encode())

    client = OpenAIClient("private-key", request=request)
    with pytest.raises(LLMError) as caught:
        client.complete([], model=MODEL)
    assert caught.value.__context__ is None
    assert len(calls) == 1
    assert "private-key" not in "".join(traceback.format_exception(caught.value))


def test_success_after_transient_and_no_system() -> None:
    from ballast.core.openai_client import OpenAIClient

    calls = []

    def request(req: Request, **kwargs: Any) -> io.BytesIO:
        calls.append(req)
        if len(calls) == 1:
            raise URLError("offline")
        return io.BytesIO(json.dumps(response()).encode())

    result = OpenAIClient("test", request=request, sleep=lambda _: None).complete([], model=DATED)
    assert result.model == DATED
    assert "instructions" not in json.loads(calls[-1].data)


def test_unknown_model_before_request() -> None:
    from ballast.core.openai_client import OpenAIClient

    def fail(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("request must not run")

    with pytest.raises(LLMError, match="model"):
        OpenAIClient("test", request=fail).complete([], model="gpt-unknown")


def test_default_redirect_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    import urllib.request

    from ballast.core.openai_client import OpenAIClient

    handlers = []
    original = urllib.request.build_opener

    def capture(*items: Any) -> Any:
        handlers.extend(items)
        return original(*items)

    monkeypatch.setattr(urllib.request, "build_opener", capture)
    OpenAIClient("test")
    redirect = next(h for h in handlers if isinstance(h, urllib.request.HTTPRedirectHandler))
    req = Request("https://api.openai.com/v1/responses", headers={"Authorization": "Bearer test"})
    assert redirect.redirect_request(req, None, 302, "redirect", {}, "https://example.com") is None


def test_metered_completion_uses_dated_response_model_and_reported_usage() -> None:
    from ballast.core.cost import CostMeter
    from ballast.core.openai_client import OpenAIClient
    from ballast.core.trace import MeteredClient, Trace

    trace = Trace("openai-cost")
    meter = CostMeter(cap_usd=1.0)

    def request(req: Request, *, timeout: float) -> io.BytesIO:
        return io.BytesIO(json.dumps(response()).encode())

    client = MeteredClient(OpenAIClient("test", request=request), meter, trace)
    client.complete([], model=MODEL)
    assert meter.spent_usd == pytest.approx(0.000165)
    assert trace.calls[0].model == DATED
    assert trace.total_tokens == 120


def test_malformed_json_does_not_retry_or_expose_response_body() -> None:
    from ballast.core.openai_client import OpenAIClient

    calls = 0

    def request(req: Request, *, timeout: float) -> io.BytesIO:
        nonlocal calls
        calls += 1
        return io.BytesIO(b"private-key-in-body")

    with pytest.raises(LLMError, match="malformed") as caught:
        OpenAIClient("test", request=request).complete([], model=MODEL)
    assert calls == 1
    assert caught.value.__context__ is None
    assert "private-key-in-body" not in "".join(traceback.format_exception(caught.value))
