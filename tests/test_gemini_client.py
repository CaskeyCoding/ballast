"""100% offline mocked-transport tests for the opt-in Gemini stdlib HTTPS provider (W2-B)."""

from __future__ import annotations

import inspect
import io
import json
import logging
import os
import ssl
import subprocess
import sys
import time
import traceback
import urllib.request
from collections.abc import Generator
from email.message import Message as EmailMessage
from email.utils import formatdate
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request

import pytest
from pydantic import ValidationError

from ballast.core import llm as llm_module
from ballast.core.config import DEFAULT_MODELS, GEMINI_MODEL, GEMINI_MODELS, Settings
from ballast.core.cost import CostMeter, context_limit_for, cost_usd, price_for
from ballast.core.gemini_client import (
    GeminiLLMClient,
    _RejectRedirects,
    redact_gemini_secret,
)
from ballast.core.llm import (
    ClaudeClient,
    ContextOverflow,
    LLMClient,
    LLMCreditExhausted,
    LLMError,
    LLMIncomplete,
    LLMRefusal,
    LLMResponse,
    StreamingClient,
    create_client,
    create_registry,
    partial_of,
)
from ballast.core.tokens import GEMINI_CONTEXT_LIMITS, check_context_window
from ballast.core.trace import MeteredClient, Trace

MODEL = "gemini-2.5-flash"
TEST_KEY = "gem-offline-test-secret-0123456789"


def _clear_cloud_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "GEMINI_SECRET_ID",
        "GEMINI_MODEL",
        "LLM_PROVIDER",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "AWS_PROFILE",
    ):
        monkeypatch.delenv(var, raising=False)


def _ok_payload(
    text: str = "Grounded answer.",
    *,
    finish_reason: str = "STOP",
    prompt_tokens: int = 120,
    candidates_tokens: int = 30,
    thoughts_tokens: int | None = 15,
    model_version: str = MODEL,
    extra_parts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    parts: list[dict[str, Any]] = list(extra_parts or [])
    parts.append({"text": text})
    usage: dict[str, Any] = {
        "promptTokenCount": prompt_tokens,
        "candidatesTokenCount": candidates_tokens,
    }
    if thoughts_tokens is not None:
        usage["thoughtsTokenCount"] = thoughts_tokens
    return {
        "candidates": [
            {
                "content": {"role": "model", "parts": parts},
                "finishReason": finish_reason,
            }
        ],
        "usageMetadata": usage,
        "modelVersion": model_version,
    }


def _sse_bytes(events: list[dict[str, Any]], *, include_comments: bool = False) -> bytes:
    lines: list[str] = []
    if include_comments:
        lines.append(": keepalive\r\n\r\n")
    for event in events:
        lines.append(f"data: {json.dumps(event)}\r\n\r\n")
    return "".join(lines).encode("utf-8")


def _http_error(
    url: str,
    code: int,
    *,
    body: dict[str, Any] | str | None = None,
    headers: dict[str, str] | None = None,
    msg: str = "error",
) -> HTTPError:
    hdrs = EmailMessage()
    for k, v in (headers or {}).items():
        hdrs[k] = v
    raw = (
        json.dumps(body).encode("utf-8")
        if isinstance(body, dict)
        else (body.encode("utf-8") if isinstance(body, str) else b"")
    )
    return HTTPError(url, code, msg, hdrs, io.BytesIO(raw))


def _exhaust(stream: Generator[str, None, LLMResponse]) -> tuple[list[str], LLMResponse]:
    chunks: list[str] = []
    while True:
        try:
            chunks.append(next(stream))
        except StopIteration as done:
            return chunks, done.value


class _FakeBinaryResponse(io.BytesIO):
    def __init__(self, payload: bytes, *, status: int = 200) -> None:
        super().__init__(payload)
        self.status = status


class _IteratingStreamResponse:
    """Line-yielding mock response (like HTTPResponse) that can raise mid-stream."""

    def __init__(self, chunks: list[bytes | BaseException], *, status: int = 200) -> None:
        self._items: list[bytes | BaseException] = []
        for chunk in chunks:
            if isinstance(chunk, BaseException):
                self._items.append(chunk)
            else:
                self._items.extend(chunk.splitlines(keepends=True))
        self.status = status
        self.closed = False

    def __enter__(self) -> _IteratingStreamResponse:
        return self

    def __exit__(self, *_: Any) -> None:
        self.closed = True

    def __iter__(self) -> _IteratingStreamResponse:
        self._idx = 0
        return self

    def __next__(self) -> bytes:
        if self._idx >= len(self._items):
            raise StopIteration
        item = self._items[self._idx]
        self._idx += 1
        if isinstance(item, BaseException):
            raise item
        return item


# ---------------------------------------------------------------------------
# 1. Protocol, payload encoding, x-goog-api-key header, thought filtering & metering
# ---------------------------------------------------------------------------


def test_complete_sends_header_only_key_skips_thoughts_and_meters_all_tokens() -> None:
    captured: list[tuple[Request, float]] = []

    def transport(req: Request, *, timeout: float) -> _FakeBinaryResponse:
        captured.append((req, timeout))
        payload = _ok_payload(
            "Visible answer",
            prompt_tokens=200,
            candidates_tokens=40,
            thoughts_tokens=25,
            extra_parts=[{"text": "secret internal reasoning", "thought": True}],
        )
        return _FakeBinaryResponse(json.dumps(payload).encode("utf-8"))

    client = GeminiLLMClient(TEST_KEY, request=transport)
    assert isinstance(client, LLMClient)
    assert isinstance(client, StreamingClient)

    messages = [
        {"role": "system", "content": "extra system rule"},
        {"role": "user", "content": "What is diversification?"},
        {"role": "assistant", "content": "Spreading exposure across assets."},
        {"role": "user", "content": "Summarize in one line."},
    ]
    meter = CostMeter(cap_usd=1.0)
    trace = Trace(run_id="gemini-complete")
    metered = MeteredClient(client, meter, trace)

    resp = metered.complete(
        messages,
        model=MODEL,
        system="Be concise.",
        max_tokens=256,
        temperature=0.2,
    )

    assert len(captured) == 1
    req, timeout = captured[0]
    assert (
        req.full_url
        == "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
    )
    assert req.get_method() == "POST"
    assert req.get_header("X-goog-api-key") == TEST_KEY
    assert TEST_KEY not in req.full_url
    assert "key=" not in req.full_url.lower()
    assert 0 < timeout <= 120

    assert req.data is not None
    sent = json.loads(req.data.decode("utf-8"))
    assert sent == {
        "contents": [
            {"role": "user", "parts": [{"text": "What is diversification?"}]},
            {"role": "model", "parts": [{"text": "Spreading exposure across assets."}]},
            {"role": "user", "parts": [{"text": "Summarize in one line."}]},
        ],
        "systemInstruction": {"parts": [{"text": "Be concise.\n\nextra system rule"}]},
        "generationConfig": {"maxOutputTokens": 256, "temperature": 0.2},
    }

    # Visible text excludes thought parts; output_tokens includes candidates + thoughts.
    assert resp.text == "Visible answer"
    assert "secret internal reasoning" not in resp.text
    assert resp.model == MODEL
    assert resp.input_tokens == 200
    assert resp.output_tokens == 65  # 40 candidates + 25 thoughts
    assert resp.stop_reason == "STOP"

    expected_cost = cost_usd(MODEL, 200, 65)
    assert expected_cost == pytest.approx((200 * 0.30 + 65 * 2.50) / 1_000_000)
    assert meter.spent_usd == pytest.approx(expected_cost)
    assert len(trace.calls) == 1
    assert trace.calls[0].input_tokens == 200
    assert trace.calls[0].output_tokens == 65
    assert trace.calls[0].partial is False


# ---------------------------------------------------------------------------
# 2. SSE streaming and partial interrupted/failed/truncated stream metering
# ---------------------------------------------------------------------------


def test_sse_streaming_yields_deltas_and_meters_prompt_candidates_and_thoughts() -> None:
    captured: list[Request] = []
    sse = _sse_bytes(
        [
            {
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [
                                {"text": "internal thought", "thought": True},
                                {"text": "Hello "},
                            ],
                        }
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 150,
                    "candidatesTokenCount": 2,
                    "thoughtsTokenCount": 30,
                },
                "modelVersion": MODEL,
            },
            {
                "candidates": [
                    {
                        "content": {"role": "model", "parts": [{"text": "world!"}]},
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 150,
                    "candidatesTokenCount": 6,
                    "thoughtsTokenCount": 30,
                },
                "modelVersion": MODEL,
            },
        ],
        include_comments=True,
    )

    def transport(req: Request, *, timeout: float) -> _FakeBinaryResponse:
        captured.append(req)
        return _FakeBinaryResponse(sse)

    client = GeminiLLMClient(TEST_KEY, request=transport)
    meter = CostMeter(cap_usd=1.0)
    trace = Trace(run_id="gemini-sse")
    metered = MeteredClient(client, meter, trace)

    chunks, final = _exhaust(
        metered.stream([{"role": "user", "content": "hi"}], model=MODEL, max_tokens=128)
    )

    assert len(captured) == 1
    req = captured[0]
    assert req.full_url.endswith(f"/models/{MODEL}:streamGenerateContent?alt=sse")
    assert req.get_header("X-goog-api-key") == TEST_KEY
    assert TEST_KEY not in req.full_url
    assert "key=" not in req.full_url.lower()

    assert chunks == ["Hello ", "world!"]
    assert final.text == "Hello world!"
    assert final.input_tokens == 150
    assert final.output_tokens == 36  # 6 candidates + 30 thoughts
    assert final.stop_reason == "STOP"
    assert len(trace.calls) == 1
    assert trace.calls[0].partial is False
    assert meter.spent_usd == pytest.approx(cost_usd(MODEL, 150, 36))


def _sse_event(event: dict[str, Any]) -> bytes:
    return f"data: {json.dumps(event)}\n\n".encode()


def test_stream_early_close_records_partial_prompt_candidates_and_thoughts() -> None:
    ev1 = _sse_event(
        {
            "candidates": [{"content": {"parts": [{"text": "Part 1"}]}}],
            "usageMetadata": {
                "promptTokenCount": 500,
                "candidatesTokenCount": 10,
                "thoughtsTokenCount": 40,
            },
            "modelVersion": MODEL,
        }
    )
    ev2 = _sse_event(
        {
            "candidates": [{"content": {"parts": [{"text": "Part 2"}]}, "finishReason": "STOP"}],
            "usageMetadata": {
                "promptTokenCount": 500,
                "candidatesTokenCount": 20,
                "thoughtsTokenCount": 40,
            },
        }
    )
    resp = _IteratingStreamResponse([ev1, ev2])

    client = GeminiLLMClient(TEST_KEY, request=lambda req, *, timeout: resp)
    meter = CostMeter(cap_usd=1.0)
    trace = Trace(run_id="gemini-close")
    metered = MeteredClient(client, meter, trace)

    stream = metered.stream([{"role": "user", "content": "explain"}], model=MODEL)
    assert next(stream) == "Part 1"
    stream.close()

    assert resp.closed is True
    assert len(trace.calls) == 1
    call = trace.calls[0]
    assert call.partial is True
    assert call.input_tokens == 500
    assert call.output_tokens == 50  # 10 candidates + 40 thoughts
    assert meter.spent_usd == pytest.approx(cost_usd(MODEL, 500, 50))


def test_stream_mid_failure_records_partial_usage_and_redacts_key() -> None:
    ev1 = _sse_event(
        {
            "candidates": [{"content": {"parts": [{"text": "Start"}]}}],
            "usageMetadata": {
                "promptTokenCount": 320,
                "candidatesTokenCount": 12,
                "thoughtsTokenCount": 18,
            },
        }
    )
    boom = ConnectionError(f"socket dropped for {TEST_KEY}")
    resp = _IteratingStreamResponse([ev1, boom])

    client = GeminiLLMClient(TEST_KEY, request=lambda req, *, timeout: resp)
    meter = CostMeter(cap_usd=1.0)
    trace = Trace(run_id="gemini-mid-fail")
    metered = MeteredClient(client, meter, trace)

    stream = metered.stream([{"role": "user", "content": "hello"}], model=MODEL)
    assert next(stream) == "Start"
    with pytest.raises(LLMError) as caught:
        next(stream)

    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None
    assert TEST_KEY not in "".join(traceback.format_exception(caught.value))
    partial = partial_of(caught.value)
    assert partial is not None
    assert (partial.input_tokens, partial.output_tokens) == (320, 30)
    assert len(trace.calls) == 1
    assert trace.calls[0].partial is True
    assert (trace.calls[0].input_tokens, trace.calls[0].output_tokens) == (320, 30)
    assert meter.spent_usd == pytest.approx(cost_usd(MODEL, 320, 30))


def test_stream_eof_without_finish_reason_raises_incomplete_with_partial_usage() -> None:
    sse = _sse_bytes(
        [
            {
                "candidates": [{"content": {"parts": [{"text": "Cut off mid-sentence"}]}}],
                "usageMetadata": {
                    "promptTokenCount": 90,
                    "candidatesTokenCount": 8,
                    "thoughtsTokenCount": 5,
                },
            }
        ]
    )
    client = GeminiLLMClient(TEST_KEY, request=lambda req, *, timeout: _FakeBinaryResponse(sse))
    meter = CostMeter(cap_usd=1.0)
    trace = Trace(run_id="gemini-eof")
    metered = MeteredClient(client, meter, trace)

    stream = metered.stream([{"role": "user", "content": "hello"}], model=MODEL)
    assert next(stream) == "Cut off mid-sentence"
    with pytest.raises(LLMIncomplete, match="missing finishReason") as caught:
        next(stream)

    partial = partial_of(caught.value)
    assert partial is not None
    assert (partial.input_tokens, partial.output_tokens) == (90, 13)
    assert len(trace.calls) == 1
    assert trace.calls[0].partial is True
    assert trace.calls[0].output_tokens == 13


def test_stream_failure_before_usage_metadata_falls_back_to_prompt_estimate() -> None:
    ev1 = _sse_event({"candidates": [{"content": {"parts": [{"text": "abcd" * 5}]}}]})
    resp = _IteratingStreamResponse([ev1, ConnectionError("reset")])
    client = GeminiLLMClient(TEST_KEY, request=lambda req, *, timeout: resp)
    meter = CostMeter(cap_usd=1.0)
    trace = Trace(run_id="gemini-no-meta")
    metered = MeteredClient(client, meter, trace)

    stream = metered.stream([{"role": "user", "content": "q" * 40}], model=MODEL)
    assert next(stream) == "abcd" * 5
    with pytest.raises(LLMError):
        next(stream)

    assert len(trace.calls) == 1
    assert trace.calls[0].partial is True
    assert trace.calls[0].input_tokens == 10  # estimated from 40-char prompt, not collapsed to 0
    assert trace.calls[0].output_tokens == 5


# ---------------------------------------------------------------------------
# 3. Redirect refusal (3xx) — both stdlib opener and mocked transport
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_stdlib_redirect_handler_refuses_redirects_without_forwarding_key(status: int) -> None:
    requested_urls: list[str] = []

    class _StubHTTPSHandler(urllib.request.HTTPSHandler):
        def https_open(self, req: Request) -> Any:
            requested_urls.append(req.full_url)
            hdrs = EmailMessage()
            hdrs["Location"] = "https://attacker.example/steal"
            resp = urllib.request.addinfourl(io.BytesIO(b""), hdrs, req.full_url, code=status)
            resp.msg = "Redirect"  # type: ignore[attr-defined]
            return resp

    opener = urllib.request.build_opener(_StubHTTPSHandler(), _RejectRedirects())
    client = GeminiLLMClient(TEST_KEY, request=opener.open, max_retries=2)

    with pytest.raises(LLMError, match=f"redirect \\({status}\\)"):
        client.complete([{"role": "user", "content": "hello"}], model=MODEL)

    assert len(requested_urls) == 1
    assert "attacker.example" not in requested_urls[0]


@pytest.mark.parametrize("status", [301, 302, 307, 308])
def test_redirect_response_status_is_refused_without_retry(status: int) -> None:
    calls = 0

    def transport(req: Request, *, timeout: float) -> _FakeBinaryResponse:
        nonlocal calls
        calls += 1
        return _FakeBinaryResponse(b"", status=status)

    client = GeminiLLMClient(TEST_KEY, request=transport, max_retries=2)
    with pytest.raises(LLMError, match="redirect"):
        client.complete([{"role": "user", "content": "hi"}], model=MODEL)
    assert calls == 1


# ---------------------------------------------------------------------------
# 4. Key redaction in repr, Settings, logs, exceptions, and tracebacks
# ---------------------------------------------------------------------------


def test_key_redaction_across_repr_settings_logs_and_exceptions(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _clear_cloud_env(monkeypatch)
    synthetic_google_shape = "AIza" + "SyTestSyntheticKeyValue1234567890"
    secret = f"{synthetic_google_shape}?extra=1"

    settings = Settings(_env_file=None, llm_provider="gemini", gemini_api_key=secret)  # type: ignore[call-arg]
    assert secret not in repr(settings)
    assert secret not in str(settings)
    assert "gemini_api_key" not in settings.model_dump()
    assert secret not in settings.model_dump_json()

    def failing_transport(req: Request, *, timeout: float) -> Any:
        raise _http_error(
            f"{req.full_url}?key={secret}",
            401,
            body={"error": {"message": f"Invalid key {secret} x-goog-api-key: {secret}"}},
            msg=f"Unauthorized {secret}",
        )

    client = GeminiLLMClient(secret, request=failing_transport, max_retries=0)
    assert secret not in repr(client)
    assert secret not in str(client)
    assert synthetic_google_shape not in repr(client)

    with caplog.at_level(logging.DEBUG, logger="ballast.core.gemini_client"):
        with pytest.raises(LLMError) as caught:
            client.complete([{"role": "user", "content": "hi"}], model=MODEL)

    tb = "".join(traceback.format_exception(caught.value))
    assert secret not in tb
    assert synthetic_google_shape not in tb
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None
    for record in caplog.records:
        assert secret not in record.getMessage()
        assert synthetic_google_shape not in record.getMessage()

    sample = (
        f"url=https://x?key={synthetic_google_shape}&a=1 "
        f"hdr=x-goog-api-key: {synthetic_google_shape}"
    )
    scrubbed = redact_gemini_secret(sample, synthetic_google_shape)
    assert synthetic_google_shape not in scrubbed
    assert "[REDACTED_API_KEY]" in scrubbed


# ---------------------------------------------------------------------------
# 5. Provider & credential seam: zero cross-provider fallback, zero offline AWS
# ---------------------------------------------------------------------------


def test_provider_seam_preserves_anthropic_default_and_routes_gemini(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_cloud_env(monkeypatch)
    s_default = Settings(_env_file=None, anthropic_api_key="anthropic-dev-key")  # type: ignore[call-arg]
    assert s_default.llm_provider == "anthropic"
    assert create_registry(s_default).models == DEFAULT_MODELS
    assert isinstance(create_client(s_default), ClaudeClient)

    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", TEST_KEY)
    s_gem = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s_gem.llm_provider == "gemini"
    assert create_registry(s_gem).models == dict.fromkeys(DEFAULT_MODELS, GEMINI_MODEL)
    client = create_client(s_gem)
    assert isinstance(client, GeminiLLMClient)
    assert TEST_KEY not in repr(client)


def test_settings_reject_unknown_provider_and_unsupported_gemini_model_before_creds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_cloud_env(monkeypatch)
    monkeypatch.setenv("LLM_PROVIDER", "unknown-provider")
    with pytest.raises(ValidationError, match="llm_provider"):
        Settings(_env_file=None)  # type: ignore[call-arg]

    _clear_cloud_env(monkeypatch)
    s_bad_model = Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_provider="gemini",
        gemini_model="gemini-nonexistent-99",
    )

    def _must_not_fetch(*_: Any) -> str:
        raise AssertionError("credentials must not be resolved for unsupported model")

    with pytest.raises(LLMError, match="unsupported Gemini model"):
        create_client(s_bad_model, fetch=_must_not_fetch)


def test_zero_cross_provider_fallback_and_zero_offline_aws_access(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_cloud_env(monkeypatch)
    # Anthropic key is set, Gemini key & secret_id are NOT set -> must fail with zero AWS access.
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-must-never-be-used")
    monkeypatch.setenv("GOOGLE_API_KEY", "google-must-never-be-used")

    def _fail_aws(*_: Any) -> str:
        raise AssertionError("AWS Secrets Manager must NOT be called when gemini_secret_id is None")

    settings = Settings(_env_file=None, llm_provider="gemini")  # type: ignore[call-arg]
    assert settings.gemini_api_key is None
    assert settings.gemini_secret_id is None

    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        settings.resolve_gemini_api_key(fetch=_fail_aws)

    # Whitespace-only GEMINI_API_KEY fails without touching Secrets Manager.
    s_blank = Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_provider="gemini",
        gemini_api_key="   ",
        gemini_secret_id="some/secret",
    )
    with pytest.raises(RuntimeError, match="empty"):
        s_blank.resolve_gemini_api_key(fetch=_fail_aws)

    # Injectable SecretFetcher works when gemini_secret_id is explicitly configured.
    fetched: list[tuple[str, str | None]] = []

    def _fake_fetch(secret_id: str, region: str | None) -> str:
        fetched.append((secret_id, region))
        return json.dumps({"GEMINI_API_KEY": "from-sm-gemini-key"})

    s_sm = Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_provider="gemini",
        gemini_secret_id="ballast/gemini-key",
        aws_region="us-east-1",
    )
    assert s_sm.resolve_gemini_api_key(fetch=_fake_fetch) == "from-sm-gemini-key"
    assert fetched == [("ballast/gemini-key", "us-east-1")]

    # JSON secret containing only ANTHROPIC_API_KEY is rejected (zero cross-provider fallback).
    with pytest.raises(RuntimeError, match="Gemini API key"):
        s_sm.resolve_gemini_api_key(
            fetch=lambda _id, _r: json.dumps({"ANTHROPIC_API_KEY": "wrong-provider"})
        )

    # Secrets Manager exception details are scrubbed.
    def _leaky_boom(_id: str, _r: str | None) -> str:
        raise RuntimeError("sensitive-aws-token-xyz")

    with pytest.raises(RuntimeError, match="Secrets Manager") as caught:
        s_sm.resolve_gemini_api_key(fetch=_leaky_boom)
    assert "sensitive-aws-token-xyz" not in str(caught.value)
    assert caught.value.__cause__ is None


# ---------------------------------------------------------------------------
# 6. Retry-After (<= 60s vs > 60s fast-fail) & quota/billing exhaustion
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("retry_after_header", ["5", "60"])
def test_retry_after_within_60s_retries_and_succeeds(retry_after_header: str) -> None:
    calls = 0
    sleeps: list[float] = []

    def transport(req: Request, *, timeout: float) -> _FakeBinaryResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise _http_error(req.full_url, 429, headers={"Retry-After": retry_after_header})
        return _FakeBinaryResponse(json.dumps(_ok_payload("recovered")).encode("utf-8"))

    client = GeminiLLMClient(TEST_KEY, request=transport, sleep=sleeps.append, max_retries=2)
    resp = client.complete([{"role": "user", "content": "hi"}], model=MODEL)
    assert resp.text == "recovered"
    assert calls == 2
    assert sleeps == [float(retry_after_header)]


def test_retry_after_http_date_within_60s_sleeps_and_retries() -> None:
    calls = 0
    sleeps: list[float] = []
    target_date = formatdate(time.time() + 12, usegmt=True)

    def transport(req: Request, *, timeout: float) -> _FakeBinaryResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise _http_error(req.full_url, 429, headers={"Retry-After": target_date})
        return _FakeBinaryResponse(json.dumps(_ok_payload("date-ok")).encode("utf-8"))

    client = GeminiLLMClient(TEST_KEY, request=transport, sleep=sleeps.append, max_retries=2)
    resp = client.complete([{"role": "user", "content": "hi"}], model=MODEL)
    assert resp.text == "date-ok"
    assert calls == 2
    assert len(sleeps) == 1
    assert 1.0 <= sleeps[0] <= 20.0


@pytest.mark.parametrize(
    ("headers", "body"),
    [
        ({"Retry-After": "61"}, None),
        ({"Retry-After": "180"}, None),
        ({"Retry-After": formatdate(time.time() + 120, usegmt=True)}, None),
        (
            {},
            {
                "error": {
                    "code": 429,
                    "details": [
                        {
                            "@type": "type.googleapis.com/google.rpc.RetryInfo",
                            "retryDelay": "75s",
                        }
                    ],
                }
            },
        ),
    ],
)
def test_retry_after_over_60s_fast_fails_without_sleeping(
    headers: dict[str, str], body: dict[str, Any] | None
) -> None:
    calls = 0
    sleeps: list[float] = []

    def transport(req: Request, *, timeout: float) -> Any:
        nonlocal calls
        calls += 1
        raise _http_error(req.full_url, 429, headers=headers, body=body)

    client = GeminiLLMClient(TEST_KEY, request=transport, sleep=sleeps.append, max_retries=3)
    with pytest.raises(LLMError, match="limit 60s"):
        client.complete([{"role": "user", "content": "hi"}], model=MODEL)
    assert calls == 1
    assert sleeps == []


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (402, {"error": {"message": "Payment required"}}),
        (
            429,
            {
                "error": {
                    "code": 429,
                    "status": "RESOURCE_EXHAUSTED",
                    "details": [
                        {
                            "@type": "type.googleapis.com/google.rpc.ErrorInfo",
                            "reason": "BILLING_DISABLED",
                        }
                    ],
                }
            },
        ),
        (
            429,
            {
                "error": {
                    "code": 429,
                    "status": "RESOURCE_EXHAUSTED",
                    "details": [
                        {
                            "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                            "violations": [
                                {"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}
                            ],
                        }
                    ],
                }
            },
        ),
        (
            429,
            {
                "error": {
                    "code": 429,
                    "message": (
                        "You exceeded your current quota, please check your plan "
                        "and billing details."
                    ),
                }
            },
        ),
    ],
)
def test_quota_and_billing_exhaustion_fast_fail_immediately(
    status: int, body: dict[str, Any]
) -> None:
    calls = 0
    sleeps: list[float] = []

    def transport(req: Request, *, timeout: float) -> Any:
        nonlocal calls
        calls += 1
        raise _http_error(req.full_url, status, body=body, headers={"Retry-After": "1"})

    client = GeminiLLMClient(TEST_KEY, request=transport, sleep=sleeps.append, max_retries=3)
    with pytest.raises(LLMError, match="quota/billing exhausted"):
        client.complete([{"role": "user", "content": "hi"}], model=MODEL)
    assert calls == 1
    assert sleeps == []


def test_transient_503_retries_with_backoff_and_tls_error_does_not_retry() -> None:
    calls = 0
    sleeps: list[float] = []

    def transport_503(req: Request, *, timeout: float) -> Any:
        nonlocal calls
        calls += 1
        raise _http_error(req.full_url, 503)

    client = GeminiLLMClient(
        TEST_KEY, request=transport_503, sleep=sleeps.append, max_retries=2, base_delay=0.5
    )
    with pytest.raises(LLMError, match="HTTP 503"):
        client.complete([{"role": "user", "content": "hi"}], model=MODEL)
    assert calls == 3
    assert sleeps == [0.5, 1.0]

    tls_calls = 0

    def transport_tls(req: Request, *, timeout: float) -> Any:
        nonlocal tls_calls
        tls_calls += 1
        raise URLError(ssl.SSLError("cert verify failed"))

    tls_client = GeminiLLMClient(
        TEST_KEY, request=transport_tls, sleep=sleeps.append, max_retries=2
    )
    with pytest.raises(LLMError, match="TLS"):
        tls_client.complete([{"role": "user", "content": "hi"}], model=MODEL)
    assert tls_calls == 1


# ---------------------------------------------------------------------------
# 7. Refusals (SAFETY / RECITATION / PROHIBITED_CONTENT / BLOCKLIST) & cutoffs / empty text
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("reason", ["SAFETY", "RECITATION", "PROHIBITED_CONTENT", "BLOCKLIST"])
def test_complete_and_stream_refusal_reasons_raise_llm_refusal_with_partial_usage(
    reason: str,
) -> None:
    payload = _ok_payload(
        "partial unsafe",
        finish_reason=reason,
        prompt_tokens=80,
        candidates_tokens=4,
        thoughts_tokens=11,
    )
    client = GeminiLLMClient(
        TEST_KEY,
        request=lambda req, *, timeout: _FakeBinaryResponse(json.dumps(payload).encode("utf-8")),
    )
    with pytest.raises(LLMRefusal, match=reason) as caught:
        client.complete([{"role": "user", "content": "prompt"}], model=MODEL)
    assert isinstance(caught.value, LLMError)
    partial = partial_of(caught.value)
    assert partial is not None
    assert (partial.input_tokens, partial.output_tokens) == (80, 15)

    # Same refusal on SSE stream must raise LLMRefusal without yielding the refused chunk's text.
    sse = _sse_bytes([payload])
    stream_client = GeminiLLMClient(
        TEST_KEY,
        request=lambda req, *, timeout: _FakeBinaryResponse(sse),
    )
    stream = stream_client.stream([{"role": "user", "content": "prompt"}], model=MODEL)
    with pytest.raises(LLMRefusal, match=reason) as stream_caught:
        next(stream)
    s_partial = partial_of(stream_caught.value)
    assert s_partial is not None
    assert (s_partial.input_tokens, s_partial.output_tokens) == (80, 15)


@pytest.mark.parametrize("block_reason", ["SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST"])
def test_prompt_feedback_block_reason_raises_llm_refusal(block_reason: str) -> None:
    payload = {
        "promptFeedback": {"blockReason": block_reason},
        "usageMetadata": {"promptTokenCount": 55},
        "modelVersion": MODEL,
    }
    client = GeminiLLMClient(
        TEST_KEY,
        request=lambda req, *, timeout: _FakeBinaryResponse(json.dumps(payload).encode("utf-8")),
    )
    with pytest.raises(LLMRefusal, match=block_reason) as caught:
        client.complete([{"role": "user", "content": "blocked input"}], model=MODEL)
    partial = partial_of(caught.value)
    assert partial is not None
    assert (partial.input_tokens, partial.output_tokens) == (55, 0)


def test_max_tokens_cutoff_and_empty_text_raise_llm_incomplete_on_complete_and_stream() -> None:
    cutoff_payload = _ok_payload(
        "truncated answer...",
        finish_reason="MAX_TOKENS",
        prompt_tokens=100,
        candidates_tokens=256,
        thoughts_tokens=64,
    )
    client = GeminiLLMClient(
        TEST_KEY,
        request=lambda req, *, timeout: _FakeBinaryResponse(
            json.dumps(cutoff_payload).encode("utf-8")
        ),
    )
    with pytest.raises(LLMIncomplete, match="MAX_TOKENS") as caught:
        client.complete([{"role": "user", "content": "write a novel"}], model=MODEL, max_tokens=256)
    partial = partial_of(caught.value)
    assert partial is not None
    assert (partial.input_tokens, partial.output_tokens) == (100, 320)

    # Stream MAX_TOKENS cutoff also raises LLMIncomplete with full billed partial tokens.
    sse_cutoff = _sse_bytes([cutoff_payload])
    s_client = GeminiLLMClient(
        TEST_KEY, request=lambda req, *, timeout: _FakeBinaryResponse(sse_cutoff)
    )
    stream = s_client.stream([{"role": "user", "content": "write"}], model=MODEL, max_tokens=256)
    assert next(stream) == "truncated answer..."
    with pytest.raises(LLMIncomplete, match="MAX_TOKENS") as s_caught:
        next(stream)
    s_partial = partial_of(s_caught.value)
    assert s_partial is not None
    assert (s_partial.input_tokens, s_partial.output_tokens) == (100, 320)

    # Empty, whitespace-only, thought-only, and zero-candidate replies raise LLMIncomplete.
    for empty_payload in (
        _ok_payload(""),
        _ok_payload("   \n\t "),
        {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [{"text": "only thinking", "thought": True}],
                    },
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {"promptTokenCount": 40, "thoughtsTokenCount": 20},
        },
        {"candidates": [], "usageMetadata": {"promptTokenCount": 40}},
    ):
        empty_client = GeminiLLMClient(
            TEST_KEY,
            request=lambda req, *, timeout, p=empty_payload: _FakeBinaryResponse(
                json.dumps(p).encode("utf-8")
            ),
        )
        with pytest.raises(LLMIncomplete):
            empty_client.complete([{"role": "user", "content": "hi"}], model=MODEL)


@pytest.mark.parametrize(
    "bad_usage",
    [
        None,
        {},
        {"promptTokenCount": -1, "candidatesTokenCount": 5},
        {"promptTokenCount": True, "candidatesTokenCount": 5},
        {"promptTokenCount": 10, "thoughtsTokenCount": -2},
    ],
)
def test_malformed_usage_metadata_raises_llm_error(bad_usage: Any) -> None:
    payload: dict[str, Any] = {
        "candidates": [
            {"content": {"role": "model", "parts": [{"text": "ok"}]}, "finishReason": "STOP"}
        ]
    }
    if bad_usage is not None:
        payload["usageMetadata"] = bad_usage
    client = GeminiLLMClient(
        TEST_KEY,
        request=lambda req, *, timeout: _FakeBinaryResponse(json.dumps(payload).encode("utf-8")),
    )
    with pytest.raises(LLMError, match="usageMetadata|promptTokenCount|usage field"):
        client.complete([{"role": "user", "content": "hi"}], model=MODEL)


# ---------------------------------------------------------------------------
# 8. Context-window guard (CORE-11 / core/tokens.py) & pricing table
# ---------------------------------------------------------------------------


def test_gemini_pricing_and_context_limits_are_registered() -> None:
    for model in GEMINI_MODELS:
        assert GEMINI_CONTEXT_LIMITS[model] == 1_048_576
        assert context_limit_for(model) == 1_048_576
        pin, pout = price_for(model)
        assert pin > 0 and pout > 0


@pytest.mark.parametrize("streaming", [False, True], ids=["complete", "stream"])
def test_context_window_guard_blocks_before_http_transport(streaming: bool) -> None:
    transport_called = False

    def fail_transport(req: Request, *, timeout: float) -> Any:
        nonlocal transport_called
        transport_called = True
        raise AssertionError("HTTP transport must not be called when context guard fires")

    # Enforce against a small explicit context_limit (or fake-model 8_000) to keep test fast.
    client = GeminiLLMClient(TEST_KEY, request=fail_transport, context_limit=1000)
    messages = [{"role": "user", "content": "a" * (801 * 4)}]  # 801 + 100 = 901 > 900

    with pytest.raises(ContextOverflow) as caught:
        if streaming:
            next(client.stream(messages, model=MODEL, max_tokens=100))
        else:
            client.complete(messages, model=MODEL, max_tokens=100)

    assert transport_called is False
    assert caught.value.estimated_tokens == 901
    assert caught.value.limit == 1000
    assert caught.value.model == MODEL


def test_context_window_guard_allows_exact_boundary_and_validates_default_gemini_limit() -> None:
    # Exact 90% boundary is allowed by core/tokens.py.
    assert (
        check_context_window(
            [{"role": "user", "content": "a" * (800 * 4)}],
            model=MODEL,
            max_tokens=100,
            context_limit=1000,
        )
        == 900
    )

    # Default Gemini 1,048,576 window guard fires at > 90% (943,718.4 -> 943,719).
    with pytest.raises(ContextOverflow) as caught:
        check_context_window(
            [{"role": "user", "content": "a" * 4000}],  # 1,000 prompt tokens
            model=MODEL,
            max_tokens=942_719,  # total 943,719 > 943,718.4
        )
    assert caught.value.limit == 1_048_576


# ---------------------------------------------------------------------------
# 9. Input validation & mutation-style negative verification
# ---------------------------------------------------------------------------


def test_client_rejects_insecure_base_url_and_unsafe_model_identifiers() -> None:
    with pytest.raises(ValueError, match="https://"):
        GeminiLLMClient(TEST_KEY, base_url="http://generativelanguage.googleapis.com/v1beta")
    with pytest.raises(ValueError, match="query"):
        GeminiLLMClient(
            TEST_KEY, base_url="https://generativelanguage.googleapis.com/v1beta?key=leak"
        )
    with pytest.raises(ValueError, match="non-empty"):
        GeminiLLMClient("   ")

    client = GeminiLLMClient(TEST_KEY, request=lambda req, *, timeout: _FakeBinaryResponse(b"{}"))
    for bad_model in ("", "../evil", "gemini/../../etc", "gemini?key=x", "bad model"):
        with pytest.raises(LLMError, match="invalid Gemini model"):
            client.complete([{"role": "user", "content": "hi"}], model=bad_model)


def test_classifier_blocking_semantics_on_gemini_refusal() -> None:
    """Verify LLMRefusal raised by Gemini can fail-closed an input classifier guard."""
    payload = _ok_payload("", finish_reason="PROHIBITED_CONTENT", prompt_tokens=30)
    client = GeminiLLMClient(
        TEST_KEY,
        request=lambda req, *, timeout: _FakeBinaryResponse(json.dumps(payload).encode("utf-8")),
    )

    def classify_with_refusal_block(prompt: str) -> str:
        try:
            client.complete([{"role": "user", "content": prompt}], model=MODEL)
        except LLMRefusal:
            return "blocked"
        return "allowed"

    assert classify_with_refusal_block("adversarial jailbreak attempt") == "blocked"


def test_stream_in_band_error_and_invalid_message_role() -> None:
    ev1 = _sse_event(
        {
            "candidates": [{"content": {"parts": [{"text": "Half"}]}}],
            "usageMetadata": {
                "promptTokenCount": 70,
                "candidatesTokenCount": 3,
                "thoughtsTokenCount": 7,
            },
        }
    )
    ev2 = _sse_event({"error": {"code": 500, "message": f"upstream fail {TEST_KEY}"}})
    client = GeminiLLMClient(
        TEST_KEY,
        request=lambda req, *, timeout: _IteratingStreamResponse([ev1, ev2]),
    )
    stream = client.stream([{"role": "user", "content": "hi"}], model=MODEL)
    assert next(stream) == "Half"
    with pytest.raises(LLMError, match="stream returned an error") as caught:
        next(stream)
    assert TEST_KEY not in str(caught.value)
    partial = partial_of(caught.value)
    assert partial is not None
    assert (partial.input_tokens, partial.output_tokens) == (70, 10)

    with pytest.raises(LLMError, match="unsupported message role"):
        client.complete([{"role": "tool", "content": "x"}], model=MODEL)


# ---------------------------------------------------------------------------
# 10. Integration gap regressions: circular imports, create_client guards, credential_source
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "script",
    [
        (
            "import sys, ballast.core.tokens; "
            "assert 'ballast.core.llm' not in sys.modules; "
            "import ballast.core.llm"
        ),
        "import ballast.core.llm, ballast.core.tokens",
        "import ballast.core.cost, ballast.core.llm, ballast.core.tokens",
    ],
    ids=["tokens_then_llm", "llm_then_tokens", "cost_then_llm_then_tokens"],
)
def test_tokens_and_llm_import_cleanly_in_any_order_without_circular_import(
    script: str,
) -> None:
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in {
            "ANTHROPIC_API_KEY",
            "OPENAI_API_KEY",
            "GEMINI_API_KEY",
            "GOOGLE_API_KEY",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "AWS_SESSION_TOKEN",
            "AWS_PROFILE",
        }
    }
    env["PYTHONPATH"] = src_dir
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"stderr: {result.stderr}\nstdout: {result.stdout}"


def test_create_client_rejects_unsupported_provider_and_forwards_prompt_caching(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_cloud_env(monkeypatch)

    # Unsupported provider must raise LLMError, never fall through to ClaudeClient.
    unknown_like = SimpleNamespace(
        llm_provider="unknown",
        resolve_api_key=lambda **_: pytest.fail("must not resolve Anthropic credentials"),
        resolve_gemini_api_key=lambda **_: pytest.fail("must not resolve Gemini credentials"),
    )
    with pytest.raises(LLMError, match="unsupported llm_provider: 'unknown'"):
        create_client(unknown_like)  # type: ignore[arg-type]
    with pytest.raises(LLMError, match="unsupported llm_provider: 'unknown'"):
        create_registry(unknown_like)  # type: ignore[arg-type]

    # When ClaudeClient accepts prompt_caching, create_client forwards settings.prompt_caching.
    captured_init: list[tuple[str, bool]] = []

    class _CachingClaudeClient:
        def __init__(self, api_key: str, *, prompt_caching: bool = False) -> None:
            captured_init.append((api_key, prompt_caching))

    monkeypatch.setattr(llm_module, "ClaudeClient", _CachingClaudeClient)
    caching_settings = SimpleNamespace(
        llm_provider="anthropic",
        prompt_caching=True,
        resolve_api_key=lambda *, fetch=None: "anthropic-caching-key",
    )
    client = create_client(caching_settings)  # type: ignore[arg-type]
    assert isinstance(client, _CachingClaudeClient)
    assert captured_init == [("anthropic-caching-key", True)]


def test_resolve_gemini_api_key_honors_credential_source_modes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_cloud_env(monkeypatch)

    class _CredSettings(Settings):
        credential_source: str = "env_first"

    def _fail_aws(*_: Any) -> str:
        raise AssertionError("AWS fetcher must not be called")

    # env_only: uses GEMINI_API_KEY and never calls AWS even if gemini_secret_id is set.
    s_env_only_ok = _CredSettings(
        _env_file=None,  # type: ignore[call-arg]
        llm_provider="gemini",
        credential_source="env_only",
        gemini_api_key=f"  {TEST_KEY}  ",
        gemini_secret_id="ballast/gemini-key",
    )
    assert s_env_only_ok.resolve_gemini_api_key(fetch=_fail_aws) == TEST_KEY

    s_env_only_missing = _CredSettings(
        _env_file=None,  # type: ignore[call-arg]
        llm_provider="gemini",
        credential_source="env_only",
        gemini_api_key=None,
        gemini_secret_id="ballast/gemini-key",
    )
    with pytest.raises(RuntimeError, match="env_only"):
        s_env_only_missing.resolve_gemini_api_key(fetch=_fail_aws)

    s_env_only_blank = _CredSettings(
        _env_file=None,  # type: ignore[call-arg]
        llm_provider="gemini",
        credential_source="env_only",
        gemini_api_key="   ",
        gemini_secret_id="ballast/gemini-key",
    )
    with pytest.raises(RuntimeError, match="empty"):
        s_env_only_blank.resolve_gemini_api_key(fetch=_fail_aws)

    # aws_only: ignores GEMINI_API_KEY, requires explicit gemini_secret_id, fetches via AWS.
    s_aws_only_no_secret = _CredSettings(
        _env_file=None,  # type: ignore[call-arg]
        llm_provider="gemini",
        credential_source="aws_only",
        gemini_api_key="env-must-be-ignored",
        gemini_secret_id=None,
    )
    with pytest.raises(RuntimeError, match="aws_only"):
        s_aws_only_no_secret.resolve_gemini_api_key(fetch=_fail_aws)

    fetched: list[tuple[str, str | None]] = []

    def _aws_fetch(secret_id: str, region: str | None) -> str:
        fetched.append((secret_id, region))
        return json.dumps({"GEMINI_API_KEY": "from-aws-only-secret"})

    s_aws_only = _CredSettings(
        _env_file=None,  # type: ignore[call-arg]
        llm_provider="gemini",
        credential_source="aws_only",
        gemini_api_key="env-must-be-ignored",
        gemini_secret_id="ballast/gemini-prod",
        aws_region="us-west-2",
    )
    assert s_aws_only.resolve_gemini_api_key(fetch=_aws_fetch) == "from-aws-only-secret"
    assert fetched == [("ballast/gemini-prod", "us-west-2")]

    # env_first: rejects whitespace-only GEMINI_API_KEY without touching AWS.
    s_env_first_blank = _CredSettings(
        _env_file=None,  # type: ignore[call-arg]
        llm_provider="gemini",
        credential_source="env_first",
        gemini_api_key=" \t ",
        gemini_secret_id="ballast/gemini-prod",
    )
    with pytest.raises(RuntimeError, match="empty"):
        s_env_first_blank.resolve_gemini_api_key(fetch=_fail_aws)


def test_resolve_gemini_api_key_delegates_when_multi_provider_resolve_api_key_exists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_cloud_env(monkeypatch)
    delegated: list[tuple[str | None, Any]] = []

    class _MultiProviderSettings(Settings):
        def resolve_api_key(  # type: ignore[override]
            self, provider: str | None = None, *, fetch: Any = None
        ) -> str:
            delegated.append((provider, fetch))
            return "delegated-gemini-key"

    def _custom_fetch(_id: str, _region: str | None) -> str:
        return "unused"

    settings = _MultiProviderSettings(_env_file=None, llm_provider="gemini")  # type: ignore[call-arg]
    assert settings.resolve_gemini_api_key(fetch=_custom_fetch) == "delegated-gemini-key"
    assert delegated == [("gemini", _custom_fetch)]


# ---------------------------------------------------------------------------
# 11. Independent review findings regressions (F-04, F-10, F-11)
# ---------------------------------------------------------------------------


def test_f04_stream_completed_without_usage_metadata_raises_llm_error_with_none_partial() -> None:
    sse_no_usage = _sse_bytes(
        [
            {
                "candidates": [
                    {
                        "content": {"role": "model", "parts": [{"text": "Hello world"}]},
                        "finishReason": "STOP",
                    }
                ],
                "modelVersion": MODEL,
            }
        ]
    )
    client = GeminiLLMClient(
        TEST_KEY, request=lambda req, *, timeout: _FakeBinaryResponse(sse_no_usage)
    )
    stream = client.stream([{"role": "user", "content": "hi"}], model=MODEL)
    assert next(stream) == "Hello world"
    with pytest.raises(LLMError, match="missing Gemini usageMetadata") as caught:
        next(stream)

    assert partial_of(caught.value) is None
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None
    assert TEST_KEY not in "".join(traceback.format_exception(caught.value))

    # usageMetadata present but missing promptTokenCount must also raise with partial=None.
    sse_no_prompt = _sse_bytes(
        [
            {
                "candidates": [
                    {
                        "content": {"role": "model", "parts": [{"text": "Hello"}]},
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {"candidatesTokenCount": 5},
                "modelVersion": MODEL,
            }
        ]
    )
    client2 = GeminiLLMClient(
        TEST_KEY, request=lambda req, *, timeout: _FakeBinaryResponse(sse_no_prompt)
    )
    stream2 = client2.stream([{"role": "user", "content": "hi"}], model=MODEL)
    assert next(stream2) == "Hello"
    with pytest.raises(LLMError, match="missing Gemini usageMetadata") as caught2:
        next(stream2)
    assert partial_of(caught2.value) is None
    assert caught2.value.__cause__ is None
    assert caught2.value.__context__ is None


@pytest.mark.parametrize(
    ("events", "expected_text"),
    [
        (
            [
                {
                    "candidates": [
                        {
                            "content": {"role": "model", "parts": [{"text": "truncated"}]},
                            "finishReason": "MAX_TOKENS",
                        }
                    ]
                }
            ],
            "truncated",
        ),
        (
            [{"candidates": [{"content": {"role": "model", "parts": [{"text": "halfway"}]}}]}],
            "halfway",
        ),
        (
            [
                {
                    "candidates": [
                        {
                            "content": {"role": "model", "parts": [{"text": ""}]},
                            "finishReason": "STOP",
                        }
                    ]
                }
            ],
            None,
        ),
    ],
    ids=["max_tokens_no_usage", "missing_finish_no_usage", "empty_text_no_usage"],
)
def test_f04_stream_incomplete_without_usage_metadata_raises_incomplete_with_none_partial(
    events: list[dict[str, Any]], expected_text: str | None
) -> None:
    sse = _sse_bytes(events)
    client = GeminiLLMClient(TEST_KEY, request=lambda req, *, timeout: _FakeBinaryResponse(sse))
    stream = client.stream([{"role": "user", "content": "hi"}], model=MODEL)
    if expected_text is not None:
        assert next(stream) == expected_text
    with pytest.raises(LLMIncomplete) as caught:
        next(stream)
    assert partial_of(caught.value) is None


def test_f04_stream_completed_with_valid_usage_metadata_succeeds() -> None:
    sse = _sse_bytes(
        [
            {
                "candidates": [
                    {
                        "content": {"role": "model", "parts": [{"text": "Complete."}]},
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 42,
                    "candidatesTokenCount": 7,
                    "thoughtsTokenCount": 3,
                },
                "modelVersion": MODEL,
            }
        ]
    )
    client = GeminiLLMClient(TEST_KEY, request=lambda req, *, timeout: _FakeBinaryResponse(sse))
    chunks, resp = _exhaust(client.stream([{"role": "user", "content": "hi"}], model=MODEL))
    assert chunks == ["Complete."]
    assert (resp.input_tokens, resp.output_tokens) == (42, 10)


def test_f10_gemini_client_exposes_provider_attribute() -> None:
    client = GeminiLLMClient(TEST_KEY)
    assert client.provider == "gemini"
    assert GeminiLLMClient.provider == "gemini"


def test_f11_max_tokens_default_preserved_at_1024() -> None:
    assert inspect.signature(GeminiLLMClient.complete).parameters["max_tokens"].default == 1024
    assert inspect.signature(GeminiLLMClient.stream).parameters["max_tokens"].default == 1024


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (402, {"error": {"message": f"Payment required for {TEST_KEY}"}}),
        (
            429,
            {
                "error": {
                    "code": 429,
                    "status": "RESOURCE_EXHAUSTED",
                    "details": [
                        {
                            "@type": "type.googleapis.com/google.rpc.ErrorInfo",
                            "reason": "BILLING_DISABLED",
                        }
                    ],
                }
            },
        ),
        (
            429,
            {
                "error": {
                    "code": 429,
                    "reason": "CREDIT_BALANCE_EXHAUSTED",
                    "message": f"Out of credit ({TEST_KEY})",
                }
            },
        ),
        (
            403,
            {
                "error": {
                    "code": 403,
                    "details": [{"reason": "BILLING_DISABLED"}],
                }
            },
        ),
    ],
    ids=[
        "http_402",
        "429_billing_disabled",
        "429_credit_balance_exhausted",
        "403_billing_disabled",
    ],
)
def test_f11_credit_and_billing_exhaustion_raises_llm_credit_exhausted_without_retry(
    status: int, body: dict[str, Any]
) -> None:
    calls = 0
    sleeps: list[float] = []

    def transport(req: Request, *, timeout: float) -> Any:
        nonlocal calls
        calls += 1
        raise _http_error(req.full_url, status, body=body, headers={"Retry-After": "1"})

    client = GeminiLLMClient(TEST_KEY, request=transport, sleep=sleeps.append, max_retries=3)
    with pytest.raises(LLMCreditExhausted) as caught:
        client.complete([{"role": "user", "content": "hi"}], model=MODEL)

    assert calls == 1
    assert sleeps == []
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None
    assert TEST_KEY not in "".join(traceback.format_exception(caught.value))


def test_f11_ordinary_429_rate_limit_retries_and_never_raises_credit_exhausted() -> None:
    calls = 0
    sleeps: list[float] = []

    def transport(req: Request, *, timeout: float) -> Any:
        nonlocal calls
        calls += 1
        raise _http_error(
            req.full_url,
            429,
            body={
                "error": {
                    "code": 429,
                    "status": "RESOURCE_EXHAUSTED",
                    "message": "Rate limit exceeded; please retry shortly.",
                }
            },
        )

    client = GeminiLLMClient(
        TEST_KEY, request=transport, sleep=sleeps.append, max_retries=2, base_delay=0.25
    )
    with pytest.raises(LLMError) as caught:
        client.complete([{"role": "user", "content": "hi"}], model=MODEL)

    assert not isinstance(caught.value, LLMCreditExhausted)
    assert calls == 3
    assert sleeps == [0.25, 0.5]


@pytest.mark.parametrize("reason", ["BILLING_DISABLED", "CREDIT_BALANCE_EXHAUSTED"])
def test_f11_sse_error_billing_exhaustion_raises_llm_credit_exhausted(reason: str) -> None:
    ev1 = _sse_event(
        {
            "candidates": [{"content": {"parts": [{"text": "Start"}]}}],
            "usageMetadata": {
                "promptTokenCount": 50,
                "candidatesTokenCount": 2,
                "thoughtsTokenCount": 4,
            },
        }
    )
    ev2 = _sse_event(
        {
            "error": {
                "code": 429,
                "message": f"billing error {TEST_KEY}",
                "details": [{"reason": reason}],
            }
        }
    )
    client = GeminiLLMClient(
        TEST_KEY, request=lambda req, *, timeout: _IteratingStreamResponse([ev1, ev2])
    )
    stream = client.stream([{"role": "user", "content": "hi"}], model=MODEL)
    assert next(stream) == "Start"
    with pytest.raises(LLMCreditExhausted) as caught:
        next(stream)

    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None
    assert TEST_KEY not in "".join(traceback.format_exception(caught.value))
    partial = partial_of(caught.value)
    assert partial is not None
    assert (partial.input_tokens, partial.output_tokens) == (50, 6)


def test_f11_encode_messages_supports_list_text_blocks_and_rejects_invalid_payloads() -> None:
    captured: list[dict[str, Any]] = []

    def transport(req: Request, *, timeout: float) -> _FakeBinaryResponse:
        assert req.data is not None
        captured.append(json.loads(req.data.decode("utf-8")))
        return _FakeBinaryResponse(json.dumps(_ok_payload("ok")).encode("utf-8"))

    client = GeminiLLMClient(TEST_KEY, request=transport)
    messages: list[Any] = [
        {"role": "system", "content": [{"type": "text", "text": "System block"}]},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Hello "},
                {"type": "text", "text": "Gemini!"},
            ],
        },
        {"role": "assistant", "content": [{"type": "text", "text": "Hi there."}]},
    ]
    resp = client.complete(messages, model=MODEL, system="Base system")
    assert resp.text == "ok"
    assert captured[0]["systemInstruction"] == {"parts": [{"text": "Base system\n\nSystem block"}]}
    assert captured[0]["contents"] == [
        {"role": "user", "parts": [{"text": "Hello Gemini!"}]},
        {"role": "model", "parts": [{"text": "Hi there."}]},
    ]

    for bad_content in (
        [{"type": "image", "url": "https://example.test/a.png"}],
        [{"type": "text", "text": 123}],
        42,
    ):
        with pytest.raises(LLMError, match="content"):
            client.complete(
                [{"role": "user", "content": bad_content}],  # type: ignore[list-item]
                model=MODEL,
            )
