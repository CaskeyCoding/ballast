"""OpenAI Responses API adapter for the non-streaming LLM client seam."""

from __future__ import annotations

import json
import math
import ssl
import time
import urllib.request
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, suppress
from datetime import UTC
from email.utils import parsedate_to_datetime
from http.client import HTTPException
from typing import Any, BinaryIO, Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request

from ballast.core.config import OPENAI_MODELS
from ballast.core.llm import (
    DEFAULT_MAX_TOKENS,
    LLMError,
    LLMIncomplete,
    LLMRefusal,
    LLMResponse,
    Message,
    attach_partial,
)

_RESPONSES_URL = "https://api.openai.com/v1/responses"
_TIMEOUT_SECONDS = 60.0

# OpenAI asks clients to wait at least as long as Retry-After says. A longer wait than this fails
# the call instead, because retrying sooner would only be refused again.
_MAX_RETRY_AFTER_SECONDS = 60.0

# Errors that a retry cannot fix: the account is out of credit or at a spending limit.
_BILLING_ERRORS = frozenset(
    {
        "insufficient_quota",
        "credit_balance_exhausted",
        "organization_spend_limit_exceeded",
        "project_spend_limit_exceeded",
        "api_key_spend_limit_exceeded",
        "organization_usage_limit_exceeded",
    }
)


class OpenRequest(Protocol):
    def __call__(self, request: Request, *, timeout: float) -> AbstractContextManager[BinaryIO]: ...


class _RejectRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(
        self, req: Request, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> None:
        return None


class OpenAIClient:
    """Complete a request with GPT-5.4 mini. Inject transport and sleep for offline tests."""

    def __init__(
        self,
        api_key: str,
        *,
        request: OpenRequest | None = None,
        sleep: Callable[[float], None] = time.sleep,
        max_retries: int = 2,
    ) -> None:
        if not 0 <= max_retries <= 3:
            raise ValueError("OpenAI max_retries must be between 0 and 3")
        self._api_key = api_key
        self._request = (
            request if request is not None else urllib.request.build_opener(_RejectRedirects()).open
        )
        self._sleep = sleep
        self._max_retries = max_retries

    def complete(
        self,
        messages: Sequence[Message],
        *,
        model: str,
        system: str | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = 0.0,
    ) -> LLMResponse:
        if model not in OPENAI_MODELS:
            raise LLMError("unsupported OpenAI model")
        # Use provider default sampling for this supported model family.
        payload: dict[str, Any] = {
            "model": model,
            "input": list(messages),
            "max_output_tokens": max(16, max_tokens),
            "reasoning": {"effort": "none"},
            "store": False,
        }
        if system is not None:
            payload["instructions"] = system
        request = Request(
            _RESPONSES_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        for attempt in range(self._max_retries + 1):
            failure = "OpenAI Responses transport failed"
            retry = False
            delay = 0.5 * 2**attempt
            try:
                with self._request(request, timeout=_TIMEOUT_SECONDS) as response:
                    body = response.read()
            except HTTPError as exc:
                failure = f"OpenAI Responses returned HTTP {exc.code}"
                retry = exc.code == 429 or 500 <= exc.code < 600
                billing = _billing_error(exc)
                wait = _retry_after(exc)
                if billing is not None:
                    failure += f" ({billing})"
                    retry = False
                elif retry and wait is not None:
                    delay = max(delay, wait)
                    if delay > _MAX_RETRY_AFTER_SECONDS:
                        failure += f" and asked for a wait of {delay:.0f} seconds"
                        retry = False
                with suppress(OSError):
                    exc.close()
            except URLError as exc:
                retry = not isinstance(exc.reason, ssl.SSLError)
            except (ConnectionError, TimeoutError):
                retry = True
            except (OSError, HTTPException, ValueError):
                pass
            else:
                return _read_reply(body, model)

            # Raise outside the exception handler to discard the original transport error.
            if not retry or attempt == self._max_retries:
                raise LLMError(failure)
            self._sleep(delay)
        raise AssertionError("OpenAI retry loop ended without a result")


def _billing_error(exc: HTTPError) -> str | None:
    """Return the known billing error the service reported, if any, and never other body text."""
    with suppress(OSError, HTTPException, ValueError, RecursionError):
        body = json.loads(exc.read())
        error = body.get("error") if isinstance(body, dict) else None
        if isinstance(error, dict):
            for value in (error.get("code"), error.get("type")):
                if isinstance(value, str) and value in _BILLING_ERRORS:
                    return value
    return None


def _retry_after(exc: HTTPError) -> float | None:
    """Seconds to wait, from a Retry-After header in seconds or as an HTTP date."""
    value = exc.headers.get("Retry-After") if exc.headers else None
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            when = parsedate_to_datetime(value)
        except ValueError:
            return None
        if when.tzinfo is None:
            when = when.replace(tzinfo=UTC)
        seconds = when.timestamp() - time.time()
    return None if math.isnan(seconds) else max(0.0, seconds)


def _read_reply(body: bytes, requested: str) -> LLMResponse:
    """Return a complete reply. The error for any other reply carries the tokens it was billed."""
    try:
        raw = json.loads(body)
    except (ValueError, RecursionError):
        raw = None
    if not isinstance(raw, dict):
        raise LLMError("malformed OpenAI Responses payload")
    try:
        return _parse_response(raw)
    except LLMError as exc:
        attach_partial(exc, _billed(raw, requested))
        raise


def _billed(raw: dict[str, Any], requested: str) -> LLMResponse | None:
    try:
        input_tokens, output_tokens = _usage(raw)
    except LLMError:
        return None
    model = raw.get("model")
    known = isinstance(model, str) and model in OPENAI_MODELS
    return LLMResponse("", str(model) if known else requested, input_tokens, output_tokens)


def _usage(raw: dict[str, Any]) -> tuple[int, int]:
    usage = raw.get("usage")
    if not isinstance(usage, dict):
        raise LLMError("missing OpenAI token usage")
    input_tokens = usage.get("input_tokens")
    output_tokens = usage.get("output_tokens")
    if type(input_tokens) is not int or type(output_tokens) is not int:
        raise LLMError("invalid OpenAI token usage")
    if input_tokens < 0 or output_tokens < 0:
        raise LLMError("invalid OpenAI token usage")
    return input_tokens, output_tokens


def _require_completed(raw: dict[str, Any]) -> None:
    status = raw.get("status")
    if status == "completed":
        return
    if status != "incomplete":
        raise LLMError("OpenAI Responses request did not complete")
    details = raw.get("incomplete_details")
    reason = details.get("reason") if isinstance(details, dict) else None
    if reason == "content_filter":
        raise LLMRefusal("OpenAI Responses stopped the reply (content_filter)")
    if reason == "max_output_tokens":
        raise LLMIncomplete("OpenAI Responses stopped early (max_output_tokens)")
    raise LLMIncomplete("OpenAI Responses stopped early")


def _parse_response(raw: dict[str, Any]) -> LLMResponse:
    _require_completed(raw)

    model = raw.get("model")
    if not isinstance(model, str) or model not in OPENAI_MODELS:
        raise LLMError("unexpected OpenAI response model")
    input_tokens, output_tokens = _usage(raw)

    output = raw.get("output")
    if not isinstance(output, list):
        raise LLMError("malformed OpenAI Responses output")
    text: list[str] = []
    for item in output:
        if not isinstance(item, dict):
            raise LLMError("malformed OpenAI Responses output item")
        if item.get("type") != "message":
            continue
        content = item.get("content")
        if not isinstance(content, list):
            raise LLMError("malformed OpenAI Responses message content")
        for part in content:
            if not isinstance(part, dict):
                raise LLMError("malformed OpenAI Responses content item")
            if part.get("type") == "refusal":
                raise LLMRefusal("OpenAI Responses returned a refusal")
            part_text = part.get("text")
            if part.get("type") != "output_text" or not isinstance(part_text, str):
                raise LLMError("malformed OpenAI Responses content item")
            text.append(part_text)
    output_text = "".join(text)
    if not output_text.strip():
        raise LLMIncomplete("OpenAI Responses returned empty text")
    return LLMResponse(output_text, model, input_tokens, output_tokens)
