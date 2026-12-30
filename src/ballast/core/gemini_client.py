"""Opt-in Google Gemini provider using Python stdlib HTTPS.

Implements both `LLMClient` (`generateContent`) and `StreamingClient`
(`streamGenerateContent?alt=sse`) with zero third-party HTTP dependencies:
- Passes `GEMINI_API_KEY` exclusively in the `x-goog-api-key` HTTP header (never in URLs).
- Refuses all HTTP 3xx redirects so credentials can never be forwarded to another host.
- Redacts API keys from `repr`, logs, and exceptions (discarding raw transport tracebacks).
- Enforces the `CORE-11` context-window guard (`core/tokens.py`) prior to any request.
- Honors `Retry-After` (and Google `RetryInfo`) up to 60s; fast-fails on waits > 60s or
  quota/billing exhaustion.
- Rejects unusable replies strictly: `SAFETY`, `RECITATION`, `PROHIBITED_CONTENT`, `BLOCKLIST`
  (and prompt blocks) raise `LLMRefusal`; `MAX_TOKENS`, unexpected finish reasons, or empty text
  raise `LLMIncomplete`.
- Meters `promptTokenCount`, `candidatesTokenCount`, and `thoughtsTokenCount` (including partial
  counts attached to exceptions on interrupted, closed, refused, or truncated streams).
"""

from __future__ import annotations

import json
import logging
import math
import re
import ssl
import time
import urllib.parse
import urllib.request
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import AbstractContextManager, suppress
from datetime import UTC
from email.utils import parsedate_to_datetime
from http.client import HTTPException
from typing import Any, BinaryIO, Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request

from ballast.core import tokens as _tokens
from ballast.core.llm import (
    LLMCreditExhausted,
    LLMError,
    LLMIncomplete,
    LLMRefusal,
    LLMResponse,
    Message,
    attach_partial,
    partial_of,
)
from ballast.core.redact import redact
from ballast.core.tokens import CONTEXT_GUARD_FRACTION, check_context_window

logger = logging.getLogger(__name__)

_DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
_TIMEOUT_SECONDS = 60.0
_MAX_RETRY_AFTER_SECONDS = 60.0
_SAFE_MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_GOOGLE_KEY_RE = re.compile(r"AIza[0-9A-Za-z_-]{20,}")
_KEY_PARAM_RE = re.compile(r"([?&]key=)[^&\s\"']+", re.IGNORECASE)
_HEADER_KEY_RE = re.compile(r"(x-goog-api-key\s*[:=]\s*)[^\s,;\"']+", re.IGNORECASE)
_RETRY_DELAY_RE = re.compile(r"^(\d+(?:\.\d+)?)s$")

_REFUSAL_FINISH_REASONS = frozenset(
    {
        "SAFETY",
        "RECITATION",
        "PROHIBITED_CONTENT",
        "BLOCKLIST",
        "SPII",
        "LANGUAGE",
        "IMAGE_SAFETY",
        "IMAGE_PROHIBITED_CONTENT",
        "IMAGE_RECITATION",
    }
)

_FINISHED_REASONS = frozenset({"STOP"})

# Explicit credit/billing exhaustion reasons that raise LLMCreditExhausted (never retried).
_CREDIT_EXHAUSTION_REASONS = frozenset(
    {
        "BILLING_DISABLED",
        "BILLING_NOT_ACTIVE",
        "ACCOUNT_STATE_INVALID",
        "CREDIT_BALANCE_EXHAUSTED",
        "SPEND_LIMIT_EXCEEDED",
        "CONSUMER_SUSPENDED",
    }
)

_CREDIT_EXHAUSTION_MESSAGE_MARKERS = (
    "billing_disabled",
    "billing disabled",
    "billing not active",
    "billing is not enabled",
    "credit_balance_exhausted",
    "out of credit",
    "payment required",
    "spend limit",
)

# Non-transient billing/quota error codes or ErrorInfo reasons that retrying cannot resolve.
_EXHAUSTION_REASONS = _CREDIT_EXHAUSTION_REASONS | frozenset(
    {
        "INSUFFICIENT_QUOTA",
        "QUOTA_EXCEEDED",
        "DAILY_QUOTA_EXCEEDED",
        "FREE_TIER_QUOTA_EXCEEDED",
        "RESOURCE_EXHAUSTED_QUOTA",
    }
)

_EXHAUSTION_QUOTA_MARKERS = (
    "perday",
    "daily",
    "monthly",
    "freetier",
    "billing",
    "spendlimit",
    "quotaexceeded",
)

_EXHAUSTION_MESSAGE_MARKERS = (
    "exceeded your current quota",
    "billing",
    "insufficient_quota",
    "credit_balance_exhausted",
    "quota exhausted",
    "daily limit",
    "spend limit",
    "payment required",
)


class OpenRequest(Protocol):
    """Injectable transport seam matching `urllib.request.OpenerDirector.open`."""

    def __call__(
        self, request: Request, /, *, timeout: float
    ) -> AbstractContextManager[BinaryIO]: ...


class _RejectRedirects(urllib.request.HTTPRedirectHandler):
    """Refuse all HTTP 3xx redirects so `x-goog-api-key` is never forwarded to another host."""

    def redirect_request(
        self, req: Request, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> None:
        return None


def redact_gemini_secret(text: str, api_key: str = "") -> str:
    """Scrub the configured Gemini key, Google key shapes, and generic secrets from text."""
    if not text:
        return text
    cleaned = text
    if api_key:
        cleaned = cleaned.replace(api_key, "[REDACTED_API_KEY]")
        encoded = urllib.parse.quote(api_key, safe="")
        if encoded and encoded != api_key:
            cleaned = cleaned.replace(encoded, "[REDACTED_API_KEY]")
    cleaned = _GOOGLE_KEY_RE.sub("[REDACTED_API_KEY]", cleaned)
    cleaned = _KEY_PARAM_RE.sub(r"\1[REDACTED_API_KEY]", cleaned)
    cleaned = _HEADER_KEY_RE.sub(r"\1[REDACTED_API_KEY]", cleaned)
    return redact(cleaned)


def _validate_base_url(base_url: str) -> str:
    parsed = urllib.parse.urlparse(base_url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError("Gemini base_url must be a valid https:// URL")
    if parsed.query or parsed.fragment or parsed.username or parsed.password:
        raise ValueError("Gemini base_url must not contain query parameters, fragments, or creds")
    return base_url.rstrip("/")


def _validate_model(model: str) -> str:
    if not isinstance(model, str) or ".." in model or not _SAFE_MODEL_RE.match(model):
        raise LLMError("invalid Gemini model identifier")
    return model


class GeminiLLMClient:
    """`LLMClient` and `StreamingClient` backed by the Gemini REST API over stdlib HTTPS."""

    provider: str = "gemini"

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = _DEFAULT_BASE_URL,
        request: OpenRequest | None = None,
        sleep: Callable[[float], None] = time.sleep,
        max_retries: int = 2,
        base_delay: float = 0.5,
        timeout: float = _TIMEOUT_SECONDS,
        context_guard_fraction: float = CONTEXT_GUARD_FRACTION,
        context_limit: int | None = None,
    ) -> None:
        if not isinstance(api_key, str) or not api_key.strip():
            raise ValueError("Gemini API key must be non-empty")
        if not 0 <= max_retries <= 5:
            raise ValueError("Gemini max_retries must be between 0 and 5")
        if timeout <= 0:
            raise ValueError("Gemini timeout must be positive")
        if base_delay < 0:
            raise ValueError("Gemini base_delay must be non-negative")
        self._api_key = api_key.strip()
        self._base_url = _validate_base_url(base_url)
        opener = urllib.request.build_opener(_RejectRedirects())

        def _default_open(request: Request, *, timeout: float) -> AbstractContextManager[BinaryIO]:
            resp: AbstractContextManager[BinaryIO] = opener.open(request, timeout=timeout)
            return resp

        self._request: OpenRequest = request if request is not None else _default_open
        self._sleep = sleep
        self._max_retries = max_retries
        self._base_delay = base_delay
        self._timeout = timeout
        self._context_guard_fraction = context_guard_fraction
        self._context_limit = context_limit

    def __repr__(self) -> str:
        return f"GeminiLLMClient(base_url={self._base_url!r}, max_retries={self._max_retries})"

    __str__ = __repr__

    def _sanitize(self, message: str) -> str:
        return redact_gemini_secret(message, self._api_key)

    def _build_request(
        self,
        messages: Sequence[Message],
        *,
        model: str,
        system: str | None,
        max_tokens: int,
        temperature: float,
        stream: bool,
    ) -> Request:
        safe_model = _validate_model(model)
        if max_tokens <= 0:
            raise LLMError("max_tokens must be positive")
        contents, system_parts = _encode_messages(messages, system)
        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "maxOutputTokens": max_tokens,
                "temperature": temperature,
            },
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}

        suffix = "streamGenerateContent?alt=sse" if stream else "generateContent"
        url = f"{self._base_url}/models/{safe_model}:{suffix}"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
        }
        if stream:
            headers["Accept"] = "text/event-stream"
        return Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )

    def _open_with_retries(self, req: Request, *, model: str) -> AbstractContextManager[BinaryIO]:
        for attempt in range(self._max_retries + 1):
            error_cls: type[LLMError] = LLMError
            failure = f"Gemini API transport failed for model {model!r}"
            retry = False
            delay = self._base_delay * (2**attempt)
            try:
                ctx = self._request(req, timeout=self._timeout)
                return ctx
            except HTTPError as exc:
                error_cls, failure, retry, delay = self._classify_http_error(
                    exc, delay=delay, model=model
                )
                with suppress(OSError):
                    exc.close()
            except URLError as exc:
                retry = not isinstance(exc.reason, ssl.SSLError)
                if not retry:
                    failure = f"Gemini API TLS error for model {model!r}"
            except (ConnectionError, TimeoutError):
                retry = True
            except (OSError, HTTPException, ValueError):
                retry = False

            safe_failure = self._sanitize(failure)
            if not retry or attempt == self._max_retries:
                logger.warning("%s", safe_failure)
                raise error_cls(safe_failure)
            logger.info(
                "Gemini API transient failure for model %r (attempt %d/%d); retrying in %.2fs",
                model,
                attempt + 1,
                self._max_retries,
                delay,
            )
            self._sleep(delay)
        raise AssertionError("Gemini retry loop ended without a result")

    def _classify_http_error(
        self, exc: HTTPError, *, delay: float, model: str
    ) -> tuple[type[LLMError], str, bool, float]:
        code = exc.code
        if 300 <= code < 400:
            return (
                LLMError,
                f"Gemini API refused HTTP redirect ({code}) for model {model!r}",
                False,
                delay,
            )

        raw_body = _read_error_body(exc)
        if code == 402:
            return (
                LLMCreditExhausted,
                f"Gemini API returned HTTP 402 (quota/billing exhausted) for model {model!r}",
                False,
                delay,
            )

        credit = _credit_exhaustion_error(raw_body)
        if credit is not None:
            return (
                LLMCreditExhausted,
                f"Gemini API returned HTTP {code} ({credit}) for model {model!r}",
                False,
                delay,
            )

        exhaustion = _quota_or_billing_error(raw_body)
        if exhaustion is not None:
            return (
                LLMError,
                f"Gemini API returned HTTP {code} ({exhaustion}) for model {model!r}",
                False,
                delay,
            )

        retry = code == 429 or 500 <= code < 600
        failure = f"Gemini API returned HTTP {code} for model {model!r}"
        if retry:
            wait = _retry_after(exc, raw_body)
            if wait is not None:
                if math.isinf(wait) or wait > _MAX_RETRY_AFTER_SECONDS:
                    wait_desc = "inf" if math.isinf(wait) else f"{wait:.0f}"
                    return (
                        LLMError,
                        f"{failure} and asked for a wait of {wait_desc} seconds (limit 60s)",
                        False,
                        delay,
                    )
                delay = max(delay, wait)
                if delay > _MAX_RETRY_AFTER_SECONDS:
                    return (
                        LLMError,
                        f"{failure} and asked for a wait of {delay:.0f} seconds (limit 60s)",
                        False,
                        delay,
                    )
        return LLMError, failure, retry, delay

    def complete(
        self,
        messages: Sequence[Message],
        *,
        model: str,
        system: str | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> LLMResponse:
        safe_model = _validate_model(model)
        check_context_window(
            messages,
            model=safe_model,
            system=system,
            max_tokens=max_tokens,
            context_limit=self._context_limit,
            fraction=self._context_guard_fraction,
        )
        req = self._build_request(
            messages,
            model=safe_model,
            system=system,
            max_tokens=max_tokens,
            temperature=temperature,
            stream=False,
        )

        for attempt in range(self._max_retries + 1):
            error_cls: type[LLMError] = LLMError
            failure = f"Gemini API transport failed for model {safe_model!r}"
            retry = False
            delay = self._base_delay * (2**attempt)
            try:
                with self._request(req, timeout=self._timeout) as response:
                    _check_response_redirect(response, safe_model)
                    body = response.read()
            except LLMError:
                raise
            except HTTPError as exc:
                error_cls, failure, retry, delay = self._classify_http_error(
                    exc, delay=delay, model=safe_model
                )
                with suppress(OSError):
                    exc.close()
            except URLError as exc:
                retry = not isinstance(exc.reason, ssl.SSLError)
                if not retry:
                    failure = f"Gemini API TLS error for model {safe_model!r}"
            except (ConnectionError, TimeoutError):
                retry = True
            except (OSError, HTTPException, ValueError):
                retry = False
            else:
                return _parse_complete_body(body, safe_model, self._api_key)

            safe_failure = self._sanitize(failure)
            if not retry or attempt == self._max_retries:
                logger.warning("%s", safe_failure)
                raise error_cls(safe_failure)
            logger.info(
                "Gemini API transient failure for model %r (attempt %d/%d); retrying in %.2fs",
                safe_model,
                attempt + 1,
                self._max_retries,
                delay,
            )
            self._sleep(delay)
        raise AssertionError("Gemini retry loop ended without a result")

    def stream(
        self,
        messages: Sequence[Message],
        *,
        model: str,
        system: str | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> Generator[str, None, LLMResponse]:
        safe_model = _validate_model(model)
        check_context_window(
            messages,
            model=safe_model,
            system=system,
            max_tokens=max_tokens,
            context_limit=self._context_limit,
            fraction=self._context_guard_fraction,
        )
        req = self._build_request(
            messages,
            model=safe_model,
            system=system,
            max_tokens=max_tokens,
            temperature=temperature,
            stream=True,
        )
        ctx = self._open_with_retries(req, model=safe_model)

        collected_text: list[str] = []
        response_model = safe_model
        prompt_tokens = 0
        candidates_tokens = 0
        thoughts_tokens = 0
        has_usage = False
        has_prompt_tokens = False
        finish_reason: str | None = None
        last_event: dict[str, Any] | None = None

        def _current_partial() -> LLMResponse | None:
            if not has_usage or not has_prompt_tokens:
                return None
            return LLMResponse(
                text="".join(collected_text),
                model=response_model,
                input_tokens=prompt_tokens,
                output_tokens=candidates_tokens + thoughts_tokens,
                stop_reason=finish_reason,
            )

        stream_error: LLMError | None = None
        try:
            with ctx as response:
                _check_response_redirect(response, safe_model)
                for data_str in _iter_sse_data(response):
                    event: Any = None
                    try:
                        event = json.loads(data_str)
                    except (ValueError, RecursionError):
                        event = None
                    if not isinstance(event, dict):
                        err = LLMError(
                            self._sanitize(f"malformed Gemini SSE payload for model {safe_model!r}")
                        )
                        attach_partial(err, _current_partial())
                        raise err
                    if "error" in event:
                        credit = _credit_exhaustion_error(event)
                        if credit is not None:
                            err = LLMCreditExhausted(
                                self._sanitize(
                                    f"Gemini stream returned an error ({credit}) "
                                    f"for model {response_model!r}"
                                )
                            )
                        else:
                            err = LLMError(
                                self._sanitize(
                                    f"Gemini stream returned an error for model {response_model!r}"
                                )
                            )
                        attach_partial(err, _current_partial())
                        raise err
                    last_event = event

                    mv = event.get("modelVersion")
                    if isinstance(mv, str) and mv.strip():
                        response_model = mv.strip()

                    usage = _extract_usage(event, require=False)
                    if usage is not None:
                        p_tok, c_tok, t_tok = usage
                        prompt_tokens = max(prompt_tokens, p_tok)
                        candidates_tokens = max(candidates_tokens, c_tok)
                        thoughts_tokens = max(thoughts_tokens, t_tok)
                        has_usage = True
                        raw_usage = event.get("usageMetadata")
                        if (
                            isinstance(raw_usage, dict)
                            and raw_usage.get("promptTokenCount") is not None
                        ):
                            has_prompt_tokens = True

                    block_reason = _prompt_block_reason(event)
                    if block_reason is not None:
                        refusal = LLMRefusal(
                            self._sanitize(
                                f"Gemini blocked the prompt ({block_reason}) "
                                f"for model {response_model!r}"
                            )
                        )
                        attach_partial(refusal, _current_partial())
                        raise refusal

                    chunk_text, chunk_finish = _extract_candidate(event)
                    if chunk_finish is not None:
                        finish_reason = chunk_finish
                    if chunk_finish in _REFUSAL_FINISH_REASONS:
                        refusal = LLMRefusal(
                            self._sanitize(
                                f"Gemini refused the reply ({chunk_finish}) "
                                f"for model {response_model!r}"
                            )
                        )
                        attach_partial(refusal, _current_partial())
                        raise refusal
                    if chunk_text:
                        collected_text.append(chunk_text)
                        yield chunk_text
        except BaseException as exc:
            partial = _current_partial()
            if isinstance(exc, LLMError):
                if partial_of(exc) is None:
                    attach_partial(exc, partial)
                raise
            if isinstance(exc, Exception):
                stream_error = LLMError(
                    self._sanitize(f"Gemini streaming failed for model {safe_model!r}")
                )
                attach_partial(stream_error, partial)
            else:
                attach_partial(exc, partial)
                raise

        if stream_error is not None:
            raise stream_error

        final_text = "".join(collected_text)
        if not has_usage or not has_prompt_tokens:
            _raise_if_unusable_without_usage(
                final_text=final_text,
                finish_reason=finish_reason,
                model=response_model,
                api_key=self._api_key,
            )
            raise LLMError(
                self._sanitize(
                    f"missing Gemini usageMetadata in completed stream for model {response_model!r}"
                )
            )
        final_resp = LLMResponse(
            text=final_text,
            model=response_model,
            input_tokens=prompt_tokens,
            output_tokens=candidates_tokens + thoughts_tokens,
            stop_reason=finish_reason,
            raw=last_event,
        )
        return _require_usable_reply(final_resp, api_key=self._api_key)


def _check_response_redirect(response: Any, model: str) -> None:
    status = getattr(response, "status", None)
    if status is None:
        getcode = getattr(response, "getcode", None)
        if callable(getcode):
            status = getcode()
    if isinstance(status, int) and 300 <= status < 400:
        raise LLMError(f"Gemini API refused HTTP redirect ({status}) for model {model!r}")


def _normalize_message_content(msg: Mapping[str, Any]) -> str:
    """Normalize string or list-of-text-blocks message content consistently across providers."""
    content = msg.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, Mapping):
                block_type = block.get("type")
                if block_type is not None and block_type != "text":
                    raise LLMError(f"unsupported Gemini message content block type: {block_type!r}")
                text = block.get("text")
                if not isinstance(text, str):
                    raise LLMError("invalid Gemini message content block: expected string text")
                parts.append(text)
            elif isinstance(block, str):
                parts.append(block)
            else:
                raise LLMError("invalid Gemini message content block")
        helper = getattr(_tokens, "message_text", None)
        if callable(helper):
            return str(helper(msg))
        return "".join(parts)
    raise LLMError("invalid Gemini message content: expected string or list of text blocks")


def _encode_messages(
    messages: Sequence[Mapping[str, Any]], system: str | None
) -> tuple[list[dict[str, Any]], list[str]]:
    system_parts: list[str] = []
    if system is not None and system != "":
        system_parts.append(system)
    contents: list[dict[str, Any]] = []
    for msg in messages:
        role = msg.get("role")
        text = _normalize_message_content(msg)
        if role == "system":
            if text:
                system_parts.append(text)
            continue
        if role == "user":
            gemini_role = "user"
        elif role == "assistant":
            gemini_role = "model"
        else:
            raise LLMError(f"unsupported message role for Gemini: {role!r}")
        contents.append({"role": gemini_role, "parts": [{"text": text}]})
    return contents, system_parts


def _read_error_body(exc: HTTPError) -> dict[str, Any] | None:
    with suppress(OSError, HTTPException, ValueError, RecursionError):
        raw = exc.read()
        if not raw:
            return None
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    return None


def _credit_exhaustion_error(body: dict[str, Any] | None) -> str | None:
    """Return a safe reason string for explicit credit/billing exhaustion, else None."""
    if not isinstance(body, dict):
        return None
    error = body.get("error")
    if not isinstance(error, dict):
        return None

    for key in ("reason", "code", "status"):
        val = error.get(key)
        if isinstance(val, str) and val.upper() in _CREDIT_EXHAUSTION_REASONS:
            return f"quota/billing exhausted: {val.upper()}"

    details = error.get("details")
    if isinstance(details, list):
        for detail in details:
            if not isinstance(detail, dict):
                continue
            reason = detail.get("reason")
            if isinstance(reason, str) and reason.upper() in _CREDIT_EXHAUSTION_REASONS:
                return f"quota/billing exhausted: {reason.upper()}"

    msg = error.get("message")
    if isinstance(msg, str):
        lower = msg.lower()
        if any(marker in lower for marker in _CREDIT_EXHAUSTION_MESSAGE_MARKERS):
            return "quota/billing exhausted"
    return None


def _quota_or_billing_error(body: dict[str, Any] | None) -> str | None:
    if not isinstance(body, dict):
        return None
    error = body.get("error")
    if not isinstance(error, dict):
        return None

    for key in ("reason", "code", "status"):
        val = error.get(key)
        if isinstance(val, str) and val.upper() in _EXHAUSTION_REASONS:
            return f"quota/billing exhausted: {val.upper()}"

    details = error.get("details")
    if isinstance(details, list):
        for detail in details:
            if not isinstance(detail, dict):
                continue
            reason = detail.get("reason")
            if isinstance(reason, str) and reason.upper() in _EXHAUSTION_REASONS:
                return f"quota/billing exhausted: {reason.upper()}"
            violations = detail.get("violations")
            if isinstance(violations, list):
                for violation in violations:
                    if not isinstance(violation, dict):
                        continue
                    blob = " ".join(
                        str(violation.get(field, ""))
                        for field in ("quotaId", "subject", "description")
                    ).lower()
                    if any(marker in blob for marker in _EXHAUSTION_QUOTA_MARKERS):
                        return "quota/billing exhausted"

    msg = error.get("message")
    if isinstance(msg, str):
        lower = msg.lower()
        if any(marker in lower for marker in _EXHAUSTION_MESSAGE_MARKERS):
            return "quota/billing exhausted"
    return None


def _retry_after(exc: HTTPError, body: dict[str, Any] | None) -> float | None:
    """Parse Retry-After header (seconds or HTTP-date), falling back to Google RetryInfo."""
    value = exc.headers.get("Retry-After") if exc.headers else None
    if value is not None:
        try:
            seconds = float(value)
        except ValueError:
            try:
                when = parsedate_to_datetime(value)
            except (TypeError, ValueError):
                seconds = math.nan
            else:
                if when.tzinfo is None:
                    when = when.replace(tzinfo=UTC)
                seconds = when.timestamp() - time.time()
        if not math.isnan(seconds):
            return max(0.0, seconds)

    if isinstance(body, dict):
        error = body.get("error")
        details = error.get("details") if isinstance(error, dict) else None
        if isinstance(details, list):
            for detail in details:
                if not isinstance(detail, dict):
                    continue
                delay_str = detail.get("retryDelay")
                if isinstance(delay_str, str):
                    match = _RETRY_DELAY_RE.match(delay_str.strip())
                    if match:
                        return max(0.0, float(match.group(1)))
    return None


def _non_neg_int(val: Any, *, field: str) -> int:
    if type(val) is not int or val < 0:
        raise LLMError(f"invalid Gemini usage field: {field}")
    return val


def _extract_usage(raw: dict[str, Any], *, require: bool) -> tuple[int, int, int] | None:
    usage = raw.get("usageMetadata")
    if usage is None:
        if require:
            raise LLMError("missing Gemini usageMetadata")
        return None
    if not isinstance(usage, dict):
        raise LLMError("invalid Gemini usageMetadata")

    prompt_raw = usage.get("promptTokenCount")
    if prompt_raw is None:
        if require:
            raise LLMError("missing Gemini promptTokenCount")
        prompt_tokens = 0
    else:
        prompt_tokens = _non_neg_int(prompt_raw, field="promptTokenCount")

    cand_raw = usage.get("candidatesTokenCount")
    candidates_tokens = (
        0 if cand_raw is None else _non_neg_int(cand_raw, field="candidatesTokenCount")
    )

    thoughts_raw = usage.get("thoughtsTokenCount")
    thoughts_tokens = (
        0 if thoughts_raw is None else _non_neg_int(thoughts_raw, field="thoughtsTokenCount")
    )
    return prompt_tokens, candidates_tokens, thoughts_tokens


def _prompt_block_reason(raw: dict[str, Any]) -> str | None:
    feedback = raw.get("promptFeedback")
    if not isinstance(feedback, dict):
        return None
    reason = feedback.get("blockReason")
    if isinstance(reason, str) and reason.strip():
        return reason.strip()
    return None


def _extract_candidate(raw: dict[str, Any]) -> tuple[str, str | None]:
    candidates = raw.get("candidates")
    if candidates is None:
        return "", None
    if not isinstance(candidates, list):
        raise LLMError("malformed Gemini candidates list")
    if not candidates:
        return "", None
    first = candidates[0]
    if not isinstance(first, dict):
        raise LLMError("malformed Gemini candidate item")

    finish_raw = first.get("finishReason")
    finish_reason = finish_raw if isinstance(finish_raw, str) and finish_raw.strip() else None

    content = first.get("content")
    if content is None:
        return "", finish_reason
    if not isinstance(content, dict):
        raise LLMError("malformed Gemini candidate content")

    parts = content.get("parts")
    if parts is None:
        return "", finish_reason
    if not isinstance(parts, list):
        raise LLMError("malformed Gemini candidate parts")

    chunks: list[str] = []
    for part in parts:
        if not isinstance(part, dict):
            raise LLMError("malformed Gemini content part")
        if part.get("thought") is True:
            continue
        text = part.get("text")
        if text is not None:
            if not isinstance(text, str):
                raise LLMError("malformed Gemini part text")
            chunks.append(text)
    return "".join(chunks), finish_reason


def _raise_if_unusable_without_usage(
    *, final_text: str, finish_reason: str | None, model: str, api_key: str
) -> None:
    """Raise refusal/incomplete errors with partial=None when stream never reported usage."""
    if finish_reason in _REFUSAL_FINISH_REASONS:
        raise LLMRefusal(
            redact_gemini_secret(
                f"Gemini refused the reply ({finish_reason}) for model {model!r}",
                api_key,
            )
        )
    if finish_reason not in _FINISHED_REASONS:
        reason = finish_reason or "missing finishReason"
        raise LLMIncomplete(
            redact_gemini_secret(
                f"Gemini stopped early ({reason}) for model {model!r}",
                api_key,
            )
        )
    if not final_text.strip():
        raise LLMIncomplete(
            redact_gemini_secret(
                f"Gemini returned empty text for model {model!r}",
                api_key,
            )
        )


def _require_usable_reply(resp: LLMResponse, *, api_key: str) -> LLMResponse:
    error: LLMError
    if resp.stop_reason in _REFUSAL_FINISH_REASONS:
        error = LLMRefusal(
            redact_gemini_secret(
                f"Gemini refused the reply ({resp.stop_reason}) for model {resp.model!r}",
                api_key,
            )
        )
    elif resp.stop_reason not in _FINISHED_REASONS:
        reason = resp.stop_reason or "missing finishReason"
        error = LLMIncomplete(
            redact_gemini_secret(
                f"Gemini stopped early ({reason}) for model {resp.model!r}",
                api_key,
            )
        )
    elif not resp.text.strip():
        error = LLMIncomplete(
            redact_gemini_secret(
                f"Gemini returned empty text for model {resp.model!r}",
                api_key,
            )
        )
    else:
        return resp
    attach_partial(error, resp)
    raise error


def _parse_complete_body(body: bytes, requested_model: str, api_key: str) -> LLMResponse:
    try:
        raw = json.loads(body)
    except (ValueError, RecursionError):
        raw = None
    if not isinstance(raw, dict):
        raise LLMError(redact_gemini_secret("malformed Gemini response payload", api_key))

    mv = raw.get("modelVersion")
    response_model = mv.strip() if isinstance(mv, str) and mv.strip() else requested_model

    usage = _extract_usage(raw, require=False)
    prompt_tokens, candidates_tokens, thoughts_tokens = usage if usage is not None else (0, 0, 0)
    billed = (
        LLMResponse(
            text="",
            model=response_model,
            input_tokens=prompt_tokens,
            output_tokens=candidates_tokens + thoughts_tokens,
        )
        if usage is not None
        else None
    )

    block_reason = _prompt_block_reason(raw)
    if block_reason is not None:
        refusal = LLMRefusal(
            redact_gemini_secret(
                f"Gemini blocked the prompt ({block_reason}) for model {response_model!r}",
                api_key,
            )
        )
        attach_partial(refusal, billed)
        raise refusal

    try:
        text, finish_reason = _extract_candidate(raw)
    except LLMError as exc:
        if partial_of(exc) is None:
            attach_partial(exc, billed)
        raise

    if finish_reason in _REFUSAL_FINISH_REASONS:
        refusal = LLMRefusal(
            redact_gemini_secret(
                f"Gemini refused the reply ({finish_reason}) for model {response_model!r}",
                api_key,
            )
        )
        attach_partial(refusal, billed)
        raise refusal

    if finish_reason not in _FINISHED_REASONS:
        reason = finish_reason or "missing finishReason"
        incomplete = LLMIncomplete(
            redact_gemini_secret(
                f"Gemini stopped early ({reason}) for model {response_model!r}",
                api_key,
            )
        )
        attach_partial(incomplete, billed)
        raise incomplete

    if not text.strip():
        incomplete = LLMIncomplete(
            redact_gemini_secret(
                f"Gemini returned empty text for model {response_model!r}",
                api_key,
            )
        )
        attach_partial(incomplete, billed)
        raise incomplete

    # Require promptTokenCount on a completed reply so missing usage never silently collapses to 0.
    prompt_tokens, candidates_tokens, thoughts_tokens = _extract_usage(raw, require=True) or (
        0,
        0,
        0,
    )

    return LLMResponse(
        text=text,
        model=response_model,
        input_tokens=prompt_tokens,
        output_tokens=candidates_tokens + thoughts_tokens,
        stop_reason=finish_reason,
        raw=raw,
    )


def _iter_sse_data(stream: BinaryIO) -> Generator[str, None, None]:
    """Yield decoded `data:` event payloads from an HTTP SSE byte stream."""
    data_lines: list[str] = []
    for raw_line in stream:
        line = raw_line.decode("utf-8").rstrip("\r\n")
        if line == "":
            if data_lines:
                payload = "\n".join(data_lines).strip()
                data_lines.clear()
                if payload and payload != "[DONE]":
                    yield payload
            continue
        if line.startswith(":"):
            continue
        if line.startswith("data:"):
            value = line[5:]
            if value.startswith(" "):
                value = value[1:]
            data_lines.append(value)
    if data_lines:
        payload = "\n".join(data_lines).strip()
        if payload and payload != "[DONE]":
            yield payload
