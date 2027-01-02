"""The swappable LLM seam: an `LLMClient` protocol and a Claude implementation.

Everything in the platform talks to this protocol, never the anthropic SDK directly. That is what
makes the eval "swap a model" goal real and lets every other module be unit-tested against the
FakeLLMClient (core/testing.py) with no API key.

`complete()` takes a logical role-resolved model id from the caller; retries are hand-rolled with
exponential backoff over the transient anthropic error classes so we add no extra dependency.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Protocol, runtime_checkable

from ballast.core.redact import redact
from ballast.core.tokens import estimate_tokens, min_prompt_cache_tokens

# A chat message. Standard entries are {"role": ..., "content": str}; callers opting into provider
# prompt caching may mark stable prefix messages or content blocks with {"cacheable": True}.
Message = dict[str, Any]

# Room for one reply, including model thinking, which counts toward the limit on Claude 5 models.
# Unused tokens cost nothing; a limit that is too low cuts the reply off.
DEFAULT_MAX_TOKENS = 4096

# Anthropic permits at most 4 prompt-cache breakpoints per request.
MAX_PROMPT_CACHE_BREAKPOINTS = 4
_EPHEMERAL_CACHE_CONTROL: dict[str, str] = {"type": "ephemeral"}
_INTERNAL_CACHE_KEYS = frozenset({"cacheable", "stable_prefix"})


@dataclass(frozen=True)
class LLMResponse:
    """The normalized result of one completion, independent of provider."""

    text: str
    model: str
    input_tokens: int
    output_tokens: int
    stop_reason: str | None = None
    raw: Any = field(default=None, repr=False, compare=False)
    # Parts of input_tokens that a prompt cache served or stored (OpenAI inclusive breakdown).
    cached_input_tokens: int = 0
    cache_write_tokens: int = 0
    # Additive Anthropic prompt-cache token counts (separate from input_tokens).
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0
    cached: bool = field(default=False, compare=False)


class LLMError(RuntimeError):
    """Raised when a completion fails terminally (after exhausting retries)."""


class LLMIncomplete(LLMError):
    """The model stopped before it finished, or returned no text."""


class LLMRefusal(LLMError):
    """The model declined the request."""


class LLMCreditExhausted(LLMError):
    """The provider account has no credit left, so no call can work until someone adds some."""


class ContextOverflow(LLMError):
    """Raised before a call whose estimated tokens exceed the context guard threshold."""

    def __init__(self, estimated_tokens: int, limit: int, model: str) -> None:
        self.estimated_tokens = estimated_tokens
        self.limit = limit
        self.model = model
        super().__init__(
            f"context guard blocked estimated {estimated_tokens} tokens for {model} "
            f"(context limit {limit})"
        )


@runtime_checkable
class LLMClient(Protocol):
    """The one interface the rest of the platform depends on."""

    def complete(
        self,
        messages: Sequence[Message],
        *,
        model: str,
        system: str | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = 0.0,
    ) -> LLMResponse: ...


@runtime_checkable
class StreamingClient(Protocol):
    """Optional capability: yield text deltas as they arrive (RAG-9 token streaming)."""

    def stream(
        self,
        messages: Sequence[Message],
        *,
        model: str,
        system: str | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = 0.0,
    ) -> Generator[str, None, LLMResponse]: ...


# The anthropic exception classes we treat as transient and worth retrying.
_TRANSIENT_ERROR_NAMES = frozenset(
    {"APIConnectionError", "APITimeoutError", "RateLimitError", "InternalServerError"}
)


def _is_transient(exc: BaseException) -> bool:
    names = {cls.__name__ for cls in type(exc).__mro__}
    return bool(names & _TRANSIENT_ERROR_NAMES)


# Claude 5 models, Mythos Preview, and Opus 4.7 and 4.8 reject a non-default temperature with a 400.
_NO_TEMPERATURE = re.compile(
    r"^claude-((opus|sonnet|haiku|fable|mythos)-5|opus-4-[78]|mythos-preview)(-|$)"
)


def _accepts_temperature(model: str) -> bool:
    return _NO_TEMPERATURE.match(model) is None


def _make_secret_scrubber(secret: str) -> Callable[[str], str]:
    def _scrub(text: str) -> str:
        cleaned = redact(text)
        if secret and secret in cleaned:
            cleaned = cleaned.replace(secret, "[REDACTED_SECRET]")
        return cleaned

    return _scrub


def _strip_cache_markers(message: Mapping[str, Any]) -> dict[str, Any]:
    """Return a clean copy of `message` with internal cache hints and cache_control removed."""
    cleaned = {k: v for k, v in message.items() if k not in _INTERNAL_CACHE_KEYS}
    content = cleaned.get("content")
    if isinstance(content, list):
        blocks: list[Any] = []
        for block in content:
            if isinstance(block, Mapping):
                copy = {
                    k: v
                    for k, v in block.items()
                    if k not in _INTERNAL_CACHE_KEYS and k != "cache_control"
                }
                blocks.append(copy)
            else:
                blocks.append(block)
        cleaned["content"] = blocks
    return cleaned


def _format_cached_request(
    messages: Sequence[Message],
    *,
    model: str,
    system: str | None,
) -> tuple[Any, list[dict[str, Any]]]:
    """Apply Anthropic ephemeral cache_control markers to eligible stable prefixes only.

    Rules enforced:
    - System prompt gets cache_control only when its estimated tokens >= model minimum.
    - Explicitly marked stable prefix messages/blocks (cacheable/stable_prefix) before the final
      user turn get cache_control only when meeting the model minimum and within the 4-breakpoint
      limit.
    - The volatile final user turn NEVER receives cache_control.
    - Short prefixes below threshold remain plain uncached strings/blocks.
    """
    min_tokens = min_prompt_cache_tokens(model)
    breakpoints = 0

    formatted_system: Any = system
    if system is not None and estimate_tokens(system) >= min_tokens:
        formatted_system = [
            {
                "type": "text",
                "text": system,
                "cache_control": dict(_EPHEMERAL_CACHE_CONTROL),
            }
        ]
        breakpoints += 1

    last_user_idx = -1
    for idx, msg in enumerate(messages):
        if msg.get("role") == "user":
            last_user_idx = idx

    formatted_messages: list[dict[str, Any]] = []
    for idx, msg in enumerate(messages):
        if idx == last_user_idx:
            formatted_messages.append(_strip_cache_markers(msg))
            continue

        msg_marked = bool(msg.get("cacheable") or msg.get("stable_prefix"))
        cleaned = {k: v for k, v in msg.items() if k not in _INTERNAL_CACHE_KEYS}
        content = cleaned.get("content")

        if isinstance(content, str):
            if (
                msg_marked
                and estimate_tokens(content) >= min_tokens
                and breakpoints < MAX_PROMPT_CACHE_BREAKPOINTS
            ):
                cleaned["content"] = [
                    {
                        "type": "text",
                        "text": content,
                        "cache_control": dict(_EPHEMERAL_CACHE_CONTROL),
                    }
                ]
                breakpoints += 1
        elif isinstance(content, list):
            new_blocks: list[Any] = []
            for block in content:
                if not isinstance(block, Mapping):
                    new_blocks.append(block)
                    continue
                block_marked = (
                    msg_marked
                    or bool(block.get("cacheable") or block.get("stable_prefix"))
                    or "cache_control" in block
                )
                block_copy = {
                    k: v
                    for k, v in block.items()
                    if k not in _INTERNAL_CACHE_KEYS and k != "cache_control"
                }
                block_text = str(block_copy.get("text", ""))
                if (
                    block_marked
                    and estimate_tokens(block_text) >= min_tokens
                    and breakpoints < MAX_PROMPT_CACHE_BREAKPOINTS
                ):
                    block_copy["cache_control"] = dict(_EPHEMERAL_CACHE_CONTROL)
                    breakpoints += 1
                new_blocks.append(block_copy)
            cleaned["content"] = new_blocks

        formatted_messages.append(cleaned)

    return formatted_system, formatted_messages


class ClaudeClient:
    """`LLMClient` backed by the Anthropic Messages API.

    The underlying SDK client is injectable (`client_factory`) so tests exercise retry and parsing
    without a network or a key. The SDK is imported lazily so importing this module costs nothing.
    Provider-side prompt caching is opt-in (`prompt_caching=False` by default) because 5-minute
    cache writes carry a 1.25x base input cost multiplier.
    """

    provider: str = "anthropic"

    def __init__(
        self,
        api_key: str,
        *,
        client_factory: Callable[[str], Any] | None = None,
        max_retries: int = 3,
        base_delay: float = 0.5,
        sleep: Callable[[float], None] = time.sleep,
        prompt_caching: bool = False,
    ) -> None:
        self._scrub = _make_secret_scrubber(api_key)
        self._max_retries = max_retries
        self._base_delay = base_delay
        self._sleep = sleep
        self._prompt_caching = prompt_caching
        if client_factory is None:

            def client_factory(key: str) -> Any:
                from anthropic import Anthropic  # lazy: no import cost, no SDK needed for tests

                return Anthropic(api_key=key)

        self._client = client_factory(api_key)

    def __repr__(self) -> str:
        return (
            f"ClaudeClient(provider={self.provider!r}, "
            f"prompt_caching={self._prompt_caching!r}, max_retries={self._max_retries!r})"
        )

    def _build_kwargs(
        self,
        messages: Sequence[Message],
        *,
        model: str,
        system: str | None,
        max_tokens: int,
        temperature: float,
    ) -> dict[str, Any]:
        if self._prompt_caching:
            formatted_system, formatted_messages = _format_cached_request(
                messages, model=model, system=system
            )
            kwargs: dict[str, Any] = {
                "model": model,
                "max_tokens": max_tokens,
                "messages": formatted_messages,
            }
            if formatted_system is not None:
                kwargs["system"] = formatted_system
        else:
            kwargs = {
                "model": model,
                "max_tokens": max_tokens,
                "messages": [_strip_cache_markers(m) for m in messages],
            }
            if system is not None:
                kwargs["system"] = system

        if _accepts_temperature(model):
            kwargs["temperature"] = temperature
        return kwargs

    def complete(
        self,
        messages: Sequence[Message],
        *,
        model: str,
        system: str | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = 0.0,
    ) -> LLMResponse:
        kwargs = self._build_kwargs(
            messages,
            model=model,
            system=system,
            max_tokens=max_tokens,
            temperature=temperature,
        )

        terminal_err: LLMError | None = None
        for attempt in range(self._max_retries + 1):
            try:
                resp = _parse_response(self._client.messages.create(**kwargs), model)
            except Exception as exc:  # noqa: BLE001 - classified just below
                if not _is_transient(exc) or attempt == self._max_retries:
                    detail = self._scrub(str(exc))
                    terminal_err = LLMError(f"completion failed for model {model!r}: {detail}")
                    break
                self._sleep(self._base_delay * (2**attempt))
            else:
                return _require_finished(resp)
        if terminal_err is not None:
            raise terminal_err
        # unreachable: the loop either returns or sets terminal_err, but keeps mypy total
        raise LLMError(f"completion failed for model {model!r}")

    def stream(
        self,
        messages: Sequence[Message],
        *,
        model: str,
        system: str | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = 0.0,
    ) -> Generator[str, None, LLMResponse]:
        kwargs = self._build_kwargs(
            messages,
            model=model,
            system=system,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        streamed_parts: list[str] = []
        stream_err: LLMError | None = None
        resp: LLMResponse | None = None
        try:
            with self._client.messages.stream(**kwargs) as stream:
                try:
                    for chunk in stream.text_stream:
                        streamed_parts.append(chunk)
                        yield chunk
                    final = stream.get_final_message()
                except BaseException as exc:  # includes GeneratorExit, when the caller stops early
                    attach_partial(exc, _partial_response(stream, model))
                    raise
                resp = _parse_response(final, model)
                if not resp.text and streamed_parts:
                    resp = replace(resp, text="".join(streamed_parts))
        except Exception as exc:  # noqa: BLE001 - normalize to our typed error
            detail = self._scrub(str(exc))
            stream_err = LLMError(f"streaming failed for model {model!r}: {detail}")
            attach_partial(stream_err, partial_of(exc))
        if stream_err is not None:
            raise stream_err
        assert resp is not None
        return _require_finished(resp)


def attach_partial(exc: BaseException, partial: LLMResponse | None) -> None:
    """Let the exception that ends a call carry what the call had used by then.

    An interrupted stream, or a finished reply that is not usable, returns no value, so this is how
    a client tells `MeteredClient` about the tokens it already spent.
    """
    exc.__dict__["partial_response"] = partial


def partial_of(exc: BaseException) -> LLMResponse | None:
    partial = getattr(exc, "partial_response", None)
    return partial if isinstance(partial, LLMResponse) else None


def _partial_response(stream: Any, model: str) -> LLMResponse | None:
    """What the SDK knows about an unfinished message, or None before its first event."""
    try:
        return _parse_response(stream.current_message_snapshot, model)
    except Exception:  # noqa: BLE001 - never replace the error that ended the stream
        return None


# The only ways a complete text reply ends. Anything else (the token limit, a full context window,
# a reason added later) is treated as unfinished.
_FINISHED = frozenset({None, "end_turn", "stop_sequence"})


def _require_finished(resp: LLMResponse) -> LLMResponse:
    """Return a complete reply; raise for a refused, cut-off or empty one. Neither is retried."""
    error: LLMError
    if resp.stop_reason == "refusal":
        error = LLMRefusal(f"model {resp.model!r} refused the request")
    elif resp.stop_reason not in _FINISHED:
        error = LLMIncomplete(f"model {resp.model!r} stopped early ({resp.stop_reason})")
    elif not resp.text.strip():
        error = LLMIncomplete(f"model {resp.model!r} returned no text")
    else:
        return resp
    attach_partial(error, resp)  # it was billed, so the caller can still record the cost
    raise error


def _parse_response(raw: Any, model: str) -> LLMResponse:
    """Normalize an anthropic Messages response into an LLMResponse."""
    text = "".join(getattr(block, "text", "") for block in getattr(raw, "content", []) or [])
    usage = getattr(raw, "usage", None)
    return LLMResponse(
        text=text,
        model=getattr(raw, "model", model),
        input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
        output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
        stop_reason=getattr(raw, "stop_reason", None),
        raw=raw,
        cache_creation_input_tokens=int(getattr(usage, "cache_creation_input_tokens", 0) or 0),
        cache_read_input_tokens=int(getattr(usage, "cache_read_input_tokens", 0) or 0),
    )
