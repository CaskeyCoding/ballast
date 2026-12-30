"""The swappable LLM seam: an `LLMClient` protocol and a Claude implementation.

Everything in the platform talks to this protocol, never the anthropic SDK directly. That is what
makes the eval "swap a model" goal real and lets every other module be unit-tested against the
FakeLLMClient (core/testing.py) with no API key.

`complete()` takes a logical role-resolved model id from the caller; retries are hand-rolled with
exponential backoff over the transient anthropic error classes so we add no extra dependency.
"""

from __future__ import annotations

import inspect
import re
import time
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from ballast.core.config import ModelRegistry, SecretFetcher, Settings

# A chat message. Kept deliberately minimal (role + text); tool use is out of scope for the seam.
Message = dict[str, str]

# Room for one reply, including the model's thinking, which counts toward the limit on Claude 5
# models. Unused tokens cost nothing; a limit that is too low cuts the reply off.
DEFAULT_MAX_TOKENS = 4096


@dataclass(frozen=True)
class LLMResponse:
    """The normalized result of one completion, independent of provider."""

    text: str
    model: str
    input_tokens: int
    output_tokens: int
    stop_reason: str | None = None
    raw: Any = field(default=None, repr=False, compare=False)
    # Parts of input_tokens that a prompt cache served or stored, which some providers price apart.
    cached_input_tokens: int = 0
    cache_write_tokens: int = 0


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


class ClaudeClient:
    """`LLMClient` backed by the Anthropic Messages API.

    The underlying SDK client is injectable (`client_factory`) so tests exercise retry and parsing
    without a network or a key. The SDK is imported lazily so importing this module costs nothing.
    """

    def __init__(
        self,
        api_key: str,
        *,
        client_factory: Callable[[str], Any] | None = None,
        max_retries: int = 3,
        base_delay: float = 0.5,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._max_retries = max_retries
        self._base_delay = base_delay
        self._sleep = sleep
        if client_factory is None:

            def client_factory(key: str) -> Any:
                from anthropic import Anthropic  # lazy: no import cost, no SDK needed for tests

                return Anthropic(api_key=key)

        self._client = client_factory(api_key)

    def complete(
        self,
        messages: Sequence[Message],
        *,
        model: str,
        system: str | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = 0.0,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": list(messages),
        }
        if _accepts_temperature(model):
            kwargs["temperature"] = temperature
        if system is not None:
            kwargs["system"] = system

        last_exc: BaseException | None = None
        for attempt in range(self._max_retries + 1):
            try:
                resp = _parse_response(self._client.messages.create(**kwargs), model)
            except Exception as exc:  # noqa: BLE001 - classified just below
                last_exc = exc
                if not _is_transient(exc) or attempt == self._max_retries:
                    raise LLMError(f"completion failed for model {model!r}: {exc}") from exc
                self._sleep(self._base_delay * (2**attempt))
            else:
                return _require_finished(resp)
        # unreachable: the loop either returns or raises, but keeps mypy total
        raise LLMError(f"completion failed for model {model!r}: {last_exc}")

    def stream(
        self,
        messages: Sequence[Message],
        *,
        model: str,
        system: str | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = 0.0,
    ) -> Generator[str, None, LLMResponse]:
        kwargs: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": list(messages),
        }
        if _accepts_temperature(model):
            kwargs["temperature"] = temperature
        if system is not None:
            kwargs["system"] = system
        try:
            with self._client.messages.stream(**kwargs) as stream:
                try:
                    yield from stream.text_stream
                    final = stream.get_final_message()
                except BaseException as exc:  # includes GeneratorExit, when the caller stops early
                    attach_partial(exc, _partial_response(stream, model))
                    raise
                resp = _parse_response(final, model)
        except Exception as exc:  # noqa: BLE001 - normalize to our typed error
            error = LLMError(f"streaming failed for model {model!r}: {exc}")
            attach_partial(error, partial_of(exc))
            raise error from exc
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


# The only ways a complete text reply ends. Anything else (the token limit, a full context window, a
# reason added later) is treated as unfinished.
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
    )


def _gemini_model(settings: Settings) -> str:
    from ballast.core.config import GEMINI_MODELS

    if settings.gemini_model not in GEMINI_MODELS:
        raise LLMError("unsupported Gemini model configured by GEMINI_MODEL")
    return settings.gemini_model


def create_client(settings: Settings, *, fetch: SecretFetcher | None = None) -> LLMClient:
    """Build the configured provider client without cross-provider credential fallback."""
    provider: str = settings.llm_provider
    if provider == "anthropic":
        kwargs: dict[str, Any] = {}
        if "prompt_caching" in inspect.signature(ClaudeClient).parameters:
            kwargs["prompt_caching"] = bool(getattr(settings, "prompt_caching", False))
        return ClaudeClient(settings.resolve_api_key(fetch=fetch), **kwargs)
    if provider == "gemini":
        from ballast.core.gemini_client import GeminiLLMClient

        _gemini_model(settings)
        return GeminiLLMClient(settings.resolve_gemini_api_key(fetch=fetch))
    raise LLMError(f"unsupported llm_provider: {provider!r}")


def create_registry(settings: Settings) -> ModelRegistry:
    """Build the role-to-model registry for the configured LLM provider."""
    from ballast.core.config import DEFAULT_MODELS, ModelRegistry

    provider: str = settings.llm_provider
    if provider == "anthropic":
        return ModelRegistry()
    if provider == "gemini":
        model = _gemini_model(settings)
        return ModelRegistry(models=dict.fromkeys(DEFAULT_MODELS, model))
    raise LLMError(f"unsupported llm_provider: {provider!r}")
