"""Facades for agent tracing and evaluation scores.

Local keyless traces are enabled by default, so no API key or external service
is needed to record and summarize agent evaluations. Langfuse upload is optional
and only activates when ``LANGFUSE_ENABLED=true`` and both API keys are set;
when both sinks are active, observations and scores are written to both.
"""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
from typing import Any

from backend.app.core.config import settings
from backend.app.observability_local import LocalSpan, infer_score_type, local_trace_sink

_CLIENT: Any | None = None
_ACTIVE_TRACE_ID: ContextVar[str | None] = ContextVar("gdsagent_active_trace_id", default=None)
_ACTIVE_OBSERVATION_ID: ContextVar[str | None] = ContextVar("gdsagent_active_observation_id", default=None)
_INHERITED_TRACE_CONTEXT: ContextVar[bool] = ContextVar("gdsagent_inherited_trace_context", default=False)


def enabled() -> bool:
    """Whether remote Langfuse upload is configured."""
    return bool(
        settings.langfuse_enabled
        and settings.langfuse_public_key
        and settings.langfuse_secret_key
    )


def local_enabled() -> bool:
    return bool(settings.local_trace_enabled)


def get_client() -> Any | None:
    global _CLIENT
    if not enabled():
        return None
    if _CLIENT is None:
        from langfuse import Langfuse

        _CLIENT = Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            base_url=settings.langfuse_base_url,
            environment=settings.langfuse_environment,
        )
    return _CLIENT


def reset_client() -> None:
    """Flush and drop the cached client (used by tests and CLI shutdown)."""
    global _CLIENT
    if _CLIENT is not None:
        _CLIENT.flush()
    _CLIENT = None


def trace_id_for(seed: str) -> str:
    """Same deterministic 32-hex trace id algorithm as Langfuse, without SDK."""
    return sha256(seed.encode("utf-8")).digest()[:16].hex()


def current_trace_id() -> str | None:
    """Return the active trace id for both local and remote sinks."""
    active = _ACTIVE_TRACE_ID.get()
    if active:
        return active
    client = get_client()
    if client is None:
        return None
    return client.get_current_trace_id()


class _CompositeSpan:
    def __init__(self, remote: Any, local: LocalSpan) -> None:
        self._remote = remote
        self._local = local

    def update(self, **fields: Any) -> None:
        self._remote.update(**fields)
        self._local.update(**fields)


@contextmanager
def trace_context(trace_id: str) -> Iterator[None]:
    """Bind nested observations in a separate task/thread to an existing trace."""
    root_id = local_trace_sink.root_observation_id(trace_id) if local_enabled() else None
    token_trace = _ACTIVE_TRACE_ID.set(trace_id)
    token_span = _ACTIVE_OBSERVATION_ID.set(root_id)
    token_inherited = _INHERITED_TRACE_CONTEXT.set(True)
    try:
        yield
    finally:
        _INHERITED_TRACE_CONTEXT.reset(token_inherited)
        _ACTIVE_OBSERVATION_ID.reset(token_span)
        _ACTIVE_TRACE_ID.reset(token_trace)


@contextmanager
def observation(
    name: str,
    *,
    as_type: str = "span",
    trace_id: str | None = None,
    parent_span_id: str | None = None,
    input: Any = None,
    output: Any = None,
    metadata: dict[str, Any] | None = None,
    version: str | None = None,
    model: str | None = None,
) -> Iterator[Any | None]:
    """Open an observation in the local sink and/or Langfuse."""
    client = get_client()
    use_local = local_enabled()
    if client is None and not use_local:
        yield None
        return

    parent_trace_id = current_trace_id()
    resolved_trace_id = trace_id or parent_trace_id or trace_id_for(name)
    resolved_parent_span_id = parent_span_id or (
        _ACTIVE_OBSERVATION_ID.get() if parent_trace_id else None
    )

    remote_kwargs: dict[str, Any] = {"name": name, "as_type": as_type}
    if input is not None:
        remote_kwargs["input"] = input
    if output is not None:
        remote_kwargs["output"] = output
    if metadata:
        remote_kwargs["metadata"] = metadata
    if version:
        remote_kwargs["version"] = version
    if model:
        remote_kwargs["model"] = model
    if trace_id:
        remote_kwargs["trace_context"] = {
            "trace_id": resolved_trace_id,
            **({"parent_span_id": parent_span_id} if parent_span_id else {}),
        }
    elif _INHERITED_TRACE_CONTEXT.get():
        # Entered via trace_context() in a task without an active remote span.
        remote_kwargs["trace_context"] = {"trace_id": resolved_trace_id}

    local_kwargs: dict[str, Any] = {
        "name": name,
        "as_type": as_type,
        "trace_id": resolved_trace_id,
        "parent_observation_id": resolved_parent_span_id,
        "input": input,
        "output": output,
        "metadata": metadata,
        "version": version,
        "model": model,
    }

    trace_token = _ACTIVE_TRACE_ID.set(resolved_trace_id)
    span_token = _ACTIVE_OBSERVATION_ID.set(resolved_parent_span_id)
    inherited_token = _INHERITED_TRACE_CONTEXT.set(False)
    try:
        if client is not None and use_local:
            with client.start_as_current_observation(**remote_kwargs) as remote_span:
                with local_trace_sink.open_observation(**local_kwargs) as local_span:
                    _ACTIVE_OBSERVATION_ID.set(local_span.observation_id)
                    yield _CompositeSpan(remote_span, local_span)
        elif client is not None:
            with client.start_as_current_observation(**remote_kwargs) as span:
                yield span
        else:
            with local_trace_sink.open_observation(**local_kwargs) as span:
                _ACTIVE_OBSERVATION_ID.set(span.observation_id)
                yield span
    finally:
        _INHERITED_TRACE_CONTEXT.reset(inherited_token)
        _ACTIVE_OBSERVATION_ID.reset(span_token)
        _ACTIVE_TRACE_ID.reset(trace_token)


def score(
    *,
    trace_id: str,
    name: str,
    value: float | str | bool,
    data_type: str | None = None,
    comment: str | None = None,
    observation_id: str | None = None,
    score_id: str | None = None,
) -> None:
    """Attach an idempotent score to the local sink and/or Langfuse."""
    resolved_type = data_type or infer_score_type(value)
    resolved_id = score_id or f"{trace_id}-{name}"
    client = get_client()
    if client is not None:
        client.create_score(
            trace_id=trace_id,
            name=name,
            value=value,
            data_type=resolved_type,
            comment=comment,
            observation_id=observation_id,
            score_id=resolved_id,
        )
    if local_enabled():
        local_trace_sink.record_score(
            trace_id=trace_id,
            name=name,
            value=value,
            data_type=resolved_type,
            comment=comment,
            score_id=resolved_id,
        )


def flush() -> None:
    client = get_client()
    if client is not None:
        client.flush()
