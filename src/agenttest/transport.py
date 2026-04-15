"""HTTP transport layer — the core of agenttest.

Provides RecordingTransport and ReplayTransport that wrap httpx transports
to intercept all outbound HTTP calls from any LLM SDK or tool.
"""

from __future__ import annotations

import json
import time
import uuid
from contextvars import ContextVar
from typing import Any

import httpx

from .matching import RequestMatcher
from .types import (
    Cassette,
    Interaction,
    InteractionMetadata,
    InteractionType,
    RequestRecord,
    ResponseRecord,
    TokenUsage,
)

# Context var for the active cassette being recorded/replayed
_active_cassette: ContextVar[Cassette | None] = ContextVar("_active_cassette", default=None)
_replay_matcher: ContextVar[RequestMatcher | None] = ContextVar("_replay_matcher", default=None)
_replay_index: ContextVar[set[int]] = ContextVar("_replay_index", default=set())


class RecordingTransport(httpx.AsyncBaseTransport):
    """Async transport that records all HTTP interactions to a cassette."""

    def __init__(self, wrapped: httpx.AsyncBaseTransport | None = None):
        self._wrapped = wrapped or httpx.AsyncHTTPTransport()
        self._interactions: list[Interaction] = []

    @property
    def interactions(self) -> list[Interaction]:
        return list(self._interactions)

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        start = time.monotonic()
        response = await self._wrapped.handle_async_request(request)
        latency_ms = (time.monotonic() - start) * 1000

        # Read the full response body so we can record it
        await response.aread()

        req_body = _parse_body(request.content)
        resp_body = _parse_body(response.content)

        interaction = Interaction(
            id=f"int-{uuid.uuid4().hex[:12]}",
            request=RequestRecord(
                method=request.method,
                url=str(request.url),
                headers=dict(request.headers),
                body=req_body,
            ),
            response=ResponseRecord(
                status_code=response.status_code,
                headers=dict(response.headers),
                body=resp_body,
            ),
            metadata=_extract_metadata(str(request.url), req_body, resp_body, latency_ms),
        )

        self._interactions.append(interaction)

        # Also append to active cassette if one exists
        cassette = _active_cassette.get()
        if cassette is not None:
            cassette.interactions.append(interaction)

        return response

    async def aclose(self) -> None:
        await self._wrapped.aclose()


class SyncRecordingTransport(httpx.BaseTransport):
    """Sync transport that records all HTTP interactions to a cassette."""

    def __init__(self, wrapped: httpx.BaseTransport | None = None):
        self._wrapped = wrapped or httpx.HTTPTransport()
        self._interactions: list[Interaction] = []

    @property
    def interactions(self) -> list[Interaction]:
        return list(self._interactions)

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        start = time.monotonic()
        response = self._wrapped.handle_request(request)
        latency_ms = (time.monotonic() - start) * 1000

        response.read()

        req_body = _parse_body(request.content)
        resp_body = _parse_body(response.content)

        interaction = Interaction(
            id=f"int-{uuid.uuid4().hex[:12]}",
            request=RequestRecord(
                method=request.method,
                url=str(request.url),
                headers=dict(request.headers),
                body=req_body,
            ),
            response=ResponseRecord(
                status_code=response.status_code,
                headers=dict(response.headers),
                body=resp_body,
            ),
            metadata=_extract_metadata(str(request.url), req_body, resp_body, latency_ms),
        )

        self._interactions.append(interaction)

        cassette = _active_cassette.get()
        if cassette is not None:
            cassette.interactions.append(interaction)

        return response

    def close(self) -> None:
        self._wrapped.close()


class ReplayTransport(httpx.AsyncBaseTransport):
    """Async transport that replays responses from a cassette instead of making real HTTP calls."""

    def __init__(self, cassette: Cassette, similarity_threshold: float = 0.7):
        self._cassette = cassette
        self._matcher = RequestMatcher(similarity_threshold=similarity_threshold)
        self._used: set[int] = set()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        req_body = _parse_body(request.content)
        req_record = RequestRecord(
            method=request.method,
            url=str(request.url),
            headers=dict(request.headers),
            body=req_body,
        )

        match = self._matcher.find_match(req_record, self._cassette.interactions, self._used)
        if not match:
            raise CassetteMissError(
                f"No matching cassette entry for {request.method} {request.url}. "
                f"Cassette has {len(self._cassette.interactions)} interactions, "
                f"{len(self._used)} already used."
            )

        # Mark as used (by index)
        for i, interaction in enumerate(self._cassette.interactions):
            if interaction is match.interaction:
                self._used.add(i)
                break

        resp = match.interaction.response
        body = json.dumps(resp.body).encode() if resp.body is not None else b""

        return httpx.Response(
            status_code=resp.status_code,
            headers=resp.headers,
            content=body,
        )

    async def aclose(self) -> None:
        pass


class SyncReplayTransport(httpx.BaseTransport):
    """Sync transport that replays responses from a cassette."""

    def __init__(self, cassette: Cassette, similarity_threshold: float = 0.7):
        self._cassette = cassette
        self._matcher = RequestMatcher(similarity_threshold=similarity_threshold)
        self._used: set[int] = set()

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        req_body = _parse_body(request.content)
        req_record = RequestRecord(
            method=request.method,
            url=str(request.url),
            headers=dict(request.headers),
            body=req_body,
        )

        match = self._matcher.find_match(req_record, self._cassette.interactions, self._used)
        if not match:
            raise CassetteMissError(
                f"No matching cassette entry for {request.method} {request.url}. "
                f"Cassette has {len(self._cassette.interactions)} interactions, "
                f"{len(self._used)} already used."
            )

        for i, interaction in enumerate(self._cassette.interactions):
            if interaction is match.interaction:
                self._used.add(i)
                break

        resp = match.interaction.response
        body = json.dumps(resp.body).encode() if resp.body is not None else b""

        return httpx.Response(
            status_code=resp.status_code,
            headers=resp.headers,
            content=body,
        )

    def close(self) -> None:
        pass


class CassetteMissError(Exception):
    """Raised when a request has no matching entry in the cassette."""


# --- Helpers ---


def _parse_body(content: bytes) -> Any:
    """Parse HTTP body content, returning JSON if possible."""
    if not content:
        return None
    try:
        return json.loads(content)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return content.decode("utf-8", errors="replace")


def _extract_metadata(
    url: str, req_body: Any, resp_body: Any, latency_ms: float
) -> InteractionMetadata:
    """Extract LLM-specific metadata from request/response bodies."""
    interaction_type = _classify_interaction(url)
    model = None
    tokens = None
    cost = None

    if isinstance(req_body, dict):
        model = req_body.get("model")

    if isinstance(resp_body, dict):
        # OpenAI usage format
        usage = resp_body.get("usage", {})
        if usage:
            tokens = TokenUsage(
                input_tokens=usage.get("prompt_tokens", 0),
                output_tokens=usage.get("completion_tokens", 0),
                total_tokens=usage.get("total_tokens", 0),
            )
        # Anthropic usage format
        if "input_tokens" in usage or (model and "claude" in str(model).lower()):
            anthropic_usage = resp_body.get("usage", {})
            if "input_tokens" in anthropic_usage:
                tokens = TokenUsage(
                    input_tokens=anthropic_usage.get("input_tokens", 0),
                    output_tokens=anthropic_usage.get("output_tokens", 0),
                    total_tokens=(
                        anthropic_usage.get("input_tokens", 0)
                        + anthropic_usage.get("output_tokens", 0)
                    ),
                )
        if not model:
            model = resp_body.get("model")

    return InteractionMetadata(
        interaction_type=interaction_type,
        model=model,
        tokens=tokens,
        cost_usd=cost,
        latency_ms=latency_ms,
    )


_LLM_URL_PATTERNS = (
    "api.openai.com",
    "api.anthropic.com",
    "generativelanguage.googleapis.com",
    "api.mistral.ai",
    "api.cohere.com",
    "api.together.xyz",
    "api.groq.com",
    "api.deepseek.com",
    "api.fireworks.ai",
)


def _classify_interaction(url: str) -> InteractionType:
    """Classify an HTTP interaction as LLM, tool, or generic HTTP."""
    url_lower = url.lower()
    for pattern in _LLM_URL_PATTERNS:
        if pattern in url_lower:
            return InteractionType.LLM
    # Heuristic: if URL contains common LLM paths
    if any(p in url_lower for p in ("/chat/completions", "/messages", "/generate", "/v1/complete")):
        return InteractionType.LLM
    return InteractionType.HTTP
