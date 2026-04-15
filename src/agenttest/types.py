"""Core data types for agenttest."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class InteractionType(str, Enum):
    LLM = "llm"
    TOOL = "tool"
    HTTP = "http"


class RequestRecord(BaseModel):
    method: str
    url: str
    headers: dict[str, str] = Field(default_factory=dict)
    body: Any = None

    def signature(self) -> str:
        """Stable signature for matching requests (ignores volatile headers)."""
        stable_headers = {
            k: v for k, v in sorted(self.headers.items()) if k.lower() not in _VOLATILE_HEADERS
        }
        content = json.dumps(
            {"method": self.method, "url": self.url, "headers": stable_headers, "body": self.body},
            sort_keys=True,
            default=str,
        )
        return hashlib.sha256(content.encode()).hexdigest()[:16]


class ResponseRecord(BaseModel):
    status_code: int
    headers: dict[str, str] = Field(default_factory=dict)
    body: Any = None


class TokenUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


class InteractionMetadata(BaseModel):
    interaction_type: InteractionType = InteractionType.HTTP
    model: str | None = None
    tokens: TokenUsage | None = None
    cost_usd: float | None = None
    latency_ms: float = 0.0
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class Interaction(BaseModel):
    """A single recorded HTTP interaction (request + response + metadata)."""

    id: str
    request: RequestRecord
    response: ResponseRecord
    metadata: InteractionMetadata = Field(default_factory=InteractionMetadata)


class Cassette(BaseModel):
    """A collection of recorded interactions."""

    name: str = ""
    recorded_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    interactions: list[Interaction] = Field(default_factory=list)

    @property
    def total_cost(self) -> float:
        return sum(i.metadata.cost_usd or 0.0 for i in self.interactions)

    @property
    def total_tokens(self) -> int:
        return sum(
            (i.metadata.tokens.total_tokens if i.metadata.tokens else 0) for i in self.interactions
        )

    @property
    def total_latency_ms(self) -> float:
        return sum(i.metadata.latency_ms for i in self.interactions)

    @property
    def tool_sequence(self) -> list[str]:
        """Extract the ordered sequence of tool/function calls."""
        tools: list[str] = []
        for interaction in self.interactions:
            if interaction.metadata.interaction_type == InteractionType.TOOL:
                url = interaction.request.url
                tools.append(url.split("/")[-1] if "/" in url else url)
            elif interaction.metadata.interaction_type == InteractionType.LLM:
                body = interaction.request.body
                if isinstance(body, dict) and "tools" in body:
                    resp_body = interaction.response.body
                    if isinstance(resp_body, dict):
                        _extract_tool_calls(resp_body, tools)
        return tools


def _extract_tool_calls(response_body: dict[str, Any], tools: list[str]) -> None:
    """Extract tool call names from LLM response bodies (OpenAI + Anthropic formats)."""
    # OpenAI format
    for choice in response_body.get("choices", []):
        msg = choice.get("message", {})
        for tc in msg.get("tool_calls", []):
            fn = tc.get("function", {})
            if name := fn.get("name"):
                tools.append(name)
    # Anthropic format
    for block in response_body.get("content", []):
        if block.get("type") == "tool_use":
            if name := block.get("name"):
                tools.append(name)


# Headers that change between requests and should be ignored in matching
_VOLATILE_HEADERS = frozenset(
    {
        "authorization",
        "x-api-key",
        "date",
        "x-request-id",
        "x-stainless-arch",
        "x-stainless-lang",
        "x-stainless-os",
        "x-stainless-package-version",
        "x-stainless-retry-count",
        "x-stainless-runtime",
        "x-stainless-runtime-version",
        "user-agent",
    }
)
