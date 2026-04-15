"""Tests for core data types."""

import pytest

from agenttest.types import (
    Cassette,
    Interaction,
    InteractionMetadata,
    InteractionType,
    RequestRecord,
    ResponseRecord,
    TokenUsage,
)


def _make_interaction(
    *,
    url: str = "https://api.openai.com/v1/chat/completions",
    method: str = "POST",
    interaction_type: InteractionType = InteractionType.LLM,
    model: str = "gpt-4o",
    input_tokens: int = 100,
    output_tokens: int = 50,
    cost: float = 0.01,
    response_body: dict | None = None,
) -> Interaction:
    return Interaction(
        id="test-001",
        request=RequestRecord(
            method=method,
            url=url,
            headers={"content-type": "application/json"},
            body={"model": model, "messages": [{"role": "user", "content": "hi"}]},
        ),
        response=ResponseRecord(
            status_code=200,
            body=response_body or {"choices": [{"message": {"content": "hello"}}]},
        ),
        metadata=InteractionMetadata(
            interaction_type=interaction_type,
            model=model,
            tokens=TokenUsage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=input_tokens + output_tokens,
            ),
            cost_usd=cost,
            latency_ms=150.0,
        ),
    )


def test_cassette_total_cost():
    c = Cassette(
        interactions=[
            _make_interaction(cost=0.01),
            _make_interaction(cost=0.02),
        ]
    )
    assert c.total_cost == pytest.approx(0.03)


def test_cassette_total_tokens():
    c = Cassette(
        interactions=[
            _make_interaction(input_tokens=100, output_tokens=50),
            _make_interaction(input_tokens=200, output_tokens=100),
        ]
    )
    assert c.total_tokens == 450


def test_cassette_tool_sequence_openai():
    c = Cassette(
        interactions=[
            _make_interaction(
                response_body={
                    "choices": [
                        {
                            "message": {
                                "tool_calls": [
                                    {"function": {"name": "search"}},
                                    {"function": {"name": "book"}},
                                ]
                            }
                        }
                    ]
                },
            ),
        ]
    )
    # The request body needs "tools" key for tool extraction to trigger
    c.interactions[0].request.body["tools"] = [{"type": "function"}]
    assert c.tool_sequence == ["search", "book"]


def test_cassette_tool_sequence_anthropic():
    c = Cassette(
        interactions=[
            _make_interaction(
                url="https://api.anthropic.com/v1/messages",
                model="claude-3-5-sonnet",
                response_body={
                    "content": [
                        {"type": "tool_use", "name": "get_weather"},
                        {"type": "text", "text": "The weather is..."},
                    ]
                },
            ),
        ]
    )
    c.interactions[0].request.body["tools"] = [{"name": "get_weather"}]
    assert c.tool_sequence == ["get_weather"]


def test_request_signature_ignores_volatile_headers():
    r1 = RequestRecord(
        method="POST",
        url="https://api.openai.com/v1/chat/completions",
        headers={"authorization": "Bearer sk-xxx", "content-type": "application/json"},
        body={"model": "gpt-4o"},
    )
    r2 = RequestRecord(
        method="POST",
        url="https://api.openai.com/v1/chat/completions",
        headers={"authorization": "Bearer sk-yyy", "content-type": "application/json"},
        body={"model": "gpt-4o"},
    )
    assert r1.signature() == r2.signature()


def test_request_signature_differs_on_body_change():
    r1 = RequestRecord(method="POST", url="https://example.com", body={"model": "gpt-4o"})
    r2 = RequestRecord(method="POST", url="https://example.com", body={"model": "gpt-3.5"})
    assert r1.signature() != r2.signature()
