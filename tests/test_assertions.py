"""Tests for the assertion library."""

import pytest

from agenttest.assertions import (
    AgentAssertionError,
    assert_cost,
    assert_interaction_count,
    assert_latency,
    assert_similar,
    assert_tokens,
    assert_tools,
)
from agenttest.types import (
    Cassette,
    Interaction,
    InteractionMetadata,
    InteractionType,
    RequestRecord,
    ResponseRecord,
    TokenUsage,
)


def _llm_interaction(
    *,
    tool_calls: list[str] | None = None,
    cost: float = 0.01,
    tokens: int = 100,
    latency: float = 200.0,
) -> Interaction:
    response_body: dict = {}
    request_body: dict = {"model": "gpt-4o", "messages": []}

    if tool_calls:
        request_body["tools"] = [{"type": "function"}]
        response_body["choices"] = [
            {"message": {"tool_calls": [{"function": {"name": name}} for name in tool_calls]}}
        ]
    else:
        response_body["choices"] = [{"message": {"content": "ok"}}]

    return Interaction(
        id="test",
        request=RequestRecord(
            method="POST", url="https://api.openai.com/v1/chat/completions", body=request_body
        ),
        response=ResponseRecord(status_code=200, body=response_body),
        metadata=InteractionMetadata(
            interaction_type=InteractionType.LLM,
            cost_usd=cost,
            tokens=TokenUsage(
                input_tokens=tokens // 2, output_tokens=tokens // 2, total_tokens=tokens
            ),
            latency_ms=latency,
        ),
    )


class TestAssertTools:
    def test_exact_match(self):
        c = Cassette(interactions=[_llm_interaction(tool_calls=["search", "book"])])
        assert_tools(c, ["search", "book"])

    def test_wrong_order_fails(self):
        c = Cassette(interactions=[_llm_interaction(tool_calls=["search", "book"])])
        with pytest.raises(AgentAssertionError, match="Tool sequence mismatch"):
            assert_tools(c, ["book", "search"])

    def test_unordered_match(self):
        c = Cassette(interactions=[_llm_interaction(tool_calls=["search", "book"])])
        assert_tools(c, ["book", "search"], ordered=False)

    def test_missing_tool_fails(self):
        c = Cassette(interactions=[_llm_interaction(tool_calls=["search"])])
        with pytest.raises(AgentAssertionError, match="Expected tools not called"):
            assert_tools(c, ["search", "book"], ordered=False)

    def test_extra_tools_allowed(self):
        c = Cassette(interactions=[_llm_interaction(tool_calls=["search", "filter", "book"])])
        assert_tools(c, ["search", "book"], ordered=True, allow_extra=True)

    def test_extra_tools_fail_by_default(self):
        c = Cassette(interactions=[_llm_interaction(tool_calls=["search", "extra", "book"])])
        with pytest.raises(AgentAssertionError, match="Tool sequence mismatch"):
            assert_tools(c, ["search", "book"])


class TestAssertCost:
    def test_within_budget(self):
        c = Cassette(interactions=[_llm_interaction(cost=0.01)])
        assert_cost(c, max_dollars=0.05)

    def test_over_budget_fails(self):
        c = Cassette(
            interactions=[
                _llm_interaction(cost=0.03),
                _llm_interaction(cost=0.03),
            ]
        )
        with pytest.raises(AgentAssertionError, match="Cost exceeded budget"):
            assert_cost(c, max_dollars=0.05)


class TestAssertTokens:
    def test_within_budget(self):
        c = Cassette(interactions=[_llm_interaction(tokens=100)])
        assert_tokens(c, max_tokens=200)

    def test_over_budget_fails(self):
        c = Cassette(interactions=[_llm_interaction(tokens=300)])
        with pytest.raises(AgentAssertionError, match="Token usage exceeded"):
            assert_tokens(c, max_tokens=200)


class TestAssertLatency:
    def test_within_limit(self):
        c = Cassette(interactions=[_llm_interaction(latency=100.0)])
        assert_latency(c, max_ms=500.0)

    def test_over_limit_fails(self):
        c = Cassette(interactions=[_llm_interaction(latency=600.0)])
        with pytest.raises(AgentAssertionError, match="Latency exceeded"):
            assert_latency(c, max_ms=500.0)


class TestAssertSimilar:
    def test_identical_strings(self):
        assert_similar("hello world", "hello world", threshold=1.0)

    def test_similar_strings(self):
        assert_similar(
            "The flight has been booked successfully",
            "Flight booked successfully",
            threshold=0.5,
        )

    def test_dissimilar_strings_fail(self):
        with pytest.raises(AgentAssertionError, match="similarity below threshold"):
            assert_similar("hello world", "completely unrelated text about cats", threshold=0.9)

    def test_empty_strings(self):
        with pytest.raises(AgentAssertionError):
            assert_similar("", "something", threshold=0.5)


class TestAssertInteractionCount:
    def test_within_range(self):
        c = Cassette(interactions=[_llm_interaction()] * 3)
        assert_interaction_count(c, min_count=1, max_count=5)

    def test_too_few_fails(self):
        c = Cassette(interactions=[_llm_interaction()])
        with pytest.raises(AgentAssertionError, match="Too few"):
            assert_interaction_count(c, min_count=3)

    def test_too_many_fails(self):
        c = Cassette(interactions=[_llm_interaction()] * 10)
        with pytest.raises(AgentAssertionError, match="Too many"):
            assert_interaction_count(c, max_count=5)
