"""Tests for smart request matching."""

from agenttest.matching import RequestMatcher
from agenttest.types import (
    Interaction,
    InteractionMetadata,
    RequestRecord,
    ResponseRecord,
)


def _make_candidate(
    url: str = "https://api.openai.com/v1/chat/completions", body: dict | None = None
) -> Interaction:
    return Interaction(
        id="test",
        request=RequestRecord(
            method="POST",
            url=url,
            headers={"content-type": "application/json"},
            body=body or {"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]},
        ),
        response=ResponseRecord(status_code=200, body={"ok": True}),
        metadata=InteractionMetadata(),
    )


class TestRequestMatcher:
    def test_exact_match(self):
        matcher = RequestMatcher()
        candidate = _make_candidate()
        request = RequestRecord(
            method="POST",
            url="https://api.openai.com/v1/chat/completions",
            headers={"content-type": "application/json"},
            body={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]},
        )
        result = matcher.find_match(request, [candidate])
        assert result.matched
        assert result.matched_by == "exact"
        assert result.score == 1.0

    def test_fuzzy_match_with_different_prompt(self):
        matcher = RequestMatcher(similarity_threshold=0.5)
        candidate = _make_candidate(
            body={"model": "gpt-4o", "messages": [{"role": "user", "content": "hello"}]}
        )
        request = RequestRecord(
            method="POST",
            url="https://api.openai.com/v1/chat/completions",
            body={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi there"}]},
        )
        result = matcher.find_match(request, [candidate])
        assert result.matched
        assert result.matched_by == "fuzzy"

    def test_no_match_for_different_url(self):
        matcher = RequestMatcher()
        candidate = _make_candidate(url="https://api.openai.com/v1/chat/completions")
        request = RequestRecord(
            method="POST",
            url="https://api.anthropic.com/v1/messages",
            body={"model": "claude-3"},
        )
        result = matcher.find_match(request, [candidate])
        assert not result.matched

    def test_used_indices_skip_already_matched(self):
        matcher = RequestMatcher()
        c1 = _make_candidate()
        c2 = _make_candidate()
        request = RequestRecord(
            method="POST",
            url="https://api.openai.com/v1/chat/completions",
            headers={"content-type": "application/json"},
            body={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]},
        )
        # First match uses index 0
        result1 = matcher.find_match(request, [c1, c2], used_indices=set())
        assert result1.interaction is c1

        # Second match skips index 0, uses index 1
        result2 = matcher.find_match(request, [c1, c2], used_indices={0})
        assert result2.interaction is c2

    def test_empty_candidates(self):
        matcher = RequestMatcher()
        request = RequestRecord(method="GET", url="https://example.com")
        result = matcher.find_match(request, [])
        assert not result.matched
