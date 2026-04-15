"""Tests for behavioral fingerprinting."""

from pathlib import Path

from agenttest.fingerprint import (
    compare_fingerprints,
    fingerprint,
    load_baseline,
    save_baseline,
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


def _make_cassette(
    *,
    tool_calls: list[str] | None = None,
    model: str = "gpt-4o",
    tokens: int = 100,
) -> Cassette:
    interactions = []

    request_body: dict = {"model": model, "messages": []}
    response_body: dict = {"choices": [{"message": {"content": "ok"}}]}

    if tool_calls:
        request_body["tools"] = [{"type": "function"}]
        response_body["choices"] = [
            {"message": {"tool_calls": [{"function": {"name": name}} for name in tool_calls]}}
        ]

    interactions.append(
        Interaction(
            id="int-001",
            request=RequestRecord(
                method="POST", url="https://api.openai.com/v1/chat/completions", body=request_body
            ),
            response=ResponseRecord(status_code=200, body=response_body),
            metadata=InteractionMetadata(
                interaction_type=InteractionType.LLM,
                model=model,
                tokens=TokenUsage(
                    input_tokens=tokens // 2, output_tokens=tokens // 2, total_tokens=tokens
                ),
            ),
        )
    )

    return Cassette(interactions=interactions)


class TestFingerprint:
    def test_basic_fingerprint(self):
        c = _make_cassette(tool_calls=["search", "book"])
        fp = fingerprint(c)

        assert fp.tool_sequence == ["search", "book"]
        assert fp.tool_set == {"search", "book"}
        assert fp.llm_call_count == 1
        assert fp.interaction_count == 1
        assert fp.total_tokens == 100
        assert "gpt-4o" in fp.models_used

    def test_fingerprint_hash_is_stable(self):
        c = _make_cassette(tool_calls=["search", "book"])
        fp1 = fingerprint(c)
        fp2 = fingerprint(c)
        assert fp1.hash == fp2.hash

    def test_different_tools_different_hash(self):
        c1 = _make_cassette(tool_calls=["search", "book"])
        c2 = _make_cassette(tool_calls=["search", "cancel"])
        fp1 = fingerprint(c1)
        fp2 = fingerprint(c2)
        assert fp1.hash != fp2.hash


class TestCompareFingerprints:
    def test_identical_fingerprints(self):
        c = _make_cassette(tool_calls=["search"])
        fp = fingerprint(c)
        report = compare_fingerprints(fp, fp)
        assert not report.changed

    def test_tool_sequence_change_detected(self):
        fp1 = fingerprint(_make_cassette(tool_calls=["search", "book"]))
        fp2 = fingerprint(_make_cassette(tool_calls=["search", "cancel"]))
        report = compare_fingerprints(fp1, fp2)
        assert report.changed
        assert any("Tool sequence" in c for c in report.changes)

    def test_model_change_detected(self):
        fp1 = fingerprint(_make_cassette(model="gpt-4o"))
        fp2 = fingerprint(_make_cassette(model="gpt-4o-mini"))
        report = compare_fingerprints(fp1, fp2)
        assert report.changed
        assert any("Models changed" in c for c in report.changes)

    def test_token_drift_detected(self):
        fp1 = fingerprint(_make_cassette(tokens=100))
        fp2 = fingerprint(_make_cassette(tokens=200))
        report = compare_fingerprints(fp1, fp2)
        assert report.changed
        assert any("Token usage" in c for c in report.changes)


class TestBaselinePersistence:
    def test_save_and_load_baseline(self, tmp_path: Path):
        c = _make_cassette(tool_calls=["search", "book"])
        fp = fingerprint(c)

        path = tmp_path / "baseline.json"
        save_baseline(fp, path)
        loaded = load_baseline(path)

        assert loaded.tool_sequence == fp.tool_sequence
        assert loaded.tool_set == fp.tool_set
        assert loaded.llm_call_count == fp.llm_call_count
        assert loaded.total_tokens == fp.total_tokens
