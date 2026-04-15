"""Tests for cassette serialization."""

from datetime import datetime, timezone
from pathlib import Path

import pytest

from agenttest.cassette import load_cassette, save_cassette
from agenttest.types import (
    Cassette,
    Interaction,
    InteractionMetadata,
    InteractionType,
    RequestRecord,
    ResponseRecord,
    TokenUsage,
)


@pytest.fixture
def sample_cassette() -> Cassette:
    return Cassette(
        name="test_sample",
        recorded_at=datetime(2026, 4, 15, tzinfo=timezone.utc),
        interactions=[
            Interaction(
                id="int-001",
                request=RequestRecord(
                    method="POST",
                    url="https://api.openai.com/v1/chat/completions",
                    headers={
                        "authorization": "Bearer sk-secret-key-123",
                        "content-type": "application/json",
                    },
                    body={
                        "model": "gpt-4o",
                        "messages": [{"role": "user", "content": "Hello"}],
                    },
                ),
                response=ResponseRecord(
                    status_code=200,
                    headers={"content-type": "application/json"},
                    body={
                        "choices": [{"message": {"content": "Hi there!"}}],
                        "usage": {
                            "prompt_tokens": 10,
                            "completion_tokens": 5,
                            "total_tokens": 15,
                        },
                        "model": "gpt-4o",
                    },
                ),
                metadata=InteractionMetadata(
                    interaction_type=InteractionType.LLM,
                    model="gpt-4o",
                    tokens=TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15),
                    cost_usd=0.001,
                    latency_ms=234.5,
                    timestamp=datetime(2026, 4, 15, 10, 30, 0, tzinfo=timezone.utc),
                ),
            ),
        ],
    )


def test_save_and_load_roundtrip(tmp_path: Path, sample_cassette: Cassette):
    path = tmp_path / "test.yaml"
    save_cassette(sample_cassette, path)
    loaded = load_cassette(path)

    assert loaded.name == sample_cassette.name
    assert len(loaded.interactions) == 1

    orig = sample_cassette.interactions[0]
    loaded_i = loaded.interactions[0]

    assert loaded_i.id == orig.id
    assert loaded_i.request.method == orig.request.method
    assert loaded_i.request.url == orig.request.url
    assert loaded_i.response.status_code == orig.response.status_code
    assert loaded_i.metadata.model == orig.metadata.model
    assert loaded_i.metadata.tokens.total_tokens == 15
    assert loaded_i.metadata.cost_usd == pytest.approx(0.001)


def test_secrets_are_sanitized_in_saved_file(tmp_path: Path, sample_cassette: Cassette):
    path = tmp_path / "test.yaml"
    save_cassette(sample_cassette, path)

    content = path.read_text()
    assert "sk-secret-key-123" not in content
    assert "[REDACTED]" in content


def test_creates_parent_directories(tmp_path: Path, sample_cassette: Cassette):
    path = tmp_path / "deep" / "nested" / "dir" / "test.yaml"
    save_cassette(sample_cassette, path)
    assert path.exists()


def test_empty_cassette_roundtrip(tmp_path: Path):
    cassette = Cassette(name="empty")
    path = tmp_path / "empty.yaml"
    save_cassette(cassette, path)
    loaded = load_cassette(path)
    assert loaded.name == "empty"
    assert len(loaded.interactions) == 0
