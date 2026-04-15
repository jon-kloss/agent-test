"""Tests for recording and replay transports."""

import httpx
import pytest

from agenttest.transport import (
    CassetteMissError,
    RecordingTransport,
    ReplayTransport,
    SyncRecordingTransport,
    SyncReplayTransport,
)
from agenttest.types import (
    Cassette,
    Interaction,
    InteractionMetadata,
    InteractionType,
    RequestRecord,
    ResponseRecord,
)

# --- Mock transport that returns canned responses ---


class MockAsyncTransport(httpx.AsyncBaseTransport):
    def __init__(self, responses: list[dict]):
        self._responses = responses
        self._call_count = 0

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if self._call_count >= len(self._responses):
            return httpx.Response(500, json={"error": "no more responses"})
        resp_data = self._responses[self._call_count]
        self._call_count += 1
        return httpx.Response(
            status_code=resp_data.get("status", 200),
            json=resp_data.get("body", {}),
        )


class MockSyncTransport(httpx.BaseTransport):
    def __init__(self, responses: list[dict]):
        self._responses = responses
        self._call_count = 0

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        if self._call_count >= len(self._responses):
            return httpx.Response(500, json={"error": "no more responses"})
        resp_data = self._responses[self._call_count]
        self._call_count += 1
        return httpx.Response(
            status_code=resp_data.get("status", 200),
            json=resp_data.get("body", {}),
        )


# --- Async recording tests ---


class TestRecordingTransport:
    async def test_records_interactions(self):
        mock = MockAsyncTransport(
            [
                {"status": 200, "body": {"choices": [{"message": {"content": "hi"}}]}},
            ]
        )
        recorder = RecordingTransport(wrapped=mock)

        async with httpx.AsyncClient(transport=recorder) as client:
            response = await client.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hello"}]},
            )

        assert response.status_code == 200
        assert len(recorder.interactions) == 1
        interaction = recorder.interactions[0]
        assert interaction.request.method == "POST"
        assert "openai.com" in interaction.request.url
        assert interaction.metadata.interaction_type == InteractionType.LLM

    async def test_records_multiple_calls(self):
        mock = MockAsyncTransport(
            [
                {"status": 200, "body": {"result": "first"}},
                {"status": 200, "body": {"result": "second"}},
            ]
        )
        recorder = RecordingTransport(wrapped=mock)

        async with httpx.AsyncClient(transport=recorder) as client:
            await client.post(
                "https://api.openai.com/v1/chat/completions", json={"model": "gpt-4o"}
            )
            await client.post(
                "https://api.openai.com/v1/chat/completions", json={"model": "gpt-4o"}
            )

        assert len(recorder.interactions) == 2


# --- Async replay tests ---


class TestReplayTransport:
    async def test_replays_from_cassette(self):
        cassette = Cassette(
            interactions=[
                Interaction(
                    id="int-001",
                    request=RequestRecord(
                        method="POST",
                        url="https://api.openai.com/v1/chat/completions",
                        body={"model": "gpt-4o"},
                    ),
                    response=ResponseRecord(
                        status_code=200,
                        body={"choices": [{"message": {"content": "replayed!"}}]},
                    ),
                    metadata=InteractionMetadata(interaction_type=InteractionType.LLM),
                ),
            ]
        )

        transport = ReplayTransport(cassette)
        async with httpx.AsyncClient(transport=transport) as client:
            response = await client.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o"},
            )

        assert response.status_code == 200
        data = response.json()
        assert data["choices"][0]["message"]["content"] == "replayed!"

    async def test_cassette_miss_raises_error(self):
        cassette = Cassette(interactions=[])
        transport = ReplayTransport(cassette)

        async with httpx.AsyncClient(transport=transport) as client:
            with pytest.raises(CassetteMissError, match="No matching cassette entry"):
                await client.get("https://example.com/missing")


# --- Sync recording tests ---


class TestSyncRecordingTransport:
    def test_records_interactions(self):
        mock = MockSyncTransport(
            [
                {"status": 200, "body": {"choices": [{"message": {"content": "hi"}}]}},
            ]
        )
        recorder = SyncRecordingTransport(wrapped=mock)

        with httpx.Client(transport=recorder) as client:
            response = client.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o"},
            )

        assert response.status_code == 200
        assert len(recorder.interactions) == 1


# --- Sync replay tests ---


class TestSyncReplayTransport:
    def test_replays_from_cassette(self):
        cassette = Cassette(
            interactions=[
                Interaction(
                    id="int-001",
                    request=RequestRecord(
                        method="POST",
                        url="https://api.openai.com/v1/chat/completions",
                        body={"model": "gpt-4o"},
                    ),
                    response=ResponseRecord(status_code=200, body={"ok": True}),
                    metadata=InteractionMetadata(),
                ),
            ]
        )

        transport = SyncReplayTransport(cassette)
        with httpx.Client(transport=transport) as client:
            response = client.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o"},
            )

        assert response.status_code == 200
        assert response.json() == {"ok": True}
