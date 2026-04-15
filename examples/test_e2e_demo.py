"""End-to-end demo: record → replay → assert → regression detect.

This example demonstrates the full agenttest workflow without needing
real API keys. It simulates an agent that:
1. Calls an LLM to decide what tool to use
2. Calls a tool (search API)
3. Calls the LLM again with tool results
4. Returns a final answer

Run with: pytest examples/test_e2e_demo.py -v
"""

from pathlib import Path

import httpx

from agenttest import (
    RecordingTransport,
    ReplayTransport,
    assert_cost,
    assert_no_regression,
    assert_similar,
    assert_tokens,
    assert_tools,
    fingerprint,
    load_cassette,
    save_cassette,
)
from agenttest.types import Cassette

# --- Simulated LLM + Tool responses (what a real API would return) ---

OPENAI_TOOL_CALL_RESPONSE = {
    "id": "chatcmpl-abc123",
    "object": "chat.completion",
    "model": "gpt-4o-2024-08-06",
    "choices": [
        {
            "index": 0,
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_xyz",
                        "type": "function",
                        "function": {
                            "name": "search_flights",
                            "arguments": '{"origin": "SFO", "destination": "NYC"}',
                        },
                    }
                ],
            },
            "finish_reason": "tool_calls",
        }
    ],
    "usage": {"prompt_tokens": 150, "completion_tokens": 30, "total_tokens": 180},
}

SEARCH_FLIGHTS_RESPONSE = {
    "flights": [
        {"id": "FL-123", "airline": "United", "price": 299, "departure": "08:00"},
        {"id": "FL-456", "airline": "Delta", "price": 349, "departure": "10:30"},
    ]
}

OPENAI_FINAL_RESPONSE = {
    "id": "chatcmpl-def456",
    "object": "chat.completion",
    "model": "gpt-4o-2024-08-06",
    "choices": [
        {
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "I found 2 flights from SFO to NYC. The cheapest is United FL-123 at $299 departing at 8:00 AM.",
            },
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 280, "completion_tokens": 45, "total_tokens": 325},
}


# --- Mock transport simulating real API responses ---


class SimulatedAPITransport(httpx.AsyncBaseTransport):
    """Simulates OpenAI + tool API responses for the demo."""

    def __init__(self) -> None:
        self._call_count = 0

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        self._call_count += 1

        if "openai.com" in url and self._call_count == 1:
            return httpx.Response(200, json=OPENAI_TOOL_CALL_RESPONSE)
        elif "search-api.example.com" in url:
            return httpx.Response(200, json=SEARCH_FLIGHTS_RESPONSE)
        elif "openai.com" in url:
            return httpx.Response(200, json=OPENAI_FINAL_RESPONSE)
        else:
            return httpx.Response(404, json={"error": "not found"})


# ============================================================
# DEMO 1: Record agent interactions to a cassette
# ============================================================


async def test_1_record_agent_interactions(tmp_path: Path):
    """Step 1: Record all HTTP interactions from an agent run."""
    cassette_path = tmp_path / "flight_agent.yaml"

    # Wrap the simulated API with our recording transport
    simulated = SimulatedAPITransport()
    recorder = RecordingTransport(wrapped=simulated)

    # Simulate an agent making LLM + tool calls
    async with httpx.AsyncClient(transport=recorder) as client:
        # Agent step 1: Ask LLM what to do
        await client.post(
            "https://api.openai.com/v1/chat/completions",
            json={
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Find me a flight from SFO to NYC"}],
                "tools": [{"type": "function", "function": {"name": "search_flights"}}],
            },
            headers={"authorization": "Bearer sk-proj-abc123xyz456def789"},
        )

        # Agent step 2: Call the tool
        await client.get(
            "https://search-api.example.com/flights?origin=SFO&destination=NYC",
            headers={"x-api-key": "tool-secret-key-12345"},
        )

        # Agent step 3: Send tool results back to LLM
        await client.post(
            "https://api.openai.com/v1/chat/completions",
            json={
                "model": "gpt-4o",
                "messages": [
                    {"role": "user", "content": "Find me a flight from SFO to NYC"},
                    {"role": "assistant", "tool_calls": [{"function": {"name": "search_flights"}}]},
                    {"role": "tool", "content": "Found 2 flights..."},
                ],
                "tools": [{"type": "function", "function": {"name": "search_flights"}}],
            },
            headers={"authorization": "Bearer sk-proj-abc123xyz456def789"},
        )

    # Save the cassette
    cassette = Cassette(name="flight_agent", interactions=recorder.interactions)
    save_cassette(cassette, cassette_path)

    # Verify: cassette was saved with 3 interactions
    assert cassette_path.exists()
    assert len(recorder.interactions) == 3

    # Verify: secrets were stripped from the saved file
    content = cassette_path.read_text()
    assert "sk-proj-abc123xyz456def789" not in content
    assert "tool-secret-key-12345" not in content
    assert "[REDACTED]" in content

    print(f"\n  Recorded {len(recorder.interactions)} interactions to {cassette_path}")
    print(f"  Cassette size: {cassette_path.stat().st_size} bytes")


# ============================================================
# DEMO 2: Replay from cassette (zero API cost)
# ============================================================


async def test_2_replay_from_cassette(tmp_path: Path):
    """Step 2: Replay the same interactions from cassette — no network needed."""
    cassette_path = tmp_path / "flight_agent.yaml"

    # First, record (same as demo 1)
    simulated = SimulatedAPITransport()
    recorder = RecordingTransport(wrapped=simulated)
    async with httpx.AsyncClient(transport=recorder) as client:
        await client.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Find flights"}]},
        )
    cassette = Cassette(name="replay_demo", interactions=recorder.interactions)
    save_cassette(cassette, cassette_path)

    # Now replay — no real HTTP calls happen
    loaded = load_cassette(cassette_path)
    replay = ReplayTransport(loaded)

    async with httpx.AsyncClient(transport=replay) as client:
        response = await client.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Find flights"}]},
        )

    # Same response as the original — replayed from cassette
    assert response.status_code == 200
    data = response.json()
    assert "choices" in data

    print(f"\n  Replayed from cassette: {response.status_code}")
    print(f"  Response: {data['choices'][0]['message']}")


# ============================================================
# DEMO 3: Behavioral assertions
# ============================================================


async def test_3_behavioral_assertions(tmp_path: Path):
    """Step 3: Assert on agent behavior — tools, cost, tokens, similarity."""
    # Record a full agent interaction
    simulated = SimulatedAPITransport()
    recorder = RecordingTransport(wrapped=simulated)

    async with httpx.AsyncClient(transport=recorder) as client:
        await client.post(
            "https://api.openai.com/v1/chat/completions",
            json={
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Find flights SFO to NYC"}],
                "tools": [{"type": "function", "function": {"name": "search_flights"}}],
            },
        )
        await client.post(
            "https://api.openai.com/v1/chat/completions",
            json={
                "model": "gpt-4o",
                "messages": [{"role": "tool", "content": "results..."}],
                "tools": [{"type": "function", "function": {"name": "search_flights"}}],
            },
        )

    cassette = Cassette(name="assertions_demo", interactions=recorder.interactions)

    # Assert tool sequence
    assert_tools(cassette, ["search_flights"], ordered=True, allow_extra=True)
    print("\n  assert_tools: PASSED (search_flights was called)")

    # Assert token budget
    assert_tokens(cassette, max_tokens=1000)
    print("  assert_tokens: PASSED (under 1000 tokens)")

    # Assert output similarity
    final_content = "I found 2 flights from SFO to NYC. The cheapest is United at $299."
    assert_similar(
        final_content,
        "Found flights from SFO to NYC, cheapest is $299",
        threshold=0.4,
    )
    print("  assert_similar: PASSED (output matches expected)")


# ============================================================
# DEMO 4: Regression detection with fingerprinting
# ============================================================


async def test_4_regression_detection(tmp_path: Path):
    """Step 4: Detect behavioral drift between agent versions."""
    baseline_path = tmp_path / "baseline.json"

    # Record baseline behavior
    simulated = SimulatedAPITransport()
    recorder = RecordingTransport(wrapped=simulated)

    async with httpx.AsyncClient(transport=recorder) as client:
        await client.post(
            "https://api.openai.com/v1/chat/completions",
            json={
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Find flights"}],
                "tools": [{"type": "function", "function": {"name": "search_flights"}}],
            },
        )

    cassette = Cassette(name="regression_demo", interactions=recorder.interactions)

    # First run: saves baseline automatically
    assert_no_regression(cassette, baseline=baseline_path, auto_save=True)
    print(f"\n  Baseline saved to {baseline_path}")

    # Second run with SAME behavior: passes
    assert_no_regression(cassette, baseline=baseline_path)
    print("  Same behavior: no regression detected")

    # Verify the fingerprint
    fp = fingerprint(cassette)
    print(f"  Fingerprint hash: {fp.hash}")
    print(f"  Tools used: {fp.tool_sequence}")
    print(f"  LLM calls: {fp.llm_call_count}")
    print(f"  Total tokens: {fp.total_tokens}")
