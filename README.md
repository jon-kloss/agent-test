# agent-test

Testing framework for AI agents. Record, replay, assert, and detect regressions.

```bash
pip install agent-test
```

**No existing tool combines record-replay + behavioral assertions + regression fingerprinting.** agenttest does all three — framework-agnostic, local-first, zero-cost replay.

## Quick Start

### 1. Record agent interactions

```python
import httpx
from agenttest import RecordingTransport, save_cassette
from agenttest.types import Cassette

# Wrap any httpx-based client with a recording transport
recorder = RecordingTransport()

async with httpx.AsyncClient(transport=recorder) as client:
    # Your agent makes LLM calls — they're all captured
    response = await client.post(
        "https://api.openai.com/v1/chat/completions",
        json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Find flights SFO to NYC"}]},
        headers={"authorization": "Bearer sk-..."},
    )

# Save to a YAML cassette (secrets are auto-stripped)
cassette = Cassette(name="my_agent", interactions=recorder.interactions)
save_cassette(cassette, "cassettes/my_agent.yaml")
```

### 2. Replay from cassette (zero API cost)

```python
from agenttest import load_cassette, ReplayTransport

cassette = load_cassette("cassettes/my_agent.yaml")
replay = ReplayTransport(cassette)

async with httpx.AsyncClient(transport=replay) as client:
    # Same request — response comes from cassette, not the network
    response = await client.post(
        "https://api.openai.com/v1/chat/completions",
        json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Find flights SFO to NYC"}]},
    )
    assert response.status_code == 200  # Replayed!
```

### 3. Assert on agent behavior

```python
from agenttest import assert_tools, assert_cost, assert_tokens, assert_similar

cassette = load_cassette("cassettes/my_agent.yaml")

# Did the agent call the right tools in the right order?
assert_tools(cassette, ["search_flights", "book_flight"])

# Did it stay within budget?
assert_cost(cassette, max_dollars=0.05)
assert_tokens(cassette, max_tokens=1000)

# Is the output what we expected?
assert_similar("Found 2 flights from SFO to NYC", "Flights from SFO to NYC found", threshold=0.5)
```

### 4. Detect regressions

```python
from agenttest import assert_no_regression, fingerprint

cassette = load_cassette("cassettes/my_agent.yaml")

# First run: saves baseline. Subsequent runs: compares against it.
assert_no_regression(cassette, baseline="baselines/my_agent.json", auto_save=True)

# Inspect the fingerprint
fp = fingerprint(cassette)
print(fp.tool_sequence)   # ['search_flights', 'book_flight']
print(fp.llm_call_count)  # 2
print(fp.total_tokens)    # 505
print(fp.hash)            # 'a1b2c3d4e5f6g7h8'
```

## Features

### Record-Replay
- Intercepts all HTTP at the `httpx` transport level — works with **any** framework
- YAML cassettes are human-readable, git-diffable, and portable
- API keys and secrets are **automatically stripped** from saved cassettes
- **Smart fuzzy matching** tolerates minor prompt variations (timestamps, session IDs)
- Supports both async and sync agents

### Behavioral Assertions
| Assertion | What it checks |
|-----------|---------------|
| `assert_tools(cassette, [...])` | Tool call sequence (ordered, unordered, allow extra) |
| `assert_cost(cassette, max_dollars=...)` | Total cost within budget |
| `assert_tokens(cassette, max_tokens=...)` | Total token usage within limit |
| `assert_latency(cassette, max_ms=...)` | Total latency within limit |
| `assert_similar(actual, expected, threshold=...)` | Text similarity (local, no API) |
| `assert_no_regression(cassette, baseline=...)` | Behavioral drift from saved baseline |
| `assert_interaction_count(cassette, min=..., max=...)` | Number of HTTP interactions |
| `assert_model_used(cassette, "gpt-4o")` | Specific model was used |

### Regression Fingerprinting
- Extracts compact behavioral fingerprints: tool sequences, models used, token counts, response structure
- Compares fingerprints to detect drift: new/removed tools, model changes, token usage shifts (>20%)
- Save/load baselines as JSON files — version control them alongside your tests
- Inspired by [AgentAssay](https://arxiv.org/abs/2603.02601) (March 2026)

### pytest Integration
```python
# Auto record/replay fixture
def test_agent(agenttest_cassette):
    # First run: records. Subsequent runs: replays.
    cassette = agenttest_cassette
    ...

# Transport fixture for manual control
async def test_with_transport(recording_transport):
    async with httpx.AsyncClient(transport=recording_transport) as client:
        await client.post(...)
    assert len(recording_transport.interactions) == 1
```

## Works With

agenttest operates at the HTTP transport level, so it works with any Python agent framework that uses `httpx` internally:

- **OpenAI SDK** (uses httpx)
- **Anthropic SDK** (uses httpx)
- **LiteLLM** (uses httpx)
- **LangChain / LangGraph** (most providers use httpx)
- **CrewAI** (uses LiteLLM -> httpx)
- **Raw httpx** calls
- Any other HTTP-based LLM/tool interaction

## How It Compares

| | agenttest | llmock | DeepEval | promptfoo | AgentAssay |
|---|---|---|---|---|---|
| Record-replay | Yes | Yes | No | No | No |
| Behavioral assertions | Yes | No | Yes (LLM-based) | Yes (prompt-level) | No |
| Regression fingerprinting | Yes | No | No | No | Yes |
| Zero-cost replay | Yes | Yes | No | No | Yes (on traces) |
| Framework-agnostic | Yes | Yes | Partial | Yes | Yes |
| pytest plugin | Yes | No | Yes | No | No |
| Secret stripping | Yes | Yes | N/A | N/A | N/A |
| Fuzzy matching | Yes | No | N/A | N/A | N/A |

## Install

```bash
# Core (no heavy dependencies)
pip install agent-test

# With TF-IDF similarity (better assert_similar accuracy)
pip install agent-test[similarity]

# Development
pip install agent-test[dev]
```

Requires Python 3.10+.

## License

MIT
