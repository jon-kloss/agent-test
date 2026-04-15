# agent-test

Testing framework for AI agents. Record, replay, assert, and detect regressions.

```bash
pip install agent-test
```

## Quick Start

```python
from agenttest import record, assert_tools, assert_cost

@record("cassettes/my_test.yaml")
async def test_my_agent():
    # First run: records all HTTP to cassette
    # Subsequent runs: replays from cassette (zero API cost)
    result = await my_agent.run("Book a flight to NYC")

# Behavioral assertions
from agenttest import assert_tools, assert_cost, assert_no_regression

@record("cassettes/booking.yaml")
async def test_booking_agent():
    cassette = ...  # from recording
    assert_tools(cassette, ["search_flights", "select_flight", "book_flight"])
    assert_cost(cassette, max_dollars=0.05)
    assert_no_regression(cassette, baseline="baselines/booking.json", auto_save=True)
```

## Features

- **Record-replay**: Capture real LLM + tool HTTP calls, replay deterministically in CI
- **Behavioral assertions**: Assert tool sequences, cost budgets, token limits, output similarity
- **Regression detection**: Behavioral fingerprinting detects drift without re-running against real APIs
- **Framework-agnostic**: Works with any agent that makes HTTP calls (OpenAI, Anthropic, LangChain, CrewAI, etc.)
- **pytest-native**: Ships as a pytest plugin with fixtures and markers
- **Zero-cost replay**: Record once, test forever — no API keys needed for replay

## License

MIT
