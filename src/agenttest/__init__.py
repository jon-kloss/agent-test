"""agenttest — Testing framework for AI agents.

Record, replay, assert, and detect regressions in agent behavior.

Usage::

    from agenttest import record, assert_tools, assert_cost, assert_no_regression

    @record("cassettes/my_test.yaml")
    async def test_my_agent():
        result = await my_agent.run("Book a flight")
        assert_tools(result, ["search_flights", "book_flight"])
        assert_cost(result, max_dollars=0.05)
"""

__version__ = "0.1.0"

from .assertions import (
    AgentAssertionError,
    assert_cost,
    assert_interaction_count,
    assert_latency,
    assert_model_used,
    assert_no_regression,
    assert_similar,
    assert_tokens,
    assert_tools,
)
from .cassette import load_cassette, save_cassette
from .decorator import record, recording, replaying
from .fingerprint import Fingerprint, fingerprint, load_baseline, save_baseline
from .transport import (
    CassetteMissError,
    RecordingTransport,
    ReplayTransport,
    SyncRecordingTransport,
    SyncReplayTransport,
)
from .types import Cassette, Interaction, InteractionType

__all__ = [
    # Core
    "record",
    "recording",
    "replaying",
    "Cassette",
    "Interaction",
    "InteractionType",
    # Transport
    "RecordingTransport",
    "ReplayTransport",
    "SyncRecordingTransport",
    "SyncReplayTransport",
    "CassetteMissError",
    # Cassette IO
    "load_cassette",
    "save_cassette",
    # Assertions
    "assert_tools",
    "assert_cost",
    "assert_tokens",
    "assert_latency",
    "assert_similar",
    "assert_no_regression",
    "assert_interaction_count",
    "assert_model_used",
    "AgentAssertionError",
    # Fingerprinting
    "fingerprint",
    "Fingerprint",
    "save_baseline",
    "load_baseline",
]
