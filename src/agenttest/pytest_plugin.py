"""pytest plugin for agenttest.

Provides fixtures and markers for agent testing.

Registered as a pytest plugin via pyproject.toml entry point:
    [project.entry-points.pytest11]
    agenttest = "agenttest.pytest_plugin"
"""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

import pytest

from .cassette import load_cassette, save_cassette
from .transport import (
    RecordingTransport,
    ReplayTransport,
    SyncRecordingTransport,
    _active_cassette,
)
from .types import Cassette


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "agenttest: mark a test for agent recording/replay")


@pytest.fixture
def cassette_dir(request: pytest.FixtureRequest, tmp_path: Path) -> Path:
    """Directory for storing cassettes. Defaults to tests/cassettes/<test_module>/."""
    test_file = Path(request.fspath)
    cassette_path = test_file.parent / "cassettes" / test_file.stem
    cassette_path.mkdir(parents=True, exist_ok=True)
    return cassette_path


@pytest.fixture
def cassette_path(request: pytest.FixtureRequest, cassette_dir: Path) -> Path:
    """Full path for this test's cassette file."""
    test_name = request.node.name
    # Clean up parametrize IDs for filename safety
    safe_name = test_name.replace("[", "_").replace("]", "").replace("/", "_")
    return cassette_dir / f"{safe_name}.yaml"


@pytest.fixture
def agenttest_cassette(cassette_path: Path) -> Generator[Cassette, None, None]:
    """Fixture that auto-records on first run and replays on subsequent runs.

    Usage::

        def test_my_agent(agenttest_cassette):
            cassette = agenttest_cassette
            # First run: records all HTTP interactions
            # Subsequent runs: replays from cassette
            result = my_agent.run("hello")
            assert_tools(cassette, ["search", "answer"])
    """
    if cassette_path.exists():
        # Replay mode
        cassette = load_cassette(cassette_path)
    else:
        # Record mode
        cassette = Cassette(name=cassette_path.stem)

    token = _active_cassette.set(cassette)
    try:
        yield cassette
    finally:
        _active_cassette.reset(token)
        if not cassette_path.exists() and cassette.interactions:
            save_cassette(cassette, cassette_path)


@pytest.fixture
def recording_transport() -> RecordingTransport:
    """Fixture that provides a recording transport for async httpx clients.

    Usage::

        async def test_with_transport(recording_transport):
            async with httpx.AsyncClient(transport=recording_transport) as client:
                response = await client.post("https://api.openai.com/v1/chat/completions", ...)
            assert len(recording_transport.interactions) == 1
    """
    return RecordingTransport()


@pytest.fixture
def sync_recording_transport() -> SyncRecordingTransport:
    """Fixture that provides a recording transport for sync httpx clients."""
    return SyncRecordingTransport()


@pytest.fixture
def replay_transport(cassette_path: Path) -> ReplayTransport | None:
    """Fixture that provides a replay transport if a cassette exists."""
    if cassette_path.exists():
        cassette = load_cassette(cassette_path)
        return ReplayTransport(cassette)
    return None
