"""@record decorator and context manager for recording/replaying agent tests."""

from __future__ import annotations

import functools
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from .cassette import load_cassette, save_cassette
from .transport import (
    RecordingTransport,
    ReplayTransport,
    SyncRecordingTransport,
    SyncReplayTransport,
    _active_cassette,
)
from .types import Cassette


def record(
    cassette_path: str | Path,
    *,
    mode: str = "auto",
    similarity_threshold: float = 0.7,
) -> Callable[..., Any]:
    """Decorator that records or replays agent HTTP interactions.

    Args:
        cassette_path: Path to the YAML cassette file.
        mode: "record" (always record), "replay" (always replay),
              or "auto" (record if cassette doesn't exist, replay if it does).
        similarity_threshold: Minimum similarity for fuzzy request matching in replay.

    Usage::

        @record("cassettes/my_test.yaml")
        async def test_my_agent():
            result = await my_agent.run("hello")
            assert result
    """
    path = Path(cassette_path)

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        if _is_async(func):

            @functools.wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                resolved_mode = _resolve_mode(mode, path)
                if resolved_mode == "replay":
                    cassette = load_cassette(path)
                    transport = ReplayTransport(cassette, similarity_threshold=similarity_threshold)
                    token = _active_cassette.set(cassette)
                    try:
                        # Inject transport into kwargs if the function accepts it
                        if "transport" in func.__code__.co_varnames:
                            return await func(*args, transport=transport, **kwargs)
                        return await func(*args, **kwargs)
                    finally:
                        _active_cassette.reset(token)
                else:
                    cassette = Cassette(name=path.stem)
                    transport = RecordingTransport()
                    token = _active_cassette.set(cassette)
                    try:
                        if "transport" in func.__code__.co_varnames:
                            result = await func(*args, transport=transport, **kwargs)
                        else:
                            result = await func(*args, **kwargs)
                        # Merge any interactions captured by the transport
                        _merge_transport_interactions(cassette, transport)
                        save_cassette(cassette, path)
                        return result
                    finally:
                        _active_cassette.reset(token)

            return async_wrapper
        else:

            @functools.wraps(func)
            def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
                resolved_mode = _resolve_mode(mode, path)
                if resolved_mode == "replay":
                    cassette = load_cassette(path)
                    transport = SyncReplayTransport(
                        cassette, similarity_threshold=similarity_threshold
                    )
                    token = _active_cassette.set(cassette)
                    try:
                        if "transport" in func.__code__.co_varnames:
                            return func(*args, transport=transport, **kwargs)
                        return func(*args, **kwargs)
                    finally:
                        _active_cassette.reset(token)
                else:
                    cassette = Cassette(name=path.stem)
                    transport = SyncRecordingTransport()
                    token = _active_cassette.set(cassette)
                    try:
                        if "transport" in func.__code__.co_varnames:
                            result = func(*args, transport=transport, **kwargs)
                        else:
                            result = func(*args, **kwargs)
                        _merge_transport_interactions(cassette, transport)
                        save_cassette(cassette, path)
                        return result
                    finally:
                        _active_cassette.reset(token)

            return sync_wrapper

    return decorator


@asynccontextmanager
async def recording(cassette_path: str | Path) -> AsyncGenerator[Cassette, None]:
    """Async context manager for recording interactions.

    Usage::

        async with recording("cassettes/my_test.yaml") as cassette:
            # ... make LLM calls ...
            assert_tools(cassette, ["search", "answer"])
    """
    path = Path(cassette_path)
    cassette = Cassette(name=path.stem)
    token = _active_cassette.set(cassette)
    try:
        yield cassette
    finally:
        _active_cassette.reset(token)
        save_cassette(cassette, path)


@asynccontextmanager
async def replaying(
    cassette_path: str | Path,
    *,
    similarity_threshold: float = 0.7,
) -> AsyncGenerator[tuple[Cassette, ReplayTransport], None]:
    """Async context manager for replaying interactions.

    Usage::

        async with replaying("cassettes/my_test.yaml") as (cassette, transport):
            client = httpx.AsyncClient(transport=transport)
            # ... calls are replayed from cassette ...
    """
    cassette = load_cassette(cassette_path)
    transport = ReplayTransport(cassette, similarity_threshold=similarity_threshold)
    token = _active_cassette.set(cassette)
    try:
        yield cassette, transport
    finally:
        _active_cassette.reset(token)


def _is_async(func: Callable[..., Any]) -> bool:
    import asyncio

    return asyncio.iscoroutinefunction(func)


def _resolve_mode(mode: str, path: Path) -> str:
    if mode == "auto":
        return "replay" if path.exists() else "record"
    return mode


def _merge_transport_interactions(
    cassette: Cassette, transport: RecordingTransport | SyncRecordingTransport
) -> None:
    """Merge transport-captured interactions into cassette (deduplicating)."""
    existing_ids = {i.id for i in cassette.interactions}
    for interaction in transport.interactions:
        if interaction.id not in existing_ids:
            cassette.interactions.append(interaction)
