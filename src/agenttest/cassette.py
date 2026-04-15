"""Cassette engine — read, write, and manage recorded interactions."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from .sanitize import sanitize_body, sanitize_headers
from .types import (
    Cassette,
    Interaction,
    InteractionMetadata,
    InteractionType,
    RequestRecord,
    ResponseRecord,
    TokenUsage,
)


def save_cassette(cassette: Cassette, path: str | Path) -> None:
    """Save a cassette to a YAML file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = _cassette_to_dict(cassette)
    with open(path, "w") as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False, allow_unicode=True)


def load_cassette(path: str | Path) -> Cassette:
    """Load a cassette from a YAML file."""
    path = Path(path)
    with open(path) as f:
        data = yaml.safe_load(f)
    return _dict_to_cassette(data)


def _cassette_to_dict(cassette: Cassette) -> dict[str, Any]:
    """Convert a Cassette to a YAML-friendly dict with sanitized secrets."""
    return {
        "name": cassette.name,
        "recorded_at": cassette.recorded_at.isoformat(),
        "interactions": [_interaction_to_dict(i) for i in cassette.interactions],
    }


def _interaction_to_dict(interaction: Interaction) -> dict[str, Any]:
    """Convert an Interaction to a dict, sanitizing secrets."""
    meta = interaction.metadata
    result: dict[str, Any] = {
        "id": interaction.id,
        "type": meta.interaction_type.value,
        "request": {
            "method": interaction.request.method,
            "url": interaction.request.url,
            "headers": sanitize_headers(interaction.request.headers),
            "body": sanitize_body(interaction.request.body),
        },
        "response": {
            "status_code": interaction.response.status_code,
            "headers": dict(interaction.response.headers),
            "body": interaction.response.body,
        },
        "metadata": {
            "latency_ms": round(meta.latency_ms, 2),
            "timestamp": meta.timestamp.isoformat(),
        },
    }
    if meta.model:
        result["metadata"]["model"] = meta.model
    if meta.tokens:
        result["metadata"]["tokens"] = {
            "input": meta.tokens.input_tokens,
            "output": meta.tokens.output_tokens,
            "total": meta.tokens.total_tokens,
        }
    if meta.cost_usd is not None:
        result["metadata"]["cost_usd"] = round(meta.cost_usd, 6)
    return result


def _dict_to_cassette(data: dict[str, Any]) -> Cassette:
    """Parse a YAML-loaded dict back into a Cassette."""
    interactions = []
    for item in data.get("interactions", []):
        req_data = item["request"]
        resp_data = item["response"]
        meta_data = item.get("metadata", {})

        tokens = None
        if "tokens" in meta_data:
            t = meta_data["tokens"]
            tokens = TokenUsage(
                input_tokens=t.get("input", 0),
                output_tokens=t.get("output", 0),
                total_tokens=t.get("total", 0),
            )

        interaction_type = InteractionType(item.get("type", "http"))

        interaction = Interaction(
            id=item["id"],
            request=RequestRecord(
                method=req_data["method"],
                url=req_data["url"],
                headers=req_data.get("headers", {}),
                body=req_data.get("body"),
            ),
            response=ResponseRecord(
                status_code=resp_data["status_code"],
                headers=resp_data.get("headers", {}),
                body=resp_data.get("body"),
            ),
            metadata=InteractionMetadata(
                interaction_type=interaction_type,
                model=meta_data.get("model"),
                tokens=tokens,
                cost_usd=meta_data.get("cost_usd"),
                latency_ms=meta_data.get("latency_ms", 0.0),
                timestamp=datetime.fromisoformat(meta_data["timestamp"])
                if "timestamp" in meta_data
                else datetime.now(timezone.utc),
            ),
        )
        interactions.append(interaction)

    recorded_at = data.get("recorded_at")
    if isinstance(recorded_at, str):
        recorded_at = datetime.fromisoformat(recorded_at)
    elif not isinstance(recorded_at, datetime):
        recorded_at = datetime.now(timezone.utc)

    return Cassette(
        name=data.get("name", ""),
        recorded_at=recorded_at,
        interactions=interactions,
    )
