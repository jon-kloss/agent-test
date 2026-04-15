"""Behavioral fingerprinting for agent regression detection.

Inspired by AgentAssay (arXiv:2603.02601) — extracts compact behavioral
fingerprints from agent execution traces for drift detection.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .types import Cassette, InteractionType


@dataclass
class Fingerprint:
    """A compact representation of agent behavior for regression detection."""

    tool_sequence: list[str] = field(default_factory=list)
    tool_set: set[str] = field(default_factory=set)
    interaction_count: int = 0
    llm_call_count: int = 0
    tool_call_count: int = 0
    total_tokens: int = 0
    models_used: set[str] = field(default_factory=set)
    response_structure: str = ""

    @property
    def hash(self) -> str:
        """Stable hash of the behavioral fingerprint."""
        data = json.dumps(
            {
                "tool_sequence": self.tool_sequence,
                "tool_set": sorted(self.tool_set),
                "interaction_count": self.interaction_count,
                "llm_call_count": self.llm_call_count,
                "tool_call_count": self.tool_call_count,
                "models_used": sorted(self.models_used),
                "response_structure": self.response_structure,
            },
            sort_keys=True,
        )
        return hashlib.sha256(data.encode()).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_sequence": self.tool_sequence,
            "tool_set": sorted(self.tool_set),
            "interaction_count": self.interaction_count,
            "llm_call_count": self.llm_call_count,
            "tool_call_count": self.tool_call_count,
            "total_tokens": self.total_tokens,
            "models_used": sorted(self.models_used),
            "response_structure": self.response_structure,
            "hash": self.hash,
        }


def fingerprint(cassette: Cassette) -> Fingerprint:
    """Extract a behavioral fingerprint from a cassette."""
    fp = Fingerprint()
    fp.interaction_count = len(cassette.interactions)
    fp.tool_sequence = cassette.tool_sequence
    fp.tool_set = set(fp.tool_sequence)
    fp.total_tokens = cassette.total_tokens

    for interaction in cassette.interactions:
        meta = interaction.metadata
        if meta.interaction_type == InteractionType.LLM:
            fp.llm_call_count += 1
            if meta.model:
                fp.models_used.add(meta.model)
        elif meta.interaction_type == InteractionType.TOOL:
            fp.tool_call_count += 1

    # Capture the structure of the final LLM response
    for interaction in reversed(cassette.interactions):
        if interaction.metadata.interaction_type == InteractionType.LLM:
            fp.response_structure = _structure_signature(interaction.response.body)
            break

    return fp


@dataclass
class RegressionReport:
    """Report comparing two fingerprints."""

    changed: bool
    changes: list[str] = field(default_factory=list)
    baseline_hash: str = ""
    current_hash: str = ""

    def __str__(self) -> str:
        if not self.changed:
            return "No behavioral regression detected."
        lines = ["Behavioral regression detected:"]
        for change in self.changes:
            lines.append(f"  - {change}")
        return "\n".join(lines)


def compare_fingerprints(baseline: Fingerprint, current: Fingerprint) -> RegressionReport:
    """Compare two fingerprints and report differences."""
    changes: list[str] = []

    if baseline.tool_sequence != current.tool_sequence:
        changes.append(
            f"Tool sequence changed: {baseline.tool_sequence} -> {current.tool_sequence}"
        )

    if baseline.tool_set != current.tool_set:
        added = current.tool_set - baseline.tool_set
        removed = baseline.tool_set - current.tool_set
        if added:
            changes.append(f"New tools used: {sorted(added)}")
        if removed:
            changes.append(f"Tools no longer used: {sorted(removed)}")

    if baseline.llm_call_count != current.llm_call_count:
        changes.append(
            f"LLM call count changed: {baseline.llm_call_count} -> {current.llm_call_count}"
        )

    if baseline.models_used != current.models_used:
        changes.append(
            f"Models changed: {sorted(baseline.models_used)} -> {sorted(current.models_used)}"
        )

    if baseline.response_structure != current.response_structure:
        changes.append("Response structure changed")

    # Token usage drift (>20% change is flagged)
    if baseline.total_tokens > 0:
        token_ratio = current.total_tokens / baseline.total_tokens
        if token_ratio > 1.2 or token_ratio < 0.8:
            changes.append(
                f"Token usage shifted by {(token_ratio - 1) * 100:+.0f}%: "
                f"{baseline.total_tokens} -> {current.total_tokens}"
            )

    return RegressionReport(
        changed=len(changes) > 0,
        changes=changes,
        baseline_hash=baseline.hash,
        current_hash=current.hash,
    )


def save_baseline(fp: Fingerprint, path: str | Path) -> None:
    """Save a fingerprint as a JSON baseline file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(fp.to_dict(), f, indent=2)


def load_baseline(path: str | Path) -> Fingerprint:
    """Load a fingerprint from a JSON baseline file."""
    with open(Path(path)) as f:
        data = json.load(f)
    return Fingerprint(
        tool_sequence=data.get("tool_sequence", []),
        tool_set=set(data.get("tool_set", [])),
        interaction_count=data.get("interaction_count", 0),
        llm_call_count=data.get("llm_call_count", 0),
        tool_call_count=data.get("tool_call_count", 0),
        total_tokens=data.get("total_tokens", 0),
        models_used=set(data.get("models_used", [])),
        response_structure=data.get("response_structure", ""),
    )


def _structure_signature(body: Any) -> str:
    """Create a signature of the structure (keys/types) of a response body."""
    if body is None:
        return "null"
    if isinstance(body, dict):
        parts = []
        for key in sorted(body.keys()):
            parts.append(f"{key}:{_type_name(body[key])}")
        return "{" + ",".join(parts) + "}"
    if isinstance(body, list):
        if not body:
            return "[]"
        return f"[{_type_name(body[0])}*{len(body)}]"
    return _type_name(body)


def _type_name(value: Any) -> str:
    if isinstance(value, dict):
        return "obj"
    if isinstance(value, list):
        return "arr"
    if isinstance(value, str):
        return "str"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int | float):
        return "num"
    return "other"
