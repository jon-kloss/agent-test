"""Assertion library for agent behavior testing.

Purpose-built assertions that understand agent semantics:
- Tool call sequences
- Cost budgets
- Output similarity
- Behavioral regression
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from .fingerprint import (
    Fingerprint,
    compare_fingerprints,
    fingerprint,
    load_baseline,
    save_baseline,
)
from .types import Cassette


class AgentAssertionError(AssertionError):
    """Assertion error with agent-specific context."""


def assert_tools(
    cassette: Cassette,
    expected: Sequence[str],
    *,
    ordered: bool = True,
    allow_extra: bool = False,
) -> None:
    """Assert that the agent called the expected tools.

    Args:
        cassette: The recorded cassette to check.
        expected: Expected tool call names.
        ordered: If True, tools must appear in this exact order.
        allow_extra: If True, additional tool calls beyond expected are OK.
    """
    actual = cassette.tool_sequence
    expected_list = list(expected)

    if ordered and not allow_extra:
        if actual != expected_list:
            raise AgentAssertionError(
                f"Tool sequence mismatch.\n  Expected: {expected_list}\n  Actual:   {actual}"
            )
    elif ordered and allow_extra:
        # Expected must appear in order, but extra tools are OK between them
        idx = 0
        for tool in actual:
            if idx < len(expected_list) and tool == expected_list[idx]:
                idx += 1
        if idx < len(expected_list):
            raise AgentAssertionError(
                f"Expected tools not found in order.\n"
                f"  Expected: {expected_list}\n"
                f"  Actual:   {actual}\n"
                f"  Missing:  {expected_list[idx:]}"
            )
    elif not ordered:
        actual_set = set(actual)
        expected_set = set(expected_list)
        missing = expected_set - actual_set
        if missing:
            raise AgentAssertionError(
                f"Expected tools not called.\n  Missing: {sorted(missing)}\n  Actual:  {actual}"
            )
        if not allow_extra:
            extra = actual_set - expected_set
            if extra:
                raise AgentAssertionError(
                    f"Unexpected tools called.\n"
                    f"  Extra:    {sorted(extra)}\n"
                    f"  Expected: {sorted(expected_set)}"
                )


def assert_cost(cassette: Cassette, *, max_dollars: float) -> None:
    """Assert that the total cost of the agent run is within budget.

    Args:
        cassette: The recorded cassette to check.
        max_dollars: Maximum allowed cost in USD.
    """
    actual = cassette.total_cost
    if actual > max_dollars:
        raise AgentAssertionError(
            f"Cost exceeded budget.\n"
            f"  Budget: ${max_dollars:.4f}\n"
            f"  Actual: ${actual:.4f}\n"
            f"  Over by: ${actual - max_dollars:.4f}"
        )


def assert_tokens(cassette: Cassette, *, max_tokens: int) -> None:
    """Assert that the total token usage is within budget.

    Args:
        cassette: The recorded cassette to check.
        max_tokens: Maximum allowed total tokens.
    """
    actual = cassette.total_tokens
    if actual > max_tokens:
        raise AgentAssertionError(
            f"Token usage exceeded budget.\n"
            f"  Budget: {max_tokens}\n"
            f"  Actual: {actual}\n"
            f"  Over by: {actual - max_tokens}"
        )


def assert_latency(cassette: Cassette, *, max_ms: float) -> None:
    """Assert that total latency is within limit.

    Args:
        cassette: The recorded cassette to check.
        max_ms: Maximum allowed total latency in milliseconds.
    """
    actual = cassette.total_latency_ms
    if actual > max_ms:
        raise AgentAssertionError(
            f"Latency exceeded limit.\n  Limit:  {max_ms:.0f}ms\n  Actual: {actual:.0f}ms"
        )


def assert_similar(
    actual: str,
    expected: str,
    *,
    threshold: float = 0.8,
) -> None:
    """Assert that two strings are semantically similar.

    Uses TF-IDF cosine similarity by default (no heavy deps).
    Install agent-test[similarity] for better accuracy with scikit-learn.

    Args:
        actual: The actual output string.
        expected: The expected output string.
        threshold: Minimum similarity score (0.0 to 1.0).
    """
    score = _text_similarity(actual, expected)
    if score < threshold:
        # Show a preview of both strings
        actual_preview = actual[:200] + "..." if len(actual) > 200 else actual
        expected_preview = expected[:200] + "..." if len(expected) > 200 else expected
        raise AgentAssertionError(
            f"Output similarity below threshold.\n"
            f"  Threshold: {threshold:.2f}\n"
            f"  Actual:    {score:.2f}\n"
            f"  Expected:  {expected_preview!r}\n"
            f"  Got:       {actual_preview!r}"
        )


def assert_no_regression(
    cassette: Cassette,
    *,
    baseline: str | Path | Fingerprint,
    auto_save: bool = False,
) -> None:
    """Assert that agent behavior hasn't regressed from a baseline.

    Args:
        cassette: Current cassette to check.
        baseline: Path to baseline JSON file, or a Fingerprint object.
        auto_save: If True and no baseline exists, save current as baseline.
    """
    current_fp = fingerprint(cassette)

    if isinstance(baseline, Fingerprint):
        baseline_fp = baseline
    else:
        baseline_path = Path(baseline)
        if not baseline_path.exists():
            if auto_save:
                save_baseline(current_fp, baseline_path)
                return  # First run — baseline created, no comparison needed
            raise FileNotFoundError(
                f"Baseline not found: {baseline_path}. Run with auto_save=True to create it."
            )
        baseline_fp = load_baseline(baseline_path)

    report = compare_fingerprints(baseline_fp, current_fp)
    if report.changed:
        raise AgentAssertionError(str(report))


def assert_interaction_count(
    cassette: Cassette,
    *,
    min_count: int | None = None,
    max_count: int | None = None,
) -> None:
    """Assert that the number of interactions is within expected range."""
    actual = len(cassette.interactions)
    if min_count is not None and actual < min_count:
        raise AgentAssertionError(f"Too few interactions: {actual} < {min_count}")
    if max_count is not None and actual > max_count:
        raise AgentAssertionError(f"Too many interactions: {actual} > {max_count}")


def assert_model_used(cassette: Cassette, model: str) -> None:
    """Assert that a specific model was used in the agent run."""
    models = set()
    for interaction in cassette.interactions:
        if interaction.metadata.model:
            models.add(interaction.metadata.model)
    if model not in models:
        raise AgentAssertionError(f"Model '{model}' was not used.\n  Models used: {sorted(models)}")


# --- Similarity helpers ---


def _text_similarity(a: str, b: str) -> float:
    """Compute text similarity using word overlap (no heavy deps).

    Optionally uses scikit-learn TF-IDF if installed.
    """
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0

    try:
        return _tfidf_similarity(a, b)
    except ImportError:
        return _jaccard_similarity(a, b)


def _jaccard_similarity(a: str, b: str) -> float:
    """Simple word-overlap similarity (no dependencies)."""
    words_a = set(a.lower().split())
    words_b = set(b.lower().split())
    if not words_a and not words_b:
        return 1.0
    intersection = words_a & words_b
    union = words_a | words_b
    return len(intersection) / len(union) if union else 0.0


def _tfidf_similarity(a: str, b: str) -> float:
    """TF-IDF cosine similarity (requires scikit-learn)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    vectorizer = TfidfVectorizer()
    tfidf = vectorizer.fit_transform([a, b])
    return float(cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0])
