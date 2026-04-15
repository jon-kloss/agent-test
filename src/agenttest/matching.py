"""Smart request matching for cassette replay.

Unlike VCR.py's exact matching, this uses fuzzy matching that tolerates
minor prompt variations (timestamps, session IDs) while catching structural changes.
"""

from __future__ import annotations

import json
from difflib import SequenceMatcher
from typing import Any

from .types import Interaction, RequestRecord


class MatchResult:
    """Result of matching a request against a cassette interaction."""

    def __init__(self, interaction: Interaction | None, score: float, matched_by: str):
        self.interaction = interaction
        self.score = score
        self.matched_by = matched_by

    @property
    def matched(self) -> bool:
        return self.interaction is not None

    def __bool__(self) -> bool:
        return self.matched


class RequestMatcher:
    """Matches incoming requests against recorded cassette interactions.

    Matching strategy (in order of preference):
    1. Exact signature match (fastest)
    2. URL + method + structural body match (handles prompt variations)
    3. URL + method match with body similarity above threshold
    """

    def __init__(self, similarity_threshold: float = 0.7):
        self.similarity_threshold = similarity_threshold

    def find_match(
        self,
        request: RequestRecord,
        candidates: list[Interaction],
        used_indices: set[int] | None = None,
    ) -> MatchResult:
        """Find the best matching interaction for a request."""
        if not candidates:
            return MatchResult(None, 0.0, "none")

        used = used_indices or set()
        request_sig = request.signature()

        # Pass 1: exact signature match
        for i, candidate in enumerate(candidates):
            if i in used:
                continue
            if candidate.request.signature() == request_sig:
                return MatchResult(candidate, 1.0, "exact")

        # Pass 2: URL + method + structural body match
        for i, candidate in enumerate(candidates):
            if i in used:
                continue
            if not _url_method_match(request, candidate.request):
                continue
            score = _body_similarity(request.body, candidate.request.body)
            if score >= self.similarity_threshold:
                return MatchResult(candidate, score, "fuzzy")

        # Pass 3: URL match only (method may differ for retries)
        for i, candidate in enumerate(candidates):
            if i in used:
                continue
            if _url_match(request.url, candidate.request.url):
                score = _body_similarity(request.body, candidate.request.body)
                if score >= self.similarity_threshold * 0.8:
                    return MatchResult(candidate, score * 0.8, "url_only")

        return MatchResult(None, 0.0, "none")


def _url_method_match(a: RequestRecord, b: RequestRecord) -> bool:
    return a.method == b.method and _url_match(a.url, b.url)


def _url_match(url_a: str, url_b: str) -> bool:
    """Match URLs ignoring query parameters."""
    return _strip_query(url_a) == _strip_query(url_b)


def _strip_query(url: str) -> str:
    return url.split("?")[0]


def _body_similarity(body_a: Any, body_b: Any) -> float:
    """Compute structural similarity between two request bodies.

    Focuses on structure (keys, types) rather than exact values,
    so prompt text variations don't break matching.
    """
    if body_a is None and body_b is None:
        return 1.0
    if body_a is None or body_b is None:
        return 0.0

    if isinstance(body_a, dict) and isinstance(body_b, dict):
        return _dict_similarity(body_a, body_b)

    # Fall back to string similarity for non-dict bodies
    str_a = json.dumps(body_a, sort_keys=True, default=str)
    str_b = json.dumps(body_b, sort_keys=True, default=str)
    return SequenceMatcher(None, str_a, str_b).ratio()


def _dict_similarity(a: dict[str, Any], b: dict[str, Any]) -> float:
    """Compare dicts structurally — keys matter more than values."""
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0

    all_keys = set(a.keys()) | set(b.keys())
    shared_keys = set(a.keys()) & set(b.keys())

    if not all_keys:
        return 1.0

    # Key overlap score (weighted heavily — structure matters most)
    key_score = len(shared_keys) / len(all_keys)

    # Value similarity for shared keys (weighted less)
    value_scores: list[float] = []
    for key in shared_keys:
        va, vb = a[key], b[key]
        if type(va) is type(vb):
            if isinstance(va, dict):
                value_scores.append(_dict_similarity(va, vb))
            elif isinstance(va, list):
                value_scores.append(_list_similarity(va, vb))
            elif va == vb:
                value_scores.append(1.0)
            else:
                # Same type, different value — structure matches
                value_scores.append(0.7)
        else:
            value_scores.append(0.0)

    value_score = sum(value_scores) / len(value_scores) if value_scores else 0.0

    # Structure-weighted: 60% key match, 40% value match
    return 0.6 * key_score + 0.4 * value_score


def _list_similarity(a: list[Any], b: list[Any]) -> float:
    """Compare lists — length and element type matter."""
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0

    length_score = 1.0 - abs(len(a) - len(b)) / max(len(a), len(b))
    type_matches = sum(1 for x, y in zip(a, b) if type(x) is type(y))
    type_score = type_matches / max(len(a), len(b))

    return 0.5 * length_score + 0.5 * type_score
