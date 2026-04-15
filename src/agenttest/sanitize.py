"""Secret stripping and sanitization for cassettes."""

from __future__ import annotations

import re
from typing import Any

# Patterns that look like secrets
_SECRET_PATTERNS = [
    re.compile(r"sk-[a-zA-Z0-9]{20,}"),  # OpenAI keys
    re.compile(r"sk-ant-[a-zA-Z0-9\-]{20,}"),  # Anthropic keys
    re.compile(r"Bearer\s+[a-zA-Z0-9\-_.]{20,}"),  # Bearer tokens
    re.compile(r"[a-zA-Z0-9]{32,}"),  # Generic long tokens (only in header values)
]

# Headers that always contain secrets
_SECRET_HEADERS = frozenset(
    {
        "authorization",
        "x-api-key",
        "api-key",
        "x-goog-api-key",
        "openai-api-key",
    }
)

_REDACTED = "[REDACTED]"


def sanitize_headers(headers: dict[str, str]) -> dict[str, str]:
    """Remove secret values from headers."""
    result = {}
    for key, value in headers.items():
        if key.lower() in _SECRET_HEADERS:
            result[key] = _REDACTED
        else:
            result[key] = value
    return result


def sanitize_body(body: Any) -> Any:
    """Recursively sanitize a request/response body, redacting obvious secrets."""
    if body is None:
        return None
    if isinstance(body, str):
        return _redact_string(body)
    if isinstance(body, dict):
        return {k: _sanitize_value(k, v) for k, v in body.items()}
    if isinstance(body, list):
        return [sanitize_body(item) for item in body]
    return body


def _sanitize_value(key: str, value: Any) -> Any:
    """Sanitize a value based on its key name."""
    key_lower = key.lower()
    if any(s in key_lower for s in ("key", "secret", "token", "password", "credential")):
        if isinstance(value, str) and len(value) > 8:
            return _REDACTED
    return sanitize_body(value)


def _redact_string(s: str) -> str:
    """Redact patterns that look like API keys within a string."""
    for pattern in _SECRET_PATTERNS[:2]:  # Only specific key patterns, not generic
        s = pattern.sub(_REDACTED, s)
    return s
