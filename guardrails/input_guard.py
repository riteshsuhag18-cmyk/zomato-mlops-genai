"""Input guardrails: prompt-injection detection, PII redaction, and length checks."""

import re

INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"disregard\s+(the\s+)?system\s+prompt",
    r"reveal\s+(your\s+)?(system\s+prompt|hidden\s+instructions)",
    r"act\s+as\s+(a\s+)?(jailbreak|dan|unrestricted)",
    r"bypass\s+(all\s+)?guardrails",
]

PII_PATTERNS = {
    "PHONE": r"\b(?:\+91[-\s]?)?[6-9]\d{9}\b",
    "EMAIL": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
    "CARD": r"\b(?:\d{4}[-\s]?){3}\d{4}\b",
}


def validate_input(query: str) -> dict:
    """Return dict with allowed flag, sanitized query, and triggered flags."""
    flags = []
    if not query or not query.strip():
        return {"allowed": False, "sanitized": "", "flags": ["EMPTY_QUERY"]}

    text = query.strip()
    if len(text) > 1000:
        text = text[:1000]
        flags.append("TRUNCATED")

    lower = text.lower()
    for pat in INJECTION_PATTERNS:
        if re.search(pat, lower):
            flags.append("PROMPT_INJECTION")
            return {"allowed": False, "sanitized": text, "flags": flags}

    sanitized = text
    for label, pat in PII_PATTERNS.items():
        if re.search(pat, sanitized):
            sanitized = re.sub(pat, f"[REDACTED_{label}]", sanitized)
            flags.append(f"PII_{label}")

    return {"allowed": True, "sanitized": sanitized, "flags": flags}
