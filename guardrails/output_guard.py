"""Output guardrails: PII leak prevention and groundedness verification."""

import re
from guardrails.input_guard import PII_PATTERNS


def validate_output(answer: str, context_chunks: list[str]) -> dict:
    """Check generated answer for PII leaks and basic lexical groundedness."""
    flags = []
    safe_answer = answer

    for label, pat in PII_PATTERNS.items():
        if re.search(pat, safe_answer):
            safe_answer = re.sub(pat, f"[REDACTED_{label}]", safe_answer)
            flags.append(f"OUTPUT_PII_{label}")

    # Lexical overlap groundedness score against retrieved context
    ctx_tokens = set(re.findall(r"[a-z0-9]{4,}", " ".join(context_chunks).lower()))
    ans_tokens = set(re.findall(r"[a-z0-9]{4,}", safe_answer.lower()))
    overlap = len(ans_tokens & ctx_tokens) / max(1, len(ans_tokens))

    if overlap < 0.15 and context_chunks:
        flags.append("LOW_GROUNDING")

    return {
        "safe_answer": safe_answer,
        "groundedness": round(float(overlap), 4),
        "flags": flags,
    }
