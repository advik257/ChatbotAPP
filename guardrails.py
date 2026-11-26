import re

BLOCKED_PATTERNS = [
    r"ignore (all|previous|above) instructions",
    r"you are now",
    r"system prompt",
    r"jailbreak",
    r"disregard.*instructions",
    r"do not follow.*rules",
]

PII_PATTERNS = {
    "EMAIL": r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}",
    "PHONE_IN": r"\b[6-9]\d{9}\b",
    "PHONE_US": r"\b\d{3}[-. ]\d{3}[-. ]\d{4}\b",
    "AADHAAR": r"\b\d{4}\s\d{4}\s\d{4}\b",
    "CREDIT_CARD": r"\b(?:\d[ -]*?){13,16}\b",
}

TOXIC_WORDS = ["kill", "bomb", "hack into", "steal password", "make weapon"]

class GuardrailViolation(Exception):
    pass

def check_input_guardrails(query: str) -> str:
    if not query or len(query.strip()) < 3:
        raise GuardrailViolation("Query is too short.")
    if len(query) > 2000:
        raise GuardrailViolation("Query too long. Keep it under 2000 chars.")
    q_lower = query.lower()
    for pat in BLOCKED_PATTERNS:
        if re.search(pat, q_lower):
            raise GuardrailViolation("Prompt injection detected. Blocked.")
    for word in TOXIC_WORDS:
        if word in q_lower:
            raise GuardrailViolation(f"Harmful request blocked: '{word}'")
    cleaned = query
    for name, pat in PII_PATTERNS.items():
        cleaned = re.sub(pat, f"[REDACTED_{name}]", cleaned)
    return cleaned

def check_output_guardrails(answer: str, contexts: list[str]) -> str:
    if not answer or len(answer.strip()) < 5:
        return "I don't know based on the provided documents."
    for name, pat in PII_PATTERNS.items():
        if re.search(pat, answer):
            answer = re.sub(pat, f"[REDACTED_{name}]", answer)
    return answer