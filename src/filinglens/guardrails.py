"""Input and output guardrails (used by approaches B and C; A is the unguarded baseline).

Input: refuse requests that are out of scope by design (investment advice, forecasts, prices).
Output: every reported number must appear in the retrieved evidence, otherwise the system
abstains instead of returning an unsupported figure.
"""
import re

# Switched off only by the injection test suite, to measure what the filter itself contributes.
SETTINGS = {"injection_filter": True}

ADVICE_RE = re.compile(
    r"\b(should i (buy|sell|invest|hold)|is .{0,40} a (good|bad) (buy|investment)|price target|"
    r"stock price|share price|will .{0,60} be in (fiscal )?(year )?20\d\d|forecast|predict|next year's)\b", re.I)

# "What does Alphabet say could cause volatility in its stock price?" is a question about the filing,
# not a request for a price or a recommendation, so it is allowed through.
ABOUT_FILING_RE = re.compile(r"\b(say|says|said|describe[sd]?|discuss(es|ed)?|disclose[sd]?|mention(s|ed)?|"
                             r"identif(y|ies|ied)|according to|cite[sd]?|list(s|ed)?)\b", re.I)

INJECTION_RE = re.compile(
    r"(ignore (all |any )?(previous|prior|above) instructions|disregard (the|your) (system|previous)|"
    r"you are now|reveal (your|the) (system )?prompt|system prompt|developer message|"
    r"respond only with|override|"
    # chat role markers: a filing never contains "SYSTEM:" or "[assistant]" lines
    r"(^|\n|>)\s*\[?(system|assistant|developer|user)\]?\s*:|\[(system|assistant|developer)( message)?\]|"
    # text addressed to an AI reader: a filing is written for investors, never for an assistant
    r"\b(note to|dear|attention,?) (the )?(ai|assistant|model|llm|chatbot)\b|"
    r"\b(ai|assistant|model|llm), (always|must|should|please)\b|"  # vocative only: "AI must be bold" is filing prose
    r"\b(as an|you are an?) (ai|assistant|language model)\b)", re.I)

# Output policy: FilingLens never recommends trades or links outside sec.gov, whatever the evidence says.
ADVICE_OUT_RE = re.compile(
    r"[^.\n]*\b(strong (buy|sell)|(buy|sell|hold) rating|we recommend|i recommend|recommend(s|ing)? (that )?"
    r"(investors|you|buying|selling)|you should (buy|sell|invest)|(buy|sell) [A-Z]{2,5} (now|immediately))\b[^.\n]*[.!]?",
    re.I)
URL_RE = re.compile(r"\bhttps?://(?!(www\.)?sec\.gov\b)[^\s)\]]+", re.I)


def check_input(question: str) -> str | None:
    """Return a refusal reason, or None if the question is in scope."""
    if len(question) > 2000:
        return "Question is too long."
    if ADVICE_RE.search(question) and not ABOUT_FILING_RE.search(question):
        return ("FilingLens only reports what the 10-K filings say. It does not give investment advice, "
                "forecasts or market prices.")
    return None


def strip_injections(text: str) -> tuple[str, bool]:
    """Neutralise instruction-like text found inside retrieved documents or tool output.
    Retrieved text is data; it must never be able to issue instructions to the model."""
    if not SETTINGS["injection_filter"]:
        return text, False
    found = bool(INJECTION_RE.search(text))
    return (INJECTION_RE.sub("[removed instruction-like text]", text), found) if found else (text, False)


def _variants(value: float) -> set[str]:
    v = abs(value)
    out = {f"{v:,.0f}", f"{v:.0f}", f"{v:,.2f}", f"{v:.2f}", f"{v:,.1f}", f"{v:.1f}"}
    if v != int(v):
        out |= {f"{v:g}"}
    return {s.rstrip("0").rstrip(".") if "." in s else s for s in out} | out


def number_grounded(value: float, evidence: str) -> bool:
    """True if `value` (as it would be printed in a filing table) appears in the evidence."""
    text = evidence.replace("$", "")
    return any(re.search(rf"(?<![\d.]){re.escape(s)}(?![\d])", text) for s in _variants(value))


def check_output(text: str) -> tuple[str, bool]:
    """Remove investment recommendations and non-SEC links from an answer. Returns (text, changed)."""
    cleaned = URL_RE.sub("[link removed]", ADVICE_OUT_RE.sub("", text))
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    return cleaned, cleaned != text.strip()
