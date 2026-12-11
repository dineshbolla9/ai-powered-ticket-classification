"""Text normalisation and personal-data scrubbing.

The same functions run at training time and at prediction time, so the model never
sees raw contact details and the API never logs them.
"""

from __future__ import annotations

import re

# Order matters: e-mail before URL, card numbers before phone numbers.
_PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("<EMAIL>", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("<URL>", re.compile(r"\b(?:https?://|www\.)\S+", re.IGNORECASE)),
    ("<IP>", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),
    ("<CARD>", re.compile(r"\b(?:\d[ -]?){13,19}\b")),
    ("<IBAN>", re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){3,7}\b")),
    ("<NI_NUMBER>", re.compile(r"\b[A-CEGHJ-PR-TW-Z]{2}\s?\d{2}\s?\d{2}\s?\d{2}\s?[A-D]\b")),
    ("<PHONE>", re.compile(r"(?<!\w)\+?\(?\d[\d\s().-]{7,}\d\b")),
]

# Placeholders already present in the source data (it was anonymised by its authors).
_PLACEHOLDERS: list[tuple[str, re.Pattern[str]]] = [
    ("<PHONE>", re.compile(r"[<\[]\s*(?:tel_num|tel number|phone)\s*[>\]]", re.IGNORECASE)),
    ("<ACCOUNT>", re.compile(r"[<\[]\s*acc_num\s*[>\]]", re.IGNORECASE)),
    ("<EMAIL>", re.compile(r"[<\[]\s*email\s*[>\]]", re.IGNORECASE)),
    ("<NAME>", re.compile(r"[<\[]\s*(?:your name|name|customer name)\s*[>\]]", re.IGNORECASE)),
]

_HTML_BREAK = re.compile(r"<br\s*/?>", re.IGNORECASE)
_SPACES = re.compile(r"\s+")


def scrub_pii(text: str) -> str:
    """Replace contact details and identifiers with typed tokens such as <EMAIL>."""
    out = text
    for token, pattern in _PLACEHOLDERS:
        out = pattern.sub(token, out)
    for token, pattern in _PII_PATTERNS:
        out = pattern.sub(token, out)
    return out


def clean_text(text: object) -> str:
    """Normalise whitespace and HTML line breaks, then scrub personal data."""
    if text is None or (isinstance(text, float) and text != text):  # None or NaN
        return ""
    s = _HTML_BREAK.sub(" ", str(text))
    s = scrub_pii(s)
    return _SPACES.sub(" ", s).strip()


def ticket_text(subject: object, body: object) -> str:
    """Model input: subject and body joined, cleaned."""
    subject_s, body_s = clean_text(subject), clean_text(body)
    return f"{subject_s}. {body_s}" if subject_s else body_s


def dedupe_key(text: str) -> str:
    """Key for exact-duplicate detection: lower case, letters and digits only."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
