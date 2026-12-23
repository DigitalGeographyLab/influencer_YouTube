"""Redact structured and named-entity personal information."""
from __future__ import annotations

import re

_EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_URL_PATTERN = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
_EMOJI_PATTERN = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0001F1E6-\U0001F1FF"
    "\U00002B00-\U00002BFF"
    "\uFE0F"
    "\u200D"
    "]+"
)


def scrub_structured_pii(texts: list[str], min_phone_digits: int, min_digit_run: int) -> list[str]:
    "Regex pass for PII patterns NER doesn't reliably catch: emails and URLs (contact info), HTML tags and emojis (formatting noise), and phone-number-like or otherwise long digit strings."
    # Replace contact patterns before running named-entity recognition.
    phone_pattern = re.compile(r"(?<!\w)\+?(?:\d[\s\-.]?){%d,}\d(?!\w)" % (min_phone_digits - 1))
    digit_run_pattern = re.compile(r"(?<!\w)\d{%d,}(?!\w)" % min_digit_run)

    def _scrub_one(text: str) -> str:
        text = _EMAIL_PATTERN.sub("[EMAIL]", text)
        text = _URL_PATTERN.sub("[URL]", text)
        text = _HTML_TAG_PATTERN.sub("", text)
        text = _EMOJI_PATTERN.sub("", text)
        text = phone_pattern.sub("[NUMBER]", text)
        text = digit_run_pattern.sub("[NUMBER]", text)
        return text

    return [_scrub_one(t) for t in texts]


def split_into_windows(text: str, max_chars: int) -> list[tuple[int, str]]:
    'Split text into (offset, piece) windows of at most max_chars each, breaking on whitespace so a word -- and therefore a potential entity -- is never cut in half.'
    # Keep each NER window within the character limit and preserve its offset.
    windows = []
    n = len(text)
    pos = 0
    while pos < n:
        end = min(pos + max_chars, n)
        if end < n:
            ws = text.rfind(" ", pos, end)
            if ws > pos:
                end = ws
        if end > pos:
            windows.append((pos, text[pos:end]))
        pos = end
        while pos < n and text[pos] == " ":
            pos += 1
    return windows


def redact_texts(
    texts: list[str], ner_pipeline, entity_types: list[str], score_threshold: float,
    window_max_chars: int, batch_size: int,
) -> list[str]:
    'Redacts PII entities (entity_group in entity_types, above score_threshold) from every string in texts, returning a same-length, same-order list of redacted strings.'
    # Split long text before NER and map entity offsets back to the original text.
    windows_by_text = [split_into_windows(t, window_max_chars) for t in texts]

    flat_windows = []
    for i, windows in enumerate(windows_by_text):
        for offset, window_text in windows:
            flat_windows.append((i, offset, window_text))

    if not flat_windows:
        return list(texts)

    flat_texts = [w[2] for w in flat_windows]
    entity_types = set(entity_types)
    all_entities = ner_pipeline(flat_texts, batch_size=batch_size)

    spans_by_text: list[list[tuple[int, int, str]]] = [[] for _ in texts]
    for (text_index, offset, _window_text), entities in zip(flat_windows, all_entities):
        for entity in entities:
            if entity["entity_group"] not in entity_types or entity["score"] <= score_threshold:
                continue
            spans_by_text[text_index].append((offset + entity["start"], offset + entity["end"], entity["entity_group"]))

    redacted = []
    for text, spans in zip(texts, spans_by_text):
        if not spans:
            redacted.append(text)
            continue
        spans.sort(key=lambda s: s[0])
        pieces = []
        cursor = 0
        for start, end, entity_group in spans:
            if start < cursor:
                continue
            pieces.append(text[cursor:start])
            pieces.append(f"[{entity_group}]")
            cursor = end
        pieces.append(text[cursor:])
        redacted.append("".join(pieces))
    return redacted
