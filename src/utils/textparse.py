"""Parsing helpers for model output. They extract; they never repair."""
from __future__ import annotations

import json
import re


def extract_json_object(text: str):
    """Return the first JSON object found in text, or None.

    Models often wrap JSON in a code fence or a sentence. Locating the object
    is parsing, not repair: the content is used exactly as the model wrote it.
    """
    if not isinstance(text, str):
        return None
    decoder = json.JSONDecoder()
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text[m.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


_ANSWER_RE = re.compile(r"ANSWER\s*[:=]\s*\(?([A-Za-z])\)?", re.I)


def extract_answer_label(text: str, allowed) -> str | None:
    """Last 'ANSWER: X' in the text, if X is an allowed label."""
    if not isinstance(text, str):
        return None
    found = _ANSWER_RE.findall(text)
    if found:
        label = found[-1].upper()
        return label if label in allowed else None
    stripped = text.strip().strip(".()").upper()
    return stripped if len(stripped) == 1 and stripped in allowed else None
