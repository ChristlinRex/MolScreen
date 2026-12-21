"""Guard against the synthesis LLM mis-transcribing or inventing numbers.

Every number in the prose must match a value from the structured results to within the rounding
the model used (e.g. "558.6" matches 558.65; "559" matches too).
"""

from __future__ import annotations

import re

_NUM = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?")


def unsupported_numbers(text: str, allowed: list[float]) -> list[str]:
    bad: list[str] = []
    for m in _NUM.finditer(text):
        token = m.group(0)
        decimals = len(token.split(".")[1]) if "." in token else 0
        tol = 0.5 * 10 ** (-decimals) + 1e-9
        value = float(token)
        if not any(abs(value - a) <= tol for a in allowed):
            bad.append(token)
    return bad
