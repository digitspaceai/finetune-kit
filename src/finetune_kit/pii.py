"""Finding and replacing personal data.

Covers email addresses, phone numbers (international, and local formats in
Singapore, Malaysia, Indonesia, Thailand and Vietnam), card numbers (checked
with the Luhn sum), IP addresses, and national ID numbers: Singapore NRIC and
FIN, Malaysian MyKad, Indonesian NIK and Thai ID (checked with its check
digit).

It errs towards removing too much: an 8-digit order number that starts with
6, 8 or 9 looks like a Singapore phone number and is replaced too.

Names can't be found reliably by patterns. Pass a list of names to replace,
use a named-entity tool, or have a person read the data.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Callable, Iterable


def _digits(text: str) -> str:
    return re.sub(r"\D", "", text)


def luhn_ok(digits: str) -> bool:
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for position, char in enumerate(reversed(digits)):
        value = int(char)
        if position % 2 == 1:
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return total % 10 == 0


def thai_id_ok(digits: str) -> bool:
    if len(digits) != 13:
        return False
    total = sum(int(digits[i]) * (13 - i) for i in range(12))
    return (11 - total % 11) % 10 == int(digits[12])


def mykad_ok(digits: str) -> bool:
    """A MyKad number starts with the birth date, YYMMDD."""
    if len(digits) != 12:
        return False
    month, day = int(digits[2:4]), int(digits[4:6])
    return 1 <= month <= 12 and 1 <= day <= 31


def _length(low: int, high: int) -> Callable[[str], bool]:
    return lambda digits: low <= len(digits) <= high


# Order matters: cards before 16-digit ID numbers, IDs before phones.
DETECTORS: list[tuple[str, re.Pattern[str], Callable[[str], bool] | None]] = [
    ("EMAIL", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), None),
    ("CARD", re.compile(r"\b(?:\d[ -]?){12,18}\d\b"), luhn_ok),
    ("ID_NUMBER", re.compile(r"\b\d[ -]?\d{4}[ -]?\d{5}[ -]?\d{2}[ -]?\d\b"), thai_id_ok),
    ("ID_NUMBER", re.compile(r"\b\d{6}-?\d{2}-?\d{4}\b"), mykad_ok),
    ("ID_NUMBER", re.compile(r"\b\d{16}\b"), None),
    ("ID_NUMBER", re.compile(r"\b[STFGM]\d{7}[A-Z]\b"), None),
    ("IP", re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"), None),
    ("PHONE", re.compile(r"(?<![\w+])\+\d{1,3}(?:[ .-]?\(?\d{1,4}\)?){2,5}"), _length(8, 15)),
    ("PHONE", re.compile(r"\b(?:[689]\d{3}[ -]?\d{4}|0\d{1,3}[ -]?\d{3,4}[ -]?\d{3,4})\b"), _length(8, 12)),
]


class Scrubber:
    def __init__(self, names: Iterable[str] = ()):
        cleaned = sorted({n.strip() for n in names if n.strip()}, key=len, reverse=True)
        self._names = (
            re.compile(r"\b(?:" + "|".join(re.escape(n) for n in cleaned) + r")\b", re.IGNORECASE) if cleaned else None
        )

    def scrub(self, text: str) -> tuple[str, Counter[str]]:
        """The text with personal data replaced by [EMAIL], [PHONE] and so on, and what was found."""
        found: Counter[str] = Counter()

        for label, pattern, valid in DETECTORS:

            def replace(match: re.Match[str], label: str = label, valid=valid) -> str:
                if valid is not None and not valid(_digits(match.group(0))):
                    return match.group(0)
                found[label] += 1
                return f"[{label}]"

            text = pattern.sub(replace, text)

        if self._names is not None:

            def replace_name(_: re.Match[str]) -> str:
                found["NAME"] += 1
                return "[NAME]"

            text = self._names.sub(replace_name, text)

        return text, found

    def find(self, text: str) -> Counter[str]:
        return self.scrub(text)[1]
