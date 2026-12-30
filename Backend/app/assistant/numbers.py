"""
Whether the numbers in an answer come from somewhere.

Language models sometimes make numbers up. Every number the assistant writes has to be in what it was
given: results, attached files, the guide, or the question. Rounding and percentages are allowed for.
"""
import re

_NUMBER = re.compile(r"(?<![\w.,])[-−+]?(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(\s?%)?(?![\w])")
# What contains digits without being a number: references such as [2] or [1, 3], code and file names
_NOT_NUMBERS = re.compile(r"\[\d+(?:\s*,\s*\d+)*\]|`[^`]*`|\S+\.(?:wav|mp3|flac|m4a|csv|json|txt|png|jpe?g|webp)\b|https?://\S+", re.I)
_LIST_ITEM = re.compile(r"^\s*(?:#+\s*)?\d+[.)]\s", re.M)
# 51,8 % in German or French; 1,234 has three digits after the comma
_DECIMAL_COMMA = re.compile(r"(?<![\d.,])(\d+),(\d{1,2})(?![\d.,]*\d)")
# "The two models" or "3 of them" is counting, not a result
_SMALL = 10


def _numbers(text: str) -> list[tuple[str, float, int, bool]]:
    """As written, value, decimals and whether it is a percentage"""
    found = []
    for match in _NUMBER.finditer(text):
        whole, decimals, percent = match.groups()
        found.append((match[0].strip(), float(whole.replace(",", "") + (decimals or "")), len(decimals or ".") - 1, bool(percent)))
    return found


def known_numbers(texts: list[str]) -> set[float]:
    known = set()
    for text in texts:
        for _, value, _, percent in _numbers(text):
            known.add(value)
            if percent:
                known.add(100 - value)   # 73% right is 27% wrong
            elif value <= 1:
                known.update((value * 100, 100 - value * 100))
    return known


def unsupported(answer: str, known: set[float]) -> list[str]:
    """The numbers of an answer that aren't known, as they are written there."""
    plain = _DECIMAL_COMMA.sub(r"\1.\2", _LIST_ITEM.sub(" ", _NOT_NUMBERS.sub(" ", answer)))
    missing = []
    for written, value, decimals, percent in _numbers(plain):
        if not percent and not decimals and value <= _SMALL:
            continue
        reach = 0.5 * 10 ** -decimals + 1e-6
        if not any(abs(value - k) <= reach for k in known) and written not in missing:
            missing.append(written)
    return missing
