"""Looks things up in ECHO's own documentation."""
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

from app.core.settings import settings

_FILES = ("USER_GUIDE.md", "MODELS_AND_DATASETS.md")
_MOST_LETTERS = 2600   # of one section
_WORD = re.compile(r"[a-z0-9]{2,}")
_COMMON = frozenset("the and for are was what how does with that this from which can you why who when where is it of to in on "
                    "do my an be or as at if not have has its about mean means".split())


def _words(text: str) -> list[str]:
    """Without endings such as plurals, so that "layer" also finds "layers\""""
    return [re.sub(r"(?:ies|es|s|ing|ed)$", "", w) if len(w) > 4 else w for w in _WORD.findall(text.lower()) if w not in _COMMON]


def _folder() -> Path:
    return Path(settings.GUIDE_DIR) if settings.GUIDE_DIR else Path(__file__).resolve().parents[3] / "docs"


@lru_cache(maxsize=1)
def _sections(folder: Path) -> list[tuple[str, str, Counter]]:
    """Title, text and words of every section"""
    found = []
    for name in _FILES:
        path = folder / name
        if not path.is_file():
            continue
        text = re.sub(r"!\[[^\]]*\]\([^)]*\)\n*", "", path.read_text(encoding="utf-8"))
        text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
        for part in re.split(r"^(?=## )", text, flags=re.M)[1:]:
            title, _, body = part[3:].partition("\n")
            # The title says best what a section is about
            found.append((title.strip(), body.strip(), Counter(_words(body) + 4 * _words(title))))
    return found


def is_there() -> bool:
    return bool(_sections(_folder()))


def look_up(question: str, count: int = 2) -> list[dict]:
    """The sections that fit a question best (BM25)."""
    sections = _sections(_folder())
    wanted = set(_words(question))
    if not sections or not wanted:
        return []
    average = sum(words.total() for *_, words in sections) / len(sections)
    scores = []
    for _, _, words in sections:
        score = 0.0
        for word in wanted & words.keys():
            having = sum(word in other for *_, other in sections)
            rarity = math.log(1 + (len(sections) - having + 0.5) / (having + 0.5))
            score += rarity * words[word] * 2.2 / (words[word] + 1.2 * (0.25 + 0.75 * words.total() / average))
        scores.append(score)
    best = sorted(range(len(sections)), key=lambda i: -scores[i])[:count]
    return [{"section": sections[i][0], "text": sections[i][1][:_MOST_LETTERS]} for i in best if scores[i] > 0]
