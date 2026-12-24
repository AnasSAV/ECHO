"""Transcript metrics: word and character error rates against a reference."""
import difflib
import json
import logging
import re
import unicodedata
from collections import Counter
from functools import lru_cache
from typing import Optional

from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
from transformers.utils import cached_file

from app.core.settings import settings

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _british_to_american() -> dict:
    """Whisper's spelling table, if a Whisper model has been downloaded (it comes with them)."""
    for model_id in ("openai/whisper-base", "openai/whisper-large-v3"):
        try:
            path = cached_file(model_id, "normalizer.json", local_files_only=True)
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            continue
    logger.info("Whisper's spelling table isn't downloaded; British and American spellings count as different")
    return {}


def _words_only(text: str) -> str:
    """
    No punctuation or symbols. Unlike Whisper's normaliser for other languages, this keeps combining
    marks: without them, words in Tamil, Hindi or Bengali fall apart into single letters.
    """
    text = unicodedata.normalize("NFKC", re.sub(r"[<\[(][^>\])]*[>\])]", " ", text.lower()))
    # Invisible joiners (Cf) are part of a word; anything else of these kinds separates words
    return " ".join("".join(
        "" if unicodedata.category(c) == "Cf" else " " if unicodedata.category(c)[0] in "PSZC" else c for c in text).split())


def normalise(text: str, language: Optional[str] = None) -> str:
    """
    Text as Whisper's own evaluation compares it: no case or punctuation, and in English also
    the same form for contractions, numbers and spellings ("don't" / "do not", "20" / "twenty").
    Without a language it is WHISPER_LANGUAGE.
    """
    if (settings.WHISPER_LANGUAGE if language is None else language).lower() in ("en", "english"):
        # The normaliser leaves full stops of an ellipsis behind, as words or parts of them
        text = re.sub(r"…|\.{2,}", " ", text)
        # The normaliser reads the O of O'Neil as a zero
        text = re.sub(r"\b([Oo])['’](?=[A-Za-z]{2})", r"\1", text)
        return EnglishTextNormalizer(_british_to_american())(text).strip()
    return _words_only(text)


def edit_distance(a, b) -> int:
    """Insertions, deletions and substitutions that turn `a` into `b` (strings or lists)."""
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def align_words(predicted: list, reference: list) -> list:
    """
    (kind, reference word, predicted word) along a cheapest way to turn one list into the other.
    Kinds: equal, wrong, missing (not predicted) and extra (not in the reference).
    """
    n, m = len(reference), len(predicted)
    cost = [[i + j if not i or not j else 0 for j in range(m + 1)] for i in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost[i][j] = min(cost[i - 1][j] + 1, cost[i][j - 1] + 1,
                             cost[i - 1][j - 1] + (reference[i - 1] != predicted[j - 1]))
    steps, i, j = [], n, m
    while i or j:
        if i and j and cost[i][j] == cost[i - 1][j - 1] + (reference[i - 1] != predicted[j - 1]):
            i, j = i - 1, j - 1
            steps.append(("equal" if reference[i] == predicted[j] else "wrong", reference[i], predicted[j]))
        elif i and cost[i][j] == cost[i - 1][j] + 1:
            i -= 1
            steps.append(("missing", reference[i], None))
        else:
            j -= 1
            steps.append(("extra", None, predicted[j]))
    return steps[::-1]


def align_transcript(predicted: str, reference: str, language: Optional[str] = None) -> list:
    """Word by word comparison of two texts, in the form their error rate is measured in."""
    return [{"kind": kind, "reference": r, "predicted": p}
            for kind, r, p in align_words(normalise(predicted, language).split(), normalise(reference, language).split())]


def word_errors(predicted: str, reference: str, language: Optional[str] = None) -> Optional[dict]:
    """Wrong, missing and extra words and what they add up to; None if the reference has no words."""
    errors = _word_errors(predicted, reference, settings.WHISPER_LANGUAGE if language is None else language)
    return errors and dict(errors)


# Results of a dataset are asked for again and again while its files are predicted
@lru_cache(maxsize=50_000)
def _word_errors(predicted: str, reference: str, language: str) -> Optional[dict]:
    p, r = normalise(predicted, language), normalise(reference, language)
    if not r:
        return None
    kinds = Counter(kind for kind, _, _ in align_words(p.split(), r.split()))
    errors = {f"{kind}_words": kinds[kind] for kind in ("wrong", "missing", "extra")}
    words = len(r.split())
    return {"word_error_rate": sum(errors.values()) / words, "words": words, "exact_match": p == r, **errors}


def transcript_metrics(predicted: str, reference: str, language: Optional[str] = None) -> dict:
    """
    Error rates of a transcript. WER can exceed 1 when the model adds words; accuracy is
    1 - WER, never below 0. Everything is None if the reference has no words.
    """
    p, r = normalise(predicted, language), normalise(reference, language)
    p_words, r_words = p.split(), r.split()
    metrics = {"word_count_predicted": len(p_words), "word_count_truth": len(r_words),
               "wrong_words": None, "missing_words": None, "extra_words": None}
    if not r_words:
        return {"accuracy_percentage": None, "word_error_rate": None, "character_error_rate": None,
                "levenshtein_distance": None, "exact_match": None, "character_similarity": None, **metrics}
    errors = Counter(kind for kind, _, _ in align_words(p_words, r_words))
    metrics.update({f"{kind}_words": errors[kind] for kind in ("wrong", "missing", "extra")})
    wer = (errors["wrong"] + errors["missing"] + errors["extra"]) / len(r_words)
    characters = edit_distance(p, r)
    return {
        "accuracy_percentage": max(0.0, 1 - wer) * 100,
        "word_error_rate": wer,
        "character_error_rate": characters / len(r),
        "levenshtein_distance": characters,
        "exact_match": float(p == r),
        "character_similarity": difflib.SequenceMatcher(None, p, r).ratio() * 100,
        **metrics,
    }
