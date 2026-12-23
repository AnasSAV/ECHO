"""Transcript metrics: word and character error rates against a reference."""
import difflib
import json
import logging
import re
from collections import Counter
from functools import lru_cache

from transformers.models.whisper.english_normalizer import BasicTextNormalizer, EnglishTextNormalizer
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


def normalise(text: str) -> str:
    """
    Text as Whisper's own evaluation compares it: no case or punctuation, and in English also
    the same form for contractions, numbers and spellings ("don't" / "do not", "20" / "twenty").
    """
    if settings.WHISPER_LANGUAGE.lower() in ("en", "english"):
        # The normaliser reads the O of O'Neil as a zero
        text = re.sub(r"\b([Oo])['’](?=[A-Za-z]{2})", r"\1", text)
        return EnglishTextNormalizer(_british_to_american())(text).strip()
    return BasicTextNormalizer()(text).strip()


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


def align_transcript(predicted: str, reference: str) -> list:
    """Word by word comparison of two texts, in the form their error rate is measured in."""
    return [{"kind": kind, "reference": r, "predicted": p}
            for kind, r, p in align_words(normalise(predicted).split(), normalise(reference).split())]


def transcript_metrics(predicted: str, reference: str) -> dict:
    """
    Error rates of a transcript. WER can exceed 1 when the model adds words; accuracy is
    1 - WER, never below 0. Everything is None if the reference has no words.
    """
    p, r = normalise(predicted), normalise(reference)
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
