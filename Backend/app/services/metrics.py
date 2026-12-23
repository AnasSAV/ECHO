"""Transcript metrics: word and character error rates against a reference."""
import difflib
import json
import logging
import re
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


def transcript_metrics(predicted: str, reference: str) -> dict:
    """
    Error rates of a transcript. WER can exceed 1 when the model adds words; accuracy is
    1 - WER, never below 0. Everything is None if the reference has no words.
    """
    p, r = normalise(predicted), normalise(reference)
    p_words, r_words = p.split(), r.split()
    metrics = {"word_count_predicted": len(p_words), "word_count_truth": len(r_words)}
    if not r_words:
        return {"accuracy_percentage": None, "word_error_rate": None, "character_error_rate": None,
                "levenshtein_distance": None, "exact_match": None, "character_similarity": None, **metrics}
    wer = edit_distance(p_words, r_words) / len(r_words)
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
