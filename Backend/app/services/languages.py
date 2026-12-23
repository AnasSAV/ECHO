"""The language a clip is transcribed in."""
import re
from pathlib import Path

from app.core.settings import settings
from app.services.dataset_catalog import DATA_DIR, DATASETS

_OF_FOLDER = {spec.directory.name: spec.language for spec in DATASETS.values()}
_COPY = re.compile(r"_perturbed_[0-9a-f]{8}\.([a-z]{2,3})\.wav")


def language_of(path: str | Path) -> str:
    """
    The language of its dataset, also for changed copies of its clips. WHISPER_LANGUAGE for
    everything else; empty means that Whisper detects it.
    """
    path = Path(path).resolve()
    if path.parent.parent == DATA_DIR.resolve() and path.parent.name in _OF_FOLDER:
        return _OF_FOLDER[path.parent.name]
    copy = _COPY.search(path.name)
    return copy[1] if copy else settings.WHISPER_LANGUAGE


def copy_suffix(path: str | Path) -> str:
    """Suffix for a changed copy of a clip, from which language_of() can tell its language."""
    language = language_of(path)
    return f".{language}.wav" if re.fullmatch("[a-z]{2,3}", language) else ".wav"
