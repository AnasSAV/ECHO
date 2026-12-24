"""
The models the application offers: the built-in ones, those added with EXTRA_MODELS, and those that
users brought for themselves (own_models.py), which only their owners are told about.

A model does one of two tasks, and everything else follows from that:
  transcription   any Whisper model (other sizes, fine-tuned, distilled)
  emotion         an audio classifier with a Wav2Vec2-like encoder (Wav2Vec2, HuBERT, WavLM, ...)
"""
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Optional

from app.core.settings import settings

TRANSCRIPTION = "transcription"
EMOTION = "emotion"

# Other names that datasets and models use for the same emotions
_EMOTION_NAMES = {
    "fearful": "fear", "fea": "fear", "surprised": "surprise", "sur": "surprise", "anger": "angry", "ang": "angry",
    "happiness": "happy", "joy": "happy", "hap": "happy", "sadness": "sad", "disgusted": "disgust", "dis": "disgust",
    "neu": "neutral", "cal": "calm",
}


def emotion_name(label: Optional[str]) -> Optional[str]:
    """One name per emotion, so that labels of datasets and models can be compared."""
    if label is None:
        return None
    label = label.strip().lower()
    return _EMOTION_NAMES.get(label, label)


@dataclass(frozen=True)
class ModelSpec:
    id: str
    label: str
    task: str
    source: str                          # Hugging Face repository
    built_in: bool = False
    trained_on: tuple = ()               # datasets of the app that the model has seen
    # Divides the scores of an emotion model before they become probabilities, so that these match
    # how often it is right on speech it wasn't trained on. None = not known, scores stay as they are.
    temperature: Optional[float] = None


BUILT_IN = (
    ModelSpec("whisper-base", "Whisper Base", TRANSCRIPTION, "openai/whisper-base", True),
    ModelSpec("whisper-large", "Whisper Large v3", TRANSCRIPTION, "openai/whisper-large-v3", True),
    ModelSpec("wavlm", "WavLM", EMOTION, "microsoft/wavlm-large", True, temperature=1.0,
              trained_on=("crema-d", "crema-d-full", "enterface", "jl-corpus", "emns", "oreau", "emozionalmente",
                          "mesd", "resd", "subesco")),
    # On CREMA-D it is right 47% of the time at 94% confidence; 4.75 was fitted on half of its speakers
    ModelSpec("wav2vec2", "Wav2Vec2", EMOTION, "r-f/wav2vec-english-speech-emotion-recognition", True, temperature=4.75,
              trained_on=("ravdess", "ravdess-full", "tess")),
)

# Ids of users' own models start with this, which no other id contains
OWN = "own:"
own_specs: Dict[str, ModelSpec] = {}

REPOSITORY = re.compile(r"[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*")


def parse_extra_models(text: str) -> tuple:
    """`task:owner/name` entries, separated by commas."""
    specs = []
    for entry in filter(None, (e.strip() for e in text.split(","))):
        task, _, source = (part.strip() for part in entry.partition(":"))
        if task not in (TRANSCRIPTION, EMOTION) or not REPOSITORY.fullmatch(source):
            raise ValueError(f"EXTRA_MODELS: '{entry}' should look like "
                             f"{TRANSCRIPTION}:owner/name or {EMOTION}:owner/name")
        name = source.split("/")[1]
        specs.append(ModelSpec(name.lower(), name, task, source))
    return tuple(specs)


@lru_cache(maxsize=4)
def _registry(extra: str) -> Dict[str, ModelSpec]:
    registry: Dict[str, ModelSpec] = {}
    for spec in BUILT_IN + parse_extra_models(extra):
        if spec.id in registry:
            raise ValueError(f"EXTRA_MODELS: there is already a model called {spec.id}")
        registry[spec.id] = spec
    return registry


def all_models() -> Dict[str, ModelSpec]:
    """Those that everyone can use"""
    return _registry(settings.EXTRA_MODELS)


def get_model(model: Optional[str], task: Optional[str] = None) -> ModelSpec:
    """The model with this id; ValueError if there is none, or if it does another task."""
    own = own_specs.get(model or "")
    if own is not None and task in (None, own.task):
        return own
    choices = {spec.id: spec for spec in all_models().values() if task in (None, spec.task)}
    if model not in choices:
        raise ValueError(f"Unsupported model: {model}. Use one of: {', '.join(choices)}")
    return choices[model]


def is_transcription(model: str) -> bool:
    return get_model(model).task == TRANSCRIPTION
