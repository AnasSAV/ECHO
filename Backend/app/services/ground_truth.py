"""What a dataset says about its files: the words spoken and the emotion expressed."""
from pathlib import Path
from typing import Dict, NamedTuple, Optional

from app.services.dataset_service import load_metadata

TRANSCRIPT_COLUMNS = ("text", "transcript", "sentence", "statement")
EMOTION_COLUMNS = ("emotion", "label", "category")

# Names that datasets use for the emotion model's classes
MODEL_EMOTIONS = {
    "fearful": "fear", "surprised": "surprise", "anger": "angry", "happiness": "happy",
    "sadness": "sad", "disgusted": "disgust",
}

# The emotion model was trained on these, so being right there says little about new recordings
TRAINING_DATASETS = {"ravdess"}


class GroundTruth(NamedTuple):
    transcript: Optional[str] = None
    # As written in the dataset, in lower case; model_emotion() gives the model's name for it
    emotion: Optional[str] = None


def model_emotion(label: Optional[str]) -> Optional[str]:
    return MODEL_EMOTIONS.get(label, label)


def _first(row: Dict[str, str], columns) -> Optional[str]:
    return next((str(row[c]).strip() for c in columns if str(row.get(c) or "").strip()), None)


def ground_truths(dataset: str, session_id: Optional[str] = None) -> Dict[str, GroundTruth]:
    """Ground truth by file name. Metadata may give a folder in front of the name."""
    result = {}
    for row in load_metadata(dataset, session_id):
        emotion = _first(row, EMOTION_COLUMNS)
        result[Path(row.get("filename") or "").name] = GroundTruth(
            _first(row, TRANSCRIPT_COLUMNS), emotion.lower() if emotion else None)
    return result


def ground_truth(dataset: Optional[str], filename: Optional[str],
                 session_id: Optional[str] = None) -> GroundTruth:
    """Ground truth of one file; empty when the dataset has none or isn't known."""
    if not dataset or not filename:
        return GroundTruth()
    try:
        return ground_truths(dataset, session_id).get(Path(filename).name, GroundTruth())
    except (FileNotFoundError, ValueError):
        return GroundTruth()
