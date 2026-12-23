"""What a dataset says about its files: the words spoken and the emotion expressed."""
from pathlib import Path
from typing import Dict, NamedTuple, Optional

from app.services.custom_dataset_service import EMOTION_COLUMNS, TRANSCRIPT_COLUMNS
from app.services.dataset_service import load_metadata


class GroundTruth(NamedTuple):
    transcript: Optional[str] = None
    # As written in the dataset, in lower case; see emotion_name() for comparisons
    emotion: Optional[str] = None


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
