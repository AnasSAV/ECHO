from pathlib import Path
from typing import Dict, List, Optional
from functools import lru_cache
import csv
import logging

import soundfile

from .dataset_catalog import DATASETS
from .custom_dataset_service import (
    get_custom_dataset_manager, 
    is_custom_dataset, 
    parse_custom_dataset_name
)

logger = logging.getLogger(__name__)


# CSV metadata files and audio folders per dataset
DATASET_PATHS: Dict[str, Path] = {spec.id: spec.directory / spec.metadata for spec in DATASETS.values()}
DATASET_BASE_DIRS: Dict[str, Path] = {spec.id: spec.directory for spec in DATASETS.values()}
# Its former name
for _paths in (DATASET_PATHS, DATASET_BASE_DIRS):
    _paths["cv-valid-dev"] = _paths["common-voice"]


def installed_datasets() -> List[dict]:
    """The built-in datasets whose files are there, with their number of files."""
    found = {id: spec for id, spec in DATASETS.items() if DATASET_PATHS[id].is_file()}
    return [{"id": id, "label": spec.label, "about": spec.about, "emotions": spec.emotions, "language": spec.language,
             "license": spec.license, "url": spec.url, "files": len(_rows(id))}
            for id, spec in found.items() if spec.sample_of not in found]


def _audio_properties(audio_path: Path) -> Dict[str, str]:
    """Duration in seconds and sample rate, from the file's header."""
    try:
        info = soundfile.info(str(audio_path))
        return {"duration": f"{info.duration:.2f}", "sample_rate": str(info.samplerate)}
    except Exception as e:
        logger.warning("Could not read the duration of %s: %s", audio_path, e)
        return {"duration": "0.0"}


def _custom_manager(dataset: str, session_id: Optional[str]):
    """
    Return (manager, dataset_name) for a custom dataset owned by the caller's session.
    A dataset is only ever resolved inside the requesting session; a legacy name that
    embeds a different session ID is treated as not found.
    """
    if not session_id:
        raise ValueError("session_id is required for custom datasets")
    embedded_sid, dataset_name = parse_custom_dataset_name(dataset)
    if embedded_sid is not None and embedded_sid != session_id:
        raise FileNotFoundError(f"Custom dataset not found: {dataset_name}")
    return get_custom_dataset_manager(session_id), dataset_name


def load_metadata(dataset: str, session_id: Optional[str] = None) -> List[Dict[str, str]]:
    """Load metadata for both global and custom datasets"""
    
    # Handle custom datasets
    if is_custom_dataset(dataset):
        manager, dataset_name = _custom_manager(dataset, session_id)
        return manager.get_dataset_files_as_csv_format(dataset_name)
    
    # Handle global datasets (existing logic)
    ds = dataset.lower()
    if ds not in DATASET_PATHS:
        raise ValueError(f"Unknown dataset: {dataset}")

    # Copies, so that callers can't change the rows kept in memory
    return [dict(row) for row in _rows(ds)]


def _rows(ds: str) -> List[Dict[str, str]]:
    csv_path = DATASET_PATHS[ds]
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset metadata not found for: {ds}")
    return _read_metadata(ds, csv_path, csv_path.stat().st_mtime_ns)


@lru_cache(maxsize=2 * len(DATASETS))
def _read_metadata(ds: str, csv_path: Path, _modified: int) -> List[Dict[str, str]]:
    """Rows of a built-in dataset; read again only when the file changes."""
    rows: List[Dict[str, str]] = []
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            # normalize keys to lowercase; strip whitespace
            normalized = {str(k).strip().lower(): (v.strip() if isinstance(v, str) else v) for k, v in row.items()}
            audio_path = DATASET_BASE_DIRS[ds] / Path(normalized.get("filename") or "").name
            if not normalized.get("sample_rate") and audio_path.is_file():
                normalized = {**_audio_properties(audio_path), **normalized}
            rows.append(normalized)
    return rows


def resolve_file(dataset: str, file_path: str, session_id: Optional[str] = None) -> Path:
    """Resolve file path for both global and custom datasets"""
    
    # Handle custom datasets
    if is_custom_dataset(dataset):
        manager, dataset_name = _custom_manager(dataset, session_id)
        return manager.resolve_file_path(dataset_name, file_path)
    
    # Handle global datasets (existing logic)
    ds = dataset.lower()
    if ds not in DATASET_BASE_DIRS:
        raise ValueError(f"Unknown dataset: {dataset}")

    base_dir = DATASET_BASE_DIRS[ds]
    safe_name = Path(file_path).name
    audio_path = base_dir / safe_name
    if not audio_path.exists() or not audio_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {safe_name}")

    return audio_path


def media_type_for(audio_path: Path) -> str:
    ext = audio_path.suffix.lower()
    media_type_map = {
        ".wav": "audio/wav",
        ".mp3": "audio/mpeg",
        ".m4a": "audio/mp4",
        ".flac": "audio/flac",
    }
    media_type = media_type_map.get(ext)
    if media_type is None:
        raise ValueError(f"Unsupported media type for extension: {ext}")
    return media_type
