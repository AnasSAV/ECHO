import csv
import io
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime, timezone
import librosa
import shutil

from app.core.security import is_valid_sid, validate_dataset_name, safe_filename, safe_join

# Metadata columns that hold a reference to compare predictions with
TRANSCRIPT_COLUMNS = ("text", "transcript", "sentence", "statement")
EMOTION_COLUMNS = ("emotion", "label", "category")

logger = logging.getLogger(__name__)

# Base directory for session-based custom datasets
SESSIONS_BASE_DIR = Path("uploads/sessions")

_FILENAME_COLUMNS = ("filename", "file", "path", "file_name", "name")
_MAX_LABEL_BYTES = 5 * 1024 * 1024
_MAX_LABEL_COLUMNS = 30


def parse_labels(table: bytes) -> Dict[str, Dict[str, str]]:
    """Columns per lower-case file name, from a CSV with a header (comma, semicolon or tab)."""
    if len(table) > _MAX_LABEL_BYTES:
        raise ValueError("The label file is larger than 5 MB")
    try:
        text = table.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError("The label file must be a CSV in UTF-8")
    header = text.lstrip().split("\n", 1)[0]
    delimiter = max(",;\t", key=header.count)
    try:
        rows = list(csv.DictReader(io.StringIO(text.lstrip()), delimiter=delimiter))
    except csv.Error as e:
        raise ValueError(f"The label file is not a valid CSV: {e}")
    columns = {str(c).strip().lower(): c for c in (rows[0] if rows else {}) if c}
    name_column = next((c for c in _FILENAME_COLUMNS if c in columns), None)
    if name_column is None:
        raise ValueError("The label file needs a header with a 'filename' column")
    if not set(columns) & {*TRANSCRIPT_COLUMNS, *EMOTION_COLUMNS}:
        raise ValueError("The label file needs a 'text' column with transcripts, or an 'emotion' column")
    if len(columns) > _MAX_LABEL_COLUMNS:
        raise ValueError(f"The label file has more than {_MAX_LABEL_COLUMNS} columns")
    # These describe the file itself and come from the audio
    kept = {c: original for c, original in columns.items()
            if c not in (*_FILENAME_COLUMNS, "duration", "sample_rate", "size", "uploaded_at")}
    labels = {}
    for row in rows:
        name = Path((row[columns[name_column]] or "").strip().replace("\\", "/")).name.lower()
        if name:
            labels[name] = {c: row[original].strip() for c, original in kept.items() if (row[original] or "").strip()}
    return labels


class CustomDatasetManager:
    """Manages session-based custom datasets"""
    
    def __init__(self, session_id: str):
        if not is_valid_sid(session_id):
            raise ValueError("Invalid session")
        self.session_id = session_id
        self.session_dir = SESSIONS_BASE_DIR / session_id
        self.datasets_dir = self.session_dir / "datasets"
        
        # Ensure directories exist
        self.datasets_dir.mkdir(parents=True, exist_ok=True)

    def _dataset_dir(self, dataset_name: str) -> Path:
        """Validated directory for a dataset; never resolves outside this session."""
        return safe_join(self.datasets_dir, validate_dataset_name(dataset_name))
    
    def create_dataset(self, dataset_name: str) -> Dict:
        """Create a new custom dataset"""
        dataset_dir = self._dataset_dir(dataset_name)
        
        if dataset_dir.exists():
            raise ValueError(f"Dataset '{dataset_name}' already exists in this session")
        
        dataset_dir.mkdir(parents=True, exist_ok=True)
        
        # Create metadata file
        metadata = {
            "dataset_name": dataset_name,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "files": [],
            "total_files": 0
        }
        
        metadata_file = dataset_dir / "dataset_metadata.json"
        with metadata_file.open("w") as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"Created custom dataset '{dataset_name}'")
        return metadata
    
    def add_file_to_dataset(self, dataset_name: str, filename: str, file_data: bytes) -> Dict:
        """Add a file to an existing custom dataset"""
        dataset_dir = self._dataset_dir(dataset_name)
        metadata_file = dataset_dir / "dataset_metadata.json"
        
        if not dataset_dir.exists() or not metadata_file.exists():
            raise ValueError(f"Dataset '{dataset_name}' does not exist")
        
        # Load existing metadata
        with metadata_file.open("r") as f:
            metadata = json.load(f)
        
        # Keep only a safe base name, then make it unique within the dataset
        original_filename = filename
        filename = safe_filename(filename)
        file_path = dataset_dir / filename
        counter = 1
        name, ext = Path(filename).stem, Path(filename).suffix
        
        while file_path.exists():
            filename = f"{name}_{counter}{ext}"
            file_path = dataset_dir / filename
            counter += 1
        
        # Save the file
        with file_path.open("wb") as f:
            f.write(file_data)
        
        # Calculate audio metadata
        try:
            duration = librosa.get_duration(path=str(file_path))
            audio_data, sample_rate = librosa.load(file_path, sr=None)
        except Exception as e:
            logger.warning(f"Could not extract audio metadata for {filename}: {e}")
            duration = 0.0
            sample_rate = 0
        
        # Add file metadata
        file_metadata = {
            "filename": filename,
            "original_filename": original_filename,
            "duration": round(duration, 2),
            "sample_rate": sample_rate,
            "size": file_path.stat().st_size,
            "uploaded_at": datetime.now(timezone.utc).isoformat()
        }
        
        metadata["files"].append(file_metadata)
        metadata["total_files"] = len(metadata["files"])
        
        # Save updated metadata
        with metadata_file.open("w") as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"Added file '{filename}' to dataset '{dataset_name}'")
        return file_metadata
    
    def list_datasets(self) -> List[Dict]:
        """List all custom datasets in the session"""
        if not self.datasets_dir.exists():
            return []
        
        datasets = []
        for dataset_dir in self.datasets_dir.iterdir():
            if dataset_dir.is_dir():
                metadata_file = dataset_dir / "dataset_metadata.json"
                if metadata_file.exists():
                    try:
                        with metadata_file.open("r") as f:
                            metadata = json.load(f)
                            metadata.pop("session_id", None)  # never expose the session token
                            datasets.append(metadata)
                    except Exception as e:
                        logger.warning(f"Could not read metadata for dataset {dataset_dir.name}: {e}")
        
        return datasets
    
    def get_dataset_metadata(self, dataset_name: str) -> Optional[Dict]:
        """Get metadata for a specific dataset"""
        dataset_dir = self._dataset_dir(dataset_name)
        metadata_file = dataset_dir / "dataset_metadata.json"
        
        if not metadata_file.exists():
            return None
        
        try:
            with metadata_file.open("r") as f:
                metadata = json.load(f)
            metadata.pop("session_id", None)  # never expose the session token
            return metadata
        except Exception as e:
            logger.error(f"Could not read metadata for dataset {dataset_name}: {e}")
            return None
    
    def delete_dataset(self, dataset_name: str) -> bool:
        """Delete a custom dataset and all its files"""
        dataset_dir = self._dataset_dir(dataset_name)
        
        if not dataset_dir.exists():
            return False
        
        # Remove all files in the dataset
        try:
            shutil.rmtree(dataset_dir)
            logger.info(f"Deleted custom dataset '{dataset_name}'")
            return True
        except Exception as e:
            logger.error(f"Could not delete dataset {dataset_name}: {e}")
            return False
    
    def resolve_file_path(self, dataset_name: str, filename: str) -> Path:
        """Resolve the full path to a file in a custom dataset"""
        dataset_dir = self._dataset_dir(dataset_name)
        try:
            file_path = safe_join(dataset_dir, safe_filename(filename))
        except ValueError:
            raise FileNotFoundError(f"File '{filename}' not found in dataset '{dataset_name}'")
        
        if not file_path.is_file():
            raise FileNotFoundError(f"File '{filename}' not found in dataset '{dataset_name}'")
        
        return file_path
    
    def set_labels(self, dataset_name: str, table: bytes) -> Dict:
        """
        Attach the columns of a CSV file (transcripts, emotions, speakers, ...) to the dataset's
        files. Rows are matched by file name, as uploaded; new labels replace all earlier ones.
        """
        metadata_file = self._dataset_dir(dataset_name) / "dataset_metadata.json"
        if not metadata_file.exists():
            raise FileNotFoundError(f"Dataset '{dataset_name}' does not exist")
        labels = parse_labels(table)
        with metadata_file.open("r") as f:
            metadata = json.load(f)
        unused = set(labels)
        labelled = 0
        for info in metadata["files"]:
            names = [Path(n).name.lower() for n in (info["original_filename"], info["filename"])]
            key = next((k for name in names for k in (name, Path(name).stem) if k in labels), None)
            info["labels"] = labels[key] if key else {}
            unused.discard(key)
            labelled += key is not None
        with metadata_file.open("w") as f:
            json.dump(metadata, f, indent=2)
        return {
            "labelled_files": labelled,
            "total_files": len(metadata["files"]),
            "columns": sorted({column for row in labels.values() for column in row}),
            "unlabelled": [i["filename"] for i in metadata["files"] if not i["labels"]][:20],
            "unmatched_rows": sorted(unused)[:20],
        }

    def get_dataset_files_as_csv_format(self, dataset_name: str) -> List[Dict[str, str]]:
        """Get dataset files in the same format as global datasets (for compatibility)"""
        metadata = self.get_dataset_metadata(dataset_name)
        if not metadata:
            return []
        
        csv_format_files = []
        for file_info in metadata["files"]:
            csv_format_files.append({
                **file_info.get("labels", {}),
                "filename": file_info["filename"],
                "duration": str(file_info["duration"]),
                "sample_rate": str(file_info.get("sample_rate", 0)),
                "size": str(file_info["size"]),
                "uploaded_at": file_info["uploaded_at"]
            })
        
        return csv_format_files


def get_custom_dataset_manager(session_id: str) -> CustomDatasetManager:
    """Factory function to create a CustomDatasetManager for a session"""
    return CustomDatasetManager(session_id)


def cleanup_session_datasets(session_id: str) -> bool:
    """Clean up all datasets for a session (called when session expires)"""
    if not is_valid_sid(session_id):
        return False
    session_dir = SESSIONS_BASE_DIR / session_id
    
    if not session_dir.exists():
        return True
    
    try:
        shutil.rmtree(session_dir)
        logger.info("Cleaned up session datasets")
        return True
    except Exception as e:
        logger.error(f"Could not clean up session datasets: {e}")
        return False


def is_custom_dataset(dataset_name: str) -> bool:
    """Check if a dataset name indicates a custom dataset"""
    return dataset_name.startswith("custom:")


def parse_custom_dataset_name(dataset_name: str) -> tuple[Optional[str], str]:
    """
    Parse a custom dataset name.

    Current format is 'custom:<dataset_name>' (resolved against the caller's session).
    The legacy 'custom:<session_id>:<dataset_name>' format is still accepted; callers
    must check that the embedded session ID matches the request's session.
    Returns (session_id_or_None, dataset_name).
    """
    if not is_custom_dataset(dataset_name):
        raise ValueError(f"Not a custom dataset name: {dataset_name}")

    rest = dataset_name[len("custom:"):]
    if ":" in rest:
        embedded_sid, name = rest.split(":", 1)
        return embedded_sid, validate_dataset_name(name)
    return None, validate_dataset_name(rest)


def format_custom_dataset_name(dataset_name: str) -> str:
    """Format a custom dataset name for external use (no session ID: it is a credential)."""
    return f"custom:{dataset_name}"
