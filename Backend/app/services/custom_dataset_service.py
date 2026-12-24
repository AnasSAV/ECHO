import csv
import io
import itertools
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime, timezone
import shutil
import sqlite3

from app.core.database import database
from app.core.security import is_valid_sid, validate_dataset_name, safe_filename, safe_join
from app.services.audio_info import audio_info, length_refusal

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


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class CustomDatasetManager:
    """The datasets of one session: records in the database, audio in uploads/sessions/<session>/datasets"""

    def __init__(self, session_id: str):
        if not is_valid_sid(session_id):
            raise ValueError("Invalid session")
        self.session_id = session_id
        self.datasets_dir = SESSIONS_BASE_DIR / session_id / "datasets"

    def _dataset_dir(self, dataset_name: str) -> Path:
        """Validated directory for a dataset; never resolves outside this session."""
        return safe_join(self.datasets_dir, validate_dataset_name(dataset_name))

    def _dataset_id(self, dataset_name: str) -> Optional[int]:
        rows = database().query("SELECT id FROM datasets WHERE sid = ? AND name = ?",
                                (self.session_id, validate_dataset_name(dataset_name)))
        return rows[0]["id"] if rows else None

    def _files(self, dataset_id: int) -> List[Dict]:
        rows = database().query("SELECT * FROM dataset_files WHERE dataset_id = ? ORDER BY id", (dataset_id,))
        return [{
            **{column: row[column] for column in
               ("filename", "original_filename", "duration", "sample_rate", "size", "uploaded_at")},
            "labels": json.loads(row["labels"]),
        } for row in rows]

    def create_dataset(self, dataset_name: str) -> Dict:
        """Create a new custom dataset"""
        dataset_dir = self._dataset_dir(dataset_name)
        try:
            database().execute("INSERT INTO datasets (sid, name, created_at) VALUES (?, ?, ?)",
                               (self.session_id, dataset_name, _now()))
        except sqlite3.IntegrityError:
            raise ValueError(f"Dataset '{dataset_name}' already exists in this session")
        dataset_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Created custom dataset '{dataset_name}'")
        return self.get_dataset_metadata(dataset_name)

    def add_file_to_dataset(self, dataset_name: str, filename: str, file_data: bytes) -> Dict:
        """Add a file to an existing custom dataset"""
        dataset_dir = self._dataset_dir(dataset_name)
        dataset_id = self._dataset_id(dataset_name)
        if dataset_id is None:
            raise ValueError(f"Dataset '{dataset_name}' does not exist")

        # Keep only a safe base name, then make it unique within the dataset
        safe_name = safe_filename(filename)
        dataset_dir.mkdir(parents=True, exist_ok=True)
        for counter in itertools.count():
            name = f"{Path(safe_name).stem}_{counter}{Path(safe_name).suffix}" if counter else safe_name
            path = dataset_dir / name
            try:
                # Fails if the file exists, also when two uploads run at the same time
                with path.open("xb") as f:
                    f.write(file_data)
                break
            except FileExistsError:
                continue

        duration, sample_rate = audio_info(path)
        if too_long := length_refusal(duration):
            path.unlink(missing_ok=True)
            raise ValueError(too_long)
        info = {
            "filename": name,
            "original_filename": filename,
            "duration": round(duration, 2),
            "sample_rate": sample_rate,
            "size": len(file_data),
            "uploaded_at": _now(),
            "labels": {},
        }
        try:
            _insert_file(database(), dataset_id, info)
        except sqlite3.IntegrityError:
            path.unlink(missing_ok=True)
            raise ValueError(f"Dataset '{dataset_name}' was deleted")
        logger.info(f"Added file '{name}' to dataset '{dataset_name}'")
        return info

    def list_datasets(self) -> List[Dict]:
        """List all custom datasets in the session"""
        rows = database().query("SELECT name FROM datasets WHERE sid = ? ORDER BY id", (self.session_id,))
        return [info for row in rows if (info := self.get_dataset_metadata(row["name"]))]

    def get_dataset_metadata(self, dataset_name: str) -> Optional[Dict]:
        """A dataset and its files, or None if there is no such dataset"""
        rows = database().query("SELECT * FROM datasets WHERE sid = ? AND name = ?",
                                (self.session_id, validate_dataset_name(dataset_name)))
        if not rows:
            return None
        files = self._files(rows[0]["id"])
        return {
            "dataset_name": dataset_name,
            "formatted_name": format_custom_dataset_name(dataset_name),
            "created_at": rows[0]["created_at"],
            "files": files,
            "total_files": len(files),
        }

    def delete_dataset(self, dataset_name: str) -> bool:
        """Delete a custom dataset and all its files"""
        dataset_dir = self._dataset_dir(dataset_name)
        if not database().execute("DELETE FROM datasets WHERE sid = ? AND name = ?", (self.session_id, dataset_name)):
            return False
        shutil.rmtree(dataset_dir, ignore_errors=True)
        logger.info(f"Deleted custom dataset '{dataset_name}'")
        return True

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
        dataset_id = self._dataset_id(dataset_name)
        if dataset_id is None:
            raise FileNotFoundError(f"Dataset '{dataset_name}' does not exist")
        labels = parse_labels(table)
        unused = set(labels)
        unlabelled, labelled = [], 0
        with database().transaction() as db:
            files = db.execute("SELECT id, filename, original_filename FROM dataset_files WHERE dataset_id = ? ORDER BY id",
                               (dataset_id,)).fetchall()
            for file in files:
                names = [Path(n).name.lower() for n in (file["original_filename"], file["filename"])]
                key = next((k for name in names for k in (name, Path(name).stem) if k in labels), None)
                found = labels[key] if key else {}
                db.execute("UPDATE dataset_files SET labels = ? WHERE id = ?", (json.dumps(found), file["id"]))
                unused.discard(key)
                labelled += key is not None
                if not found:
                    unlabelled.append(file["filename"])
        return {
            "labelled_files": labelled,
            "total_files": len(files),
            "columns": sorted({column for row in labels.values() for column in row}),
            "unlabelled": unlabelled[:20],
            "unmatched_rows": sorted(unused)[:20],
        }

    def get_dataset_files_as_csv_format(self, dataset_name: str) -> List[Dict[str, str]]:
        """Get dataset files in the same format as global datasets (for compatibility)"""
        dataset_id = self._dataset_id(dataset_name)
        if dataset_id is None:
            return []
        return [{
            **file["labels"],
            "filename": file["filename"],
            "duration": str(file["duration"]),
            "sample_rate": str(file["sample_rate"]),
            "size": str(file["size"]),
            "uploaded_at": file["uploaded_at"],
        } for file in self._files(dataset_id)]


def _insert_file(db, dataset_id: int, info: Dict) -> None:
    db.execute(
        """INSERT INTO dataset_files
           (dataset_id, filename, original_filename, duration, sample_rate, size, uploaded_at, labels)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (dataset_id, info["filename"], info["original_filename"], info["duration"], info["sample_rate"],
         info["size"], info["uploaded_at"], json.dumps(info["labels"])))


def import_json_datasets() -> int:
    """Takes over datasets of earlier versions, which described each one in a JSON file."""
    imported = 0
    for path in SESSIONS_BASE_DIR.glob("*/datasets/*/dataset_metadata.json"):
        sid = path.parents[2].name
        if not is_valid_sid(sid):
            continue
        try:
            old = json.loads(path.read_text())
            with database().transaction() as db:
                dataset_id = db.execute("INSERT INTO datasets (sid, name, created_at) VALUES (?, ?, ?)",
                                        (sid, path.parent.name, old["created_at"])).lastrowid
                for info in old["files"]:
                    _insert_file(db, dataset_id, {"sample_rate": 0, "labels": {}, **info})
            path.unlink()
            imported += 1
        except (OSError, ValueError, KeyError, TypeError, sqlite3.IntegrityError) as e:
            logger.warning("Could not take over a dataset of an earlier version: %s", e)
    return imported


def get_custom_dataset_manager(session_id: str) -> CustomDatasetManager:
    """Factory function to create a CustomDatasetManager for a session"""
    return CustomDatasetManager(session_id)


def forget_session_datasets(session_id: str) -> None:
    """Removes the records of a session's datasets, whose files are deleted separately."""
    database().execute("DELETE FROM datasets WHERE sid = ?", (session_id,))


def cleanup_session_datasets(session_id: str) -> bool:
    """Deletes all datasets of a session"""
    if not is_valid_sid(session_id):
        return False
    forget_session_datasets(session_id)
    session_dir = SESSIONS_BASE_DIR / session_id
    if not session_dir.exists():
        return True
    try:
        shutil.rmtree(session_dir)
        return True
    except OSError as e:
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
