"""Input validation helpers that keep user-supplied values out of unsafe paths."""
import re
from pathlib import Path
from typing import Optional

from fastapi import HTTPException, UploadFile

from .settings import settings

# Session IDs are generated as uuid4().hex; anything else from a cookie is rejected.
_SID_RE = re.compile(r"^[0-9a-f]{32}$")
# Dataset names: start with a letter/digit, then letters, digits, space, dot, dash, underscore.
_DATASET_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._-]{0,63}$")
# Characters allowed in stored file names; everything else becomes "_".
_UNSAFE_FILENAME_CHARS = re.compile(r"[^A-Za-z0-9._-]")

UPLOAD_DIR = Path(settings.UPLOAD_DIR)
_CHUNK = 1024 * 1024


def is_valid_sid(sid: Optional[str]) -> bool:
    return bool(sid) and bool(_SID_RE.match(sid))


def validate_dataset_name(name: str) -> str:
    """Return the name if it is a safe single path segment, else raise ValueError."""
    if not isinstance(name, str) or not _DATASET_NAME_RE.match(name) or ".." in name:
        raise ValueError(
            "Invalid dataset name. Use 1-64 letters, digits, spaces, '.', '-' or '_', "
            "starting with a letter or digit."
        )
    return name


def safe_filename(filename: Optional[str]) -> str:
    """Reduce a client-supplied file name to a safe base name."""
    name = Path((filename or "").replace("\\", "/")).name
    name = _UNSAFE_FILENAME_CHARS.sub("_", name).lstrip(".")
    if not name or name in {".", ".."}:
        raise ValueError("Invalid file name")
    return name[:200]


def safe_join(base: Path, *parts: str) -> Path:
    """Join parts onto base and refuse any result that escapes base."""
    base_resolved = base.resolve()
    candidate = base_resolved.joinpath(*parts).resolve()
    if candidate != base_resolved and base_resolved not in candidate.parents:
        raise ValueError("Path escapes its allowed directory")
    return candidate


def resolve_upload_path(file_path: str) -> Path:
    """
    Resolve a client-supplied path to a file that sits directly in the uploads folder.

    Only top-level files in uploads/ are allowed (not uploads/sessions/...), so a
    client can never point the server at arbitrary files or other sessions' datasets.
    Raises FileNotFoundError for anything else, without echoing server paths.
    """
    upload_root = UPLOAD_DIR.resolve()
    try:
        candidate = Path(file_path)
        if not candidate.is_absolute():
            candidate = Path.cwd() / candidate
        candidate = candidate.resolve()
    except (OSError, RuntimeError, ValueError, TypeError):
        raise FileNotFoundError("Audio file not found")
    if candidate.parent != upload_root or not candidate.is_file():
        raise FileNotFoundError("Audio file not found")
    return candidate


def max_upload_bytes() -> int:
    return settings.MAX_UPLOAD_MB * 1024 * 1024


async def save_upload_with_limit(upload: UploadFile, destination: Path) -> int:
    """Stream an upload to disk, aborting with 413 once it exceeds MAX_UPLOAD_MB."""
    limit = max_upload_bytes()
    written = 0
    try:
        with destination.open("wb") as out:
            while chunk := await upload.read(_CHUNK):
                written += len(chunk)
                if written > limit:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File too large. Maximum size is {settings.MAX_UPLOAD_MB} MB.",
                    )
                out.write(chunk)
    except BaseException:
        destination.unlink(missing_ok=True)
        raise
    return written


async def read_upload_with_limit(upload: UploadFile) -> bytes:
    """Read an upload into memory, refusing anything over MAX_UPLOAD_MB."""
    limit = max_upload_bytes()
    data = await upload.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Maximum size is {settings.MAX_UPLOAD_MB} MB.",
        )
    return data
