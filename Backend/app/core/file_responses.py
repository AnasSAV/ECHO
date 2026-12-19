"""Serve files with HTTP Range support so audio players can seek."""
import re
from pathlib import Path
from typing import Optional

from fastapi import Request
from fastapi.responses import FileResponse, Response, StreamingResponse

_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")
_CHUNK = 64 * 1024


def _parse_range(header: str, size: int) -> Optional[tuple[int, int]]:
    """
    Parse a single-range 'bytes=' header into inclusive (start, end).
    Returns None when the header should be ignored (malformed or multi-range),
    and raises ValueError when the range cannot be satisfied.
    """
    m = _RANGE_RE.match(header.strip())
    if not m:
        return None
    first, last = m.groups()
    if not first and not last:
        return None
    if not first:  # suffix range: the last N bytes
        length = int(last)
        if length == 0 or size == 0:
            raise ValueError("unsatisfiable")
        return max(0, size - length), size - 1
    start = int(first)
    end = int(last) if last else size - 1
    if start >= size or end < start:
        raise ValueError("unsatisfiable")
    return start, min(end, size - 1)


def _iter_file(path: Path, start: int, length: int):
    with path.open("rb") as f:
        f.seek(start)
        remaining = length
        while remaining > 0:
            chunk = f.read(min(_CHUNK, remaining))
            if not chunk:
                break
            remaining -= len(chunk)
            yield chunk


def ranged_file_response(request: Request, path: Path, media_type: str,
                         headers: Optional[dict] = None) -> Response:
    """FileResponse for whole files; 206 Partial Content / 416 for Range requests."""
    size = path.stat().st_size
    base_headers = {"Accept-Ranges": "bytes", **(headers or {})}

    range_header = request.headers.get("range")
    byte_range = None
    if range_header:
        try:
            byte_range = _parse_range(range_header, size)
        except ValueError:
            return Response(status_code=416, headers={**base_headers, "Content-Range": f"bytes */{size}"})

    if byte_range is None:
        return FileResponse(path=path, media_type=media_type, headers=base_headers)

    start, end = byte_range
    length = end - start + 1
    range_headers = {
        **base_headers,
        "Content-Range": f"bytes {start}-{end}/{size}",
        "Content-Length": str(length),
    }
    if request.method == "HEAD":
        return Response(status_code=206, media_type=media_type, headers=range_headers)
    return StreamingResponse(_iter_file(path, start, length), status_code=206,
                             media_type=media_type, headers=range_headers)
