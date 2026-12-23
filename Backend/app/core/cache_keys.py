"""Cache keys derived from audio file contents, so results follow the audio, not the path."""
import hashlib
import threading
from collections import OrderedDict
from pathlib import Path

_CHUNK = 1024 * 1024
_MEMO_SIZE = 100_000   # the largest datasets have thousands of files
_memo: "OrderedDict[tuple, str]" = OrderedDict()
_lock = threading.Lock()


def file_fingerprint(path: Path | str) -> str:
    """
    MD5 of the file's bytes.

    Two paths with the same audio share cached results, and a file replaced under the
    same name gets new ones. Digests are memoised by (path, size, mtime) so unchanged
    files are only read once.
    """
    p = Path(path).resolve()
    st = p.stat()
    memo_key = (str(p), st.st_size, st.st_mtime_ns)
    with _lock:
        digest = _memo.get(memo_key)
        if digest is not None:
            _memo.move_to_end(memo_key)
            return digest

    h = hashlib.md5()
    with p.open("rb") as f:
        while chunk := f.read(_CHUNK):
            h.update(chunk)
    digest = h.hexdigest()

    with _lock:
        _memo[memo_key] = digest
        while len(_memo) > _MEMO_SIZE:
            _memo.popitem(last=False)
    return digest
