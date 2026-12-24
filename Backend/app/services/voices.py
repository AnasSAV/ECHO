"""
Whose voice it is: how alike the voices of two clips are, and how well that tells people apart.

A voice can identify a person, so what is computed from users' own recordings is only held in
memory, for an hour after its last use. For the clips of the built-in datasets it is stored.
"""
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import List, Optional

import librosa
import numpy as np
from threadpoolctl import threadpool_limits

from app.core.cache_keys import file_fingerprint
from app.core.work import model_lane
from app.services import results
from app.services.dataset_catalog import DATA_DIR
from app.services.groups import SPEAKER_COLUMNS, speakers_of, splits
from app.services.speaker_model import SAMPLE_RATE, features, voice_numbers

MAX_SECONDS = 30
MIN_SPEECH = 0.5                # seconds
KEEP_SECONDS = 60 * 60
_KEEP_AT_MOST = 50_000          # voices, of about 2 KB each
_NAME = "voices"                # of the lane and of the stored results

# How likely two clips are of the same person, from how alike they are and the seconds of speech in
# the shorter one. Fitted on 12 datasets that name their speakers; on datasets left out of the
# fitting it was right as often as it said (98% where it said 98%, 39% where it said 40%).
_CONSTANT, _ALIKE, _LENGTH = -3.957, 17.264, -1.653
_LENGTHS = (0.5, 10)
SURE = 0.9

_MIN_SPEAKERS = 3               # with several clips
_MIN_SPEAKERS_OF_GROUP = 5      # or it is left out
_MAX_GROUPS = 40
_RESAMPLES = 400
BINS = np.linspace(-0.425, 1.025, 30)      # around -0.4, -0.35, ...


# --- One voice ----------------------------------------------------------------------------

def _voice_of(path: str) -> dict:
    sound = features(librosa.load(path, sr=SAMPLE_RATE, duration=MAX_SECONDS)[0])
    seconds = len(sound) / 100
    if seconds < MIN_SPEECH:
        raise ValueError("There is less than half a second of speech in this clip, too little to know a voice by")
    return {"voice": [round(float(x), 5) for x in voice_numbers(sound)], "seconds": seconds}


_own: "OrderedDict[str, tuple[float, dict]]" = OrderedDict()    # by key: when it was last used, and the voice
_own_lock = threading.Lock()


def _is_stored(path: Path) -> bool:
    return DATA_DIR.resolve() in Path(path).resolve().parents


def _key(path: Path) -> str:
    return f"voice_v1_{file_fingerprint(path)}"


def forget_old() -> int:
    """Drops the voices of users' recordings that weren't used for a while."""
    with _own_lock:
        limit, before = time.monotonic() - KEEP_SECONDS, len(_own)
        while _own and (len(_own) > _KEEP_AT_MOST or next(iter(_own.values()))[0] < limit):
            _own.popitem(last=False)
        return before - len(_own)


def _held(key: str) -> Optional[dict]:
    forget_old()
    with _own_lock:
        if key not in _own:
            return None
        voice = _own.pop(key)[1]
        _own[key] = time.monotonic(), voice     # as the last, so that the oldest are first
        return voice


async def voice(path: Path) -> dict:
    """{"voice": 256 numbers, "seconds": of speech}"""
    key = _key(path)
    if _is_stored(path):
        return await results.get_or_compute(model_lane(_NAME), _NAME, key, path, _voice_of, str(path))

    def work():
        found = _held(key)
        if found is None:
            found = _voice_of(str(path))
            with _own_lock:
                _own[key] = time.monotonic(), found
        return found

    return _held(key) or await model_lane(_NAME).run(work, key=key)


def known_voices(paths: List[Path]) -> List[Optional[dict]]:
    """The same for many files, None for those that weren't computed yet."""
    stored = [path for path in paths if _is_stored(path)]
    found = dict(zip(stored, results.get_many(_NAME, [_key(path) for path in stored])))
    return [found[path] if path in found else _held(_key(path)) for path in paths]


# --- Two voices ---------------------------------------------------------------------------

def _probability(alike: np.ndarray, seconds: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-(_CONSTANT + _ALIKE * alike + _LENGTH * np.log(np.clip(seconds, *_LENGTHS)))))


def compare(a: dict, b: dict) -> dict:
    alike = float(np.dot(a["voice"], b["voice"]))
    probability = float(_probability(np.array(alike), np.array(min(a["seconds"], b["seconds"]))))
    return {"alike": alike, "probability": probability, "seconds": [a["seconds"], b["seconds"]],
            "verdict": "same" if probability >= SURE else "different" if probability <= 1 - SURE else "unclear"}


def most_alike(wanted: dict, voices: List[dict], count: int) -> List[dict]:
    """The places in `voices` that are most like `wanted`, with how alike they are."""
    alike = np.array([v["voice"] for v in voices]) @ np.array(wanted["voice"])
    probability = _probability(alike, np.minimum([v["seconds"] for v in voices], wanted["seconds"]))
    return [{"index": int(i), "alike": float(alike[i]), "probability": float(probability[i])}
            for i in np.argsort(-alike, kind="stable")[:count]]


# --- How well it works --------------------------------------------------------------------

class _Pairs:
    """All pairs of clips, and whether each was judged rightly."""

    def __init__(self, voices: List[dict], speakers: np.ndarray):
        self.speakers, self.count = speakers, int(speakers.max()) + 1
        vectors = np.array([v["voice"] for v in voices], dtype=np.float32)
        seconds = np.array([v["seconds"] for v in voices])
        self.alike = vectors @ vectors.T
        self.i, self.j = np.triu_indices(len(voices), 1)
        self.score = self.alike[self.i, self.j]
        self.same = speakers[self.i] == speakers[self.j]
        judged_same = _probability(self.score, np.minimum(seconds[self.i], seconds[self.j])) >= 0.5
        self.right = judged_same == self.same
        # Pairs of the same two people have the same number
        low, high = np.minimum(speakers[self.i], speakers[self.j]), np.maximum(speakers[self.i], speakers[self.j])
        self.people = low * self.count + high
        # Other samples of people, by how often each is in them
        self.samples = np.random.default_rng(0).multinomial(self.count, np.full(self.count, 1 / self.count), _RESAMPLES)

    def rates(self, chosen: np.ndarray, least: int = _MIN_SPEAKERS_OF_GROUP) -> Optional[dict]:
        """How often the chosen pairs were judged rightly. Everyone counts the same, however many clips they have."""
        size = self.count ** 2
        total = np.bincount(self.people[chosen], minlength=size).reshape(self.count, -1)
        right = np.bincount(self.people[chosen], self.right[chosen], minlength=size).reshape(self.count, -1)
        given, rate = (total > 0).astype(float), right / np.maximum(total, 1)
        own_given, own = np.diag(given).copy(), np.diag(rate).copy()
        if own_given.sum() < least or given.sum() == own_given.sum():
            return None
        np.fill_diagonal(given, 0)
        np.fill_diagonal(rate, 0)

        def of(w):
            with np.errstate(invalid="ignore", divide="ignore"):
                same = (w @ own) / (w @ own_given)
                different = ((w @ rate) * w).sum(axis=1) / ((w @ given) * w).sum(axis=1)
            return np.stack([same, different, (same + different) / 2])

        values = of(np.ones((1, self.count)))[:, 0]
        low, high = np.nanpercentile(of(self.samples.astype(float)), [2.5, 97.5], axis=1)
        return {"speakers": int(own_given.sum()),
                **{name: {"value": float(v), "low": float(min(a, v)), "high": float(max(b, v))}
                   for name, v, a, b in zip(("same", "different", "right"), values, low, high)}}


@threadpool_limits.wrap(limits=4)
def accuracy(rows: List[dict], voices: List[dict]) -> Optional[dict]:
    """
    How often it is judged rightly whether two clips are of the same person. `rows`: the clips'
    rows of the dataset. None if they don't name enough speakers with several clips.
    """
    names = speakers_of(rows)
    given = [i for i, row in enumerate(rows) if names.get(Path(row.get("filename") or "").name)]
    if len(given) < 2:
        return None
    rows, voices = [rows[i] for i in given], [voices[i] for i in given]
    files = [Path(row["filename"]).name for row in rows]
    speakers = np.unique([names[name] for name in files], return_inverse=True)[1]
    pairs = _Pairs(voices, speakers)
    overall = pairs.rates(np.ones(len(pairs.i), dtype=bool), _MIN_SPEAKERS)
    if overall is None:
        return None

    groups = []
    for split in splits(rows):
        if split.column in SPEAKER_COLUMNS or len(split.names) > _MAX_GROUPS:
            continue
        member = np.array([split.group_of.get(name, -1) for name in files])
        a, b = member[pairs.i], member[pairs.j]
        found = [{"name": name, **rates} for g, name in enumerate(split.names)
                 if (rates := pairs.rates((a == g) & (b == g))) is not None]
        # Only for what changes from clip to clip, such as the emotion
        across = pairs.rates((a != b) & (a >= 0) & (b >= 0)) if split.column != "duration" else None
        if len(found) > 1 or (found and across):
            groups.append({"column": split.column, "groups": found, "across": across})

    alike = pairs.alike.copy()
    np.fill_diagonal(alike, -np.inf)
    clips = np.bincount(speakers)
    found = np.bincount(speakers, speakers[alike.argmax(axis=1)] == speakers)
    several = clips > 1
    return {
        "files": len(files), "speakers": pairs.count, "overall": overall, "grouped": groups,
        "nearest": float((found[several] / clips[several]).mean()),
        "scores": {"edges": [round(float(e), 3) for e in BINS], **{
            name: (np.histogram(np.clip(pairs.score[mask], BINS[0], BINS[-1]), BINS)[0] / mask.sum()).tolist()
            for name, mask in (("same", pairs.same), ("different", ~pairs.same))}},
    }
