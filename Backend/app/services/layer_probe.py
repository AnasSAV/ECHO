"""
What a model has learned: how well properties of a clip can be read from each layer.

For every layer a simple classifier is trained on some of the clips and tested on the others
(ridge regression, which does as well here as logistic regression and is much faster). Three
things keep the scores honest:
  - Properties are read from speakers that the classifier hasn't heard. Otherwise it could learn
    who is male instead of what makes a voice male. Only the speaker itself needs known voices.
  - The same is done with shuffled labels, which shows what chance can do. Labels that belong to a
    person (gender, accent) are shuffled between persons, all others between the clips of a person.
  - Length, loudness and pitch alone give away a lot, so their score is there to compare with.
"""
import base64
import math
import os
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional

import librosa
import numpy as np
import torch
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits

from app.services.groups import NOT_GIVEN, NOT_GROUPS, SPEAKER_COLUMNS, number_of, speakers_of
from app.services.model_loader_service import get_emotion, whisper_for
from app.services.model_registry import is_transcription

SAMPLE_RATE = 16000
MAX_SECONDS = 30            # what Whisper hears
SOUND = ("duration", "loudness", "pitch")

_TEXT_COLUMNS = ("sentence", "text", "transcript", "statement")
_MIN_CLIPS = 5              # of a value, or it is left out
_MAX_VALUES = 200
_MIN_NUMBERS = 50           # clips with a number
_MAX_NUMBERS = 6            # numbers with more different values than this are not treated as classes
_FOLDS = 10
_SHUFFLES, _SHUFFLES_OF_MANY = 59, 19    # the latter with many classes, whose work grows with their number
_MANY = 30
_RESAMPLES = 200
_THREADS = min(4, os.cpu_count() or 1)     # the matrices are small: with 20 threads it takes 10 times as long
_RIDGE = 1e-3               # of the average variance; the best or close to it for all models and properties tried


# --- What is kept of a clip ---------------------------------------------------------------

def layers_of_clip(path: str, model: str) -> dict:
    """The average over the clip of what every layer of the encoder gives out, and how it sounds."""
    audio = librosa.load(path, sr=SAMPLE_RATE, duration=MAX_SECONDS)[0].astype(np.float32)
    if len(audio) == 0:
        raise ValueError("The audio file is empty")
    if is_transcription(model):
        bundle = whisper_for(model)
        with bundle.lock, torch.no_grad():
            states = _states(bundle.model.model.encoder(bundle.features(audio), output_hidden_states=True))
            # Whisper fills up to 30 s with silence, which is left out (50 frames per second)
            frames = max(1, math.ceil(len(audio) / SAMPLE_RATE * 50))
            layers = torch.stack([layer[0, :frames].float().mean(dim=0) for layer in states])
    else:
        bundle = get_emotion(model)
        values, mask = bundle.inputs(audio)
        with bundle.lock, torch.no_grad():
            states = _states(bundle.base(input_values=values, attention_mask=mask, output_hidden_states=True))
            layers = torch.stack([layer[0].float().mean(dim=0) for layer in states])
    layers = layers.cpu().numpy()
    scale = np.maximum(np.abs(layers).max(axis=1, keepdims=True), 1e-9)
    return {"shape": list(layers.shape), "scale": scale[:, 0].tolist(), "sound": _sound(audio),
            "layers": base64.b64encode((layers / scale).astype("<f2").tobytes()).decode()}


def _states(outputs) -> tuple:
    # In some models a last step follows on the last layer, which the listed states leave out
    return (*outputs.hidden_states[:-1], outputs.last_hidden_state)


def _sound(audio: np.ndarray) -> List[float]:
    """Length in seconds, loudness in dB, and pitch in semitones."""
    frame, hop = 1024, 512
    loudness = librosa.feature.rms(y=audio, frame_length=frame, hop_length=hop)[0]
    pitch = 0.0
    if len(audio) >= frame:
        steps = librosa.yin(audio, fmin=65, fmax=500, sr=SAMPLE_RATE, frame_length=frame, hop_length=hop)
        n = min(len(steps), len(loudness))
        louder_half = np.argsort(loudness[:n])[n // 2:]     # pauses have no pitch
        pitch = float(12 * np.log2(np.median(steps[louder_half]) / 100))
    return [len(audio) / SAMPLE_RATE, float(20 * np.log10(loudness.mean() + 1e-6)), pitch]


def unpack(stored: dict) -> np.ndarray:
    layers = np.frombuffer(base64.b64decode(stored["layers"]), "<f2").reshape(stored["shape"]).astype(np.float32)
    return layers * np.asarray(stored["scale"], dtype=np.float32)[:, None]


# --- What there is to read ----------------------------------------------------------------

class Property(NamedTuple):
    name: str
    values: Optional[List[str]]     # the classes; None for a number
    y: np.ndarray                   # per clip: index of the class or the number; NaN where it isn't given
    left_out: List[str]             # classes with too few clips or speakers


def properties(rows: List[dict], sound: np.ndarray, speakers: Optional[np.ndarray]) -> List[Property]:
    """`rows`: the clips' rows of the dataset. `speakers`: a number per clip."""
    found = []
    for column in dict.fromkeys(column for row in rows for column in row):
        name = column.lower()
        # The length is measured, as only 30 s are heard
        if (name in NOT_GROUPS and name not in _TEXT_COLUMNS) or name in SOUND:
            continue
        given = [str(row.get(column) or "").strip() for row in rows]
        given = ["" if value.lower() in NOT_GIVEN else value for value in given]
        distinct = set(given) - {""}
        numbers = {value: number_of(value) for value in distinct}
        is_speaker = name in SPEAKER_COLUMNS
        if not is_speaker and len(distinct) > _MAX_NUMBERS and all(n is not None for n in numbers.values()):
            y = np.array([numbers[value] if value else np.nan for value in given], dtype=float)
            if np.isfinite(y).sum() >= _MIN_NUMBERS:
                found.append(Property(name, None, y, []))
            continue
        kept, left_out = [], []
        for value in sorted(distinct, key=str.casefold):
            clips = np.array([v == value for v in given])
            # With a single speaker, a class can't be recognised in others
            heard = is_speaker or speakers is None or len(np.unique(speakers[clips])) > 1
            (kept if clips.sum() >= _MIN_CLIPS and heard else left_out).append(value)
        if not 2 <= len(kept) <= _MAX_VALUES:
            continue
        index = {value: i for i, value in enumerate(kept)}
        # In free speech only the likes of "yeah" are said several times
        if name in _TEXT_COLUMNS and sum(value in index for value in given) < len(rows) / 2:
            continue
        found.append(Property(name, kept, np.array([index.get(value, np.nan) for value in given], dtype=float), left_out))
    found += [Property(name, None, sound[:, i].astype(float), []) for i, name in enumerate(SOUND) if np.ptp(sound[:, i]) > 1e-6]
    return found


# --- Reading it -----------------------------------------------------------------------------

def _folds(prop: Property, clips: np.ndarray, speakers: Optional[np.ndarray]) -> List[tuple]:
    """
    Which clips are trained on and tested, as positions in `clips`. Chosen without a look at the
    labels: folds that are balanced for the real labels would favour them over the shuffled ones.
    """
    if speakers is None or prop.name in SPEAKER_COLUMNS:
        units = np.arange(len(clips))
    else:
        units = np.unique(speakers[clips], return_inverse=True)[1]
    count = units.max() + 1
    if count < 2:
        return []
    fold_of = np.random.default_rng(0).permutation(count) % min(_FOLDS, count)
    return [(np.flatnonzero(fold_of[units] != i), np.flatnonzero(fold_of[units] == i)) for i in range(min(_FOLDS, count))]


def _shuffled(prop: Property, clips: np.ndarray, speakers: Optional[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    y = prop.y[clips]
    if speakers is None or prop.name in (*SPEAKER_COLUMNS, *SOUND):
        return rng.permutation(y)
    owners = np.unique(speakers[clips], return_inverse=True)[1]
    first = np.zeros(owners.max() + 1)
    first[owners] = y
    if np.array_equal(first[owners], y):
        return rng.permutation(first)[owners]
    # Keeps what a speaker's clips have in common
    order = np.lexsort((rng.random(len(y)), owners))
    result = np.empty_like(y)
    result[np.argsort(owners, kind="stable")] = y[order]
    return result


def _targets(prop: Property, y: np.ndarray) -> np.ndarray:
    return np.eye(len(prop.values))[y.astype(int)] if prop.values else y[:, None]


def _read(kernel: np.ndarray, folds: List[tuple], targets: np.ndarray) -> np.ndarray:
    """For every clip what the classifier says that was trained without it: `targets` as a deviation from their average."""
    said = np.zeros_like(targets)
    for train, test in folds:
        k = kernel[np.ix_(train, train)]
        means = k.mean(axis=0)
        centred = k - means - means[:, None] + means.mean()
        ridge = _RIDGE * np.trace(centred) + 1e-9
        across = kernel[np.ix_(test, train)]
        across = across - across.mean(axis=1, keepdims=True) - means + means.mean()
        centred[np.diag_indices_from(centred)] += ridge
        said[test] = across @ cho_solve(cho_factor(centred, overwrite_a=True, check_finite=False),
                                        targets[train] - targets[train].mean(axis=0), check_finite=False)
    return said


def _decide(prop: Property, folds: List[tuple], targets: np.ndarray, said: np.ndarray) -> np.ndarray:
    """The class of every clip, or its number."""
    decided = np.empty(len(said))
    for train, test in folds:
        share = targets[train].mean(axis=0)
        if prop.values is None:
            decided[test] = said[test, 0] + share[0]
        else:
            # Relative to how common a class is, or rare ones would never be chosen
            scores = np.where(share > 0, said[test] / np.maximum(share, 1e-9), -np.inf)
            decided[test] = scores.argmax(axis=1)
    return decided


def _score(prop: Property, y: np.ndarray, decided: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """
    Per row of `weights` (how often each clip counts): the share of right answers, averaged over the
    classes; for numbers the share of their variance that is explained.
    """
    if prop.values:
        member = np.eye(len(prop.values))[y.astype(int)]
        count = weights @ member
        right = weights @ (member * (decided == y)[:, None])
        return np.nanmean(np.where(count > 0, right / np.maximum(count, 1e-9), np.nan), axis=1)
    total = weights.sum(axis=1)
    spread = weights @ y**2 - (weights @ y) ** 2 / total
    return 1 - weights @ (y - decided) ** 2 / np.maximum(spread, 1e-9)


def _kernel(features: np.ndarray) -> np.ndarray:
    z = features - features.mean(axis=0)
    z = z / (z.std(axis=0) + 1e-6)
    return (z @ z.T / z.shape[1]).astype(np.float64)


class _Task:
    """One property with everything about it that is the same for all layers."""

    def __init__(self, prop: Property, folds: List[tuple], clips: np.ndarray, speakers: Optional[np.ndarray]):
        rng = np.random.default_rng(0)
        self.prop, self.clips, self.folds = prop, clips, folds
        self.y = prop.y[clips]
        self.versions = [self.y, *(_shuffled(prop, clips, speakers, rng) for _ in range(_SHUFFLES_OF_MANY if len(prop.values or []) > _MANY else _SHUFFLES))]
        self.targets = [_targets(prop, y) for y in self.versions]
        # Other speakers of the same kind, or other clips
        owners = np.arange(len(clips)) if speakers is None or prop.name in SPEAKER_COLUMNS \
            else np.unique(speakers[clips], return_inverse=True)[1]
        count = owners.max() + 1
        self.resamples = rng.multinomial(count, np.full(count, 1 / count), _RESAMPLES)[:, owners].astype(float)

    def scores(self, kernel: np.ndarray) -> dict:
        kernel = kernel[np.ix_(self.clips, self.clips)]
        width = self.targets[0].shape[1]
        said = _read(kernel, self.folds, np.hstack(self.targets))
        everything = np.ones((1, len(self.y)))
        scores = []
        for i, (y, targets) in enumerate(zip(self.versions, self.targets)):
            decided = _decide(self.prop, self.folds, targets, said[:, i * width:(i + 1) * width])
            scores.append(float(_score(self.prop, y, decided, everything)[0]))
            if i == 0:
                low, high = np.nanpercentile(_score(self.prop, y, decided, self.resamples), [2.5, 97.5])
        return {"score": scores[0], "low": float(min(low, scores[0])), "high": float(max(high, scores[0])), "shuffled": scores[1:]}


@threadpool_limits.wrap(limits=_THREADS)
def probe(rows: List[dict], stored: List[dict]) -> dict:
    """`rows` and `stored`: per clip its row of the dataset and what layers_of_clip() gave."""
    layers = np.stack([unpack(clip) for clip in stored])         # clips, layers, features
    sound = np.array([clip["sound"] for clip in stored])
    names = speakers_of(rows)
    speakers = None
    if names:
        owners = [names.get(Path(row.get("filename") or "").name, f"clip {i}") for i, row in enumerate(rows)]
        speakers = np.unique(owners, return_inverse=True)[1]

    tasks = []
    for prop in properties(rows, sound, speakers):
        clips = np.flatnonzero(np.isfinite(prop.y))
        folds = _folds(prop, clips, speakers)
        if folds:
            tasks.append(_Task(prop, folds, clips, speakers))

    by_layer = []
    for i in range(layers.shape[1]):
        kernel = _kernel(layers[:, i])
        by_layer.append([task.scores(kernel) for task in tasks])
    z = (sound - sound.mean(axis=0)) / (sound.std(axis=0) + 1e-6)
    simple = _kernel(np.column_stack([z, z**2, z[:, :1] * z[:, 1:], z[:, 1:2] * z[:, 2:]]))

    results = []
    for t, task in enumerate(tasks):
        prop, scores = task.prop, [layer[t] for layer in by_layer]
        # The best layer is chosen among all, so chance gets the best of all as well
        best_of_chance = np.max([score.pop("shuffled") for score in scores], axis=0)
        results.append({
            "name": prop.name, "values": prop.values, "left_out": prop.left_out,
            "files": len(task.clips),
            "speakers": None if speakers is None else len(np.unique(speakers[task.clips])),
            "new_speakers": speakers is not None and prop.name not in SPEAKER_COLUMNS,
            "guessing": 1 / len(prop.values) if prop.values else 0.0,
            # Beating it has a probability of 5% when there is nothing to know
            "chance": float(np.sort(best_of_chance)[-((len(best_of_chance) + 1) // 20)]),
            "from_sound": None if prop.name in SOUND else task.scores(simple)["score"],
            "layers": scores,
        })
    return {"files": len(rows), "speakers": None if speakers is None else int(speakers.max() + 1),
            "layer_count": layers.shape[1], "properties": results}
