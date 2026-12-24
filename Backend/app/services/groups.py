"""
Results split by what a dataset says about its files: gender, accent, age, speaker, length, ...

Clips of one person are alike, so a thousand clips of two speakers say little about an accent.
All ranges and comparisons therefore add up the errors per speaker first, and depend on how much
the speakers differ (a cluster-robust variance with a t distribution). With few speakers they
are wide. If a dataset doesn't name its speakers, every file counts as one.

Whisper sometimes repeats a phrase hundreds of times. On EdAcc, 2% of the files make up half of
all word errors this way. Here a file has at most as many errors as words, or those few files
would decide every comparison.
"""
import math
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional

import numpy as np
from scipy import stats

SPEAKER_COLUMNS = ("speaker", "actor", "speaker_id", "client_id")
NOT_GIVEN = {"", "unknown", "<unk>", "unspecified", "none", "nan", "n/a", "don't know"}
NOT_GROUPS = {"id", "path", "file", "filepath", "filename", "text", "sentence", "transcript", "statement",
               "label", "category", "sample_rate", "up_votes", "down_votes", "locale", "segment", "chapter", "repetition",
               "size", "uploaded_at", "original_filename"}
_MIN_FILES = 5         # a column splits a dataset into groups of at least this many files on average
_MAX_NUMBERS = 6       # numbers with more different values than this are put into ranges
_CONFIDENCE = 0.95


class Split(NamedTuple):
    column: str
    names: List[str]              # the groups, in the order of their values
    group_of: Dict[str, int]      # by file name
    is_ordered: bool


def number_of(text: str) -> Optional[float]:
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _split(column: str, values: Dict[str, str], is_speaker: bool) -> Optional[Split]:
    """`values`: by file name, without those that aren't given"""
    distinct = set(values.values())
    numbers = {text: number_of(text) for text in distinct}
    is_numeric = not is_speaker and all(n is not None for n in numbers.values())
    if is_numeric and len(distinct) > _MAX_NUMBERS:
        if column == "age":
            starts = {text: int(n // 10) * 10 for text, n in numbers.items()}
            group = {text: f"{start}–{start + 9}" for text, start in starts.items()}
            order = [f"{start}–{start + 9}" for start in sorted(set(starts.values()))]
        else:
            edges = np.unique(np.quantile([numbers[v] for v in values.values()], [0, 0.25, 0.5, 0.75, 1]).round(1))
            if len(edges) < 3:
                return None
            unit = " s" if column == "duration" else ""
            order = [f"{a:g}–{b:g}{unit}" for a, b in zip(edges, edges[1:])]
            group = {text: order[int(np.clip(np.searchsorted(edges, n, side="right") - 1, 0, len(order) - 1))]
                     for text, n in numbers.items()}
    else:
        group = {text: text for text in distinct}
        order = sorted(distinct, key=lambda text: (numbers[text] or 0, text) if is_numeric else (0, text.casefold()))
    if len(order) < 2 or len(values) < _MIN_FILES * len(order):
        return None
    place = {name: i for i, name in enumerate(order)}
    return Split(column, order, {name: place[group[text]] for name, text in values.items()}, is_numeric)


def splits(rows: List[dict]) -> List[Split]:
    """The ways a dataset can be split into groups"""
    columns = list(dict.fromkeys(column for row in rows for column in row))
    found = []
    for column in columns:
        if column.lower() in NOT_GROUPS:
            continue
        values = {Path(row.get("filename") or "").name: str(row.get(column) or "").strip() for row in rows}
        given = {name: value for name, value in values.items() if value.lower() not in NOT_GIVEN}
        split = _split(column.lower(), given, column.lower() in SPEAKER_COLUMNS)
        if split is not None:
            found.append(split)
    return found


def speakers_of(rows: List[dict]) -> Dict[str, str]:
    """By file name; empty if the dataset doesn't say who speaks"""
    column = next((c for c in SPEAKER_COLUMNS if any(str(row.get(c) or "").strip() for row in rows)), None)
    if column is None:
        return {}
    return {Path(row.get("filename") or "").name: value for row in rows if (value := str(row.get(column) or "").strip())}


def _variance(influence: np.ndarray, unit: np.ndarray, floor: float) -> float:
    """Of a rate, from what every file adds to its error, added up per unit (speaker or file)"""
    totals = np.bincount(unit, influence)
    counted = np.bincount(unit) > 0
    k = int(counted.sum())
    return max(floor, float((totals[counted] ** 2).sum()) * k / (k - 1)) if k > 1 else math.inf


def _least_variance(errors: float, weight: float) -> float:
    """What chance alone gives: a few files that all went well prove little"""
    rate = min(0.5, (errors + 1) / (weight + 2))
    return rate * (1 - rate) / weight


def compare(split: Split, files: List[str], errors: np.ndarray, weights: np.ndarray, speakers: Dict[str, str]) -> dict:
    """
    Error rate (errors / weights) of every group. A group is `worse` or `better` when it differs
    from all other files by more than chance explains, allowing for the number of groups compared.
    """
    members = np.array([split.group_of.get(name, -1) for name in files])
    by_file = split.column in SPEAKER_COLUMNS or not speakers
    names = [name if by_file else speakers.get(name, f"file {name}") for name in files]
    unit = np.unique(names, return_inverse=True)[1]
    given = members >= 0
    present = [g for g in range(len(split.names)) if (members == g).any() and weights[members == g].sum() > 0]

    groups = []
    for g in present:
        inside, outside = members == g, given & (members != g)
        weight, wrong = weights[inside].sum(), errors[inside].sum()
        rate = float(wrong / weight)
        own = np.where(inside, errors - rate * weights, 0) / weight
        units = len(np.unique(unit[inside]))
        floor = _least_variance(wrong, weight)
        low = high = None
        if units > 1:
            reach = stats.t.ppf((1 + _CONFIDENCE) / 2, units - 1) * math.sqrt(_variance(own[inside], unit[inside], floor))
            low, high = max(0.0, rate - reach), min(1.0, rate + reach)

        verdict = "unclear"
        others = weights[outside].sum()
        other_units = len(np.unique(unit[outside]))
        if units < 2 or other_units < 2:
            verdict = "too_few"
        elif others > 0:
            other_rate = float(errors[outside].sum() / others)
            influence = own - np.where(outside, errors - other_rate * weights, 0) / others
            spread = math.sqrt(_variance(influence[given], unit[given], floor + _least_variance(errors[outside].sum(), others)))
            chance = 2 * stats.t.sf(abs(rate - other_rate) / spread, min(units, other_units) - 1)
            if chance < (1 - _CONFIDENCE) / len(present):
                verdict = "worse" if rate > other_rate else "better"
        groups.append({"name": split.names[g], "files": int(inside.sum()), "speakers": None if by_file else units,
                       "error_rate": rate, "low": low, "high": high, "verdict": verdict, "index": g})
    if not split.is_ordered:
        groups.sort(key=lambda group: (-group["error_rate"], group["name"]))
    place = {group.pop("index"): i for i, group in enumerate(groups)}
    return {"column": split.column, "groups": groups, "error_rate": float(errors[given].sum() / max(1, weights[given].sum())), "members": [place.get(int(g), -1) for g in members]}


def group_results(transcription: bool, files: List[dict], rows: List[dict]) -> List[dict]:
    """`files`: as in the results of evaluate(). Splits with fewer than two groups so far are left out."""
    if not files:
        return []
    if transcription:
        weights = np.array([f["words"] for f in files], dtype=float)
        errors = np.minimum(weights, [f["wrong_words"] + f["missing_words"] + f["extra_words"] for f in files])
    else:
        errors = np.array([not f["correct"] for f in files], dtype=float)
        weights = np.ones(len(files))
    names, speakers = [f["filename"] for f in files], speakers_of(rows)
    results = [compare(split, names, errors, weights, speakers) for split in splits(rows)
               if transcription or split.column != "emotion"]   # per emotion: see the confusion matrix
    return [result for result in results if len(result["groups"]) > 1]
