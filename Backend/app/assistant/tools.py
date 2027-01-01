"""
What the assistant can look up. Everything here only reads, and goes through the same functions as
the page does, so it can't see more than the person who asks: their session decides.

Numbers are given the way people read them (73.1%), as the assistant copies them into its answer.
"""
import ast
import asyncio
import math
import operator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Literal, Optional

import numpy as np
import pandas as pd
from fastapi import HTTPException, Request
from pydantic import BaseModel, Field, ValidationError
from scipy import stats

from app.api.common import audio_path_or_404, get_session_id
from app.api.routes import emotions, evaluation, probe, saliency, transcripts, voices
from app.api.schemas import (
    AudioRequest, ClipReference, DetailedEmotionRequest, ProbeRequest, RobustnessRequest, SaliencyRequest, VoiceComparisonRequest,
)
from app.assistant import guide
from app.assistant.charts import query_table
from app.services import predictions
from app.services.dataset_service import installed_datasets, load_metadata, resolve_file
from app.services.groups import NOT_GIVEN, SPEAKER_COLUMNS, speakers_of, _variance
from app.services.model_registry import TRANSCRIPTION, all_models, get_model

SELECTED = "selected"


@dataclass
class Context:
    """The person who asks, and what they have on screen"""
    request: Request
    model: Optional[str] = None
    dataset: Optional[str] = None
    file: Optional[str] = None                             # name of the selected clip
    uploads: dict[str, str] = field(default_factory=dict)  # name -> path, of uploaded clips
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)


class ToolError(Exception):
    """With a message that helps the assistant to do better, or to explain"""


@dataclass(frozen=True)
class Tool:
    name: str
    about: str
    arguments: type[BaseModel]
    run: Callable[[Context, Any], Awaitable[dict]]
    title: Callable[[Any], str]


TOOLS: dict[str, Tool] = {}


def tool(name: str, title: Callable[[Any], str]):
    def add(run):
        TOOLS[name] = Tool(name, " ".join(run.__doc__.split()), run.__annotations__["wanted"], run, title)
        return run
    return add


def percent(share: Optional[float]) -> Optional[str]:
    return None if share is None else f"{share * 100:.1f}%"


def _title(model: str) -> str:
    try:
        return get_model(model).label
    except ValueError:
        return model


def _label(dataset: str) -> str:
    return next((d["label"] for d in installed_datasets() if d["id"] == dataset), dataset.removeprefix("custom:"))


def known_about_speakers(dataset: str) -> list[str]:
    """What a built-in dataset says about the people in it"""
    rows = load_metadata(dataset)
    return [column for column in ("speaker", "gender", "age", "accent", "first_language")
            if any(str(row.get(column) or "").strip().lower() not in NOT_GIVEN for row in rows)]


# --- Arguments ---

class OnDataset(BaseModel):
    model: str = Field(description="Id of the model, such as wavlm")
    dataset: str = Field(description="Id of the dataset, such as crema-d")


class ForGroups(OnDataset):
    column: Optional[str] = Field(None, description="Only this column, such as gender, accent, speaker or duration")


class ModelsOfAKind(BaseModel):
    kind: Literal["transcription", "emotion"] = Field(description="transcription: models that write down speech. emotion: models that name emotions")


class TwoModels(BaseModel):
    first_model: str
    second_model: str
    dataset: str


class Files(OnDataset):
    which: Literal["all", "wrong", "right"] = "all"
    label: Optional[str] = Field(None, description="Emotion models: only clips that really have this emotion, by the dataset's label")
    predicted: Optional[str] = Field(None, description="Emotion models: only clips that the model took for this emotion")
    column: Optional[str] = Field(None, description="Only clips of one group of speakers: the dataset's column, such as gender")
    value: Optional[str] = Field(None, description="With column: the group, such as female")
    contains: Optional[str] = Field(None, description="Only clips in which exactly this word is said or predicted")
    order: Literal["worst_first", "best_first"] = "worst_first"
    count: int = Field(8, ge=1, le=20, description="How many to list. The number of all that match is always given")


class OneClip(BaseModel):
    file: str = Field(SELECTED, description="File name of the clip, or 'selected' for the one on screen")
    dataset: Optional[str] = Field(None, description="Dataset of the file, if it isn't the one on screen")


class OneClipAndModel(OneClip):
    model: str = Field(description="Id of the model, such as whisper-base")


class Explained(OneClipAndModel):
    word: Optional[int] = Field(None, ge=1, description="Whisper models: number of the word to explain, the first is 1. Leave it out for everything")
    method: Optional[str] = Field(None, description="Leave it out for the usual one")


class Changed(OneClipAndModel):
    change: Literal["noise", "pitch", "speed"]


class TwoClips(BaseModel):
    first_file: str = Field(SELECTED, description="File name, or 'selected'")
    second_file: str
    first_dataset: Optional[str] = None
    second_dataset: Optional[str] = None


class Calculation(BaseModel):
    expression: str = Field(max_length=300, description="Such as (73.1 - 41.0) / 41.0 * 100, or mean(3, 5, 8). Numbers only, no % signs")


class Condition(BaseModel):
    column: str
    comparison: Literal["is", "is_not", "contains", "above", "below"]
    value: str


class TableQuestion(BaseModel):
    table: str = Field(description="Name of the attached chart")
    conditions: list[Condition] = Field([], description="Rows have to meet all of them")
    measure: Literal["count", "mean", "median", "min", "max", "sum"] = "count"
    column: Optional[str] = Field(None, description="Column with the numbers, for everything but count")
    by: Optional[str] = Field(None, description="Give the result for each value of this column")


class Missing(BaseModel):
    what: str = Field(max_length=100, description="Name of the model or dataset")


class GuideQuestion(BaseModel):
    topic: str = Field(max_length=200, description="What to look for, in a few words")


# --- Helpers ---

async def _evaluate(context: Context, model: str, dataset: str) -> dict:
    result = await evaluation.evaluate_dataset(context.request, model, dataset)
    if not result["labelled_files"]:
        raise ToolError(f"{_label(dataset)} has no {'transcripts' if result['task'] == TRANSCRIPTION else 'emotion labels'} to compare "
                        f"{_title(model)} with. Choose a dataset or a model for the other task.")
    if not result["files"]:
        raise ToolError(f"{_title(model)} hasn't predicted any file of {_label(dataset)} yet. The person can choose both in the menus at the "
                        "top; ECHO then works through the files by itself.")
    return result


def _basis(result: dict) -> dict:
    done, all_ = result["predicted_files"], result["labelled_files"]
    basis = {"model": _title(result["model"]), "dataset": _label(result["dataset"]), "files_with_results": done, "files_with_labels": all_}
    # Or the one on screen gets called the only or the best one
    if others := [m.label for m in all_models().values() if m.task == result["task"] and m.id != result["model"]]:
        basis["other_models_that_do_the_same_and_are_not_part_of_this"] = others
    if done < all_:
        basis["caution"] = f"Only {done} of {all_} files are predicted so far, so the results can still change."
    if result["dataset_in_training"]:
        basis["caution_training"] = "The model was trained on this dataset. Expect it to be worse than this on new recordings."
    return basis


def _file(result: dict, row: dict) -> dict:
    if result["task"] == TRANSCRIPTION:
        return {"file": row["filename"], "word_error_rate": percent(row["word_error_rate"]), "reference": row["reference"][:300],
                "predicted": row["predicted"].strip()[:300]}
    return {"file": row["filename"], "label": row["reference"], "predicted": row["predicted"], "correct": row["correct"],
            "confidence": percent(row["confidence"])}


def _clip(context: Context, file: Optional[str], dataset: Optional[str]) -> dict:
    """What the requests of the page call a clip: an upload, or a file of a dataset"""
    name = context.file if file in (None, "", SELECTED) else file
    if not name:
        raise ToolError("No clip is selected. The person can click one in the list of files.")
    if name in context.uploads and dataset in (None, context.dataset):
        return {"file_path": context.uploads[name]}
    dataset = dataset or context.dataset
    if not dataset or dataset == "custom":
        raise ToolError(f"There is no clip {name} among the uploads. Give the dataset it belongs to.")
    return {"dataset": dataset, "dataset_file": Path(name).name}


def _name(clip: dict) -> dict:
    return {"file": clip["dataset_file"], "dataset": clip["dataset"]} if "dataset" in clip else {"file": "the uploaded clip"}


def _seconds(start: float, end: float) -> str:
    return f"{start:.2f}–{end:.2f} s"


# --- Tools ---

@tool("dataset_results", lambda w: f"Results of {_title(w.model)} on {_label(w.dataset)}")
async def dataset_results(context: Context, wanted: OnDataset) -> dict:
    """How well a model does on a whole dataset: accuracy per emotion and the usual mix-ups, or word error rates of
    transcripts and the numbers of wrong, missing and invented words. Start here for any question about how good a model is, or how good it would be on other recordings."""
    result = await _evaluate(context, wanted.model, wanted.dataset)
    scores, about = result["scores"], _basis(result)
    if result["task"] == TRANSCRIPTION:
        return {**about, "word_error_rate": percent(scores["word_error_rate"]),
                "median_word_error_rate_per_file": percent(scores["median_word_error_rate"]),
                "files_without_any_mistake": percent(scores["exact_match_rate"]),
                "files_with_mistakes": sum(f["word_error_rate"] > 0 for f in result["files"]),
                "words_in_references": scores["words"], "mistakes_most_common_first": dict(sorted(
                    {"wrong words": scores["wrong_words"], "missing words": scores["missing_words"],
                     "extra words that nobody said": scores["extra_words"]}.items(), key=lambda kind: -kind[1])),
                "worst_files": [_file(result, f) for f in result["files"][:4]]}
    labels, usual = scores["labels"], scores["most_common_share"]
    # Small models judge numbers badly, so the comparisons are made for them
    too_sure = (scores["mean_confidence"] - scores["accuracy"]) * 100
    mixed = sorted(((n, said, meant) for meant, row in zip(labels, scores["confusion"]) for said, n in zip(labels, row)
                    if n and said != meant), reverse=True)
    right = sum(f["correct"] for f in result["files"])
    return {**about, "accuracy": percent(scores["accuracy"]), "files_right": right, "files_wrong": len(result["files"]) - right, "accuracy_averaged_over_emotions": percent(scores["balanced_accuracy"]),
            "accuracy_of_always_guessing_the_most_common_emotion": f"{percent(usual)}; the model is right {scores['accuracy'] / usual:.1f} times as often",
            "average_confidence": f"{percent(scores['mean_confidence'])}, {abs(too_sure):.1f} points {'above' if too_sure > 0 else 'below'} the accuracy: "
                                  + ("too sure of itself" if too_sure > 5 else "less sure than it could be" if too_sure < -5 else "about right on average"),
            # Apart from each other: next to each other, small models mix them up
            "accuracy_for_clips_of_each_emotion": {c["label"]: f"{percent(c['recall'])} of {c['files']} files" for c in scores["per_class"]},
            "something_else_precision_how_often_the_model_is_right_when_it_answers": {c["label"]: percent(c["precision"]) for c in scores["per_class"]},
            "most_common_mistakes": [f"{n} {meant} files predicted as {said}" for n, said, meant in mixed[:8]],
            **({"files_left_out": f"{result['unknown_labels']} files have an emotion the model doesn't know"} if result["unknown_labels"] else {})}


def _given(rows: dict[str, dict], files: list[dict], column: str) -> dict:
    """How many files a column of the dataset says something about. The length is known of all."""
    if column == "duration":
        return {}
    known = sum(any(key.lower() == column and str(value or "").strip().lower() not in NOT_GIVEN for key, value in rows.get(f["filename"], {}).items())
                for f in files)
    name = column.replace("_", " ")
    return {f"files_that_say_the_{name}": known, f"files_that_don't_say_the_{name}": len(files) - known}


_VERDICTS = {"worse": "clearly worse than the others", "better": "clearly better than the others",
             "unclear": "can't be told from these files: not clearly different, as chance can explain it", "too_few": "too few speakers to tell"}


def _in_short(groups: list[dict]) -> str:
    """The small model takes "not clearly different" for "the same", so it gets the conclusion"""
    clear = [f"{g['name']} is {_VERDICTS[g['verdict']]}" for g in groups if g["verdict"] in ("worse", "better")]
    return "; ".join(clear[:8]) if clear else "These files can't tell whether it is worse for some groups than for others. That is neither a yes nor a no."


@tool("group_results", lambda w: f"{_title(w.model)} on {_label(w.dataset)} by {(w.column or 'group').replace('_', ' ')}")
async def group_results_tool(context: Context, wanted: ForGroups) -> dict:
    """Whether a model does better or worse for some people or recordings: results by gender, accent, age, speaker, clip
    length and other columns, with ranges and a test whether chance explains the difference. Also for how many clips there
    are of each group."""
    result = await _evaluate(context, wanted.model, wanted.dataset)
    grouped = result["grouped"]
    if not grouped:
        raise ToolError("This dataset says nothing about its files that they could be grouped by, or too few files are predicted.")
    names = [split["column"] for split in grouped]
    transcription = result["task"] == TRANSCRIPTION
    if wanted.column:
        column = wanted.column.strip().lower().replace(" ", "_")
        column = {"clip_length": "duration", "length": "duration"}.get(column, column)
        if column == "speaker" and column not in names:
            column = next((c for c in SPEAKER_COLUMNS if c in names), column)
        grouped = [split for split in grouped if split["column"] == column]
        if not grouped:
            raise ToolError(f"The results can't be split by {wanted.column}. Possible: {', '.join(names)}")
    rows = {Path(row.get("filename") or "").name: row for row in load_metadata(wanted.dataset, get_session_id(context.request))}
    shown = []
    for split in grouped:
        groups = []
        for group in split["groups"]:
            rate, low, high = group["error_rate"], group["low"], group["high"]
            if not transcription:
                rate, low, high = 1 - rate, None if high is None else 1 - high, None if low is None else 1 - low
            groups.append({"group": group["name"], "files": group["files"], "share_of_files": percent(group["files"] / len(result["files"])), **({"speakers": group["speakers"]} if group["speakers"] else {}),
                           "word_error_rate" if transcription else "accuracy": percent(rate),
                           **({"range": f"{percent(low)} to {percent(high)}"} if low is not None else {}),
                           "verdict": _VERDICTS[group["verdict"]]})
        most = 15 if wanted.column else 4
        if len(groups) > most:
            clear = [g for g, raw in zip(groups, split["groups"]) if raw["verdict"] in ("worse", "better")]
            groups = (clear + [g for g in groups if g not in clear])[:most]
        shown.append({"split_by": "clip length" if split["column"] == "duration" else split["column"], "number_of_groups": len(split["groups"]),
                      "in_short": _in_short(split["groups"]),
                      **_given(rows, result["files"], split["column"]),
                      "groups": groups})
    # Or one of the groups gets taken for all of them
    measure = "word_error_rate" if transcription else "accuracy"
    return {**_basis(result), f"overall_{measure}_of_all_files": percent(result["scores"][measure]), "splits": shown, "note": "A clear difference doesn't tell its cause. In transcripts, a file counts at "
            "most as many errors as it has words, so these rates can be lower than the overall one." if transcription else
            "A clear difference doesn't tell its cause."}


@dataclass(frozen=True)
class Paired:
    """Two models on the files that both have predicted"""
    pairs: list[tuple[dict, dict]]
    mistakes: tuple[np.ndarray, np.ndarray]
    rates: tuple[float, float]   # word error rate or accuracy
    first_is_better: bool
    is_clear: bool               # chance is an unlikely explanation for the difference


def _mistakes(file: dict) -> float:
    return file["wrong_words"] + file["missing_words"] + file["extra_words"] if "word_error_rate" in file else float(not file["correct"])


def _pair(a: dict, b: dict, rows: list[dict]) -> Optional[Paired]:
    transcription = a["task"] == TRANSCRIPTION
    others = {f["filename"]: f for f in b["files"]}
    pairs = [(f, others[f["filename"]]) for f in a["files"] if f["filename"] in others]
    if not pairs:
        return None
    first, second = (np.array([_mistakes(pair[side]) for pair in pairs], dtype=float) for side in (0, 1))
    weights = np.array([f["words"] for f, _ in pairs], dtype=float) if transcription else np.ones(len(pairs))
    speakers = speakers_of(rows)
    unit = np.unique([speakers.get(f["filename"], f"file {f['filename']}") for f, _ in pairs], return_inverse=True)[1]
    # In the test a file has at most as many errors as words, as in groups.py
    difference = np.minimum(first, weights) - np.minimum(second, weights) if transcription else first - second
    gap = difference.sum() / weights.sum()
    units = len(np.unique(unit))
    chance = 1.0
    if units > 1 and difference.any():
        spread = math.sqrt(_variance((difference - gap * weights) / weights.sum(), unit, 0))
        chance = 2 * stats.t.sf(abs(gap) / spread, units - 1) if spread else 0.0
    rates = [abs((0 if transcription else 1) - side.sum() / weights.sum()) for side in (first, second)]
    return Paired(pairs, (first, second), (rates[0], rates[1]), bool(gap < 0), bool(chance < 0.05))


@tool("compare_models", lambda w: f"{_title(w.first_model)} and {_title(w.second_model)} on {_label(w.dataset)}")
async def compare_models(context: Context, wanted: TwoModels) -> dict:
    """Which of two models of the same kind is better on a dataset: both on exactly the same files, with a test whether
    chance explains the difference. Works on every dataset, whatever the models were trained on. Use this rather than two
    calls of dataset_results."""
    if get_model(wanted.first_model).task != get_model(wanted.second_model).task:
        raise ToolError("One of them writes down speech and the other names emotions, so they can't be compared on any dataset.")
    a = await _evaluate(context, wanted.first_model, wanted.dataset)
    b = await _evaluate(context, wanted.second_model, wanted.dataset)
    found = _pair(a, b, load_metadata(wanted.dataset, get_session_id(context.request)))
    if found is None:
        raise ToolError("There is no file that both models have predicted.")
    one, two = _title(wanted.first_model), _title(wanted.second_model)
    name = "word_error_rate" if a["task"] == TRANSCRIPTION else "accuracy"
    first, second = found.mistakes
    differing = sorted((p for p, x, y in zip(found.pairs, first, second) if x != y), key=lambda p: -abs(_mistakes(p[0]) - _mistakes(p[1])))
    return {"dataset": _label(wanted.dataset), "files_both_predicted": len(found.pairs), one: {name: percent(found.rates[0])}, two: {name: percent(found.rates[1])},
            f"files where {one} made fewer mistakes": int((first < second).sum()),
            f"files where {two} made fewer mistakes": int((second < first).sum()),
            "files where both did equally well": int((first == second).sum()),
            "difference_in_percentage_points": f"{abs(found.rates[0] - found.rates[1]) * 100:.1f}",
            "verdict": f"{one if found.first_is_better else two} is clearly better: chance is an unlikely explanation" if found.is_clear
                       else "no clear difference: chance can explain it",
            **({"caution_training": f"Trained on this dataset, which makes its result too good: {', '.join(trained)}"}
               if (trained := [_title(r["model"]) for r in (a, b) if r["dataset_in_training"]]) else {}),
            "examples": [{"file": x["filename"], "reference": x["reference"][:200], one: x["predicted"].strip()[:200], two: y["predicted"].strip()[:200]} for x, y in differing[:4]]}


_ENOUGH_FILES = 20


def _models_for(kind: str) -> list:
    return [m for m in all_models().values() if (m.task == TRANSCRIPTION) == (kind == "transcription")]


@tool("best_model", lambda w: f"{' and '.join(m.label for m in _models_for(w.kind))} on all datasets")
async def best_model(context: Context, wanted: ModelsOfAKind) -> dict:
    """Compares all models of one kind on every dataset with results. Use it whenever someone asks which model is the best,
    which one to use, or for an overview of the models, without naming exactly two of them."""
    transcription = wanted.kind == "transcription"
    models = _models_for(wanted.kind)
    own = get_model(context.model) if context.model and context.model not in all_models() else None
    if own and (own.task == TRANSCRIPTION) == transcription:
        models.append(own)

    def rate(files: list[dict]) -> float:
        mistakes = sum(map(_mistakes, files))
        return mistakes / sum(f["words"] for f in files) if transcription else 1 - mistakes / len(files)

    results = []
    for dataset in installed_datasets():
        if dataset["emotions"] == transcription:
            continue
        found = [r for m in models if len((r := await evaluation.evaluate_dataset(context.request, m.id, dataset["id"]))["files"]) >= _ENOUGH_FILES]
        common = set.intersection(*({f["filename"] for f in r["files"]} for r in found)) if len(found) > 1 else set()
        if len(common) < _ENOUGH_FILES:
            continue
        found = [{**r, "files": [f for f in r["files"] if f["filename"] in common]} for r in found]
        found.sort(key=lambda r: rate(r["files"]) * (1 if transcription else -1))
        rows, best = load_metadata(dataset["id"]), found[0]
        is_clear = all(pair.is_clear and pair.first_is_better for r in found[1:] if (pair := _pair(best, r, rows)))
        trained = [_title(r["model"]) for r in found if r["dataset_in_training"]]
        results.append({
            "dataset": dataset["label"], "files": len(common), "measure": "word error rate, lower is better" if transcription else "accuracy, higher is better",
            **{_title(r["model"]): percent(rate(r["files"])) for r in found},
            "clearly_best": _title(best["model"]) if is_clear else "none: chance can explain the difference",
            "is_a_fair_comparison": f"no: this dataset was used to train {', '.join(trained)}" if trained else "yes"})
    fair = [r for r in results if r["is_a_fair_comparison"] == "yes"]
    winners = {r["clearly_best"] for r in fair}
    compared = f"{len(fair)} dataset{'' if len(fair) == 1 else 's'} ({', '.join(r['dataset'] for r in fair)})"
    if not fair:
        verdict = "These results can't tell which one is best on new recordings: " + (
            "each dataset with results for several models was used to train one of them." if results else "no dataset has results for several models yet.")
    elif len(winners) == 1 and not (winner := next(iter(winners))).startswith("none"):
        verdict = f"{winner} is clearly the best on {compared}."
    else:
        verdict = f"No model is clearly the best on all of {compared}."
    about = [] if transcription else guide.look_up("emotion models new recordings average accuracy WavLM Wav2Vec2", 1)
    return {"all_models_of_this_kind": [m.label for m in models], "verdict": verdict, "results": results,
            "note": "Datasets where fewer than two models have enough results are left out. More results come by choosing a dataset and each model in the menus.",
            **({"from_the_guide": about[0]["text"]} if about else {})}


def _which_files(wanted: Files) -> str:
    return ", ".join(filter(None, [
        f"labelled {wanted.label}" if wanted.label else "", f"taken for {wanted.predicted}" if wanted.predicted else "",
        "" if wanted.which == "all" else f"predicted {'wrongly' if wanted.which == 'wrong' else 'without mistakes'}",
        f"{wanted.column} {wanted.value}" if wanted.column else "", f"with the text “{wanted.contains}”" if wanted.contains else ""])) or "all"


@tool("find_files", lambda w: f"{_title(w.model)} on {_label(w.dataset)}, files: {_which_files(w)}")
async def find_files(context: Context, wanted: Files) -> dict:
    """Counts and lists clips of a dataset by what a model made of them, for instance angry clips that were predicted as
    happy, the worst transcripts, or the mistakes for women. Use it for every question of how many files, and with contains
    for what is said in them. For how many words were wrong, missing or invented, use dataset_results."""
    result = await _evaluate(context, wanted.model, wanted.dataset)
    transcription = result["task"] == TRANSCRIPTION
    rows = result["files"]
    if wanted.column:
        column = wanted.column.strip().lower()
        about = {Path(row.get("filename") or "").name: row for row in load_metadata(wanted.dataset, get_session_id(context.request))}
        values = {str(row.get(column) or "").strip() for row in about.values()} - {""}
        if not values:
            columns = sorted({c for row in about.values() for c in row})
            raise ToolError(f"The dataset has no column {wanted.column}. It has: {', '.join(columns)}")
        value = str(wanted.value or "").strip().casefold()
        if value not in {v.casefold() for v in values}:
            said = sum(value in f"{f['reference']} {f['predicted']}".casefold() for f in rows) if transcription and value else 0
            raise ToolError(f"No clip has {wanted.value} in {wanted.column}. Some that exist: {', '.join(sorted(values)[:30])}."
                            + (f" But “{wanted.value}” is said or predicted in {said} files: look them up with contains, without column and value." if said else ""))
        rows = [f for f in rows if str(about.get(f["filename"], {}).get(column) or "").strip().casefold() == value]
    if (wanted.label or wanted.predicted) and transcription:
        raise ToolError("label and predicted are for emotion models. For transcripts use contains.")
    compared = len(rows)
    for key, value in (("reference", wanted.label), ("predicted", wanted.predicted)):
        if value:
            known = result["scores"]["labels"]
            if value.strip().lower() not in known:
                raise ToolError(f"There is no emotion {value} here. The emotions are: {', '.join(known)}")
            rows = [f for f in rows if f[key] == value.strip().lower()]
            if key == "reference" or not wanted.label:   # of the sad clips, the share taken for angry
                compared = len(rows)

    def is_right(f: dict) -> bool:
        return f["word_error_rate"] == 0 if transcription else f["correct"]

    if wanted.which != "all":
        rows = [f for f in rows if is_right(f) == (wanted.which == "right")]
    if wanted.contains:
        text = wanted.contains.casefold()
        rows = [f for f in rows if text in f["reference"].casefold() or text in f["predicted"].casefold()]
    if wanted.order == "best_first":
        rows = rows[::-1]
    return {**_basis(result), "counted": f"files: {_which_files(wanted)}", "files_that_match": len(rows),
            **({"they_are": f"{percent(len(rows) / compared)} of {compared} files" + (" of that emotion or group" if compared < len(result["files"]) else "")}
               if len(rows) < compared else {}),   # "100% of 79 files" was taken for the share that is right
            **({"the_model_was_right_on": f"{sum(map(is_right, rows))} of them, {percent(sum(map(is_right, rows)) / len(rows))}"} if wanted.which == "all" and rows else {}),
            **({"order": f"Those with the most mistakes come first, so the list isn't typical: {sum(map(is_right, rows))} of these {len(rows)} files have no mistake."}
               if wanted.which == "all" and wanted.order == "worst_first" and len(rows) > wanted.count else {}),
            "why_files_go_wrong": "ECHO doesn't know. Say so, and say how they go wrong instead: compare what is correct with what was predicted in the files below. "
                                  "To look for a cause, the person can click a file, listen to it, and open the tabs Saliency and Robustness.",
            "files": [_file(result, f) for f in rows[:wanted.count]]}


_MOST_PROBED = 2000


@tool("layer_results", lambda w: f"Layers of {_title(w.model)} on {_label(w.dataset)}")
async def layer_results(context: Context, wanted: OnDataset) -> dict:
    """What each layer of a model knows about the clips, as in the tab Layers: how well emotion, speaker, gender, accent,
    length or loudness can be read from it, and in which layer best. Only for questions about layers: what a model is good or bad
    at is in dataset_results."""
    sid = get_session_id(context.request)

    def computed() -> list[str]:
        names = [Path(row["filename"]).name for row in load_metadata(wanted.dataset, sid) if row.get("filename")]
        stored = predictions.known_layers(wanted.model, [resolve_file(wanted.dataset, name, sid) for name in names])
        return [name for name, layers in zip(names, stored) if layers]

    names = await asyncio.to_thread(computed)
    if len(names) < probe.MIN_FILES:
        raise ToolError(f"The layers of {_title(wanted.model)} haven't been worked out for {_label(wanted.dataset)} yet, so nothing is known about them. "
                        "The person can open the tab Layers, click Run there, and then ask again.")
    result = await probe.probe_layers(context.request, ProbeRequest(
        model=wanted.model, dataset=wanted.dataset, files=names[::math.ceil(len(names) / _MOST_PROBED)]))
    found = []
    for prop in result["properties"]:
        scores = [layer["score"] for layer in prop["layers"]]
        best = max(range(len(scores)), key=scores.__getitem__)
        about = {"property": prop["name"].replace("_", " "), "clips": prop["files"]}
        if scores[best] <= prop["chance"]:
            found.append({**about, "best_layer": "none: no layer is better than chance"})
            continue
        low, high = prop["layers"][best]["low"], prop["layers"][best]["high"]
        found.append({**about, "best_layer": best or "what goes into layer 1", "score_there": f"{percent(scores[best])} (range {percent(low)} to {percent(high)})",
                      "score_means": "share of right answers" if prop["values"] else "share of the differences that is explained",
                      "score_of_guessing": percent(prop["guessing"]), "score_in_the_last_layer": percent(scores[-1]),
                      **({"score_from_length_loudness_and_pitch_alone": percent(prop["from_sound"])} if prop["from_sound"] is not None else {}),
                      "scores_from_layer_1_to_the_last": " ".join(f"{max(score, 0) * 100:.0f}%" for score in scores[1:]),
                      **({} if prop["new_speakers"] else {"caution": "Tested on speakers that may also be in the training clips"} if prop["name"] not in SPEAKER_COLUMNS else {})})
    return {"model": _title(wanted.model), "dataset": _label(wanted.dataset), "clips": result["files"], "layers": result["layer_count"] - 1,
            "what_this_is": f"What a separate classifier can read from the layers. The model itself only {'writes down speech' if get_model(wanted.model).task == TRANSCRIPTION else 'names emotions'}: "
                            "how good it is at that, and at what it is best, is in dataset_results.", "properties": found,
            "note": "Neighbouring layers whose ranges overlap are about equally good. That something can be read from a layer doesn't mean that the model uses it."}


@tool("clip_result", lambda w: f"{_title(w.model)} on {'the selected clip' if w.file == SELECTED else w.file}")
async def clip_result(context: Context, wanted: OneClipAndModel) -> dict:
    """What a model makes of one clip: the transcript compared with the reference word by word, or the probabilities of all
    emotions."""
    clip = _clip(context, wanted.file, wanted.dataset)
    if get_model(wanted.model).task == TRANSCRIPTION:
        result = await transcripts.get_whisper_accuracy(context.request, AudioRequest(model=wanted.model, **clip))
        changes = [{"kind": step["kind"], "reference": step["reference"], "predicted": step["predicted"]}
                   for step in result["diff"] or [] if step["kind"] != "equal"]
        return {**_name(clip), "model": _title(wanted.model), "transcript": result["predicted_transcript"].strip(),
                "reference": result["ground_truth"] or "none, so nothing can be said about mistakes",
                **({"word_error_rate": percent(result["word_error_rate"]), "wrong_words": result["wrong_words"], "missing_words": result["missing_words"],
                    "extra_words": result["extra_words"], "words_in_reference": result["word_count_truth"], "differences": changes[:25]}
                   if result["word_error_rate"] is not None else {})}
    result = await emotions.get_wav2vec2_detailed_prediction(
        context.request, DetailedEmotionRequest(model=wanted.model, include_attention=False, **clip))
    ranked = sorted(result["probabilities"].items(), key=lambda item: -item[1])
    return {**_name(clip), "model": _title(wanted.model), "predicted": result["predicted_emotion"],
            "probabilities": {emotion: percent(p) for emotion, p in ranked},
            "label_of_the_dataset": result["ground_truth_emotion"] or "none", "correct": result["is_correct"],
            **({"note": "The model has no class for this label, so it can't be right."} if result["ground_truth_known_to_model"] is False else {}),
            **({"caution_training": "The model was trained on this dataset, so this doesn't show how it does on new recordings."} if result["dataset_in_training"] else {}),
            "how_far_to_trust_the_probabilities": "They match how often the model is right on new speech." if result["calibrated"]
            else "They aren't calibrated: a high one doesn't mean that the model is usually right."}


@tool("clip_explanation", lambda w: f"Saliency of {_title(w.model)} for {'the selected clip' if w.file == SELECTED else w.file}")
async def clip_explanation(context: Context, wanted: Explained) -> dict:
    """Why a model gave its output for one clip: the moments of the audio it is based on (saliency), and a test whether that
    explanation holds. Can take half a minute."""
    clip = _clip(context, wanted.file, wanted.dataset)
    asked = SaliencyRequest(model=wanted.model, word_index=wanted.word - 1 if wanted.word else None,
                            **({"method": wanted.method} if wanted.method else {}), **clip)
    found = await saliency.generate_saliency_endpoint(context.request, asked)
    check = await saliency.check_explanation_endpoint(context.request, asked)
    strongest = sorted(found["segments"], key=lambda s: -s["intensity"])[:6]
    verdicts = {"holds": "it holds: silencing these moments hurts the output much more than silencing random ones",
                "weak": "it holds only weakly: these moments matter just a little more than random ones",
                "fails": "it fails: silencing these moments hurts no more than silencing random ones, so don't rely on it",
                "unclear": "unclear: silencing parts changes too little to tell"}
    return {**_name(clip), "model": _title(wanted.model), "explains": found["target"], "method": found["method"],
            "clip_length": f"{found['total_duration']:.1f} s",
            "most_important_moments": [{"time": _seconds(s["start_time"], s["end_time"]), **({"word": s["word"]} if s.get("word") else {}),
                                        "importance_compared_with_the_strongest": percent(s["intensity"])} for s in strongest if s["intensity"] > 0],
            "test_of_the_explanation": verdicts[check["verdict"]],
            "average_loss_when_silencing_important_moments": percent(check["important_drop"]),
            "average_loss_when_silencing_random_moments": percent(check["random_drop"]),
            f"output_without_the_most_important_{check['shown_at'] * 100:.0f}%": check["after"]}


@tool("clip_robustness", lambda w: f"{_title(w.model)} with changed {w.change}")
async def clip_robustness(context: Context, wanted: Changed) -> dict:
    """What a model makes of one clip as it gets noisier, higher or lower, faster or slower, step by step."""
    clip = _clip(context, wanted.file, wanted.dataset)
    result = await evaluation.robustness_curve(context.request, RobustnessRequest(model=wanted.model, kind=wanted.change, **clip))
    levels = [p["level"] for p in result["points"] if p["level"] is not None]

    def describe(level: float) -> str:
        if wanted.change == "noise":
            place = "strongest" if level == min(levels) else "weakest" if level == max(levels) else "medium"
            return f"{place} noise, {abs(level):g} dB {'louder' if level < 0 else 'quieter'} than the clip"
        return f"{level:+g} semitones" if wanted.change == "pitch" else f"{level:g} times as fast"

    steps = [{"change": "none" if p["level"] is None else describe(p["level"]), "prediction": p["prediction"].strip()[:200],
              **({"word_error_rate": percent(p["word_error_rate"])} if p.get("word_error_rate") is not None else {}),
              **({"correct": p["correct"], "probability_of_the_reference": percent(p["probability"])} if p.get("probability") is not None else {})}
             for p in result["points"]]
    return {**_name(clip), "model": _title(wanted.model), "compared_with": result["reference"],
            "that_is": "the dataset's reference" if result["reference_is_label"] else "the prediction for the unchanged clip, as there is no reference",
            "steps": steps}


_SOUND = {"duration": "length in seconds", "tempo": "tempo (beats per minute)", "rms_energy_mean": "average loudness (0 to 1)",
          "rms_energy_max": "highest loudness (0 to 1)", "spectral_centroid_mean": "brightness (spectral centroid, Hz)",
          "spectral_rolloff_mean": "85% of the energy lies below (Hz)", "zero_crossing_rate_mean": "zero crossing rate"}


@tool("clip_sound", lambda w: f"Sound of {'the selected clip' if w.file == SELECTED else w.file}")
async def clip_sound(context: Context, wanted: OneClip) -> dict:
    """What is known about one clip besides predictions: its row in the dataset (speaker, gender, accent, ...), length,
    loudness and brightness."""
    clip = _clip(context, wanted.file, wanted.dataset)
    path = audio_path_or_404(context.request, clip.get("file_path"), clip.get("dataset"), clip.get("dataset_file"))
    features = await predictions.audio_features(path)
    rows = load_metadata(clip["dataset"], get_session_id(context.request)) if "dataset" in clip else []
    row = next((r for r in rows if Path(r.get("filename") or "").name == path.name), {})
    return {**_name(clip), "in_the_dataset": {k: v for k, v in row.items() if v not in (None, "") and k != "filename"},
            "sound": {label: round(float(features[key]), 4) for key, label in _SOUND.items() if key in features}}


@tool("compare_voices", lambda w: "Whether two clips are of the same person")
async def compare_voices(context: Context, wanted: TwoClips) -> dict:
    """How likely two clips are of the same speaker."""
    first, second = _clip(context, wanted.first_file, wanted.first_dataset), _clip(context, wanted.second_file, wanted.second_dataset)
    result = await voices.compare_voices(context.request, VoiceComparisonRequest(first=ClipReference(**first), second=ClipReference(**second)))
    return {"first": _name(first), "second": _name(second), "probability_of_the_same_person": percent(result["probability"]),
            "verdict": {"same": "probably the same person", "different": "probably different people", "unclear": "can't be decided"}[result["verdict"]],
            "seconds_of_speech": [round(s, 1) for s in result["seconds"]],
            "note": "Holds if both were equally likely beforehand. Short clips, strong emotions and noise make one person sound like two."}


@tool("table_question", lambda w: f"Rows of {w.table}")
async def table_question(context: Context, wanted: TableQuestion) -> dict:
    """Counts rows of the numbers behind an attached chart or list, or takes the mean, median, smallest, largest or sum of a column, for rows that meet
    conditions and per group."""
    rows = context.tables.get(wanted.table)
    if rows is None:
        raise ToolError(f"There is no attached chart {wanted.table}. Attached: {', '.join(context.tables) or 'none'}")
    return query_table(rows, [c.model_dump() for c in wanted.conditions], wanted.measure, wanted.column, wanted.by)


@tool("not_in_echo", lambda w: "Models and datasets of ECHO")
async def not_in_echo(context: Context, wanted: Missing) -> dict:
    """For every question that names a model or dataset which is in neither list. Use this one first then, not the results of
    another dataset: people can't choose what ECHO doesn't have."""
    models, datasets = all_models(), installed_datasets()
    name = wanted.what.strip().casefold()
    for id, label in [*((m.id, m.label) for m in models.values()), *((d["id"], d["label"]) for d in datasets)]:
        if name in (id.casefold(), label.casefold()):
            raise ToolError(f"ECHO has {label}. Its id is {id}.")
    return {"ECHO doesn't have": wanted.what, "so": "nothing is known about its results, and it can't be chosen in the menus",
            "models": [f"{m.label}, {'writes down speech' if m.task == TRANSCRIPTION else 'names emotions'}" for m in models.values()], "datasets": [d["label"] for d in datasets],
            "instead": "People can upload recordings of their own, and use some models from Hugging Face."}


@tool("read_guide", lambda w: "ECHO's guide")
async def read_guide(context: Context, wanted: GuideQuestion) -> dict:
    """ECHO's own documentation: what it can do and what not, how to do something in it, such as uploading audio or using an
    own model, what its tabs, charts and measures mean, and facts about its models and datasets."""
    found = guide.look_up(wanted.topic)
    if not found:
        raise ToolError("The guide says nothing about this.")
    return {"sections": found}


_OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Mod: operator.mod,
              ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCTIONS = {"abs": abs, "round": round, "min": min, "max": max, "sqrt": math.sqrt,
              "sum": lambda *values: math.fsum(values), "mean": lambda *values: math.fsum(values) / len(values)}


def _calculate(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _calculate(node.body)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_calculate(node.left), _calculate(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_calculate(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCTIONS and not node.keywords:
        return _FUNCTIONS[node.func.id](*map(_calculate, node.args))
    raise ToolError("Only numbers, + - * / %, brackets, and abs, round, min, max, sqrt, sum and mean are possible.")


@tool("calculate", lambda w: f"Calculation: {w.expression}")
async def calculate(context: Context, wanted: Calculation) -> dict:
    """Works out differences, ratios, sums and averages. Never calculate in your head."""
    try:
        result = float(_calculate(ast.parse(wanted.expression.strip(), mode="eval")))
    except (SyntaxError, ZeroDivisionError, OverflowError, TypeError, ValueError, RecursionError) as e:
        raise ToolError(f"This can't be calculated: {e}") from e
    if not math.isfinite(result):
        raise ToolError("The result is too large.")
    return {"expression": wanted.expression, "result": round(result, 4)}


# --- For the conversation ---

def _schema(node: Any, parts: Optional[dict] = None) -> Any:
    """Complete in itself, and without what only repeats the names: it would be read again with every question."""
    if isinstance(node, dict):
        parts = parts or node.get("$defs", {})
        if "$ref" in node:
            return _schema(parts[node["$ref"].rpartition("/")[2]], parts)
        if "anyOf" in node:   # an optional value
            kept = [option for option in node["anyOf"] if option.get("type") != "null"]
            if len(kept) == 1:
                node = {**{k: v for k, v in node.items() if k != "anyOf"}, **kept[0]}
        return {k: _schema(v, parts) for k, v in node.items()
                if k != "$defs" and not (k == "title" and isinstance(v, str)) and not (k == "default" and v is None)}
    return [_schema(item, parts) for item in node] if isinstance(node, list) else node


def offered(context: Context) -> list[dict]:
    """The tools that are of use for this question, as language models are told about them"""
    left_out = set() if context.tables else {"table_question"}
    if not guide.is_there():
        left_out.add("read_guide")
    return [{"type": "function", "function": {"name": t.name, "description": t.about, "parameters": _schema(t.arguments.model_json_schema())}}
            for t in TOOLS.values() if t.name not in left_out]


def understand(context: Context, name: str, arguments: dict) -> tuple[str, Any]:
    """A title for people, and the checked arguments, in which the selected clip has its name."""
    known = TOOLS.get(name)
    if known is None:
        raise ToolError(f"There is no tool {name}. The tools are: {', '.join(TOOLS)}")
    try:
        # Models like to write null, or an empty text, for what they leave out
        wanted = known.arguments.model_validate({k: v for k, v in arguments.items() if v not in (None, "")})
    except ValidationError as e:
        raise ToolError("; ".join(f"{'.'.join(map(str, error['loc']))}: {error['msg']}" for error in e.errors())) from e
    for file, dataset in (("file", "dataset"), ("first_file", "first_dataset"), ("second_file", "second_dataset")):
        if getattr(wanted, file, None) is None:
            continue
        if getattr(wanted, file) == SELECTED and context.file:
            wanted = wanted.model_copy(update={file: context.file, dataset: context.dataset})
        elif not getattr(wanted, dataset):
            wanted = wanted.model_copy(update={dataset: context.dataset})
    return known.title(wanted), wanted


async def use(context: Context, name: str, wanted: Any) -> dict:
    """The result. ToolError says what went wrong."""
    try:
        return await TOOLS[name].run(context, wanted)
    except HTTPException as e:
        raise ToolError(str(e.detail)) from e
    except ValueError as e:
        raise ToolError(str(e)) from e
