"""How well a model does on a whole dataset, from predictions that have already been made."""
from collections import Counter
from typing import Dict, List, NamedTuple, Optional

from app.services.ground_truth import GroundTruth
from app.services.metrics import transcript_metrics
from app.services.model_registry import emotion_name


class Prediction(NamedTuple):
    filename: str
    payload: Optional[dict]   # as cached by the inference routes; None if not predicted yet
    truth: GroundTruth


def evaluate_transcripts(predictions: List[Prediction]) -> dict:
    """
    Error rates over all files. The overall word error rate counts every word once (errors of
    all files / words of all references), so long clips weigh more than short ones.
    """
    files = []
    totals: Counter = Counter()
    for p in predictions:
        metrics = transcript_metrics(p.payload["prediction"], p.truth.transcript)
        if metrics["word_error_rate"] is None:
            continue
        errors = {kind: metrics[kind] for kind in ("wrong_words", "missing_words", "extra_words")}
        totals.update(errors, words=metrics["word_count_truth"], exact=int(metrics["exact_match"]))
        files.append({
            "filename": p.filename, "reference": p.truth.transcript, "predicted": p.payload["prediction"],
            "word_error_rate": metrics["word_error_rate"], "words": metrics["word_count_truth"], **errors,
        })
    files.sort(key=lambda f: (-f["word_error_rate"], f["filename"]))
    if not files:
        return {"files": []}
    errors = totals["wrong_words"] + totals["missing_words"] + totals["extra_words"]
    return {
        "word_error_rate": errors / totals["words"],
        "median_word_error_rate": sorted(f["word_error_rate"] for f in files)[len(files) // 2],
        "exact_match_rate": totals["exact"] / len(files),
        "words": totals["words"],
        **{kind: totals[kind] for kind in ("wrong_words", "missing_words", "extra_words")},
        "files": files,
    }


def evaluate_emotions(predictions: List[Prediction]) -> dict:
    """Accuracy and confusion matrix. Files whose label the model has no class for are left out."""
    if not predictions:
        return {"files": []}
    classes = list(next(p.payload["details"]["probabilities"] for p in predictions))
    files, unknown = [], 0
    for p in predictions:
        label = emotion_name(p.truth.emotion)
        if label not in classes:
            unknown += 1
            continue
        predicted = p.payload["prediction"]
        files.append({"filename": p.filename, "reference": label, "predicted": predicted,
                      "correct": predicted == label, "confidence": p.payload["details"]["confidence"],
                      "label_probability": p.payload["details"]["probabilities"][label]})
    # Wrong ones first, the most confident mistakes at the top
    files.sort(key=lambda f: (f["correct"], -f["confidence"], f["filename"]))
    if not files:
        return {"files": [], "unknown_labels": unknown}

    cells = Counter((f["reference"], f["predicted"]) for f in files)
    references = Counter(f["reference"] for f in files)
    predicted = Counter(f["predicted"] for f in files)
    present = [c for c in classes if references[c] or predicted[c]]
    per_class = [{
        "label": c,
        "files": references[c],
        "recall": cells[c, c] / references[c] if references[c] else None,
        "precision": cells[c, c] / predicted[c] if predicted[c] else None,
    } for c in present]
    recalls = [c["recall"] for c in per_class if c["recall"] is not None]
    return {
        "accuracy": sum(f["correct"] for f in files) / len(files),
        # Average over the emotions, so a common emotion doesn't count more than a rare one
        "balanced_accuracy": sum(recalls) / len(recalls),
        "mean_confidence": sum(f["confidence"] for f in files) / len(files),
        "most_common_share": max(references.values()) / len(files),
        "unknown_labels": unknown,
        "labels": present,
        "confusion": [[cells[row, column] for column in present] for row in present],
        "per_class": per_class,
        "files": files,
    }


def evaluate(transcription: bool, payloads: Dict[str, Optional[dict]], truths: Dict[str, GroundTruth]) -> dict:
    """`payloads`: cached prediction per file name, None where there is none yet."""
    evaluate_task = evaluate_transcripts if transcription else evaluate_emotions
    labelled = [Prediction(name, payload, truths.get(name, GroundTruth())) for name, payload in payloads.items()]
    labelled = [p for p in labelled if (p.truth.transcript if transcription else p.truth.emotion)]
    done = [p for p in labelled if p.payload is not None]
    return {
        "total_files": len(payloads),
        "labelled_files": len(labelled),
        "predicted_files": len(done),
        **evaluate_task(done),
    }
