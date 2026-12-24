"""How good a model is: on a whole dataset, and as the audio gets worse."""
import asyncio
import logging

from fastapi import APIRouter, HTTPException, Request

from app.api.common import audio_path_or_404, failures_as_http, get_session_id, model_or_400
from app.api.schemas import EmotionScores, Evaluation, Robustness, RobustnessRequest, TranscriptScores
from app.core.work import model_lane
from app.services import results
from app.services.dataset_catalog import DATASETS
from app.services.dataset_service import load_metadata, resolve_file
from app.services.evaluation import evaluate
from app.services.groups import group_results
from app.services.ground_truth import ground_truth, ground_truths
from app.services.model_registry import TRANSCRIPTION
from app.services.predictions import prediction_key
from app.services.robustness import robustness

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/evaluation", response_model=Evaluation)
async def evaluate_dataset(http_request: Request, model: str, dataset: str):
    """
    Results of a model on a dataset, from the predictions made so far (`predicted_files` of
    `labelled_files`). Nothing is predicted here: the file table works through the dataset.
    """
    spec = model_or_400(http_request, model)
    session_id = get_session_id(http_request)

    def score():
        try:
            truths = ground_truths(dataset, session_id)
        except (FileNotFoundError, ValueError) as e:
            raise HTTPException(status_code=404, detail=str(e))
        keys = {}
        for name in truths:
            try:
                keys[name] = prediction_key(model, resolve_file(dataset, name, session_id))
            except (FileNotFoundError, ValueError):
                logger.warning("Listed in the dataset but missing: %s", name)
        known = dict(zip(keys, results.get_many(model, list(keys.values()))))
        language = DATASETS[dataset].language if dataset in DATASETS else None
        result = evaluate(spec.task == TRANSCRIPTION, known, truths, language)
        rows = load_metadata(dataset, session_id)
        return {**result, "grouped": group_results(spec.task == TRANSCRIPTION, result["files"], rows)}

    result = await asyncio.to_thread(score)
    fields = (TranscriptScores if spec.task == TRANSCRIPTION else EmotionScores).model_fields
    return {"model": model, "dataset": dataset, "task": spec.task,
            "dataset_in_training": dataset in spec.trained_on, "unknown_labels": 0, **result,
            "scores": {name: result[name] for name in fields} if result["files"] else None}


@router.post("/robustness", response_model=Robustness)
async def robustness_curve(http_request: Request, request: RobustnessRequest):
    """Predictions for a file as noise, pitch or speed changes step by step"""
    model_or_400(http_request, request.model)
    path = audio_path_or_404(http_request, request.file_path, request.dataset, request.dataset_file)
    truth = await asyncio.to_thread(ground_truth, request.dataset if not request.file_path else None,
                                    request.dataset_file, get_session_id(http_request))
    # The reference is part of the result, and labels of custom datasets can change
    key = f"robustness_v1_{request.kind}_{prediction_key(request.model, path)}_{truth.transcript}_{truth.emotion}"
    with failures_as_http("Robustness test failed", value_error=422):
        return await results.get_or_compute(
            model_lane(request.model), "robustness", key, path, robustness, str(path), request.model, request.kind, truth)
