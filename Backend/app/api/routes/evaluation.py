"""How good a model is: on a whole dataset, and as the audio gets worse."""
import asyncio
import logging
from typing import Literal

from fastapi import APIRouter, HTTPException, Request

from app.api.common import AudioRequest, audio_path_or_404, get_session_id, model_or_400
from app.api.routes.inferences import PREDICTION_TTL, prediction_key
from app.core.redis import cache_result, get_result, get_results
from app.services.dataset_service import resolve_file
from app.services.evaluation import evaluate
from app.services.ground_truth import ground_truth, ground_truths
from app.services.model_registry import TRANSCRIPTION
from app.services.robustness import robustness

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/evaluation")
async def evaluate_dataset(http_request: Request, model: str, dataset: str):
    """
    Results of a model on a dataset, from the predictions made so far (`predicted_files` of
    `labelled_files`). Nothing is predicted here: the file table works through the dataset.
    """
    spec = model_or_400(model)
    session_id = get_session_id(http_request)

    def look_up():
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
        return truths, keys

    truths, keys = await asyncio.to_thread(look_up)
    payloads = dict(zip(keys, await get_results(model, list(keys.values()))))
    result = await asyncio.to_thread(evaluate, spec.task == TRANSCRIPTION, payloads, truths)
    return {"model": model, "dataset": dataset, "task": spec.task,
            "dataset_in_training": dataset in spec.trained_on, **result}


class RobustnessRequest(AudioRequest):
    kind: Literal["noise", "pitch", "speed"]


@router.post("/robustness")
async def robustness_curve(http_request: Request, request: RobustnessRequest):
    """Predictions for a file as noise, pitch or speed changes step by step"""
    model_or_400(request.model)
    path = audio_path_or_404(http_request, request.file_path, request.dataset, request.dataset_file)
    truth = await asyncio.to_thread(ground_truth, request.dataset if not request.file_path else None,
                                    request.dataset_file, get_session_id(http_request))
    # The reference is part of the result, and labels of custom datasets can change
    key = f"robustness_v1_{request.kind}_{prediction_key(request.model, path)}_{truth.transcript}_{truth.emotion}"
    result = await get_result("robustness", key)
    if result is None:
        try:
            result = await asyncio.to_thread(robustness, str(path), request.model, request.kind, truth)
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e))
        except Exception as e:
            logger.exception("Robustness test failed")
            raise HTTPException(status_code=500, detail=f"Robustness test failed: {e}")
        await cache_result("robustness", key, result, ttl=PREDICTION_TTL)
    return result
