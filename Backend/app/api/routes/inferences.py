"""Run a model on one file, and check which files already have stored results."""
import asyncio
import logging
from typing import Optional

from fastapi import APIRouter, HTTPException, Request

from app.api.common import get_session_id, model_or_400, upload_path_or_404
from app.api.schemas import AudioRequest, ModelInfo, StoredPredictions, StoredPredictionsRequest
from app.services import own_models, predictions, results
from app.services.dataset_service import resolve_file
from app.services.model_registry import OWN, all_models

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/models", response_model=list[ModelInfo])
async def list_models(http_request: Request):
    """The models that can be chosen, and what each of them does. The session's own model comes last."""
    own = own_models.of_session(get_session_id(http_request))
    specs = [*all_models().values(), *([own.spec] if own and own.state in ("ready", "asleep") else [])]
    return [{"id": m.id, "label": m.label, "task": m.task, "source": m.source, "built_in": m.built_in,
             "own": m.id.startswith(OWN)} for m in specs]


@router.post("/inferences/run", response_model=str)
async def run_inference_endpoint(http_request: Request, request: AudioRequest):
    """The transcript or the emotion of one file"""
    return await run_inference(http_request, request.model, request.file_path, request.dataset, request.dataset_file)


@router.post("/inferences/batch-check", response_model=StoredPredictions)
async def check_stored_predictions(http_request: Request, request: StoredPredictionsRequest):
    """The predictions of a dataset's files that are already known"""
    model_or_400(http_request, request.model)
    session_id = get_session_id(http_request)

    def look_up():
        known, missing, keys = {}, [], {}
        for filename in request.files:
            try:
                keys[filename] = predictions.prediction_key(request.model, resolve_file(request.dataset, filename, session_id))
            except (FileNotFoundError, ValueError):
                missing.append(filename)
        for filename, stored in zip(keys, results.get_many(request.model, list(keys.values()))):
            if stored is None:
                missing.append(filename)
            else:
                known[filename] = stored["prediction"]
        return known, missing

    # Reads every file the first time
    known, missing = await asyncio.to_thread(look_up)
    return {
        "cached_results": known,
        "missing_files": missing,
        "cache_hit_rate": len(known) / len(request.files) if request.files else 0,
    }


async def run_inference(
    http_request: Request,
    model: str,
    file_path: Optional[str] = None,
    dataset: Optional[str] = None,
    dataset_file: Optional[str] = None,
) -> str:
    """The prediction for an upload or a dataset's file, as text"""
    logger.info("inferences.run model=%s file_path=%s dataset=%s dataset_file=%s", model, file_path, dataset, dataset_file)
    model_or_400(http_request, model)
    if file_path:
        path = upload_path_or_404(file_path)
    elif dataset and dataset_file:
        try:
            path = resolve_file(dataset, dataset_file, get_session_id(http_request))
        except (FileNotFoundError, ValueError) as e:
            raise HTTPException(status_code=404, detail=str(e))
    else:
        raise HTTPException(
            status_code=400,
            detail="Missing audio reference. Provide either 'file_path' or 'dataset' + 'dataset_file'.",
        )
    return (await predictions.prediction(model, path))["prediction"]
