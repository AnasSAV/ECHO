"""Wav2Vec2 emotion predictions: batch and detailed."""
import logging
from collections import Counter

from fastapi import APIRouter, HTTPException, Request

from app.api.common import audio_path_or_404, batch_file, batch_or_400, failures_as_http, get_session_id, model_or_400
from app.api.schemas import DetailedEmotionRequest, EmotionBatch, EmotionBatchRequest, EmotionPrediction
from app.core.settings import settings
from app.core.work import model_lane
from app.services.ground_truth import ground_truth
from app.services.model_loader_service import predict_emotion_wave2vec_with_attention
from app.services.model_registry import EMOTION, ModelSpec, emotion_name
from app.services.predictions import prediction

logger = logging.getLogger(__name__)
router = APIRouter()


def _with_ground_truth(spec: ModelSpec, result: dict, dataset, dataset_file, session_id) -> dict:
    """The prediction plus the dataset's own label, whether the model knows it, and if it matches."""
    label = ground_truth(dataset, dataset_file, session_id).emotion
    # RAVDESS has an emotion ("calm") that the model can't predict
    known = emotion_name(label) in result["probabilities"] if label else None
    return {
        **result,
        "ground_truth_emotion": label,
        "ground_truth_known_to_model": known,
        "is_correct": result["predicted_emotion"] == emotion_name(label) if known else None,
        "dataset_in_training": dataset in spec.trained_on,
        "calibrated": spec.temperature is not None and settings.EMOTION_TEMPERATURE != 1,
    }


@router.post("/inferences/wav2vec2-batch", response_model=EmotionBatch)
async def batch_wav2vec2_prediction(http_request: Request, request: EmotionBatchRequest):
    """Emotions of several files, and how often each was predicted"""
    model = model_or_400(http_request, request.model, EMOTION).id
    session_id = get_session_id(http_request)
    individual_predictions = []
    for filename in batch_or_400(request.filenames):
        try:
            result = (await prediction(model, batch_file(request.dataset, filename, session_id)))["details"]
        except Exception:
            logger.exception("Could not predict a file of the batch")
            continue
        individual_predictions.append({
            "filename": filename,
            "predicted_emotion": result["predicted_emotion"],
            "probabilities": result["probabilities"],
            "confidence": result["confidence"],
        })
    if not individual_predictions:
        raise HTTPException(status_code=404, detail="No valid files could be processed")

    counts = Counter(p["predicted_emotion"] for p in individual_predictions)
    total = len(individual_predictions)
    dominant, dominant_count = counts.most_common(1)[0]
    return {
        "emotion_distribution": {emotion: count / total for emotion, count in counts.items()},
        "emotion_counts": counts,
        "individual_predictions": individual_predictions,
        "summary": {
            "total_files": total,
            "dominant_emotion": dominant,
            "dominant_count": dominant_count,
            "dominant_percentage": dominant_count / total,
        },
    }


@router.post("/inferences/wav2vec2-detailed", response_model=EmotionPrediction)
async def get_wav2vec2_detailed_prediction(http_request: Request, request: DetailedEmotionRequest):
    """An emotion model's probabilities for a file, and the dataset's own label if there is one"""
    spec = model_or_400(http_request, request.model, EMOTION)
    path = audio_path_or_404(http_request, request.file_path, request.dataset, request.dataset_file)
    with failures_as_http("Emotion prediction failed", value_error=500):
        if request.include_attention:
            # The weights are too large to keep
            result = await model_lane(spec.id).run(predict_emotion_wave2vec_with_attention, str(path), spec.id)
        else:
            result = {**(await prediction(spec.id, path))["details"], "attention": None}
    return _with_ground_truth(spec, result, request.dataset, request.dataset_file, get_session_id(http_request))
