"""Wav2Vec2 emotion predictions: batch and detailed."""
import asyncio
import logging

from fastapi import APIRouter, Body, HTTPException, Request

from app.api.common import audio_path_or_404, get_session_id, model_or_400
from app.api.routes.inferences import cached_prediction
from app.core.security import UPLOAD_DIR, resolve_upload_path
from app.core.settings import settings
from app.services.dataset_service import resolve_file
from app.services.ground_truth import ground_truth
from app.services.model_loader_service import predict_emotion_wave2vec_with_attention
from app.services.model_registry import EMOTION, ModelSpec, emotion_name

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
        "calibrated": spec.calibrated and settings.EMOTION_TEMPERATURE != 1,
    }


@router.post("/inferences/wav2vec2-batch")
async def batch_wav2vec2_prediction(request: Request):
    """
    Get batch wav2vec2 predictions for multiple files and calculate aggregated probabilities.
    Uses cached results when available, only runs model for uncached files.
    """
    try:
        body = await request.json()
        filenames = body.get("filenames", [])
        dataset = body.get("dataset")
        
        if not filenames:
            raise HTTPException(status_code=400, detail="No filenames provided")
        
        if len(filenames) > 50:  # Limit batch size
            raise HTTPException(status_code=400, detail="Too many files. Maximum 50 files per batch.")
        
        session_id = get_session_id(request)
        
        model = model_or_400(body.get("model", "wav2vec2"), EMOTION).id

        # Process each file
        individual_predictions = []
        predicted_emotions = []  # Store just the predicted emotions for distribution
        
        for filename in filenames:
            try:
                # Resolve file path
                if dataset:
                    file_path = resolve_file(dataset, filename, session_id)
                else:
                    try:
                        # Only files directly inside uploads/ (no absolute paths or ../)
                        file_path = resolve_upload_path(str(UPLOAD_DIR / str(filename)))
                    except FileNotFoundError:
                        logger.warning("Upload not found: %s", filename)
                        continue
                
                result = (await cached_prediction(model, file_path))["details"]
                individual_predictions.append({
                    "filename": filename,
                    "predicted_emotion": result["predicted_emotion"],
                    "probabilities": result["probabilities"], 
                    "confidence": result["confidence"]
                })
                
                # Store the predicted emotion for distribution calculation
                predicted_emotions.append(result["predicted_emotion"])
                    
            except Exception:
                logger.exception(f"Error processing {filename}")
                continue
        
        if not individual_predictions:
            raise HTTPException(status_code=404, detail="No valid files could be processed")
        
        # Calculate emotion distribution (percentage of files predicted as each emotion)
        emotion_counts = {}
        for emotion in predicted_emotions:
            emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1
        
        total_files = len(predicted_emotions)
        emotion_distribution = {}
        for emotion, count in emotion_counts.items():
            emotion_distribution[emotion] = count / total_files
        
        # Find dominant emotion (most frequent prediction)
        dominant_emotion = max(emotion_counts.items(), key=lambda x: x[1])
        
        return {
            "emotion_distribution": emotion_distribution,  # Percentage of files predicted as each emotion
            "emotion_counts": emotion_counts,  # Raw counts
            "individual_predictions": individual_predictions,
            "summary": {
                "total_files": total_files,
                "dominant_emotion": dominant_emotion[0],
                "dominant_count": dominant_emotion[1],
                "dominant_percentage": dominant_emotion[1] / total_files
            }
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error in batch wav2vec2 prediction")
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")


@router.post("/inferences/wav2vec2-detailed")
async def get_wav2vec2_detailed_prediction(
    http_request: Request,
    request: dict = Body(..., examples=[{
        "model": "wav2vec2",
        "file_path": "/path/to/audio.wav",
        "dataset": "common-voice", 
        "dataset_file": "sample-001.mp3",
        "include_attention": True
    }])
):
    """Get detailed wav2vec2 prediction with probabilities for all emotions and ground truth if available"""
    dataset, dataset_file = request.get("dataset"), request.get("dataset_file")
    spec = model_or_400(request.get("model", "wav2vec2"), EMOTION)
    path = audio_path_or_404(http_request, request.get("file_path"), dataset, dataset_file)

    try:
        if request.get("include_attention", True):
            # The weights are far too large for the cache
            result = await asyncio.to_thread(predict_emotion_wave2vec_with_attention, str(path), spec.id)
        else:
            result = {**(await cached_prediction(spec.id, path))["details"], "attention": None}
    except Exception as e:
        logger.exception("Error getting detailed emotion prediction")
        raise HTTPException(status_code=500, detail=f"Emotion prediction failed: {e}")
    return _with_ground_truth(spec, result, dataset, dataset_file, get_session_id(http_request))
