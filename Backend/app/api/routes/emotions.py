"""Wav2Vec2 emotion predictions: batch and detailed."""
import asyncio
import logging

import pandas as pd
from fastapi import APIRouter, Body, HTTPException, Request

from app.api.common import get_session_id, upload_path_or_404
from app.core.cache_keys import file_fingerprint
from app.core.redis import cache_result, get_result
from app.core.security import UPLOAD_DIR, resolve_upload_path
from app.services.dataset_service import DATA_DIR, resolve_file
from app.services.model_loader_service import (
    predict_emotion_wave2vec,
    predict_emotion_wave2vec_with_attention,
)

logger = logging.getLogger(__name__)
router = APIRouter()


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
        
        # Process each file
        individual_predictions = []
        predicted_emotions = []  # Store just the predicted emotions for distribution
        cache_stats = {"hits": 0, "misses": 0}
        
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
                
                # Create cache key
                file_content_hash = file_fingerprint(file_path)
                cache_key = f"wav2vec2_detailed_{file_content_hash}"
                
                # Check cache first
                cached_result = await get_result("wav2vec2", cache_key)
                if cached_result is not None:
                    # Use cached result
                    result = cached_result.get("prediction", cached_result)
                    cache_stats["hits"] += 1
                    logger.debug(f"Using cached wav2vec2 result for {filename}")
                else:
                    # Run model and cache result
                    result = await asyncio.to_thread(predict_emotion_wave2vec, str(file_path))
                    await cache_result("wav2vec2", cache_key, {"prediction": result}, ttl=6*60*60)
                    cache_stats["misses"] += 1
                    logger.debug(f"Generated and cached wav2vec2 result for {filename}")
                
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
            },
            "cache_info": {
                "cached_count": cache_stats["hits"],
                "missing_count": cache_stats["misses"],
                "cache_hit_rate": cache_stats["hits"] / (cache_stats["hits"] + cache_stats["misses"]) if (cache_stats["hits"] + cache_stats["misses"]) > 0 else 0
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
        "file_path": "/path/to/audio.wav",
        "dataset": "common-voice", 
        "dataset_file": "sample-001.mp3",
        "include_attention": True
    }])
):
    """Get detailed wav2vec2 prediction with probabilities for all emotions and ground truth if available"""
    file_path = request.get("file_path")
    dataset = request.get("dataset")
    dataset_file = request.get("dataset_file")
    include_attention = request.get("include_attention", True)  # Default to True for attention extraction
    
    session_id = get_session_id(http_request)
    
    # Resolve file path
    resolved_path = None
    if file_path:
        resolved_path = upload_path_or_404(file_path)
    elif dataset and dataset_file:
        try:
            resolved_path = resolve_file(dataset, dataset_file, session_id)
        except (FileNotFoundError, ValueError) as e:
            raise HTTPException(status_code=404, detail=str(e))
    else:
        raise HTTPException(
            status_code=400,
            detail="Missing audio reference. Provide either 'file_path' or 'dataset' + 'dataset_file'."
        )
    
    if not resolved_path.exists():
        raise HTTPException(status_code=404, detail="Audio file not found")
    
    # Create cache key for detailed predictions (v3 after fixing attention extraction)
    file_content_hash = file_fingerprint(resolved_path)
    cache_key = f"wav2vec2_detailed_attention_v3_{file_content_hash}"
    
    # Check if result is cached
    cached_result = await get_result("wav2vec2", cache_key)
    if cached_result is not None:
        logger.info(f"Found cached detailed wav2vec2 result for {resolved_path}")
        cached_prediction = cached_result.get("prediction", cached_result)
        
        # Check if cached result has attention data
        cached_has_attention = cached_prediction.get("attention") is not None if isinstance(cached_prediction, dict) else False
        
        # If attention is requested but not in cache, we need to regenerate
        if include_attention and not cached_has_attention:
            logger.info(f"Attention requested but not in cache, regenerating for {resolved_path}")
        else:
            # Debug: Check if cached result has attention
            cached_layers = len(cached_prediction.get("attention", [])) if cached_has_attention else 0
            logger.info(f"Returning cached wav2vec2 result - has attention: {cached_has_attention}, layers: {cached_layers}")
            return cached_prediction
    
    # Get detailed prediction with probabilities and conditionally include attention
    try:
        if include_attention:
            # Use the more expensive attention-enabled function
            detailed_result = await asyncio.to_thread(predict_emotion_wave2vec_with_attention, str(resolved_path))
        else:
            # Use the regular prediction function which is faster
            detailed_result = await asyncio.to_thread(predict_emotion_wave2vec, str(resolved_path))
            # Ensure the result has the expected structure
            if "attention" not in detailed_result:
                detailed_result["attention"] = None
        
        # Try to get ground truth emotion if we have dataset information
        ground_truth_emotion = ""
        if dataset and dataset_file:
            # Only try to get emotion ground truth from RAVDESS dataset
            if dataset == "ravdess":
                metadata_path = DATA_DIR / "ravdess_subset" / "ravdess_subset_metadata.csv"
                if metadata_path.exists():
                    df = pd.read_csv(metadata_path)
                    file_rows = df[df['filename'] == dataset_file]
                    if not file_rows.empty:
                        # Try different column names for emotion
                        for col in ['emotion', 'label', 'category']:
                            if col in df.columns:
                                ground_truth_emotion = str(file_rows.iloc[0][col])
                                break
        
        # Add ground truth to the result if available
        if ground_truth_emotion:
            detailed_result["ground_truth_emotion"] = ground_truth_emotion
        else:
            detailed_result["ground_truth_emotion"] = None
        
        # Cache the detailed result without attention data to avoid memory issues
        cache_data = detailed_result.copy()
        if "attention" in cache_data:
            # Remove attention data from cache to prevent MemoryError
            cache_data["attention"] = None
            logger.info("Excluded attention data from cache to prevent memory issues")
        
        await cache_result("wav2vec2", cache_key, {"prediction": cache_data}, ttl=6*60*60)
        logger.info(f"Cached detailed wav2vec2 prediction for {resolved_path} (without attention data)")
        
        # Debug: Log if attention data is present
        has_attention = detailed_result.get("attention") is not None
        logger.info(f"Wav2Vec2 result has attention data: {has_attention}")
        if has_attention:
            attention_shape = f"layers: {len(detailed_result['attention'])}"
            logger.info(f"Attention shape: {attention_shape}")
        
        return detailed_result
        
    except Exception as e:
        logger.error(f"Error getting detailed wav2vec2 prediction: {str(e)}")
        import traceback
        logger.error(f"Full traceback: {traceback.format_exc()}")
        
        # Return a fallback response instead of raising 500 error
        fallback_result = {
            "predicted_emotion": "unknown",
            "probabilities": {"unknown": 1.0},
            "confidence": 0.0,
            "attention": None,
            "error": str(e),
            "fallback": True
        }
        logger.info("Returning fallback result for wav2vec2 prediction")
        return fallback_result
