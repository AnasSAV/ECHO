"""Frequency-domain audio features for a set of files."""
import asyncio
import logging

import numpy as np
from fastapi import APIRouter, HTTPException, Request

from app.api.common import get_session_id
from app.core.cache_keys import file_fingerprint
from app.core.redis import cache_result, get_result
from app.core.security import UPLOAD_DIR, resolve_upload_path
from app.services.dataset_service import resolve_file
from app.services.model_loader_service import extract_audio_frequency_features

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/inferences/audio-frequency-batch")
async def batch_audio_frequency_analysis(request: Request):
    """
    Extract frequency-domain audio features for multiple files for analysis.
    This provides detailed spectral analysis for both whisper and wav2vec2 models.
    """
    try:
        body = await request.json()
        filenames = body.get("filenames", [])
        dataset = body.get("dataset")
        model = body.get("model", "whisper-base")  # Track which model context this is for
        
        if not filenames:
            raise HTTPException(status_code=400, detail="No filenames provided")
        
        if len(filenames) > 50:  # Limit batch size
            raise HTTPException(status_code=400, detail="Too many files. Maximum 50 files per batch.")
        
        session_id = get_session_id(request)
        
        # Process each file
        individual_analyses = []
        all_features = []
        cache_stats = {"hits": 0, "misses": 0}
        
        for filename in filenames:
            try:
                logger.info(f"Processing file: {filename}")
                # Resolve file path
                if dataset:
                    file_path = resolve_file(dataset, filename, session_id)
                    logger.info(f"Resolved file path: {file_path}")
                else:
                    try:
                        # Only files directly inside uploads/ (no absolute paths or ../)
                        file_path = resolve_upload_path(str(UPLOAD_DIR / str(filename)))
                    except FileNotFoundError:
                        logger.warning("Upload not found: %s", filename)
                        continue
                    logger.info(f"Using upload file path: {file_path}")
                
                # Create cache key for audio frequency features
                file_content_hash = file_fingerprint(file_path)
                cache_key = f"audio_frequency_{file_content_hash}"
                
                # Check cache first
                cached_result = await get_result("audio_frequency", cache_key)
                if cached_result is not None:
                    # Use cached result
                    features = cached_result.get("features", cached_result)
                    cache_stats["hits"] += 1
                    logger.debug(f"Using cached audio frequency features for {filename}")
                else:
                    # Extract features and cache result
                    features = await asyncio.to_thread(extract_audio_frequency_features, str(file_path))
                    await cache_result("audio_frequency", cache_key, {"features": features}, ttl=24*60*60)  # 24h cache
                    cache_stats["misses"] += 1
                    logger.debug(f"Generated and cached audio frequency features for {filename}")
                
                individual_analyses.append({
                    "filename": filename,
                    "features": features
                })
                
                # Collect features for aggregate analysis
                all_features.append(features)
                    
            except Exception:
                logger.exception(f"Error processing {filename}")
                continue
        
        if not individual_analyses:
            raise HTTPException(status_code=404, detail="No valid files could be processed for frequency analysis")
        
        # Calculate aggregate statistics across all files
        feature_keys = set()
        for features in all_features:
            feature_keys.update(features.keys())
        
        aggregate_stats = {}
        feature_distributions = {}
        
        for key in feature_keys:
            values = [features.get(key, 0) for features in all_features if key in features]
            if values:
                aggregate_stats[key] = {
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values)),
                    "min": float(np.min(values)),
                    "max": float(np.max(values)),
                    "median": float(np.median(values))
                }
                
                # Create distribution bins for visualization
                hist, bins = np.histogram(values, bins=10)
                feature_distributions[key] = {
                    "histogram": hist.tolist(),
                    "bins": bins.tolist()
                }
        
        # Identify most common/prevalent features (highest normalized mean values)
        common_features = []
        for key, stats in aggregate_stats.items():
            # Normalize mean by the range to get a comparable score
            feature_range = stats["max"] - stats["min"]
            if feature_range > 0:
                normalized_mean = (stats["mean"] - stats["min"]) / feature_range
                
                # Calculate stability (inverse of coefficient of variation)
                stability = 1.0
                if stats["mean"] != 0:
                    cv = stats["std"] / abs(stats["mean"])
                    stability = 1.0 / (1.0 + cv)  # Higher stability = lower variation
                
                common_features.append({
                    "feature": key,
                    "normalized_mean": float(normalized_mean),
                    "stability_score": float(stability),
                    "prevalence_score": float(normalized_mean * stability),  # Combined score
                    "mean": stats["mean"],
                    "std": stats["std"]
                })
        
        # Sort by prevalence score (descending) - features that are both high and stable
        common_features.sort(key=lambda x: x["prevalence_score"], reverse=True)
        
        # Categorize features for better presentation
        feature_categories = {
            "spectral": [f for f in feature_keys if f.startswith(("spectral_", "zero_crossing"))],
            "energy": [f for f in feature_keys if "rms" in f or "energy" in f],
            "mfcc": [f for f in feature_keys if f.startswith("mfcc_")],
            "chroma": [f for f in feature_keys if f.startswith("chroma_")],
            "tonnetz": [f for f in feature_keys if f.startswith("tonnetz_")],
            "temporal": [f for f in feature_keys if f in ["tempo", "duration"]],
            "metadata": [f for f in feature_keys if f in ["sample_rate"]]
        }
        
        return {
            "model_context": model,
            "individual_analyses": individual_analyses,
            "aggregate_statistics": aggregate_stats,
            "feature_distributions": feature_distributions,
            "most_common_features": common_features[:10],  # Top 10 most common/prevalent
            "feature_categories": feature_categories,
            "summary": {
                "total_files": len(individual_analyses),
                "total_features_extracted": len(feature_keys),
                "avg_duration": aggregate_stats.get("duration", {}).get("mean", 0),
                "avg_tempo": aggregate_stats.get("tempo", {}).get("mean", 0)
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
        logger.exception("Error in batch audio frequency analysis")
        raise HTTPException(status_code=500, detail=f"Audio frequency analysis failed: {str(e)}")
