"""Frequency-domain audio features for a set of files."""
import asyncio
import logging

import numpy as np
from fastapi import APIRouter, HTTPException, Request

from app.api.common import batch_file, batch_or_400, get_session_id
from app.api.schemas import AudioFeaturesBatch, TranscriptBatchRequest
from app.services.predictions import audio_features

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/inferences/audio-frequency-batch", response_model=AudioFeaturesBatch)
async def batch_audio_frequency_analysis(http_request: Request, request: TranscriptBatchRequest):
    """Spectral, energy and tempo features of several files, and which of them stand out"""
    session_id = get_session_id(http_request)
    individual_analyses = []
    for filename in batch_or_400(request.filenames):
        try:
            features = await audio_features(batch_file(request.dataset, filename, session_id))
        except Exception:
            logger.exception("Could not analyse a file of the batch")
            continue
        individual_analyses.append({"filename": filename, "features": features})
    if not individual_analyses:
        raise HTTPException(status_code=404, detail="No valid files could be processed for frequency analysis")
    return {"model_context": request.model, **await asyncio.to_thread(_summary, individual_analyses)}


def _summary(individual_analyses: list[dict]) -> dict:
    all_features = [analysis["features"] for analysis in individual_analyses]

    # Calculate aggregate statistics across all files
    feature_keys = list(dict.fromkeys(key for features in all_features for key in features))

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
        }
    }
