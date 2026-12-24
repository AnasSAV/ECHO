"""Embeddings: per file, and reduced to 2D/3D for a set of files."""
import asyncio
import logging

import librosa
from fastapi import APIRouter, HTTPException, Request

from app.api.common import audio_path_or_404, batch_or_400, get_session_id, model_or_400
from app.api.schemas import AudioRequest, Embeddings, EmbeddingsRequest, SingleEmbedding
from app.core.work import plot_lane
from app.services import predictions
from app.services.dataset_service import resolve_file
from app.services.model_loader_service import reduce_dimensions, remove_length
from app.services.model_registry import is_transcription

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/inferences/embeddings", response_model=Embeddings)
async def extract_embeddings_endpoint(http_request: Request, request: EmbeddingsRequest):
    """Embeddings of several files, reduced to a few dimensions unless reduction_method is null"""
    model_or_400(http_request, request.model)
    session_id = get_session_id(http_request)

    files, vectors, paths = [], [], []
    for filename in batch_or_400(request.files):
        try:
            path = resolve_file(request.dataset, filename, session_id)
            vector = await predictions.embedding(request.model, path)
        except (FileNotFoundError, ValueError) as e:
            logger.warning("Skipping %s: %s", filename, e)
            continue
        except Exception:
            logger.exception("Could not compute the embedding of %s", filename)
            continue
        # The vectors are about 100 times the size of the plotted points; only on request
        files.append({"filename": filename, "embedding_dim": len(vector),
                      "embedding": vector.tolist() if request.include_vectors else None})
        vectors.append(vector)
        paths.append(path)
    if not vectors:
        raise HTTPException(status_code=400, detail="No valid embeddings could be extracted")

    points = None
    length_removed = False
    if request.reduction_method and len(vectors) > 1:
        try:
            if is_transcription(request.model):
                durations = await asyncio.to_thread(lambda: [librosa.get_duration(path=p) for p in paths])
                vectors, length_removed = remove_length(vectors, durations)
            reduced = await plot_lane.run(reduce_dimensions, vectors, request.reduction_method, request.n_components)
        except Exception as e:
            logger.exception("Dimensionality reduction failed")
            raise HTTPException(status_code=500, detail=f"Dimensionality reduction failed: {e}")
        points = [{"filename": file["filename"], "coordinates": point.tolist()} for file, point in zip(files, reduced)]

    return {
        "model": request.model,
        "dataset": request.dataset,
        "reduction_method": request.reduction_method,
        "n_components": request.n_components,
        "length_removed": length_removed,
        "embeddings": files,
        "reduced_embeddings": points,
        "total_files": len(files),
        "original_dimension": vectors[0].shape[0],
    }


@router.post("/inferences/embeddings/single", response_model=SingleEmbedding)
async def extract_single_embedding_endpoint(http_request: Request, request: AudioRequest):
    """The embedding of one file"""
    model_or_400(http_request, request.model)
    path = audio_path_or_404(http_request, request.file_path, request.dataset, request.dataset_file)
    vector = await predictions.embedding(request.model, path)
    return {"model": request.model, "file_path": str(path), "embedding": vector.tolist(), "embedding_dim": len(vector)}
