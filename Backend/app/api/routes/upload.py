from fastapi import APIRouter, BackgroundTasks, UploadFile, File, Form, HTTPException, Request
from fastapi.responses import JSONResponse
import asyncio
import logging
from pathlib import Path
import uuid
import librosa
import soundfile as sf
from .inferences import run_inference
from ...core import redis as r
from ...core.security import UPLOAD_DIR, resolve_upload_path, save_upload_with_limit
from ...core.file_responses import ranged_file_response

router = APIRouter()
logger = logging.getLogger(__name__)

# Ensure uploads directory exists
UPLOAD_DIR.mkdir(exist_ok=True)

ALLOWED_EXTENSIONS = {'.wav', '.mp3', '.m4a', '.flac'}
MEDIA_TYPES = {
    '.wav': 'audio/wav',
    '.mp3': 'audio/mpeg',
    '.m4a': 'audio/mp4',
    '.flac': 'audio/flac',
}


def _uploaded_file(file_id: str) -> Path:
    """Resolve a file id to a file directly inside uploads/, or 404."""
    try:
        return resolve_upload_path(str(UPLOAD_DIR / file_id))
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="File not found")


def _audio_info(file_path: Path) -> tuple:
    """(duration seconds, native sample rate) without decoding the whole file; (0, 0) if unreadable."""
    try:
        info = sf.info(str(file_path))
        return float(info.duration), int(info.samplerate)
    except Exception:
        pass
    try:
        # Formats libsndfile can't read (e.g. m4a): decode once
        return float(librosa.get_duration(path=str(file_path))), int(librosa.get_samplerate(str(file_path)))
    except Exception:
        return 0, 0


async def _warm_embedding(model: str, file_path: str) -> None:
    """Compute and cache the upload's embedding so the embeddings panel finds it ready."""
    from app.api.routes.embeddings import get_or_compute_embedding
    if not (model.startswith("whisper") or model == "wav2vec2"):
        return
    try:
        await get_or_compute_embedding(model, Path(file_path))
    except Exception:
        logger.warning("Embedding generation failed for %s", file_path, exc_info=True)


@router.get("/upload/test")
async def test_upload_endpoint():
    """Test endpoint to verify upload service is working"""
    return {"status": "Upload service is working"}

@router.post("/upload")
async def upload_audio_file(request: Request, background_tasks: BackgroundTasks, file: UploadFile = File(...), model: str = Form(...)):
    """
    Upload an audio file and return the file path for processing
    """
    # Validate file type
    if not file.content_type or not file.content_type.startswith('audio/'):
        raise HTTPException(status_code=400, detail="Invalid file type. Only audio files are allowed.")

    # Validate file extension
    file_extension = Path(file.filename or "").suffix.lower()
    if file_extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Invalid file extension. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}")

    try:
        # Generate unique filename to avoid conflicts
        unique_filename = f"{uuid.uuid4()}{file_extension}"
        file_path = UPLOAD_DIR / unique_filename

        # Save the uploaded file (aborts with 413 past MAX_UPLOAD_MB)
        file_size = await save_upload_with_limit(file, file_path)
        await r.record_upload(request.state.sid, unique_filename)

        # Header-only metadata read, off the event loop
        duration, sample_rate = await asyncio.to_thread(_audio_info, file_path)
        if not duration:
            # Not decodable audio (or empty): don't keep it
            file_path.unlink(missing_ok=True)
            await r.forget_upload(request.state.sid, unique_filename)
            raise HTTPException(status_code=400, detail="The file is not readable audio.")

        try:
            prediction = await run_inference(model, str(file_path))
        except Exception:
            logger.exception("Prediction failed for upload %s", unique_filename)
            prediction = {}

        # Embeddings aren't part of the response: compute them after it is sent
        background_tasks.add_task(_warm_embedding, model, str(file_path))

        return JSONResponse(
            status_code=200,
            content={
                "message": "File uploaded successfully",
                "filename": file.filename,
                "file_path": str(file_path),
                "file_id": unique_filename,
                "duration": duration,
                "sample_rate": sample_rate,
                "size": file_size,
                "prediction": prediction
            }
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to upload file: {str(e)}")

@router.delete("/upload/{file_id}")
async def delete_uploaded_file(request: Request, file_id: str):
    """
    Delete an uploaded file (only the session that uploaded it may delete it)
    """
    file_path = _uploaded_file(file_id)
    if not await r.owns_upload(request.state.sid, file_path.name):
        # Same answer as a missing file, so other sessions' file ids aren't confirmed
        raise HTTPException(status_code=404, detail="File not found")

    try:
        file_path.unlink()
        await r.forget_upload(request.state.sid, file_path.name)
        return JSONResponse(
            status_code=200,
            content={"message": "File deleted successfully"}
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to delete file: {str(e)}")

@router.get("/upload/file/{file_id}")
@router.head("/upload/file/{file_id}")
async def serve_audio_file(request: Request, file_id: str):
    """
    Serve an uploaded audio file for playback (supports Range requests for seeking)
    """
    file_path = _uploaded_file(file_id)
    media_type = MEDIA_TYPES.get(file_path.suffix.lower(), 'application/octet-stream')
    return ranged_file_response(request, file_path, media_type, headers={
        'Cache-Control': 'private, max-age=3600',
        'Content-Disposition': f'inline; filename="{file_path.name}"',
        'X-Content-Type-Options': 'nosniff',
    })

@router.get("/upload/metadata/{file_id}")
async def get_audio_metadata(file_id: str):
    """
    Get metadata for an uploaded audio file
    """
    file_path = _uploaded_file(file_id)

    try:
        audio_data, sample_rate = await asyncio.to_thread(librosa.load, file_path, sr=None, mono=False)
        duration = librosa.get_duration(y=audio_data, sr=sample_rate)
        file_size = file_path.stat().st_size

        return JSONResponse(
            status_code=200,
            content={
                "file_id": file_path.name,
                "duration": duration,
                "sample_rate": sample_rate,
                "size": file_size,
                "channels": 1 if len(audio_data.shape) == 1 else audio_data.shape[0]
            }
        )
    except Exception:
        raise HTTPException(status_code=500, detail="Failed to read audio metadata")

@router.get("/upload/list")
async def list_uploaded_files(request: Request):
    """
    List the files uploaded by the current session
    """
    try:
        files = []
        for file_id in sorted(await r.list_uploads(request.state.sid)):
            file_path = UPLOAD_DIR / file_id
            if file_path.is_file():
                stat = file_path.stat()
                files.append({
                    "file_id": file_id,
                    "filename": file_id,
                    "size": stat.st_size,
                    "created_at": stat.st_ctime
                })

        return JSONResponse(
            status_code=200,
            content={"files": files}
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to list files: {str(e)}")
