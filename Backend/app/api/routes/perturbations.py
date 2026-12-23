"""Changed copies of a clip: noise, masking, pitch and speed."""
import logging
from functools import partial
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request

from app.api.common import get_session_id
from app.api.schemas import PerturbRequest, PerturbResult
from app.core import redis as r
from app.core.security import UPLOAD_DIR
from app.core.work import audio_lane
from app.services.pertubation_service import perturb_and_save

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post("/perturb", response_model=PerturbResult)
async def apply_perturbations(http_request: Request, request: PerturbRequest):
    """
    Apply multiple perturbations to the given audio file and save the result.
    """
    session_id = get_session_id(http_request)
    try:
        # The service checks the file
        result = await audio_lane.run(partial(
            perturb_and_save,
            file_path=request.file_path,
            perturbations=[{"type": p.type, "params": p.params} for p in request.perturbations],
            output_dir=str(UPLOAD_DIR),
            dataset=request.dataset,
            session_id=session_id,
        ))
    except Exception as e:
        logger.exception("Error applying perturbations")
        raise HTTPException(status_code=500, detail=f"Failed to apply perturbations: {e}")

    if not result["success"]:
        # The file couldn't be found or read, or a perturbation couldn't be applied to it
        raise HTTPException(status_code=422 if result["applied_perturbations"] else 404, detail=result["error"])

    # The perturbed copy belongs to the session that created it
    await r.record_upload(session_id, Path(result["perturbed_file"]).name)
    return result
