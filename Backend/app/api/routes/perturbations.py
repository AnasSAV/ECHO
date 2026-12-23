from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
from pathlib import Path
import asyncio
import logging
from app.services.pertubation_service import perturb_and_save
from app.core import redis as r
from app.core.security import UPLOAD_DIR

router = APIRouter()
logger = logging.getLogger(__name__)


def get_session_id(request: Request) -> Optional[str]:
    """Extract session ID from request (optional for backwards compatibility)"""
    return getattr(request.state, 'sid', None)

class Perturbation(BaseModel):
    type: str
    params: Dict[str, Any] = {}

class PerturbRequest(BaseModel):
    file_path: str
    perturbations: List[Perturbation]
    dataset: Optional[str] = None

# --- Response schema ---
class PerturbResponse(BaseModel):
    perturbed_file: str
    filename: str
    duration_ms: int
    sample_rate: int
    applied_perturbations: List[Dict[str, Any]]
    success: bool
    error: Optional[str] = None

# --- Endpoint ---
@router.post("/perturb", response_model=PerturbResponse)
async def apply_perturbations(http_request: Request, request: PerturbRequest):
    """
    Apply multiple perturbations to the given audio file and save the result.
    """
    session_id = get_session_id(http_request)
    try:
        # Convert Pydantic models to dictionaries for the service
        perturbations_list = [
            {"type": perturbation.type, "params": perturbation.params}
            for perturbation in request.perturbations
        ]
        
        # Apply perturbations and save (file validation happens inside the service)
        result = await asyncio.to_thread(
            perturb_and_save,
            file_path=request.file_path,
            perturbations=perturbations_list,
            output_dir=str(UPLOAD_DIR),
            dataset=request.dataset,
            session_id=session_id,
        )
    except Exception as e:
        logger.error(f"Error applying perturbations: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to apply perturbations: {str(e)}")

    if not result["success"]:
        # The file couldn't be found or read, or a perturbation couldn't be applied to it
        raise HTTPException(status_code=422 if result["applied_perturbations"] else 404, detail=result["error"])

    # The perturbed copy belongs to the session that created it
    await r.record_upload(session_id, Path(result["perturbed_file"]).name)
    logger.info(f"Successfully applied perturbations to {request.file_path}")
    
    return PerturbResponse(
        perturbed_file=result["perturbed_file"],
        filename=result["filename"],
        duration_ms=result["duration_ms"],
        sample_rate=result["sample_rate"],
        applied_perturbations=result["applied_perturbations"],
        success=result["success"]
    )
