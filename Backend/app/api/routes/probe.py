"""What a model has learned, layer by layer."""
import asyncio
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request

from app.api.common import failures_as_http, get_session_id, model_or_400
from app.api.schemas import Probe, ProbeRequest
from app.core.work import probe_lane
from app.services import predictions
from app.services.dataset_service import load_metadata, resolve_file
from app.services.layer_probe import probe

router = APIRouter()

MIN_FILES = 50


@router.post("/probe", response_model=Probe)
async def probe_layers(http_request: Request, request: ProbeRequest):
    """
    How well emotion, speaker, clip length and other properties can be read from every layer.
    Uses the files whose layers are known: a job of the kind `layers` computes them.
    """
    model_or_400(http_request, request.model)
    sid = get_session_id(http_request)

    def known() -> tuple[list[dict], list[dict]]:
        try:
            rows = {Path(row.get("filename") or "").name: row for row in load_metadata(request.dataset, sid)}
        except (FileNotFoundError, ValueError) as e:
            raise HTTPException(status_code=404, detail=str(e))
        paths = {}
        for name in dict.fromkeys(request.files):
            try:
                paths[name] = resolve_file(request.dataset, name, sid)
            except (FileNotFoundError, ValueError):
                continue   # the job has reported it
        stored = predictions.known_layers(request.model, list(paths.values()))
        found = [(rows.get(Path(name).name, {"filename": name}), layers) for name, layers in zip(paths, stored) if layers]
        return [row for row, _ in found], [layers for _, layers in found]

    rows, layers = await asyncio.to_thread(known)
    if len(rows) < MIN_FILES:
        raise HTTPException(status_code=400, detail=f"At least {MIN_FILES} clips are needed to test what the layers "
                                                    f"know, and there are {len(rows)}")
    with failures_as_http("The layers could not be tested"):
        result = await probe_lane.run(probe, rows, layers)
    return {"model": request.model, "dataset": request.dataset, **result}
