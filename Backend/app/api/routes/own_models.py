"""A model of the user's own: from Hugging Face, for this session only, and never stored."""
import asyncio
import logging

from fastapi import APIRouter, HTTPException, Request

from app.api.common import get_session_id
from app.api.schemas import OwnModelRequest, OwnModels
from app.core import redis as r
from app.core.settings import settings
from app.core.visitors import spend
from app.core.work import model_lane
from app.services import jobs, own_models, voices
from app.services.model_loader_service import give_back_gpu_memory, load_own_model

logger = logging.getLogger(__name__)
router = APIRouter()

_LOOK_AFTER_SECONDS = 60
_loading: set[asyncio.Task] = set()


def _answer(own: own_models.OwnModel | None) -> dict:
    return {
        "offered": settings.OWN_MODELS_AT_ONCE > 0,
        "max_mb": settings.OWN_MODEL_MAX_MB,
        "idle_minutes": round(settings.OWN_MODEL_IDLE_SECONDS / 60),
        "model": own and {
            "id": own.spec.id, "label": own.spec.label, "task": own.spec.task, "source": own.spec.source,
            "revision": own.revision, "state": own.state, "done_bytes": own.done_bytes,
            "total_bytes": own.total_bytes, "error": own.error, "labels": own.labels,
        },
    }


async def _load(model_id: str) -> None:
    try:
        await model_lane(model_id).run(load_own_model, model_id, key="load")
    except Exception as e:
        # The model's state says what went wrong
        logger.info("A user's model isn't available: %s", type(e).__name__)


@router.get("/models/own", response_model=OwnModels)
async def own_model(http_request: Request):
    """The session's own model, and how far loading it is"""
    return _answer(own_models.of_session(get_session_id(http_request)))


@router.post("/models/own", response_model=OwnModels, status_code=202)
async def add_own_model(http_request: Request, request: OwnModelRequest):
    """
    Uses a Hugging Face repository as the session's own model, in place of the one before. The
    answer comes at once; loading goes on after that.
    """
    sid = get_session_id(http_request)
    before = own_models.of_session(sid)
    spend(http_request.state.visitor, "own models", 1, settings.VISITOR_OWN_MODELS_PER_DAY,
          f"You can add {settings.VISITOR_OWN_MODELS_PER_DAY} models per day on this server. Try again tomorrow.")
    try:
        token = request.token.get_secret_value() if request.token else None
        own = await asyncio.to_thread(own_models.add, sid, request.source, token)
    except own_models.OwnModelError as e:
        raise HTTPException(status_code=e.status, detail=str(e))
    if before is not None and before.spec.id != own.spec.id:
        await jobs.cancel_all(sid, before.spec.id)
    if own.state != "ready":
        task = asyncio.create_task(_load(own.spec.id))
        _loading.add(task)
        task.add_done_callback(_loading.discard)
    return _answer(own)


@router.delete("/models/own", response_model=OwnModels)
async def remove_own_model(http_request: Request):
    """Removes the session's own model and its results"""
    sid = get_session_id(http_request)
    own = own_models.of_session(sid)
    if own is not None:
        await jobs.cancel_all(sid, own.spec.id)
        await asyncio.to_thread(own_models.remove, own)
    return _answer(None)


async def let_go() -> None:
    """Takes unused models out of the memory, and removes those of sessions that ended."""
    await asyncio.to_thread(own_models.put_to_sleep)
    for own in own_models.unused():
        if not await r.redis.exists(r.k_meta(own.sid)):
            await asyncio.to_thread(own_models.remove, own)


async def let_go_periodically() -> None:
    while True:
        await asyncio.sleep(_LOOK_AFTER_SECONDS)
        try:
            await let_go()
            voices.forget_old()
            await asyncio.to_thread(give_back_gpu_memory)
        except Exception:
            logger.exception("Could not look after the models, voices and memory")
