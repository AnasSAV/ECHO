from fastapi import APIRouter, Body, Request
from ...core import redis as r

router = APIRouter()

# Client-side result store. Entries are scoped to the caller's session and kept in a
# separate keyspace from the server's model-result cache, so clients cannot overwrite
# predictions the models serve to anyone else.

@router.get("/results/{model}/{h}")
async def results_get(req: Request, model: str, h: str):
    payload = await r.get_client_result(req.state.sid, model, h)
    return {"cached": payload is not None, "payload": payload}

@router.post("/results/{model}/{h}")
async def results_put(req: Request, model: str, h: str, payload: dict = Body(...)):
    await r.cache_client_result(req.state.sid, model, h, payload)
    return {"ok": True}
