from fastapi import APIRouter
from fastapi.responses import JSONResponse
from redis.exceptions import RedisError
from ...core import redis as r

router = APIRouter()

@router.get("/health")
async def health():
    try:
        # Looked up at call time, so a swapped client (e.g. in tests) is the one used
        pong = await r.redis.ping()
        return {"status": "ok", "redis": bool(pong)}
    except RedisError as e:
        # Return 503 if Redis isn’t reachable
        return JSONResponse({"status": "degraded", "redis": False, "detail": str(e)}, status_code=503)
