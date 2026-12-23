import json, uuid
from typing import Any
from redis.asyncio import from_url
from .settings import settings
from .security import is_valid_sid

# Initialize Redis connection with connection pool
redis = from_url(
    settings.REDIS_URL, 
    decode_responses=True,
    max_connections=20,
    retry_on_timeout=True,
    socket_connect_timeout=5,
    socket_timeout=5
)

def k_sess(sid: str) -> str:  return f"sess:{sid}"
def k_queue(sid: str) -> str: return f"{k_sess(sid)}:queue"
def k_meta(sid: str) -> str:  return f"{k_sess(sid)}:meta"
def k_result(model: str, h: str) -> str: return f"result:{model}:{h}"
def k_uploads(sid: str) -> str: return f"{k_sess(sid)}:uploads"
def k_client_result(sid: str, model: str, h: str) -> str: return f"client:{sid}:{model}:{h}"

async def ensure_session(sid: str | None) -> str:
    if not sid or not is_valid_sid(sid): sid = uuid.uuid4().hex
    p = redis.pipeline()
    p.hsetnx(k_meta(sid), "created", "1")
    p.expire(k_queue(sid), settings.SESSION_TTL_SECONDS)
    p.expire(k_meta(sid), settings.SESSION_TTL_SECONDS)
    # Uploads stay owned for as long as the session is in use
    p.expire(k_uploads(sid), settings.SESSION_TTL_SECONDS)
    await p.execute()
    return sid

async def get_queue(sid: str) -> dict[str, Any]:
    raw = await redis.get(k_queue(sid))
    return json.loads(raw) if raw else {"items": [], "processing": None, "completed": []}

async def put_queue(sid: str, state: dict[str, Any]) -> None:
    await redis.set(k_queue(sid), json.dumps(state), ex=settings.SESSION_TTL_SECONDS)

async def cache_result(model: str, h: str, payload: dict, ttl: int = 6*60*60) -> None:
    await redis.set(k_result(model, h), json.dumps(payload), ex=ttl)

async def get_result(model: str, h: str) -> dict | None:
    raw = await redis.get(k_result(model, h))
    return json.loads(raw) if raw else None

async def get_results(model: str, hashes: list[str]) -> list[dict | None]:
    """Several cached results in one round trip, in the order asked for."""
    if not hashes:
        return []
    return [json.loads(raw) if raw else None for raw in await redis.mget([k_result(model, h) for h in hashes])]

# --- Upload ownership: which session uploaded which file in uploads/ ---
async def record_upload(sid: str, file_id: str) -> None:
    p = redis.pipeline()
    p.sadd(k_uploads(sid), file_id)
    p.expire(k_uploads(sid), settings.SESSION_TTL_SECONDS)
    await p.execute()

async def owns_upload(sid: str, file_id: str) -> bool:
    return bool(await redis.sismember(k_uploads(sid), file_id))

async def forget_upload(sid: str, file_id: str) -> None:
    await redis.srem(k_uploads(sid), file_id)

async def list_uploads(sid: str) -> set[str]:
    return set(await redis.smembers(k_uploads(sid)))

# --- Client-writable result cache, kept per session and apart from model results ---
async def cache_client_result(sid: str, model: str, h: str, payload: dict, ttl: int = 6*60*60) -> None:
    await redis.set(k_client_result(sid, model, h), json.dumps(payload), ex=ttl)

async def get_client_result(sid: str, model: str, h: str) -> dict | None:
    raw = await redis.get(k_client_result(sid, model, h))
    return json.loads(raw) if raw else None
