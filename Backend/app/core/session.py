from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware
from .settings import settings
from .redis import ensure_session
from .security import is_valid_sid

class SessionMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        raw_sid = request.cookies.get(settings.SESSION_COOKIE_NAME)
        # Only accept IDs in the format the server issues; anything else gets a fresh session.
        sid = await ensure_session(raw_sid if is_valid_sid(raw_sid) else None)
        request.state.sid = sid
        resp: Response = await call_next(request)
        if raw_sid != sid:
            resp.set_cookie(
                settings.SESSION_COOKIE_NAME, sid,
                max_age=settings.SESSION_TTL_SECONDS,
                httponly=True, secure=settings.COOKIE_SECURE,
                samesite=settings.COOKIE_SAMESITE, domain=settings.COOKIE_DOMAIN, path="/",
            )
        return resp
