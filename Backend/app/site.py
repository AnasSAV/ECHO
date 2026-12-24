"""
The page and the API in one process, for a server without Docker and nginx:

    uvicorn app.site:site --port 8100

The page is the finished build of the frontend (`npm run build`), and the API is under /api.
"""
import os
from pathlib import Path

from starlette.datastructures import URL
from starlette.exceptions import HTTPException
from starlette.responses import PlainTextResponse, RedirectResponse
from starlette.staticfiles import StaticFiles

from app.main import app as api

FRONTEND = Path(os.getenv("FRONTEND_DIR") or Path(__file__).resolve().parents[2] / "Frontend" / "dist")

# The page only loads its own files. Plotly builds functions for 3D plots, hence unsafe-eval
_CONTENT = "; ".join((
    "default-src 'self'", "script-src 'self' 'unsafe-eval'", "style-src 'self' 'unsafe-inline'",
    "img-src 'self' data: blob:", "media-src 'self' data: blob:", "font-src 'self' data:",
    "worker-src 'self' blob:", "object-src 'none'", "base-uri 'self'", "form-action 'self'", "frame-ancestors 'none'",
))
_HEADERS = {
    "Content-Security-Policy": _CONTENT,
    "Permissions-Policy": "camera=(), geolocation=(), microphone=(self)",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Strict-Transport-Security": "max-age=31536000",  # browsers ignore it without HTTPS
    "X-Content-Type-Options": "nosniff",
}


class Page(StaticFiles):
    async def get_response(self, path, scope):
        try:
            response = await super().get_response(path, scope)
        except HTTPException as e:
            # Addresses inside the page, such as /report, are its own business
            if e.status_code != 404 or path.startswith("assets/"):
                raise
            path = "index.html"
            response = await super().get_response(path, scope)
        # Built files have a content hash in their name
        response.headers["Cache-Control"] = "public, max-age=31536000, immutable" if path.startswith("assets/") \
            else "no-cache"
        response.headers.update(_HEADERS)
        return response


class Site:
    def __init__(self, folder: Path = FRONTEND):
        # Without a build, requests for the page fail and say so in the logs
        self.page = Page(directory=folder, html=True, check_dir=False)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await api(scope, receive, send)
        if (b"x-forwarded-proto", b"http") in scope["headers"]:
            # Someone left out the https, without which there is no session and no microphone
            return await RedirectResponse(URL(scope=scope).replace(scheme="https"), 308)(scope, receive, send)
        path = scope["path"]
        if path == "/api" or path.startswith("/api/"):
            # As nginx does it: the API doesn't know about the prefix
            inner = path[4:] or "/"
            return await api({**scope, "path": inner, "raw_path": inner.encode()}, receive, send)
        try:
            await self.page(scope, receive, send)
        except HTTPException as e:
            await PlainTextResponse(e.detail, e.status_code, headers=e.headers)(scope, receive, send)


site = Site()
