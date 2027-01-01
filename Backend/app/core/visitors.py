"""
What one visitor may use up, for a server that is open to everyone. Every limit is off unless its
setting says otherwise (settings.py).

A visitor is an address on the internet, as a session costs nothing: whoever drops the cookie gets
a new one. People behind the same address, such as in a university, share the limits. Addresses
are only held in memory, and forgotten after a day.
"""
import asyncio
import ipaddress
import time
from pathlib import Path

from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse

from .security import UPLOAD_DIR
from .settings import settings

_MB = 1024 * 1024
# Requests that make a model or the processor work while someone waits
_WORK = ("/inferences/", "/saliency/", "/robustness", "/probe", "/voices/", "/perturb", "/assistant/")
_STORES = ("/upload", "/perturb")
_MOST_WAITING = 40
_MEASURE_UPLOADS_SECONDS = 60


class LimitReached(HTTPException):
    def __init__(self, detail: str, status_code: int = 429, retry_after: int = 60):
        super().__init__(status_code, detail, {"Retry-After": str(retry_after)})


def _answer(refusal: LimitReached) -> JSONResponse:
    return JSONResponse({"detail": refusal.detail}, refusal.status_code, refusal.headers)


def visitor_of(scope) -> str:
    """Who a request comes from. For IPv6 that is the network, as one computer has countless addresses."""
    address = None
    if settings.VISITOR_ADDRESS_HEADER:
        wanted = settings.VISITOR_ADDRESS_HEADER.lower().encode()
        address = next((value.decode("latin-1") for name, value in scope["headers"] if name == wanted), None)
    if address is None:
        address = (scope.get("client") or ("unknown",))[0]
    try:
        ip = ipaddress.ip_address(address.strip())
    except ValueError:
        return "unknown"
    if ip.version == 6:
        return str(ip.ipv4_mapped or ipaddress.ip_network((ip, 64), strict=False).network_address)
    return str(ip)


class _Visitor:
    def __init__(self):
        self.allowance = float(settings.VISITOR_REQUESTS_PER_MINUTE)
        self.seen = time.monotonic()
        self.day = 0
        self.spent: dict[str, int] = {}
        self.working = asyncio.Semaphore(settings.VISITOR_WORK_AT_ONCE or 1)
        self.waiting = 0


_visitors: dict[str, _Visitor] = {}


def _get(name: str) -> _Visitor:
    now, day = time.monotonic(), int(time.time() // 86400)
    if len(_visitors) > 10_000:
        for old in [n for n, v in _visitors.items() if v.day != day or (not v.spent and now - v.seen > 120)]:
            if not _visitors[old].waiting:
                del _visitors[old]
    visitor = _visitors.setdefault(name, _Visitor())
    if visitor.day != day:
        visitor.day, visitor.spent = day, {}
    return visitor


def forget_all() -> None:
    _visitors.clear()


def spend(name: str | None, what: str, amount: int, limit: int, refusal: str) -> None:
    """Counts towards a limit for one day, or refuses if it doesn't fit any more."""
    if not limit or name is None:
        return
    spent = _get(name).spent
    if spent.get(what, 0) + amount > limit:
        raise LimitReached(refusal, retry_after=3600)
    spent[what] = spent.get(what, 0) + amount


def _may_ask(visitor: _Visitor) -> bool:
    """Lets a visitor ask in bursts, but not more often than the limit in the long run."""
    limit = settings.VISITOR_REQUESTS_PER_MINUTE
    now = time.monotonic()
    visitor.allowance = min(limit, visitor.allowance + (now - visitor.seen) * limit / 60)
    visitor.seen = now
    if limit and visitor.allowance < 1:
        return False
    visitor.allowance -= 1
    return True


class _Uploads:
    """How much room all uploads take up. Measured now and then, and added up in between."""

    def __init__(self):
        self.size, self.measured = 0, None

    async def full(self) -> bool:
        if self.measured is None or time.monotonic() - self.measured > _MEASURE_UPLOADS_SECONDS:
            self.measured = time.monotonic()
            self.size = await asyncio.to_thread(_size_of, UPLOAD_DIR)
        return self.size > settings.MAX_UPLOADS_GB * 1024 * _MB


def _size_of(folder: Path) -> int:
    total = 0
    for path in folder.rglob("*"):
        try:
            total += path.stat().st_size if path.is_file() else 0
        except OSError:
            pass  # deleted just now
    return total


class VisitorLimits:
    def __init__(self, app):
        self.app = app
        self.uploads = _Uploads()

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        name = visitor_of(scope)
        scope.setdefault("state", {})["visitor"] = name
        try:
            visitor = _get(name)
            if not _may_ask(visitor):
                raise LimitReached("Too many requests. Wait a minute and try again.")
            if scope["method"] == "POST" and scope["path"].startswith(_STORES):
                receive, send = await self._stored(scope, receive, send, name)
            if settings.VISITOR_WORK_AT_ONCE and scope["method"] == "POST" and scope["path"].startswith(_WORK):
                return await self._in_turn(visitor, scope, receive, send)
        except LimitReached as refusal:
            return await _answer(refusal)(scope, receive, send)
        await self.app(scope, receive, send)

    async def _in_turn(self, visitor: _Visitor, scope, receive, send):
        """A visitor's requests wait for each other, so that others get their turn at the models."""
        if visitor.waiting >= _MOST_WAITING:
            raise LimitReached("Too many requests at once. Wait until the others are answered.", retry_after=10)
        visitor.waiting += 1
        try:
            async with visitor.working:
                await self.app(scope, receive, send)
        finally:
            visitor.waiting -= 1

    async def _stored(self, scope, receive, send, name: str):
        """Counts what is uploaded, also when the request doesn't say its size beforehand."""
        if settings.MAX_UPLOADS_GB and await self.uploads.full():
            raise LimitReached("The server has no room for more recordings right now. Try again later.", 507, 3600)
        limit = settings.VISITOR_UPLOAD_MB_PER_DAY * _MB
        refusal = f"You can upload {settings.VISITOR_UPLOAD_MB_PER_DAY} MB per day. Try again tomorrow."
        announced = next((int(v) for n, v in scope["headers"] if n == b"content-length" and v.isdigit()), 0)
        if limit and _get(name).spent.get("uploads", 0) + announced > limit:
            raise LimitReached(refusal, retry_after=3600)

        refused = None

        async def counted():
            nonlocal refused
            message = await receive()
            if message["type"] == "http.request":
                size = len(message.get("body", b""))
                self.uploads.size += size
                try:
                    spend(name, "uploads", size, limit, refusal)
                except LimitReached as reached:
                    refused = reached
                    raise
            return message

        async def explained(message):
            """What reads the request only knows that reading failed, so the reason is put in here."""
            if refused is None:
                await send(message)
            elif message["type"] == "http.response.start":
                await _answer(refused)(scope, receive, send)

        return counted, explained
