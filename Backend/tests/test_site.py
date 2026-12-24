"""The page and the API from one process."""
import pytest
from httpx import ASGITransport, AsyncClient

from app.site import Site


@pytest.fixture
async def visitor(tmp_path):
    (tmp_path / "assets").mkdir()
    (tmp_path / "index.html").write_text("<div id=root></div>")
    (tmp_path / "assets" / "app-1a2b.js").write_text("1")
    async with AsyncClient(transport=ASGITransport(app=Site(tmp_path)), base_url="http://test") as client:
        yield client


async def test_page(visitor):
    for path in ("/", "/report?model=wavlm"):
        answer = await visitor.get(path)
        assert "id=root" in answer.text and answer.headers["cache-control"] == "no-cache"
        assert "frame-ancestors 'none'" in answer.headers["content-security-policy"]


async def test_built_files_are_kept_by_the_browser(visitor):
    assert "immutable" in (await visitor.get("/assets/app-1a2b.js")).headers["cache-control"]
    assert (await visitor.get("/assets/old.js")).status_code == 404


async def test_api(visitor):
    assert (await visitor.get("/api/health")).json()["status"] == "ok"
    assert (await visitor.get("/api/nothing")).json() == {"detail": "Not Found"}
    assert "sid" in visitor.cookies


async def test_without_https_visitors_are_sent_on(visitor):
    answer = await visitor.get("/report?model=wavlm", headers={"X-Forwarded-Proto": "http"})
    assert answer.status_code == 308 and answer.headers["location"] == "https://test/report?model=wavlm"
    assert (await visitor.get("/", headers={"X-Forwarded-Proto": "https"})).status_code == 200


@pytest.mark.parametrize("path", ["/../app/main.py", "/%2e%2e/%2e%2e/etc/passwd", "/assets/..%2f..%2fmain.py"])
async def test_nothing_else_is_served(visitor, path):
    answer = await visitor.get(path)
    assert answer.status_code in (404, 405) or "id=root" in answer.text
