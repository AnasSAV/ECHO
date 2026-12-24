"""
Regression tests for the security hardening: session ID validation, path confinement,
cross-session isolation, result-cache scoping, debug routes and request size limits.
"""
import io
import shutil
import uuid
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from httpx import ASGITransport, AsyncClient
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from app.main import app
from app.core import redis as redis_module
from app.core.limits import BodySizeLimitMiddleware
from app.core.security import UPLOAD_DIR, is_valid_sid, safe_filename, resolve_upload_path
from app.services import custom_dataset_service, results
from app.services.custom_dataset_service import CustomDatasetManager


def _wav_bytes(seconds: float = 0.2, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.zeros(int(seconds * sr), dtype=np.float32), sr, format="WAV")
    return buf.getvalue()


async def _new_session(client: AsyncClient) -> str:
    sid = (await client.get("/session")).json()["sid"]
    assert is_valid_sid(sid)
    return sid


@pytest.fixture
async def other_client():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test", follow_redirects=True) as ac:
        yield ac


@pytest.fixture(autouse=True)
def _remove_new_upload_entries():
    """Remove any files or session folders a test leaves in uploads/."""
    custom_dataset_service.SESSIONS_BASE_DIR.mkdir(parents=True, exist_ok=True)
    before = set(UPLOAD_DIR.iterdir()) | set(custom_dataset_service.SESSIONS_BASE_DIR.iterdir())
    yield
    for p in (set(UPLOAD_DIR.iterdir()) | set(custom_dataset_service.SESSIONS_BASE_DIR.iterdir())) - before:
        shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)


@pytest.fixture
def cleanup_paths():
    paths: list[Path] = []
    yield paths
    for p in paths:
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        else:
            p.unlink(missing_ok=True)


# --- Session IDs -------------------------------------------------------------------

@pytest.mark.parametrize("bad_sid", ["../../etc", "/tmp/evil", "abc", "A" * 32, "g" * 32])
async def test_invalid_session_cookie_is_replaced(client, bad_sid):
    r = await client.get("/session", cookies={"sid": bad_sid})
    sid = r.json()["sid"]
    assert sid != bad_sid and is_valid_sid(sid)
    assert f"sid={sid}" in r.headers.get("set-cookie", "")


async def test_valid_session_cookie_is_kept(client):
    sid = await _new_session(client)
    r = await client.get("/session")
    assert r.json()["sid"] == sid
    assert "set-cookie" not in r.headers


def test_dataset_manager_rejects_invalid_session_id():
    for bad in ["../..", "/tmp/x", "", "not-a-sid"]:
        with pytest.raises(ValueError):
            CustomDatasetManager(bad)


# --- Path confinement ---------------------------------------------------------------

@pytest.mark.parametrize("name", ["..", "../x", "/tmp/x", "a/b", ".hidden", "x" * 65, "a:b", ""])
async def test_create_dataset_rejects_unsafe_names(client, name):
    await _new_session(client)
    r = await client.post("/upload/dataset/create", data={"dataset_name": name})
    assert r.status_code in (400, 422)  # 422: FastAPI rejects an empty required form field


def test_dataset_dir_cannot_escape_session():
    manager = CustomDatasetManager(uuid.uuid4().hex)
    try:
        for bad in ["..", "../..", "/etc"]:
            with pytest.raises(ValueError):
                manager._dataset_dir(bad)
    finally:
        shutil.rmtree(manager.datasets_dir.parent, ignore_errors=True)


async def test_delete_dataset_dotdot_does_not_delete_session(client, cleanup_paths):
    sid = await _new_session(client)
    session_dir = custom_dataset_service.SESSIONS_BASE_DIR / sid
    cleanup_paths.append(session_dir)
    assert (await client.post("/upload/dataset/create", data={"dataset_name": "keep"})).status_code == 201

    r = await client.delete("/upload/dataset/%2E%2E")
    assert r.status_code == 404
    assert (session_dir / "datasets" / "keep").is_dir()
    assert (await client.get("/upload/dataset/keep/metadata")).status_code == 200


async def test_uploaded_filename_is_confined_to_dataset(client, cleanup_paths, tmp_path):
    sid = await _new_session(client)
    cleanup_paths.append(custom_dataset_service.SESSIONS_BASE_DIR / sid)
    assert (await client.post("/upload/dataset/create", data={"dataset_name": "probe"})).status_code == 201

    escaped = tmp_path / "escaped.wav"
    for evil in ["../../../escaped.wav", str(escaped)]:
        r = await client.post(
            "/upload/dataset/probe/files",
            files={"files": (evil, _wav_bytes(), "audio/wav")},
        )
        assert r.status_code == 200, r.text
    assert not escaped.exists()
    stored = {f["filename"] for f in r.json()["dataset_metadata"]["files"]}
    assert all("/" not in name and not name.startswith(".") for name in stored)
    dataset_dir = custom_dataset_service.SESSIONS_BASE_DIR / sid / "datasets" / "probe"
    assert all((dataset_dir / name).is_file() for name in stored)


def test_safe_filename():
    assert safe_filename("../../a b.wav") == "a_b.wav"
    assert safe_filename("C:\\x\\..\\y.wav") == "y.wav"
    with pytest.raises(ValueError):
        safe_filename("..")


@pytest.mark.parametrize("path", ["/etc/passwd", "/etc/shadow", "../README.md", "uploads/../app/main.py", "uploads/sessions"])
async def test_inference_rejects_paths_outside_uploads(client, path):
    r = await client.post("/inferences/run", json={"model": "whisper-base", "file_path": path})
    assert r.status_code == 404
    assert r.json()["detail"] == "Audio file not found"


async def test_saliency_and_perturb_reject_paths_outside_uploads(client, tmp_path):
    outside = tmp_path / "x.wav"
    outside.write_bytes(_wav_bytes())
    r = await client.post("/saliency/generate", json={"model": "whisper-base", "file_path": str(outside)})
    assert r.status_code == 404
    r = await client.post("/perturb", json={"file_path": str(outside), "perturbations": []})
    assert r.status_code == 404


def test_resolve_upload_path_excludes_session_datasets(cleanup_paths):
    nested = UPLOAD_DIR / "sessions" / uuid.uuid4().hex / "a.wav"
    nested.parent.mkdir(parents=True, exist_ok=True)
    nested.write_bytes(b"x")
    cleanup_paths.append(nested.parent)
    with pytest.raises(FileNotFoundError):
        resolve_upload_path(str(nested))


async def test_upload_file_route_rejects_dotdot(client):
    # Percent-encoded so the client does not collapse it before it reaches the route
    assert (await client.get("/upload/file/%2E%2E")).status_code == 404


# --- Cross-session isolation --------------------------------------------------------

async def test_other_session_cannot_read_custom_dataset(client, other_client, cleanup_paths):
    sid_a = await _new_session(client)
    await _new_session(other_client)
    cleanup_paths.append(custom_dataset_service.SESSIONS_BASE_DIR / sid_a)
    r = await client.post("/upload/dataset/create", data={"dataset_name": "mine"})
    assert r.json()["dataset_name"] == "custom:mine"
    await client.post("/upload/dataset/mine/files", files={"files": ("a.wav", _wav_bytes(), "audio/wav")})

    assert len((await client.get("/custom%3Amine/metadata")).json()) == 1
    # The new format resolves in the caller's own session: B sees nothing of A's
    r = await other_client.get("/custom%3Amine/metadata")
    assert r.status_code == 200 and r.json() == []
    # The legacy format with A's session ID is refused for B
    assert (await other_client.get(f"/custom%3A{sid_a}%3Amine/metadata")).status_code == 404
    assert (await other_client.get(f"/custom%3A{sid_a}%3Amine/file/a.wav")).status_code == 404


async def test_upload_list_and_delete_are_per_session(client, other_client, cleanup_paths):
    sid_a = await _new_session(client)
    await _new_session(other_client)
    file_id = f"{uuid.uuid4()}.wav"
    path = UPLOAD_DIR / file_id
    path.write_bytes(_wav_bytes())
    cleanup_paths.append(path)
    await redis_module.record_upload(sid_a, file_id)

    assert [f["file_id"] for f in (await client.get("/upload/list")).json()["files"]] == [file_id]
    assert (await other_client.get("/upload/list")).json()["files"] == []

    for url in (f"/upload/file/{file_id}", f"/upload/metadata/{file_id}"):
        assert (await client.get(url)).status_code == 200
        assert (await other_client.get(url)).status_code == 404
    assert (await other_client.delete(f"/upload/{file_id}")).status_code == 404
    assert path.exists()
    assert (await client.delete(f"/upload/{file_id}")).status_code == 200
    assert not path.exists()


async def test_dataset_responses_do_not_expose_session_id(client, cleanup_paths):
    sid = await _new_session(client)
    cleanup_paths.append(custom_dataset_service.SESSIONS_BASE_DIR / sid)
    r = await client.post("/upload/dataset/create", data={"dataset_name": "d1"})
    assert sid not in r.text
    assert sid not in (await client.get("/upload/dataset/list")).text


# --- Result cache -------------------------------------------------------------------

async def test_results_endpoint_cannot_poison_model_cache(client, other_client):
    await _new_session(client)
    await _new_session(other_client)
    key = "whisper-base_0123456789abcdef0123456789abcdef"
    assert (await client.post(f"/results/whisper-base/{key}", json={"prediction": "POISON"})).status_code == 200

    assert results.get("whisper-base", key) is None
    assert (await client.get(f"/results/whisper-base/{key}")).json()["cached"] is True
    assert (await other_client.get(f"/results/whisper-base/{key}")).json()["cached"] is False


# --- Debug routes, CORS, size limits ------------------------------------------------

async def test_debug_routes_disabled_by_default(client):
    assert (await client.get("/debug/session")).status_code == 404
    assert (await client.get("/inferences/attention-pairs-test")).status_code in (404, 405)


async def test_upload_test_does_not_leak_server_path(client):
    assert "upload_dir" not in (await client.get("/upload/test")).json()


async def test_no_wildcard_cors_on_file_routes(client, cleanup_paths):
    file_id = f"{uuid.uuid4()}.wav"
    path = UPLOAD_DIR / file_id
    path.write_bytes(_wav_bytes())
    cleanup_paths.append(path)
    await redis_module.record_upload(await _new_session(client), file_id)
    r = await client.get(f"/upload/file/{file_id}", headers={"Origin": "http://evil.example"})
    assert r.status_code == 200
    assert r.headers.get("access-control-allow-origin") != "*"
    r = await client.get(f"/upload/file/{file_id}", headers={"Origin": "http://localhost:8080"})
    assert r.headers.get("access-control-allow-origin") == "http://localhost:8080"


def _echo_app(max_bytes: int):
    async def echo(request: Request):
        body = await request.body()
        return JSONResponse({"size": len(body)})
    return BodySizeLimitMiddleware(Starlette(routes=[Route("/", echo, methods=["POST"])]), max_bytes=max_bytes)


async def test_body_size_limit_by_content_length():
    async with AsyncClient(transport=ASGITransport(app=_echo_app(100)), base_url="http://test") as ac:
        assert (await ac.post("/", content=b"x" * 50)).status_code == 200
        assert (await ac.post("/", content=b"x" * 101)).status_code == 413


async def test_body_size_limit_for_chunked_body():
    async def gen():
        for _ in range(5):
            yield b"x" * 40

    async with AsyncClient(transport=ASGITransport(app=_echo_app(100)), base_url="http://test") as ac:
        assert (await ac.post("/", content=gen())).status_code == 413


async def test_upload_rejects_files_over_limit(client, monkeypatch):
    from app.core import security
    monkeypatch.setattr(security.settings, "MAX_UPLOAD_MB", 0)
    before = set(UPLOAD_DIR.iterdir())
    r = await client.post(
        "/upload",
        files={"file": ("big.wav", _wav_bytes(), "audio/wav")},
        data={"model": "whisper-base"},
    )
    assert r.status_code == 413
    assert set(UPLOAD_DIR.iterdir()) == before


@pytest.mark.parametrize("endpoint", ["audio-frequency-batch", "wav2vec2-batch", "whisper-batch"])
async def test_batch_endpoints_reject_paths_outside_uploads(client, endpoint, tmp_path):
    outside = tmp_path / "outside.wav"
    outside.write_bytes(_wav_bytes())
    names = [str(outside), "../README.md", "../../../etc/hostname", "sessions"]
    r = await client.post(f"/inferences/{endpoint}", json={"filenames": names})
    # Nothing outside uploads/ is processed, so the batch has no usable files
    assert r.status_code == 404
