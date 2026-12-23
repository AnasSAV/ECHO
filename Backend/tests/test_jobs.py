"""Jobs work through many files by themselves, and can be paused, cancelled and continued."""
import asyncio
import threading

import pytest

from app.core import database
from app.services import jobs, predictions

FILES = [f"{i}.wav" for i in range(4)]
JOB = {"kind": "predictions", "model": "whisper-base", "dataset": "ravdess", "files": FILES}


@pytest.fixture
async def model(tmp_path, monkeypatch):
    """A model that waits for permission for every file, unless it is let loose."""
    class Model:
        calls: list = []
        loose = True
        permits = threading.Semaphore(0)

        def __call__(self, path):
            name = path.rsplit("/", 1)[-1]
            self.calls.append(name)
            if not self.loose:
                self.permits.acquire(timeout=5)
            if name == "2.wav" and self.broken:
                raise RuntimeError("broken file")
            return f"text of {name}"

        broken = False

    model = Model()
    model.calls = []
    for name in FILES:
        (tmp_path / name).write_bytes(f"{tmp_path}{name}".encode())
    monkeypatch.setitem(predictions.MODEL_FUNCTIONS, "whisper-base", model)

    def resolve(dataset, name, sid=None):
        if not (tmp_path / name).is_file():
            raise FileNotFoundError(f"Dataset file not found: {name}")
        return tmp_path / name

    monkeypatch.setattr(jobs, "resolve_file", resolve)
    yield model
    for _ in FILES:
        model.permits.release()
    await jobs.shut_down()


async def _until(client, job, reached):
    for _ in range(300):
        status = (await client.get(f"/jobs/{job['id']}")).json()
        if reached(status):
            return status
        await asyncio.sleep(0.01)
    raise AssertionError(status)


async def _calls(model, count):
    for _ in range(300):
        if len(model.calls) >= count:
            return
        await asyncio.sleep(0.01)
    raise AssertionError(model.calls)


async def test_a_job_reports_every_file(client, model):
    model.broken = True
    job = (await client.post("/jobs", json={**JOB, "files": [*FILES, "gone.wav", "0.wav"]})).json()
    status = await _until(client, job, lambda s: s["state"] == "done")
    assert (status["done"], status["failed"]) == (5, 2)
    assert status["outcomes"][0] == {"filename": "0.wav", "prediction": "text of 0.wav", "error": None}
    errors = {o["filename"]: o["error"] for o in status["outcomes"] if o["error"]}
    assert errors == {"2.wav": "broken file", "gone.wav": "Dataset file not found: gone.wav"}

    # All known by now, so the answer to the request already has everything
    again = (await client.post("/jobs", json={**JOB, "files": FILES[:2]})).json()
    assert (again["state"], again["done"], len(model.calls)) == ("done", 2, 4)

    later = (await client.get(f"/jobs/{job['id']}?after=4")).json()
    assert (later["done"], [o["filename"] for o in later["outcomes"]]) == (5, ["gone.wav"])
    assert database.database().query("SELECT * FROM jobs") == []


async def test_pause_continue_and_cancel(client, model):
    model.loose = False
    job = (await client.post("/jobs", json=JOB)).json()
    model.permits.release()
    await _until(client, job, lambda s: s["done"] == 1)
    await _calls(model, 2)

    assert (await client.post(f"/jobs/{job['id']}/pause")).json()["state"] == "paused"
    model.permits.release()  # the file it was at is finished, and no other started
    await asyncio.sleep(0.05)
    assert model.calls == ["0.wav", "1.wav"]
    # Asking again gives the same job, still paused
    again = (await client.post("/jobs", json=JOB)).json()
    assert (again["id"], again["state"], again["done"]) == (job["id"], "paused", 1)

    assert (await client.post(f"/jobs/{job['id']}/resume")).json()["state"] == "running"
    await _calls(model, 3)
    assert model.calls == ["0.wav", "1.wav", "2.wav"]  # the result of 1.wav was kept
    assert (await client.delete(f"/jobs/{job['id']}")).json()["state"] == "cancelled"
    model.permits.release()
    await asyncio.sleep(0.05)
    assert model.calls == ["0.wav", "1.wav", "2.wav"]
    for action in ("pause", "resume"):
        assert (await client.post(f"/jobs/{job['id']}/{action}")).json()["state"] == "cancelled"
    assert (await client.post("/jobs", json=JOB)).json()["id"] != job["id"]


async def test_jobs_continue_after_a_restart(client, model):
    model.loose = False
    running = (await client.post("/jobs", json=JOB)).json()
    model.permits.release()
    await _until(client, running, lambda s: s["done"] == 1)
    paused = (await client.post("/jobs", json={**JOB, "dataset": "crema-d"})).json()
    await client.post(f"/jobs/{paused['id']}/pause")

    await jobs.shut_down()
    assert (await client.get(f"/jobs/{running['id']}")).status_code == 404
    model.loose = True
    model.permits.release()
    assert jobs.restore() == 2
    status = await _until(client, running, lambda s: s["state"] == "done")
    assert [o["filename"] for o in status["outcomes"]] == FILES
    assert sorted(model.calls) == FILES
    assert (await client.get(f"/jobs/{paused['id']}")).json()["state"] == "paused"


async def test_users_go_before_jobs(client, model, tmp_path, monkeypatch):
    model.loose = False
    monkeypatch.setattr("app.api.routes.inferences.resolve_file", lambda dataset, name, sid=None: tmp_path / name)
    await client.post("/jobs", json=JOB)
    await _calls(model, 1)
    click = asyncio.create_task(client.post("/inferences/run", json={
        "model": "whisper-base", "dataset": "ravdess", "dataset_file": "3.wav"}))
    await asyncio.sleep(0.05)
    model.permits.release()
    model.permits.release()
    assert (await click).json() == "text of 3.wav"
    assert model.calls[:2] == ["0.wav", "3.wav"]


async def test_embeddings_and_features(client, model, monkeypatch):
    seen = []
    monkeypatch.setattr(predictions, "extract_whisper_embeddings", lambda path, model: seen.append("e") or [1.0, 2.0])
    monkeypatch.setattr(predictions, "extract_audio_frequency_features", lambda path: seen.append("f") or {"tempo": 1.0})
    for kind in ("embeddings", "audio-features"):
        job = (await client.post("/jobs", json={**JOB, "kind": kind})).json()
        status = await _until(client, job, lambda s: s["state"] == "done")
        assert (status["done"], status["failed"], status["outcomes"][0]["prediction"]) == (4, 0, None)
    assert sorted(seen) == ["e"] * 4 + ["f"] * 4


async def test_jobs_belong_to_a_session(client, model):
    model.loose = False
    job = (await client.post("/jobs", json=JOB)).json()
    client.cookies.clear()
    for request in (client.get(f"/jobs/{job['id']}"), client.delete(f"/jobs/{job['id']}"),
                    client.post(f"/jobs/{job['id']}/pause")):
        assert (await request).status_code == 404


async def test_a_reloaded_page_finds_its_jobs(client, model):
    model.loose = False
    assert (await client.get("/jobs")).json() == []
    job = (await client.post("/jobs", json=JOB)).json()
    model.permits.release()
    await _until(client, job, lambda s: s["done"] == 1)
    found = (await client.get("/jobs")).json()
    assert [(j["id"], j["dataset"], j["done"], j["outcomes"]) for j in found] == [(job["id"], "ravdess", 1, [])]
    await client.delete(f"/jobs/{job['id']}")
    assert (await client.get("/jobs")).json() == []


async def test_requests_that_make_no_sense(client, model, monkeypatch):
    for change, status in (({"kind": "dance"}, 422), ({"files": []}, 422), ({"model": "x"}, 400)):
        assert (await client.post("/jobs", json={**JOB, **change})).status_code == status
    model.loose = False
    monkeypatch.setattr(jobs, "MAX_JOBS_PER_SESSION", 1)
    await client.post("/jobs", json=JOB)
    r = await client.post("/jobs", json={**JOB, "dataset": "crema-d"})
    assert r.status_code == 429 and "Cancel one" in r.json()["detail"]
