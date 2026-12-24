"""Limits per visitor, for servers that are open to everyone."""
import asyncio
import io
import time

import numpy as np
import pytest
import soundfile as sf
from httpx import ASGITransport, AsyncClient

from app.core import visitors
from app.core.settings import settings
from app.core.visitors import VisitorLimits, visitor_of
from app.main import app
from app.services import jobs


@pytest.fixture(autouse=True)
def nobody_yet(monkeypatch):
    visitors.forget_all()
    monkeypatch.setattr(settings, "VISITOR_ADDRESS_HEADER", "CF-Connecting-IP")
    yield
    visitors.forget_all()


def _from(address: str) -> dict:
    return {"CF-Connecting-IP": address}


def _wav(seconds: float) -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, 0.1 * np.sin(np.arange(int(seconds * 8000)) / 5), 8000, format="WAV")
    return buffer.getvalue()


def _scope(*headers, client=("10.0.0.1", 1)) -> dict:
    return {"headers": [(k.encode(), v.encode()) for k, v in headers], "client": client}


class TestWhoIsAsking:
    def test_the_proxy_says_who_it_is(self):
        assert visitor_of(_scope(("cf-connecting-ip", "203.0.113.7"))) == "203.0.113.7"

    def test_nobody_else_is_believed(self, monkeypatch):
        monkeypatch.setattr(settings, "VISITOR_ADDRESS_HEADER", "")
        assert visitor_of(_scope(("cf-connecting-ip", "203.0.113.7"))) == "10.0.0.1"

    def test_one_ipv6_network_is_one_visitor(self):
        one, two = (visitor_of(_scope(("cf-connecting-ip", ip))) for ip in ("2001:db8:1:2::1", "2001:db8:1:2:ffff::9"))
        assert one == two != visitor_of(_scope(("cf-connecting-ip", "2001:db8:1:3::1")))

    def test_nonsense_is_one_visitor(self):
        assert visitor_of(_scope(("cf-connecting-ip", "a" * 9999))) == "unknown"


class TestRequests:
    async def test_no_limit_unless_set(self, client):
        assert {(await client.get("/health")).status_code for _ in range(50)} == {200}

    async def test_too_many_requests_are_refused_for_that_visitor_only(self, client, monkeypatch):
        monkeypatch.setattr(settings, "VISITOR_REQUESTS_PER_MINUTE", 5)
        answers = [await client.get("/health", headers=_from("203.0.113.1")) for _ in range(7)]
        assert [a.status_code for a in answers] == [200] * 5 + [429] * 2
        assert "Too many requests" in answers[-1].json()["detail"] and answers[-1].headers["retry-after"]
        assert (await client.get("/health", headers=_from("203.0.113.2"))).status_code == 200

    async def test_a_new_session_does_not_help(self, monkeypatch):
        monkeypatch.setattr(settings, "VISITOR_REQUESTS_PER_MINUTE", 2)
        codes = []
        for _ in range(3):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as fresh:
                codes.append((await fresh.get("/health", headers=_from("203.0.113.1"))).status_code)
        assert codes == [200, 200, 429]

    async def test_requests_are_allowed_again_after_a_while(self, client, monkeypatch):
        monkeypatch.setattr(settings, "VISITOR_REQUESTS_PER_MINUTE", 60)
        for _ in range(60):
            await client.get("/health", headers=_from("203.0.113.1"))
        visitors._visitors["203.0.113.1"].seen = time.monotonic() - 3
        assert (await client.get("/health", headers=_from("203.0.113.1"))).status_code == 200


class TestWork:
    async def _run(self, requests: list[tuple[str, str]]):
        """Sends requests that take a moment; returns the most that ran at once, per visitor."""
        running, most = {}, {}

        async def slow(scope, receive, send):
            who = scope["state"]["visitor"]
            running[who] = running.get(who, 0) + 1
            most[who] = max(most.get(who, 0), running[who])
            await asyncio.sleep(0.02)
            running[who] -= 1
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b""})

        async with AsyncClient(transport=ASGITransport(app=VisitorLimits(slow)), base_url="http://test") as c:
            answers = await asyncio.gather(*(c.post(path, headers=_from(who)) for who, path in requests))
        return most, [a.status_code for a in answers]

    async def test_work_waits_for_its_turn(self, monkeypatch):
        monkeypatch.setattr(settings, "VISITOR_WORK_AT_ONCE", 2)
        most, codes = await self._run([("203.0.113.1", "/inferences/run")] * 8 + [("203.0.113.2", "/probe")] * 3)
        assert most == {"203.0.113.1": 2, "203.0.113.2": 2} and set(codes) == {200}

    async def test_other_requests_do_not_wait(self, monkeypatch):
        monkeypatch.setattr(settings, "VISITOR_WORK_AT_ONCE", 1)
        most, _ = await self._run([("203.0.113.1", "/jobs")] * 5)
        assert most == {"203.0.113.1": 5}

    async def test_a_flood_is_refused(self, monkeypatch):
        monkeypatch.setattr(settings, "VISITOR_WORK_AT_ONCE", 6)
        _, codes = await self._run([("203.0.113.1", "/saliency/generate")] * 60)
        assert codes.count(429) == 20
        assert visitors._visitors["203.0.113.1"].waiting == 0


class TestUploads:
    async def _upload(self, client, seconds=1.0, who="203.0.113.1"):
        return await client.post("/upload", headers=_from(who), data={"model": "none"},
                                 files={"file": ("a.wav", _wav(seconds), "audio/wav")})

    async def test_uploads_per_day(self, client, monkeypatch):
        monkeypatch.setattr(settings, "VISITOR_UPLOAD_MB_PER_DAY", 1)
        seconds = 30  # 480 KB
        codes = [(await self._upload(client, seconds)).status_code for _ in range(3)]
        assert codes == [200, 200, 429]
        assert (await self._upload(client, seconds, "203.0.113.2")).status_code == 200

    async def test_an_upload_that_hides_its_size_counts_as_well(self, client, monkeypatch):
        monkeypatch.setattr(settings, "VISITOR_UPLOAD_MB_PER_DAY", 1)

        async def pieces():
            yield b'--x\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\nContent-Type: audio/wav\r\n\r\n'
            for _ in range(30):
                yield b"x" * 100_000

        answer = await client.post("/upload", content=pieces(), headers={
            **_from("203.0.113.1"), "content-type": "multipart/form-data; boundary=x"})
        assert answer.status_code == 429 and "1 MB per day" in answer.json()["detail"]

    async def test_a_full_server_takes_no_more(self, client, monkeypatch):
        monkeypatch.setattr(settings, "MAX_UPLOADS_GB", 1)
        monkeypatch.setattr(visitors, "_size_of", lambda folder: 2 * 1024 ** 3)
        # The size is only measured once a minute, so use limits that haven't measured yet
        async with AsyncClient(transport=ASGITransport(app=VisitorLimits(app)), base_url="http://test") as fresh:
            answer = await self._upload(fresh)
            assert answer.status_code == 507 and "no room" in answer.json()["detail"]
            assert (await fresh.get("/health")).status_code == 200

    async def test_long_recordings_are_refused(self, client, monkeypatch):
        monkeypatch.setattr(settings, "MAX_CLIP_SECONDS", 60)
        answer = await self._upload(client, 61)
        assert answer.status_code == 413 and "60 seconds" in answer.json()["detail"]
        assert (await self._upload(client, 59)).status_code == 200

    async def test_long_recordings_are_refused_in_datasets(self, client, monkeypatch):
        monkeypatch.setattr(settings, "MAX_CLIP_SECONDS", 60)
        await client.post("/upload/dataset/create", data={"dataset_name": "mine"})
        answer = await client.post("/upload/dataset/mine/files", files=[
            ("files", ("long.wav", _wav(61), "audio/wav")), ("files", ("short.wav", _wav(1), "audio/wav"))])
        assert answer.status_code == 207 and [f["filename"] for f in answer.json()["uploaded_files"]] == ["short.wav"]

    async def test_recordings_belong_to_who_uploaded_them(self, client):
        file_id = (await self._upload(client)).json()["file_id"]
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as other:
            for path in ("/upload/file/", "/upload/metadata/"):
                assert (await client.get(path + file_id)).status_code == 200
                assert (await other.get(path + file_id)).status_code == 404


class TestJobs:
    @pytest.fixture(autouse=True)
    async def no_others(self):
        # Each test has an event loop of its own, and jobs can only be stopped in theirs
        jobs._jobs.clear()
        yield
        await jobs.shut_down()

    async def _start(self, client, files, who="203.0.113.1", kind="audio-features"):
        return await client.post("/jobs", headers=_from(who), json={
            "kind": kind, "model": "whisper-base", "dataset": "custom:none", "files": files})

    async def test_files_per_day(self, client, monkeypatch):
        monkeypatch.setattr(settings, "VISITOR_JOB_FILES_PER_DAY", 3)
        assert (await self._start(client, ["a", "b"])).status_code == 200
        answer = await self._start(client, ["c", "d"])
        assert answer.status_code == 429 and "per day" in answer.json()["detail"]
        assert (await self._start(client, ["c", "d"], "203.0.113.2")).status_code == 200

    async def test_unfinished_jobs_of_all_sessions_count(self, client, monkeypatch):
        async def forever(*_):
            await asyncio.sleep(60)

        monkeypatch.setattr(settings, "VISITOR_JOBS_AT_ONCE", 1)
        monkeypatch.setattr(jobs, "_result", forever)
        monkeypatch.setattr(jobs, "resolve_file", lambda *_: None)
        assert (await self._start(client, ["a"])).status_code == 200
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as other:
            assert (await self._start(other, ["b"])).status_code == 429

    async def test_own_models_per_day(self, client, monkeypatch):
        monkeypatch.setattr(settings, "VISITOR_OWN_MODELS_PER_DAY", 1)
        codes = [(await client.post("/models/own", headers=_from("203.0.113.1"),
                                    json={"source": "not a model"})).status_code for _ in range(2)]
        assert codes[0] != 429 and codes[1] == 429
