"""The lanes that heavy work runs in, and what happens to requests nobody waits for any more."""
import asyncio
import threading
import time

import pytest

from app.core.disconnect import CancelOnDisconnect
from app.core.work import Lane, in_background


class Blocker:
    """Keeps a lane busy until it is let go."""

    def __init__(self, lane):
        self.go = threading.Event()
        self.started = threading.Event()
        self.task = asyncio.create_task(lane.run(self._wait))

    def _wait(self):
        self.started.set()
        self.go.wait(5)

    async def begun(self):
        await asyncio.to_thread(self.started.wait, 5)
        return self


async def _settled():
    for _ in range(5):
        await asyncio.sleep(0)


async def test_what_a_user_waits_for_goes_before_jobs():
    lane, order = Lane("test"), []
    blocker = await Blocker(lane).begun()
    tasks = []
    with in_background():
        tasks += [asyncio.create_task(lane.run(order.append, f"job {i}")) for i in range(3)]
    await _settled()
    tasks.append(asyncio.create_task(lane.run(order.append, "click")))
    await _settled()
    blocker.go.set()
    await asyncio.gather(blocker.task, *tasks)
    assert order == ["click", "job 0", "job 1", "job 2"]


async def test_the_same_work_is_done_once_and_moves_up_for_a_user():
    lane, order = Lane("test"), []
    blocker = await Blocker(lane).begun()

    def work(name):
        order.append(name)
        return name

    with in_background():
        tasks = [asyncio.create_task(lane.run(work, name, key=name)) for name in ("a", "b")]
    await _settled()
    tasks.append(asyncio.create_task(lane.run(work, "b", key="b")))
    await _settled()
    blocker.go.set()
    assert await asyncio.gather(*tasks) == ["a", "b", "b"]
    assert order == ["b", "a"]
    assert await lane.run(work, "b", key="b") == "b"
    assert order == ["b", "a", "b"]  # only overlapping calls share a run


async def test_waiting_work_is_dropped_only_when_nobody_wants_it():
    lane, order = Lane("test"), []
    blocker = await Blocker(lane).begun()
    alone = asyncio.create_task(lane.run(order.append, "alone", key="alone"))
    first, second = (asyncio.create_task(lane.run(order.append, "shared", key="shared")) for _ in range(2))
    await _settled()
    alone.cancel()
    first.cancel()
    await _settled()
    blocker.go.set()
    await second
    await lane.run(order.append, "last")
    assert order == ["shared", "last"]


async def test_started_work_is_finished_and_errors_reach_everyone():
    lane, done = Lane("test"), []
    blocker = Blocker(lane)
    await blocker.begun()
    blocker.task.cancel()
    await _settled()
    blocker.go.set()

    def fail():
        done.append(True)
        raise ValueError("no")

    waiting = [asyncio.create_task(lane.run(fail, key="fail")) for _ in range(2)]
    results = await asyncio.gather(*waiting, return_exceptions=True)
    assert [str(r) for r in results] == ["no", "no"] and len(done) == 1
    assert await lane.run(lambda: "still working") == "still working"


async def test_lanes_do_not_hold_each_other_up():
    slow, fast = Lane("slow"), Lane("fast", 2)
    blocker = await Blocker(slow).begun()
    start = time.monotonic()
    await asyncio.gather(*(fast.run(time.sleep, 0.1) for _ in range(2)))
    assert time.monotonic() - start < 0.19
    blocker.go.set()
    await blocker.task


@pytest.mark.parametrize("path, stopped", [("/inferences/run", True), ("/upload", False)])
async def test_giving_up_stops_requests_that_compute(path, stopped):
    events = []
    leave = asyncio.Event()

    async def app(scope, receive, send):
        assert (await receive())["body"] == b"{}"
        events.append("started")
        try:
            await asyncio.sleep(0.05)
            events.append("finished")
        except asyncio.CancelledError:
            events.append("cancelled")
            raise

    messages = iter([{"type": "http.request", "body": b"{}", "more_body": False}])

    async def receive():
        for message in messages:
            return message
        await leave.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        raise AssertionError("nobody is listening")

    asyncio.get_running_loop().call_later(0.01, leave.set)
    await CancelOnDisconnect(app, ("/inferences/",))({"type": "http", "path": path}, receive, send)
    assert events == ["started", "cancelled" if stopped else "finished"]


async def test_a_burst_leaves_room_for_simple_requests(client, monkeypatch):
    """More waiting predictions than the shared thread pool has threads"""
    from app.services import dataset_service, predictions
    go = threading.Event()
    monkeypatch.setitem(predictions.MODEL_FUNCTIONS, "whisper-base", lambda path: go.wait(5) and "text")
    monkeypatch.setattr(predictions, "file_fingerprint", lambda path: path.name)
    monkeypatch.setattr("app.api.routes.inferences.resolve_file", lambda dataset, name, sid=None: dataset_service.DATA_DIR / name)
    burst = [asyncio.create_task(client.post("/inferences/run", json={
        "model": "whisper-base", "dataset": "ravdess", "dataset_file": f"{i}.wav"})) for i in range(80)]
    await asyncio.sleep(0.2)
    start = time.monotonic()
    await client.get("/evaluation?model=wav2vec2&dataset=custom:none")
    assert time.monotonic() - start < 1
    go.set()
    assert {r.json() for r in await asyncio.gather(*burst)} == {"text"}
