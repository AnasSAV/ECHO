"""
Where heavy work runs: a few lanes of threads, apart from the ones that answer simple requests.

Every model has a lane of its own with a single thread, since a model can only do one thing at a
time. In a lane, what a user is waiting for goes before the work of jobs; asking twice for the
same thing runs it once; and what nobody waits for any more is dropped before it starts.
"""
import asyncio
import heapq
import itertools
import os
import threading
from concurrent.futures import Future
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from enum import IntEnum
from typing import Any, Callable, Hashable, Optional


class Priority(IntEnum):
    USER = 0        # someone is waiting for it
    BACKGROUND = 1  # part of a job


_priority: ContextVar[Priority] = ContextVar("priority", default=Priority.USER)


@contextmanager
def in_background():
    """Work started inside goes behind what users are waiting for."""
    token = _priority.set(Priority.BACKGROUND)
    try:
        yield
    finally:
        _priority.reset(token)


class _Task:
    def __init__(self, call: Callable[[], Any], key: Optional[Hashable], priority: Priority):
        self.call = call
        self.key = key
        self.priority = priority
        self.future: Future = Future()
        self.waiting = 0
        self.started = False


class Lane:
    def __init__(self, name: str, threads: int = 1):
        self.name = name
        self._size = threads
        self._threads: list[threading.Thread] = []
        self._changed = threading.Condition()
        self._order = itertools.count()
        self._queue: list[tuple[Priority, int, _Task]] = []
        self._by_key: dict[Hashable, _Task] = {}
        self._closed = False

    async def run(self, call: Callable, *args, key: Optional[Hashable] = None) -> Any:
        """`call(*args)` in this lane. Calls with the same key that overlap share one run."""
        task = self._join(call, args, key)
        try:
            # Shielded: giving up must not cancel it for others who wait for the same task
            return await asyncio.shield(asyncio.wrap_future(task.future))
        finally:
            self._leave(task)

    def _join(self, call: Callable, args: tuple, key: Optional[Hashable]) -> _Task:
        priority = _priority.get()
        with self._changed:
            task = self._by_key.get(key) if key is not None else None
            if task is None:
                context = copy_context()
                task = _Task(lambda: context.run(call, *args), key, priority)
                if key is not None:
                    self._by_key[key] = task
                self._push(task)
            elif priority < task.priority and not task.started:
                # A job got here first, but now someone waits for it. The old entry is skipped later
                task.priority = priority
                self._push(task)
            task.waiting += 1
            return task

    def _push(self, task: _Task) -> None:
        heapq.heappush(self._queue, (task.priority, next(self._order), task))
        if len(self._threads) < self._size:
            thread = threading.Thread(target=self._work, name=f"{self.name}-{len(self._threads)}", daemon=True)
            self._threads.append(thread)
            thread.start()
        self._changed.notify()

    def _leave(self, task: _Task) -> None:
        with self._changed:
            task.waiting -= 1
            if task.waiting or task.started:
                return
            task.started = True  # so that no thread takes it
            self._forget(task)
        task.future.cancel()

    def _forget(self, task: _Task) -> None:
        if task.key is not None and self._by_key.get(task.key) is task:
            del self._by_key[task.key]

    def close(self) -> None:
        """Ends the threads once nothing is waiting."""
        with self._changed:
            self._closed = True
            self._changed.notify_all()

    def _next(self) -> Optional[_Task]:
        with self._changed:
            while True:
                while not self._queue:
                    if self._closed:
                        # Whatever still comes gets a new thread
                        self._threads.remove(threading.current_thread())
                        return None
                    self._changed.wait()
                task = heapq.heappop(self._queue)[2]
                if not task.started:
                    task.started = True
                    # From here on it can't be cancelled
                    if task.future.set_running_or_notify_cancel():
                        return task
                    self._forget(task)

    def _work(self) -> None:
        while True:
            task = self._next()
            if task is None:
                return
            result, error = None, None
            try:
                result = task.call()
            except BaseException as e:
                error = e
            with self._changed:
                self._forget(task)
            if error is not None:
                task.future.set_exception(error)
            else:
                task.future.set_result(result)
            # An idle thread must not hold on to the last result
            del task, result, error


_lanes: dict[str, Lane] = {}
_lanes_lock = threading.Lock()


def model_lane(model: str) -> Lane:
    with _lanes_lock:
        return _lanes.setdefault(model, Lane(model))


def drop_lane(model: str) -> None:
    """For a model that is gone."""
    with _lanes_lock:
        lane = _lanes.pop(model, None)
    if lane is not None:
        lane.close()


# Reading and changing audio, which needs no model
AUDIO_THREADS = max(1, min(4, (os.cpu_count() or 1) // 2))
audio_lane = Lane("audio", AUDIO_THREADS)
# Placing embeddings in 2D or 3D. One at a time: UMAP crashes when two threads run it
plot_lane = Lane("plot")
# Training the many small classifiers of layer_probe.py, which use several processors by themselves
probe_lane = Lane("probe")
