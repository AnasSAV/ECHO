"""
Work on many files that goes on by itself: predictions, embeddings, layers, voices or audio features.

A job only makes sure that the result of every file is stored (see results.py), so continuing
one, or starting the same one again, costs nothing for the files that are done. Unfinished jobs
are in the database and continue after a restart.
"""
import asyncio
import json
import logging
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional

from app.core.database import database
from app.core.settings import settings
from app.core.visitors import spend
from app.core.work import AUDIO_THREADS, in_background
from app.services import predictions, voices
from app.services.dataset_service import resolve_file
from app.services.model_registry import OWN

logger = logging.getLogger(__name__)

JobKind = Literal["predictions", "embeddings", "layers", "voices", "audio-features"]
JobState = Literal["running", "paused", "done", "cancelled"]

MAX_JOBS_PER_SESSION = 10
_KEEP_FINISHED_SECONDS = 60 * 60


class TooManyJobs(Exception):
    pass


@dataclass
class Job:
    id: str
    sid: str
    kind: JobKind
    model: str
    dataset: str
    files: list[str]
    state: JobState = "running"
    created_at: float = field(default_factory=time.time)
    # {"filename", "prediction", "error"} per file, in the order they were finished
    outcomes: list[dict] = field(default_factory=list)
    failed: int = 0
    finished_at: Optional[float] = None
    task: Optional[asyncio.Task] = None
    visitor: Optional[str] = None  # not known after a restart

    @property
    def active(self) -> bool:
        return self.state in ("running", "paused")


_jobs: dict[str, Job] = {}


async def _result(job: Job, path: Path) -> Optional[str]:
    if job.kind == "predictions":
        return (await predictions.prediction(job.model, path))["prediction"]
    if job.kind == "embeddings":
        await predictions.embedding(job.model, path)
    elif job.kind == "layers":
        await predictions.layers(job.model, path)
    elif job.kind == "voices":
        await voices.voice(path)
    else:
        await predictions.audio_features(path)
    return None


async def _work(job: Job) -> None:
    done = {outcome["filename"] for outcome in job.outcomes}
    waiting = deque(name for name in job.files if name not in done)

    async def work_through():
        while waiting:
            name = waiting.popleft()
            text, error = None, None
            try:
                text = await _result(job, resolve_file(job.dataset, name, job.sid))
            except (FileNotFoundError, ValueError) as e:
                error = str(e)
            except Exception as e:
                logger.exception("A %s job failed on a file of %s", job.kind, job.dataset)
                error = str(e) or type(e).__name__
            job.failed += error is not None
            job.outcomes.append({"filename": name, "prediction": text, "error": error})
            # Files that are already known take no time at all; let others have a turn
            await asyncio.sleep(0)

    with in_background():
        # A model works on one file at a time anyway
        at_once = AUDIO_THREADS if job.kind == "audio-features" else 1
        await asyncio.gather(*(work_through() for _ in range(at_once)))
    _finish(job, "done")


def _finish(job: Job, state: JobState) -> None:
    job.state = state
    job.finished_at = time.time()
    database().execute("DELETE FROM jobs WHERE id = ?", (job.id,))


def _run(job: Job) -> None:
    job.state = "running"
    job.task = asyncio.create_task(_work(job), name=f"job-{job.id}")


async def _halt(job: Job) -> None:
    if job.task is not None:
        job.task.cancel()
        await asyncio.gather(job.task, return_exceptions=True)
        job.task = None


async def start(sid: str, kind: JobKind, model: str, dataset: str, files: list[str],
                visitor: Optional[str] = None) -> Job:
    """A new job, or the session's unfinished one for the same files, as it is."""
    now = time.time()
    for old in [j for j in _jobs.values() if j.finished_at and now - j.finished_at > _KEEP_FINISHED_SECONDS]:
        del _jobs[old.id]

    files = list(dict.fromkeys(files))
    active = unfinished(sid)
    for job in active:
        if (job.kind, job.model, job.dataset) == (kind, model, dataset) and set(files) <= set(job.files):
            return job
    if len(active) >= MAX_JOBS_PER_SESSION:
        raise TooManyJobs(f"At most {MAX_JOBS_PER_SESSION} jobs can be unfinished. Cancel one first.")

    most = settings.VISITOR_JOBS_AT_ONCE
    if most and visitor and sum(job.active and job.visitor == visitor for job in _jobs.values()) >= most:
        raise TooManyJobs(f"At most {most} jobs can be unfinished on this server. Cancel one or wait for it.")
    spend(visitor, "job files", len(files), settings.VISITOR_JOB_FILES_PER_DAY,
          "You have worked through as many files as this server allows per day. Try again tomorrow, or run ECHO yourself.")

    job = Job(uuid.uuid4().hex, sid, kind, model, dataset, files, visitor=visitor)
    database().execute(
        "INSERT INTO jobs (id, sid, kind, model, dataset, files, paused, created_at) VALUES (?, ?, ?, ?, ?, ?, 0, ?)",
        (job.id, sid, kind, model, dataset, json.dumps(files), job.created_at))
    _jobs[job.id] = job
    _run(job)
    return job


async def settle(job: Job, seconds: float) -> None:
    """Gives a job a moment: when all of its results are known, that is all it takes."""
    if job.task is not None:
        await asyncio.wait({job.task}, timeout=seconds)


def get(sid: str, job_id: str) -> Optional[Job]:
    """A job of this session; others' jobs don't exist as far as it can tell."""
    job = _jobs.get(job_id)
    return job if job is not None and job.sid == sid else None


def unfinished(sid: str) -> list[Job]:
    return [job for job in _jobs.values() if job.sid == sid and job.active]


async def pause(job: Job) -> None:
    if job.state == "running":
        # First, so that nothing else happens to the job while it comes to a halt
        job.state = "paused"
        await _halt(job)
        database().execute("UPDATE jobs SET paused = 1 WHERE id = ?", (job.id,))


async def resume(job: Job) -> None:
    if job.state == "paused" and job.task is None:
        database().execute("UPDATE jobs SET paused = 0 WHERE id = ?", (job.id,))
        _run(job)


async def cancel(job: Job) -> None:
    if job.active:
        _finish(job, "cancelled")
        await _halt(job)


async def cancel_all(sid: str, model: str) -> None:
    """The session's jobs for a model."""
    for job in unfinished(sid):
        if job.model == model:
            await cancel(job)


def restore() -> int:
    """Continues the jobs that a restart interrupted."""
    database().execute("DELETE FROM jobs WHERE created_at < ?", (time.time() - settings.SESSION_TTL_SECONDS,))
    # Users' own models are gone after a restart
    database().execute("DELETE FROM jobs WHERE model LIKE ?", (f"{OWN}%",))
    rows = database().query("SELECT * FROM jobs ORDER BY created_at")
    for row in rows:
        job = Job(row["id"], row["sid"], row["kind"], row["model"], row["dataset"], json.loads(row["files"]),
                  created_at=row["created_at"])
        _jobs[job.id] = job
        if row["paused"]:
            job.state = "paused"
        else:
            _run(job)
    return len(rows)


async def shut_down() -> None:
    """Stops all jobs, which stay in the database."""
    for job in list(_jobs.values()):
        await _halt(job)
    _jobs.clear()
