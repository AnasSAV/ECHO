"""Jobs: work on many files that goes on in the background."""
from fastapi import APIRouter, HTTPException, Query, Request

from app.api.common import batch_or_400, get_session_id, model_or_400
from app.api.schemas import JobRequest, JobStatus
from app.services import jobs

router = APIRouter()


def _status(job: jobs.Job, after: int = 0) -> dict:
    return {
        "id": job.id, "kind": job.kind, "model": job.model, "dataset": job.dataset, "state": job.state,
        "total": len(job.files), "done": len(job.outcomes), "failed": job.failed, "outcomes": job.outcomes[after:],
    }


def _job_or_404(request: Request, job_id: str) -> jobs.Job:
    job = jobs.get(get_session_id(request), job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="There is no such job")
    return job


@router.post("/jobs", response_model=JobStatus)
async def start_job(http_request: Request, request: JobRequest):
    """
    Works through files of a dataset and stores the results. If the session has an unfinished job
    for the same files, the answer is that one.
    """
    model_or_400(http_request, request.model)
    try:
        job = await jobs.start(get_session_id(http_request), request.kind, request.model, request.dataset,
                               batch_or_400(request.files), http_request.state.visitor)
    except jobs.TooManyJobs as e:
        raise HTTPException(status_code=429, detail=str(e))
    await jobs.settle(job, 0.2)
    return _status(job)


@router.get("/jobs", response_model=list[JobStatus])
async def unfinished_jobs(http_request: Request):
    """The session's jobs that are running or paused, without their outcomes"""
    sid = get_session_id(http_request)
    return [_status(job, len(job.outcomes)) for job in jobs.unfinished(sid)] if sid else []


@router.get("/jobs/{job_id}", response_model=JobStatus)
async def job_status(http_request: Request, job_id: str, after: int = Query(0, ge=0)):
    """How far a job is. `after`: how many outcomes the caller already has."""
    return _status(_job_or_404(http_request, job_id), after)


@router.post("/jobs/{job_id}/pause", response_model=JobStatus)
async def pause_job(http_request: Request, job_id: str):
    job = _job_or_404(http_request, job_id)
    await jobs.pause(job)
    return _status(job)


@router.post("/jobs/{job_id}/resume", response_model=JobStatus)
async def resume_job(http_request: Request, job_id: str):
    job = _job_or_404(http_request, job_id)
    await jobs.resume(job)
    return _status(job)


@router.delete("/jobs/{job_id}", response_model=JobStatus)
async def cancel_job(http_request: Request, job_id: str):
    """Stops a job. What it has done is kept."""
    job = _job_or_404(http_request, job_id)
    await jobs.cancel(job)
    return _status(job)
