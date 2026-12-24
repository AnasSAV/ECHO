import { ApiError, deleteJson, getJson, postJson, type Schema } from "./api";

export type JobRequest = Schema["JobRequest"];
export type JobStatus = Schema["JobStatus"];

const FIRST_LOOK = 150;
const SLOWEST_LOOK = 1000;
/** How long to wait for a backend that doesn't answer, e.g. because it restarts */
const PATIENCE = 60_000;

/** Cancellations on their way. The same work started meanwhile would join the job that is about to end. */
let ending: Promise<unknown> | null = null;
const endsWith = (cancelled: Promise<unknown>) => {
  const all: Promise<unknown> = Promise.all([ending, cancelled]).then(() => { if (ending === all) ending = null; });
  ending = all;
};

export interface JobHandle {
  pause: () => void;
  resume: () => void;
  /** Cancels the job, and reports nothing any more. */
  stop: () => void;
  /** Reports nothing any more, but lets the job go on. */
  leave: () => void;
}

/**
 * Starts work on many files, which goes on in the backend even if the page is closed; if it is
 * already going on, this follows it. So does the id of a job instead of a request. `onUpdate` gets the state of the job, with only those
 * outcomes that are new since the last time.
 */
export function startJob(request: JobRequest | string, onUpdate: (status: JobStatus) => void, onError: (error: Error) => void): JobHandle {
  let id = typeof request === "string" ? request : null;
  let seen = 0;
  let stopped = false;
  let isCancelled = false;
  let timer: ReturnType<typeof setTimeout> | undefined;
  let wait = FIRST_LOOK;
  let silentSince: number | null = null;
  let starting: Promise<unknown> = Promise.resolve();

  const receive = (status: JobStatus, after: number) => {
    silentSince = null;
    if (stopped) return;
    // Two answers may overlap when the job is paused while its progress is asked for
    const outcomes = status.outcomes.slice(seen - after);
    seen += outcomes.length;
    onUpdate({ ...status, outcomes });
    if (status.state === "running") lookLater();
  };
  const lookLater = () => {
    clearTimeout(timer);
    timer = setTimeout(look, wait);
    wait = Math.min(SLOWEST_LOOK, wait * 1.5);
  };
  const fail = (error: unknown) => {
    if (stopped) return;
    const status = error instanceof ApiError ? error.status : null;
    if (status === 404 && id !== null && typeof request !== "string") {
      // The backend lost it; what was done is stored, so starting again costs little
      id = null;
      begin();
      return;
    }
    silentSince ??= Date.now();
    if ((status === null || status >= 500) && Date.now() - silentSince < PATIENCE) {
      wait = SLOWEST_LOOK;
      clearTimeout(timer);
      timer = setTimeout(id === null ? begin : look, wait);
      return;
    }
    onError(error instanceof Error ? error : new Error("Unknown error"));
  };
  const look = () => {
    const after = seen;
    getJson("/jobs/{job_id}", { params: { job_id: id! }, query: { after } }).then(status => receive(status, after)).catch(fail);
  };
  const begin = () => {
    if (typeof request === "string") {
      look();
      return;
    }
    if (ending) {
      void ending.then(() => { if (!stopped) begin(); });
      return;
    }
    starting = postJson("/jobs", request).then(status => {
      id = status.id;
      seen = 0;
      // Stopped before there was anything to cancel
      if (isCancelled) return cancel();
      receive(status, 0);
    }).catch(fail);
  };
  const cancel = async () => {
    if (id !== null) await deleteJson("/jobs/{job_id}", { job_id: id }).catch(() => { /* it is gone already, or ends by itself */ });
  };
  const tell = (path: "/jobs/{job_id}/pause" | "/jobs/{job_id}/resume") => {
    if (id === null || stopped) return;
    wait = FIRST_LOOK;
    postJson(path, undefined, undefined, { job_id: id }).then(look).catch(fail);
  };
  begin();

  return {
    pause: () => tell("/jobs/{job_id}/pause"),
    resume: () => tell("/jobs/{job_id}/resume"),
    stop: () => {
      stopped = true;
      isCancelled = true;
      clearTimeout(timer);
      endsWith(id === null ? starting : cancel());
    },
    leave: () => {
      stopped = true;
      clearTimeout(timer);
    },
  };
}

/** Runs a job to its end. Aborting the signal cancels it, and rejects. */
export function runJob(request: JobRequest, signal: AbortSignal, onProgress: (status: JobStatus) => void): Promise<JobStatus> {
  return new Promise((resolve, reject) => {
    const aborted = () => {
      job.stop();
      reject(new DOMException("Cancelled", "AbortError"));
    };
    const settle = () => signal.removeEventListener("abort", aborted);
    const job = startJob(request, status => {
      onProgress(status);
      if (status.state === "done") {
        settle();
        resolve(status);
      } else if (status.state === "cancelled") {
        settle();
        reject(new Error("The job was cancelled in another window."));
      }
    }, error => {
      settle();
      reject(error);
    });
    if (signal.aborted) aborted();
    else signal.addEventListener("abort", aborted);
  });
}

/** Rough time that is left, judged by the steps made in `seconds`. A job may have been continued at `doneBefore`. Null while there is too little to judge by. */
export function timeLeft(done: number, total: number, seconds: number, doneBefore = 0): string | null {
  const steps = done - doneBefore;
  if (steps < 2 || seconds < 2 || done >= total) return null;
  const left = (seconds / steps) * (total - done);
  return left < 60 ? `about ${Math.max(5, Math.ceil(left / 5) * 5)} s left` : `about ${Math.round(left / 60)} min left`;
}
