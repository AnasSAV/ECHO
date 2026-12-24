import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { fetchAnalysis, MAX_FILES } from "./analysis";
import { runJob, startJob, timeLeft, type JobStatus } from "./jobs";

const files = ["a", "b", "c", "d"];
const request = { kind: "predictions" as const, model: "whisper-base", dataset: "ravdess", files };

/** A backend with one job; `done` files are finished, and requests can be made to fail. */
class Backend {
  done = 0;
  state: JobStatus["state"] = "running";
  calls: string[] = [];
  failWith: number | "offline" | null = null;
  started = 0;

  fetch = async (url: string, init?: RequestInit) => {
    const { pathname, searchParams } = new URL(url, "http://x");
    this.calls.push(`${init?.method ?? "GET"} ${pathname.replace("/api", "")}${searchParams.has("after") ? ` after ${searchParams.get("after")}` : ""}`);
    if (this.failWith === "offline") throw new TypeError("Failed to fetch");
    // Only a known job can be lost
    if (this.failWith === 404 && pathname.endsWith("/jobs")) this.failWith = null;
    if (this.failWith !== null) return new Response("{}", { status: this.failWith });
    if (pathname.startsWith("/api/inferences")) return new Response(JSON.stringify({ summary: "of all files" }));
    if (init?.method === "DELETE") this.state = "cancelled";
    if (pathname.endsWith("/pause")) this.state = "paused";
    if (pathname.endsWith("/resume")) this.state = "running";
    if (pathname.endsWith("/jobs")) {
      this.started++;
      this.state = "running";
    }
    if (this.done >= files.length && this.state === "running") this.state = "done";
    const outcomes = files.slice(0, this.done).map(filename => ({ filename, prediction: `text ${filename}`, error: null }));
    return new Response(JSON.stringify({
      id: `job${this.started}`, ...request, state: this.state, total: files.length, done: this.done, failed: 0,
      outcomes: outcomes.slice(Number(searchParams.get("after") ?? 0)),
    }));
  };
}

let backend: Backend;
beforeEach(() => {
  vi.useFakeTimers();
  backend = new Backend();
  vi.stubGlobal("fetch", backend.fetch);
});
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});
const pass = (ms = 1500) => vi.advanceTimersByTimeAsync(ms);

function follow() {
  const seen: string[] = [];
  const states: string[] = [];
  const onError = vi.fn();
  const job = startJob(request, status => {
    states.push(`${status.state} ${status.done}`);
    seen.push(...status.outcomes.map(outcome => outcome.filename));
  }, onError);
  return { job, seen, states, onError };
}

describe("startJob", () => {
  it("reports every outcome once, until the job is done", async () => {
    const { seen, states } = follow();
    await pass();
    backend.done = 2;
    await pass();
    backend.done = 4;
    await pass();
    expect(seen).toEqual(files);
    expect(states[0]).toBe("running 0");
    expect(states.at(-1)).toBe("done 4");
    const calls = backend.calls.length;
    await pass(10_000);
    expect(backend.calls).toHaveLength(calls);
  });

  it("pauses, continues, and cancels when stopped", async () => {
    const { job, seen, states } = follow();
    backend.done = 1;
    await pass();
    job.pause();
    await pass();
    expect(states.at(-1)).toBe("paused 1");
    const calls = backend.calls.length;
    await pass(5000);
    expect(backend.calls).toHaveLength(calls);
    job.resume();
    backend.done = 3;
    await pass();
    expect(seen).toEqual(["a", "b", "c"]);
    job.stop();
    await pass(5000);
    expect(backend.calls.at(-1)).toBe("DELETE /jobs/job1");
  });

  it("cancels a job that was stopped before the backend had answered", async () => {
    const { job, states } = follow();
    job.stop();
    await pass();
    expect(backend.calls).toEqual(["POST /jobs", "DELETE /jobs/job1"]);
    expect(states).toEqual([]);
  });

  it("waits for a backend that restarts, and starts again if the job was lost", async () => {
    const { seen, onError, states } = follow();
    backend.done = 1;
    await pass();
    for (const failure of ["offline", 502] as const) {
      backend.failWith = failure;
      await pass(5000);
    }
    backend.failWith = 404;
    backend.done = 4;
    await pass(3000);
    expect(onError).not.toHaveBeenCalled();
    expect(states.at(-1)).toBe("done 4");
    expect(new Set(seen)).toEqual(new Set(files));
    expect(backend.started).toBe(2);
  });

  it("gives up when starting again finds nothing either", async () => {
    const { onError } = follow();
    await pass();
    vi.stubGlobal("fetch", async () => new Response("{}", { status: 404 }));
    await pass(5000);
    expect(onError).toHaveBeenCalledTimes(1);
  });

  it("gives up when the request is refused, or the backend stays away", async () => {
    backend.failWith = 429;
    const refused = follow();
    await pass();
    expect(refused.onError).toHaveBeenCalledTimes(1);
    backend.failWith = "offline";
    const away = follow();
    await pass(120_000);
    expect(away.onError).toHaveBeenCalledTimes(1);
  });
});

describe("runJob", () => {
  it("ends when the job does", async () => {
    const progress: number[] = [];
    const result = runJob(request, new AbortController().signal, status => progress.push(status.done));
    await pass();
    backend.done = 4;
    await pass();
    expect((await result).state).toBe("done");
    expect(progress.at(-1)).toBe(4);
  });

  it("cancels the job when aborted, and fails when another window cancels it", async () => {
    const controller = new AbortController();
    const mine = runJob(request, controller.signal, () => {});
    const refusal = expect(mine).rejects.toThrow("Cancelled");
    await pass();
    controller.abort();
    await refusal;
    await pass();
    expect(backend.calls.at(-1)).toBe("DELETE /jobs/job1");

    const theirs = expect(runJob(request, new AbortController().signal, () => {})).rejects.toThrow(/another window/);
    await pass();
    backend.state = "cancelled";
    await pass();
    await theirs;
  });
});

it.each([["at once", false], ["when it has started", true]])("starts work again that was cancelled %s", async (_, hasStarted) => {
  const controller = new AbortController();
  const first = expect(runJob(request, controller.signal, () => {})).rejects.toThrow("Cancelled");
  if (hasStarted) await pass();
  controller.abort();
  const again = runJob(request, new AbortController().signal, () => {});
  await first;
  await vi.waitFor(() => expect(backend.calls.filter(call => !call.startsWith("GET"))).toEqual(["POST /jobs", "DELETE /jobs/job1", "POST /jobs"]));
  backend.done = 4;
  await pass();
  expect((await again).state).toBe("done");
});

describe("fetchAnalysis", () => {
  it("has a job do the work, then asks for the summary", async () => {
    const { signal } = new AbortController();
    backend.done = 4;
    expect(await fetchAnalysis("audio-features", files, "whisper-base", "ravdess", signal, () => {}))
      .toEqual({ type: "audio-features", data: { summary: "of all files" } });
    expect(backend.calls).toEqual(["POST /jobs", "POST /inferences/audio-frequency-batch"]);
    await expect(fetchAnalysis("predictions", Array(MAX_FILES + 1).fill("a"), "wav2vec2", "ravdess", signal, () => {})).rejects.toThrow(/at most/);
  });
});

it("estimates the time left from the steps made so far", () => {
  expect(timeLeft(1, 10, 5)).toBeNull();
  expect(timeLeft(5, 10, 10)).toBe("about 10 s left");
  expect(timeLeft(10, 100, 20)).toBe("about 3 min left");
  // Continued at 90: only the 5 steps since then took these 10 seconds
  expect(timeLeft(95, 100, 10, 90)).toBe("about 10 s left");
});

it("follows a job by its id, and leaves it alone when told to", async () => {
  backend.started = 1;
  backend.done = 2;
  const seen: string[] = [];
  const onError = vi.fn();
  const job = startJob("job1", status => seen.push(...status.outcomes.map(outcome => outcome.filename)), onError);
  await pass();
  job.leave();
  backend.done = 4;
  await pass(5000);
  expect(seen).toEqual(["a", "b"]);
  expect(backend.calls.some(call => /^(POST|DELETE)/.test(call))).toBe(false);

  // One that is gone can't be started again without knowing what it did
  backend.failWith = 404;
  startJob("job1", () => {}, onError);
  await pass();
  expect(onError).toHaveBeenCalledTimes(1);
});
