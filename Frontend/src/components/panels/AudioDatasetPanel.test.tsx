import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AudioDatasetPanel } from "./AudioDatasetPanel";

const metadata: Record<string, Array<Record<string, string>>> = {
  "common-voice": [{ filename: "dir/a.mp3", text: "a" }, { filename: "dir/b.mp3", text: "b" }],
  "crema-d": [{ filename: "broken.mp3" }, { filename: "a.mp3" }],
  tess: Array.from({ length: 1000 }, (_, i) => ({ filename: `${i}.wav` })),
  "custom:mine": [{ filename: "c.wav" }],
};
const upload = { file_id: "u1.wav", filename: "mine.wav", file_path: "uploads/u1.wav", message: "File uploaded successfully" };

let runs: Array<Record<string, unknown>>;
let checks: Array<Record<string, unknown>>;
let unfinished: unknown[];

beforeEach(() => {
  runs = [];
  checks = [];
  unfinished = [];
  vi.stubGlobal("fetch", async (url: string, init?: RequestInit) => {
    const body = init?.body ? JSON.parse(init.body as string) : undefined;
    const reply = (data: unknown) => new Response(JSON.stringify(data));
    if (url.endsWith("/metadata")) return reply(metadata[decodeURIComponent(url.split("/")[2])]);
    if (url.endsWith("/batch-check")) {
      checks.push(body);
      return reply({ cached_results: { "a.mp3": "cached a" }, missing_files: ["b.mp3"] });
    }
    if (init?.method === "DELETE") return reply({});
    if (url.endsWith("/jobs") && !body) return reply(unfinished);
    if (url.includes("/jobs/")) return reply({ ...(unfinished[0] as object), state: "running", outcomes: [{ filename: "7.wav", prediction: "from before", error: null }] });
    runs.push(body);
    const outcomes = body.files.map((filename: string) => (
      filename === "broken.mp3" ? { filename, prediction: null, error: "unreadable" } : { filename, prediction: "fresh", error: null }));
    return reply({ id: "job", ...body, state: "done", total: outcomes.length, done: outcomes.length, failed: 0, outcomes });
  });
});
afterEach(() => vi.unstubAllGlobals());

const makeProps = () => ({
  model: "whisper-base",
  dataset: "common-voice",
  onPredictionsUpdate: vi.fn(),
  onBatchInferenceStart: vi.fn(),
  onBatchInferenceComplete: vi.fn(),
  onRowsChange: vi.fn(),
});

describe("AudioDatasetPanel", () => {
  it("shows cached predictions and runs only the missing files", async () => {
    const props = makeProps();
    render(<AudioDatasetPanel {...props} />);
    await waitFor(() => expect(props.onBatchInferenceComplete).toHaveBeenCalled());
    expect(props.onPredictionsUpdate.mock.calls).toEqual([[{ "dir/a.mp3": "cached a" }], [{ "dir/b.mp3": "fresh" }]]);
    expect(runs).toEqual([{ kind: "predictions", model: "whisper-base", dataset: "common-voice", files: ["b.mp3"] }]);
    expect(props.onRowsChange).toHaveBeenCalledWith(metadata["common-voice"], "common-voice");
  });

  it("keeps going, with the same dataset, when a file is uploaded meanwhile", async () => {
    const props = makeProps();
    const { rerender } = render(<AudioDatasetPanel {...props} />);
    await waitFor(() => expect(props.onBatchInferenceStart).toHaveBeenCalled());
    rerender(<AudioDatasetPanel {...props} uploadedFiles={[upload]} />);
    expect(screen.getByText("mine.wav")).toBeInTheDocument();
    await waitFor(() => expect(props.onBatchInferenceComplete).toHaveBeenCalled());
    expect(runs.map(r => r.dataset)).toEqual(["common-voice"]);
    expect(checks).toHaveLength(1);
  });

  it("never checks one dataset's files against another", async () => {
    const props = makeProps();
    const { rerender } = render(<AudioDatasetPanel {...props} />);
    await waitFor(() => expect(checks).toHaveLength(1));
    rerender(<AudioDatasetPanel {...props} dataset="custom:mine" />);
    await waitFor(() => expect(checks).toHaveLength(2));
    expect(checks[1]).toMatchObject({ dataset: "custom:mine", files: ["c.wav"] });
  });

  it("marks files that the model failed on", async () => {
    const consoleError = vi.spyOn(console, "error").mockImplementation(() => {});
    const props = makeProps();
    render(<AudioDatasetPanel {...props} dataset="crema-d" />);
    await waitFor(() => expect(props.onBatchInferenceComplete).toHaveBeenCalled());
    expect(await screen.findByText("Failed")).toBeInTheDocument();
    expect(Object.assign({}, ...props.onPredictionsUpdate.mock.calls.map(([news]) => news))).toEqual({ "a.mp3": "cached a" });
    consoleError.mockRestore();
  });

  it("doesn't ask for a file of a large dataset that was predicted on selection", async () => {
    render(<AudioDatasetPanel {...makeProps()} dataset="tess" predictionMap={{ "5.wav": "angry" }} />);
    expect(await screen.findByText("999 of 1,000 files have no prediction yet")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Predict all" }));
    expect(await screen.findByText("Every file predicted")).toBeInTheDocument();
    expect(runs[0].files).toHaveLength(999);
  });

  it("asks how many files of a large dataset to predict", async () => {
    const props = makeProps();
    render(<AudioDatasetPanel {...props} dataset="tess" />);
    expect(await screen.findByText("1,000 of 1,000 files have no prediction yet")).toBeInTheDocument();
    expect(runs).toEqual([]);

    fireEvent.click(screen.getByRole("button", { name: "Predict 300 at random" }));
    expect(await screen.findByText("700 of 1,000 files have no prediction yet")).toBeInTheDocument();
    expect(new Set(runs[0].files as string[]).size).toBe(300);
    expect(screen.queryByText("Every file predicted")).toBeNull();

    fireEvent.click(screen.getByRole("button", { name: "Predict all" }));
    expect(await screen.findByText("Every file predicted")).toBeInTheDocument();
    expect(new Set(runs.flatMap(run => run.files as string[])).size).toBe(1000);
    expect(runs[1].files).toHaveLength(700);
  });

  it("follows work on a large dataset that was started earlier", async () => {
    unfinished = [{ id: "old", kind: "predictions", model: "whisper-base", dataset: "tess", state: "running", total: 1000, done: 1, failed: 0, outcomes: [] }];
    const props = makeProps();
    render(<AudioDatasetPanel {...props} dataset="tess" />);
    expect(await screen.findByText(/^1 of 1000/)).toBeInTheDocument();
    expect(props.onPredictionsUpdate).toHaveBeenCalledWith({ "7.wav": "from before" });
    expect(runs).toEqual([]);
  });
});
