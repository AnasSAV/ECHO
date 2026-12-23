import { render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AudioDatasetPanel } from "./AudioDatasetPanel";

const metadata: Record<string, Array<Record<string, string>>> = {
  "common-voice": [{ filename: "dir/a.mp3", text: "a" }, { filename: "dir/b.mp3", text: "b" }],
  "custom:mine": [{ filename: "c.wav" }],
};
const upload = { file_id: "u1.wav", filename: "mine.wav", file_path: "uploads/u1.wav", message: "File uploaded successfully" };

let runs: Array<Record<string, unknown>>;
let checks: Array<Record<string, unknown>>;

beforeEach(() => {
  runs = [];
  checks = [];
  vi.stubGlobal("fetch", async (url: string, init?: RequestInit) => {
    const body = init?.body ? JSON.parse(init.body as string) : undefined;
    const reply = (data: unknown) => new Response(JSON.stringify(data));
    if (url.endsWith("/metadata")) return reply(metadata[decodeURIComponent(url.split("/")[2])]);
    if (url.endsWith("/batch-check")) {
      checks.push(body);
      return reply({ cached_results: { "a.mp3": "cached a" }, missing_files: ["b.mp3"] });
    }
    runs.push(body);
    return reply("fresh");
  });
});
afterEach(() => vi.unstubAllGlobals());

const makeProps = () => ({
  model: "whisper-base",
  dataset: "common-voice",
  onPredictionUpdate: vi.fn(),
  onBatchInferenceStart: vi.fn(),
  onBatchInferenceComplete: vi.fn(),
  onAvailableFilesChange: vi.fn(),
});

describe("AudioDatasetPanel", () => {
  it("shows cached predictions and runs only the missing files", async () => {
    const props = makeProps();
    render(<AudioDatasetPanel {...props} />);
    await waitFor(() => expect(props.onBatchInferenceComplete).toHaveBeenCalled());
    expect(props.onPredictionUpdate.mock.calls).toEqual([["dir/a.mp3", "cached a"], ["dir/b.mp3", "fresh"]]);
    expect(runs).toEqual([{ model: "whisper-base", dataset: "common-voice", dataset_file: "b.mp3" }]);
    expect(props.onAvailableFilesChange).toHaveBeenCalledWith(["a.mp3", "b.mp3"], "common-voice");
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
});
