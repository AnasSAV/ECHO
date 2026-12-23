import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { postJson } from "@/lib/api";
import { SaliencyVisualization } from "./SaliencyVisualization";

vi.mock("@/lib/api", async (original) => ({ ...(await original<typeof import("@/lib/api")>()), postJson: vi.fn() }));

const response = {
  model: "whisper-base",
  method: "gradient",
  target: "the transcript",
  total_duration: 4,
  analysed_duration: 4,
  segments: [
    { start_time: 1, end_time: 2, saliency: 3, intensity: 1, word: "hello" },
    { start_time: 3, end_time: 4, saliency: -1, intensity: 0, word: "world" },
  ],
  words: [{ text: "hello", timestamp: [1, 2] }, { text: "world", timestamp: [3, 4] }],
  series: [0, 1, 0, 0],
};

const props = { selectedFile: "a.mp3", dataset: "common-voice", method: null, onMethodChange: vi.fn() };

describe("SaliencyVisualization", () => {
  beforeEach(() => {
    vi.mocked(postJson).mockReset();
    vi.mocked(postJson).mockResolvedValue(response as never);
  });

  it("asks each model for a method it has", async () => {
    const { rerender } = render(<SaliencyVisualization {...props} model="whisper-base" />);
    await waitFor(() => expect(postJson).toHaveBeenCalled());
    expect(vi.mocked(postJson).mock.calls[0][1]).toMatchObject({ method: "gradient" });
    rerender(<SaliencyVisualization {...props} model="wav2vec2" />);
    await waitFor(() => expect(vi.mocked(postJson).mock.lastCall?.[1]).toMatchObject({ method: "gradcam" }));
  });

  it("places words at the time they were spoken", async () => {
    render(<SaliencyVisualization {...props} model="whisper-base" />);
    const hello = await screen.findByTitle(/Word: hello/);
    expect(hello.style.left).toBe("25%");
    expect(hello.style.width).toBe("25%");
    expect(screen.getByTitle(/Word: world/).title).toContain("works against the output");
    expect(screen.getByText(/led to the transcript/)).toBeInTheDocument();
  });

  it("uses the cache unless asked to compute again", async () => {
    render(<SaliencyVisualization {...props} model="whisper-base" />);
    await screen.findByTitle(/Word: hello/);
    fireEvent.click(screen.getByRole("button", { name: "Compute again" }));
    await waitFor(() => expect(postJson).toHaveBeenCalledTimes(2));
    expect(vi.mocked(postJson).mock.calls.map(call => (call[1] as unknown as { no_cache: boolean }).no_cache)).toEqual([false, true]);
  });

  it("can be cancelled and computed after all", async () => {
    vi.mocked(postJson).mockImplementationOnce(() => new Promise(() => {}));
    render(<SaliencyVisualization {...props} model="whisper-base" />);
    fireEvent.click(await screen.findByRole("button", { name: /^Cancel/ }));
    expect(vi.mocked(postJson).mock.calls[0][2]?.aborted).toBe(true);
    fireEvent.click(screen.getByRole("button", { name: "Compute it after all" }));
    expect(await screen.findByTitle(/Word: hello/)).toBeInTheDocument();
  });
});
