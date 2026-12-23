import { beforeEach, describe, expect, it, vi } from "vitest";
import { fetchAnalysis, MAX_FILES } from "./analysis";
import { postJson } from "./api";
import { inChunks, timeLeft } from "./jobs";

vi.mock("./api", async (original) => ({ ...(await original<typeof import("./api")>()), postJson: vi.fn() }));

const files = (count: number) => Array.from({ length: count }, (_, i) => `${i}.wav`);

describe("jobs", () => {
  beforeEach(() => vi.mocked(postJson).mockReset().mockResolvedValue({}));

  it("estimates the time left from the steps made so far", () => {
    expect(timeLeft(1, 10, 5)).toBeNull();
    expect(timeLeft(5, 10, 10)).toBe("about 10 s left");
    expect(timeLeft(10, 100, 20)).toBe("about 3 min left");
    // Continued at 90: only the 5 steps since then took these 10 seconds
    expect(timeLeft(95, 100, 10, 90)).toBe("about 10 s left");
  });

  it("stops between chunks when aborted", async () => {
    const controller = new AbortController();
    const done: number[] = [];
    await inChunks(files(10), 4, controller.signal, async () => {}, n => { done.push(n); if (n === 8) controller.abort(); });
    expect(done).toEqual([4, 8]);
  });

  it("analyses more files than fit in one request, then asks for the whole", async () => {
    const progress: number[] = [];
    await fetchAnalysis("audio-features", files(64), "whisper-base", "ravdess", new AbortController().signal, n => progress.push(n));
    const sent = vi.mocked(postJson).mock.calls.map(call => (call[1] as { filenames: string[] }).filenames.length);
    expect(sent).toEqual([10, 10, 10, 10, 10, 10, 4, 64]);
    expect(progress.at(-1)).toBe(64);
  });

  it("sends a small selection at once, and refuses an absurd one", async () => {
    const { signal } = new AbortController();
    await fetchAnalysis("predictions", files(3), "wav2vec2", "ravdess", signal, () => {});
    expect(postJson).toHaveBeenCalledTimes(1);
    await expect(fetchAnalysis("predictions", files(MAX_FILES + 1), "wav2vec2", "ravdess", signal, () => {})).rejects.toThrow(/at most/);
  });
});
