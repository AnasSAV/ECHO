import { act, renderHook, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { usePredictions } from "./usePredictions";

const upload = { file_id: "u1.wav", filename: "mine.wav", file_path: "uploads/u1.wav", message: "File uploaded successfully" };

// Each request stays pending until the test answers it
function stubFetch() {
  const calls: Array<{ url: string; body: Record<string, unknown>; signal: AbortSignal; answer: (data: unknown, status?: number) => void }> = [];
  vi.stubGlobal("fetch", (url: string, init: RequestInit) => new Promise<Response>(resolve => {
    calls.push({
      url,
      body: JSON.parse(init.body as string),
      signal: init.signal as AbortSignal,
      answer: (data, status = 200) => resolve(new Response(JSON.stringify(data), { status })),
    });
  }));
  return calls;
}

afterEach(() => vi.unstubAllGlobals());

describe("usePredictions", () => {
  const base = { model: "whisper-base", dataset: "common-voice", perturbation: null, onPrediction: vi.fn() };

  it("ignores the answer for a file that is no longer selected", async () => {
    const calls = stubFetch();
    const { result, rerender } = renderHook(props => usePredictions(props), { initialProps: { ...base, selection: "a.mp3" } });
    rerender({ ...base, selection: "b.mp3" });
    expect(calls).toHaveLength(2);
    expect(calls[0].signal.aborted).toBe(true);

    // The first answer arrives after the second one
    await act(async () => calls[1].answer({ predicted_transcript: "b" }));
    await act(async () => calls[0].answer({ predicted_transcript: "a" }));
    await waitFor(() => expect(result.current.isLoading).toBe(false));
    expect(result.current.whisperPrediction?.predicted_transcript).toBe("b");
  });

  it("reports uploads without inventing scores for them", async () => {
    const calls = stubFetch();
    const onPrediction = vi.fn();
    const { result } = renderHook(() => usePredictions({ ...base, selection: upload, onPrediction }));
    expect(calls[0].url).toBe("/api/inferences/whisper-accuracy");
    expect(calls[0].body).toEqual({ model: "whisper-base", file_path: "uploads/u1.wav" });
    await act(async () => calls[0].answer({ predicted_transcript: "hello", ground_truth: "", accuracy_percentage: null }));
    await waitFor(() => expect(result.current.whisperPrediction?.predicted_transcript).toBe("hello"));
    expect(result.current.whisperPrediction?.accuracy_percentage).toBeNull();
    expect(onPrediction).toHaveBeenCalledWith("u1.wav", "hello");
  });

  it("reports files of a dataset by name", async () => {
    const calls = stubFetch();
    const onPrediction = vi.fn();
    renderHook(() => usePredictions({ ...base, selection: "a.wav", onPrediction }));
    await act(async () => calls[0].answer({ predicted_transcript: "hello" }));
    await waitFor(() => expect(onPrediction).toHaveBeenCalledWith("a.wav", "hello"));
  });

  it("scores a perturbed copy against the reference of its original", async () => {
    const calls = stubFetch();
    const perturbation = { success: true, perturbed_file: "uploads/p.wav", filename: "p.wav", duration_ms: 1000, sample_rate: 16000, applied_perturbations: [], error: null };
    renderHook(() => usePredictions({ ...base, selection: "a.mp3", perturbation }));
    expect(calls[1].body).toEqual({ model: "whisper-base", dataset: "common-voice", dataset_file: "a.mp3", file_path: "uploads/p.wav" });
  });

  it("shows the backend's error message", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    const calls = stubFetch();
    const { result } = renderHook(() => usePredictions({ ...base, model: "wav2vec2", selection: "a.wav" }));
    await act(async () => calls[0].answer({ detail: "Audio file not found" }, 404));
    await waitFor(() => expect(result.current.error).toBe("Audio file not found"));
  });
});
