import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import type { DatasetRow } from "@/lib/datasetRows";
import { describeSearch, likelihood, namesSpeakers, type VoiceAccuracy, type VoiceSearch } from "@/lib/voices";
import { VoicesPanel } from "./VoicesPanel";

const rate = (value: number) => ({ value, low: value - 0.05, high: Math.min(1, value + 0.05) });
const rates = (same: number, different: number) => ({ speakers: 10, same: rate(same), different: rate(different), right: rate((same + different) / 2) });
const accuracy: VoiceAccuracy = {
  dataset: "x", files: 58, speakers: 10, overall: rates(0.8, 0.98), nearest: 0.9,
  scores: { edges: [0, 0.3, 0.6, 1], same: [0.1, 0.5, 0.4], different: [0.95, 0.04, 0.01] },
  grouped: [
    { column: "gender", groups: [{ name: "female", ...rates(0.81, 0.95) }, { name: "male", ...rates(0.79, 0.96) }], across: null },
    { column: "emotion", groups: [{ name: "calm", ...rates(1, 0.98) }], across: rates(0.7, 0.98) },
  ],
};
const search: VoiceSearch = {
  searched: 59, seconds: 2.4, speaker: "p0", same_searched: 2,
  matches: [
    { filename: "10.wav", alike: 0.8, probability: 0.99, speaker: "p0", is_same: true },
    { filename: "3.wav", alike: 0.4, probability: 0.8, speaker: "p3", is_same: false },
    { filename: "20.wav", alike: 0.3, probability: 0.6, speaker: "p0", is_same: true },
  ],
};
const rows = Array.from({ length: 60 }, (_, i) => ({ filename: `${i}.wav`, speaker: `p${i % 10}` })) as DatasetRow[];

let asked: { path: string; body: Record<string, unknown> }[];
beforeEach(() => {
  asked = [];
  vi.stubGlobal("fetch", async (url: string, init?: RequestInit) => {
    const body = JSON.parse(String(init?.body));
    const path = url.replace("/api", "");
    asked.push({ path, body });
    return new Response(JSON.stringify({
      "/voices/compare": { alike: 0.2, probability: 0.4, verdict: "unclear", seconds: [3.1, 1.2] },
      "/voices/search": search, "/voices/accuracy": accuracy,
    }[path] ?? { id: "1", ...body, state: "done", total: body.files.length, done: body.files.length, failed: 2, outcomes: [] }));
  });
});
afterEach(() => vi.unstubAllGlobals());

it("is never certain", () => {
  expect([0.0001, 0.04, 0.5, 0.94, 0.9999].map(likelihood)).toEqual(["under 1%", "4%", "50%", "94%", "over 99%"]);
});

it("says what a search found", () => {
  expect(describeSearch(search)).toBe("2 of the other clips are of the same person, and 1 of the first 2 found.");
  expect(describeSearch({ ...search, same_searched: 0 })).toMatch(/^None of the other clips/);
  expect(describeSearch({ ...search, speaker: null, same_searched: null })).toBeNull();
});

it("knows when a dataset names its speakers", () => {
  expect(namesSpeakers(rows)).toBe(true);
  expect(namesSpeakers(rows.map(({ filename }) => ({ filename })))).toBe(false);
  expect(namesSpeakers(rows.map(({ filename }) => ({ filename, speaker: String(filename) })))).toBe(false);
});

it("compares two clips once both are chosen", async () => {
  const panel = (selection: string) => <VoicesPanel selection={selection} model="wavlm" dataset="x" rows={rows} onFileSelect={() => {}} />;
  const { rerender, unmount } = render(panel("1.wav"));
  fireEvent.click(screen.getByRole("button", { name: "Use selected clip as the first clip" }));
  expect(asked).toHaveLength(0);
  rerender(panel("2.wav"));
  fireEvent.click(screen.getByRole("button", { name: "Use selected clip as the second clip" }));
  expect(await screen.findByText("Can't tell")).toBeInTheDocument();
  expect(screen.getByText(/is 40%, if nothing else is known.* only 1\.2 s of speech/)).toBeInTheDocument();
  expect(asked).toEqual([{ path: "/voices/compare", body: { first: { dataset: "x", dataset_file: "1.wav" }, second: { dataset: "x", dataset_file: "2.wav" } } }]);

  // Another tab was open in between
  unmount();
  render(panel("2.wav"));
  expect(await screen.findByText("Can't tell")).toBeInTheDocument();
  expect(screen.getByText("1.wav")).toBeInTheDocument();
});

it("finds clips of the same voice", async () => {
  const onFileSelect = vi.fn();
  render(<VoicesPanel selection="0.wav" model="wavlm" dataset="x" rows={rows} onFileSelect={onFileSelect} />);
  fireEvent.click(screen.getByRole("button", { name: "Find the voice of the selected clip" }));
  expect(await screen.findByText(/1 of the first 2 found/)).toBeInTheDocument();
  expect(asked.find(({ path }) => path === "/jobs")!.body).toMatchObject({ kind: "voices", dataset: "x" });
  expect(asked.find(({ path }) => path === "/voices/search")!.body).toMatchObject({ clip: { dataset: "x", dataset_file: "0.wav" } });
  fireEvent.click(screen.getByRole("button", { name: "3.wav" }));
  expect(onFileSelect).toHaveBeenCalledWith("3.wav");
});

it("measures how well it works, first where a person changes", async () => {
  render(<VoicesPanel selection={null} model="wavlm" dataset="x" rows={rows} onFileSelect={() => {}} />);
  expect(screen.getByRole("button", { name: "Find the voice of the selected clip" })).toBeDisabled();
  fireEvent.click(screen.getByRole("button", { name: "Measure" }));
  expect(await screen.findByText(/recognised as such in 80% of cases, and two different people are told apart in 98%/)).toBeInTheDocument();
  const row = screen.getByRole("row", { name: /^Not the same emotion/ });
  expect(within(row).getByText("70%")).toBeInTheDocument();
  expect(screen.getByText(/2 more clips were left out/)).toBeInTheDocument();
});

it("says what is missing to measure it", async () => {
  render(<VoicesPanel selection={null} model="wavlm" dataset="y" rows={[{ filename: "a.wav" }]} onFileSelect={() => {}} />);
  await waitFor(() => expect(screen.getByText(/This needs a dataset with a/)).toBeInTheDocument());
});
