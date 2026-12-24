import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import type { DatasetRow } from "@/lib/datasetRows";
import { describeProperty, isKnown, knowledge, type Probe, type ProbedProperty } from "@/lib/probe";
import { LayersPanel } from "./LayersPanel";

const layers = (...scores: number[]) => scores.map(score => ({ score, low: score - 0.05, high: score + 0.05 }));
const emotion: ProbedProperty = {
  name: "emotion", values: ["angry", "calm", "happy", "sad"], left_out: ["surprise"], files: 60, speakers: 12, new_speakers: true,
  guessing: 0.25, chance: 0.4, from_sound: 0.45, layers: layers(0.3, 0.85, 0.55),
};
const city: ProbedProperty = { ...emotion, name: "city", values: ["Galle", "Kandy"], left_out: [], guessing: 0.5, chance: 0.6, layers: layers(0.5, 0.55, 0.45) };
const length: ProbedProperty = { ...emotion, name: "duration", values: null, left_out: [], guessing: 0, chance: 0.02, from_sound: null, layers: layers(0.7, 0.8, 0.9) };
const probe: Probe = { model: "wavlm", dataset: "x", files: 60, speakers: 12, layer_count: 3, properties: [emotion, city, length] };

const rowsOf = (count: number) => Array.from({ length: count }, (_, i) => ({ filename: `${i}.wav` })) as DatasetRow[];

let asked: { path: string; body: { kind?: string; files: string[] } }[];
beforeEach(() => {
  asked = [];
  vi.stubGlobal("fetch", async (url: string, init?: RequestInit) => {
    const body = JSON.parse(String(init?.body));
    asked.push({ path: url.replace("/api", ""), body });
    return new Response(JSON.stringify(url.endsWith("/probe") ? probe
      : { id: "1", ...body, state: "done", total: body.files.length, done: body.files.length, failed: 0, outcomes: [] }));
  });
});
afterEach(() => vi.unstubAllGlobals());

it("puts every property on one scale", () => {
  expect(knowledge(emotion, 0.25)).toBe(0);
  expect(knowledge(emotion, 1)).toBe(1);
  expect(knowledge(city, 0.75)).toBe(0.5);
  expect(knowledge(length, -0.3)).toBe(0);
});

it("says in words what the layers know", () => {
  expect(describeProperty(emotion)).toBe("Emotion can be read best from layer 1: 85% right, where guessing gives 25%. By the last layer that falls to 55%.");
  expect(isKnown(city)).toBe(false);
  expect(describeProperty(city)).toBe("City: no layer tells more than chance would.");
  expect(describeProperty(length)).toBe("Clip length can be read best from layer 2: 90% of the differences explained. It is clearest at the end.");
});

it("computes the layers, shows the map, and looks closer at a row", async () => {
  const { unmount } = render(<LayersPanel model="wavlm" dataset="x" rows={rowsOf(1000)} />);
  fireEvent.click(screen.getByRole("button", { name: "Run" }));
  await screen.findByRole("group", { name: "What can be read from each layer" });
  expect(asked.map(({ path }) => path)).toEqual(["/jobs", "/probe"]);
  expect(asked[0].body.kind).toBe("layers");
  expect(asked[0].body.files).toHaveLength(600);
  expect(asked[1].body.files).toEqual(asked[0].body.files);
  expect(screen.getByRole("status")).toHaveTextContent("Emotion can be read best from layer 1");
  expect(screen.getByText(/Left out, with too few clips or speakers: surprise/)).toBeInTheDocument();

  fireEvent.click(screen.getByRole("button", { name: /^Clip length 90% at 2\. Clip length can be read/ }));
  expect(screen.getByRole("status")).toHaveTextContent("90% of the differences explained");

  // Another tab was open in between
  unmount();
  render(<LayersPanel model="wavlm" dataset="x" rows={rowsOf(1000)} />);
  expect(screen.getByRole("group", { name: "What can be read from each layer" })).toBeInTheDocument();
  expect(asked).toHaveLength(2);
});

it("asks for more clips when there are too few", async () => {
  render(<LayersPanel model="wavlm" dataset="tiny" rows={rowsOf(12)} />);
  expect(screen.getByText(/At least 50 clips are needed/)).toBeInTheDocument();
  await waitFor(() => expect(screen.queryByRole("button", { name: "Run" })).toBeNull());
});
