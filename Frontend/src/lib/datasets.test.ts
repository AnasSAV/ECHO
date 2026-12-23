import { describe, expect, it } from "vitest";
import { datasetLabel, evenSample, languageName, SAMPLE_SIZE } from "./datasets";

describe("evenSample", () => {
  it("keeps small datasets whole", () => {
    const items = Array.from({ length: SAMPLE_SIZE }, (_, i) => i);
    expect(evenSample(items)).toBe(items);
  });

  it("spreads over large ones without repeating anything", () => {
    const sample = evenSample(Array.from({ length: 7442 }, (_, i) => i));
    expect(new Set(sample).size).toBe(SAMPLE_SIZE);
    expect(sample[0]).toBe(0);
    expect(sample[SAMPLE_SIZE - 1]).toBeGreaterThan(7400);
    expect(new Set(evenSample(Array.from({ length: SAMPLE_SIZE + 1 }, (_, i) => i))).size).toBe(SAMPLE_SIZE);
  });
});

it("names datasets and languages", () => {
  expect(datasetLabel("custom:mine")).toBe("mine");
  expect(languageName("ta")).toBe("Tamil");
});
