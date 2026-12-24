import { describe, expect, it } from "vitest";
import { datasetLabel, evenSample, languageName, SAMPLE_SIZE, variedSample } from "./datasets";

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

it("samples a dataset in a repeating order fairly", () => {
  // Every second item is of the other kind, and every fourth step of the even sample as well
  const items = Array.from({ length: 1200 }, (_, i) => ({ i, kind: i % 2 }));
  const sample = variedSample(items, 300);
  expect(new Set(sample.map(({ i }) => i)).size).toBe(300);
  expect(sample.filter(({ kind }) => kind === 1).length).toBeGreaterThan(120);
  expect(sample.filter(({ kind }) => kind === 1).length).toBeLessThan(180);
  expect(variedSample(items, 300)).toEqual(sample);
  expect(variedSample(items, 5000)).toBe(items);
});

it("names datasets and languages", () => {
  expect(datasetLabel("custom:mine")).toBe("mine");
  expect(languageName("ta")).toBe("Tamil");
});
