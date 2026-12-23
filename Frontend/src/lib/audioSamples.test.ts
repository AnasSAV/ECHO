import { describe, expect, it } from "vitest";
import { loudness, SAMPLE_RATE, spectrogram } from "./audioSamples";

const tone = (frequency: number, seconds: number) =>
  Float32Array.from({ length: SAMPLE_RATE * seconds }, (_, i) => 0.5 * Math.sin((2 * Math.PI * frequency * i) / SAMPLE_RATE));

describe("spectrogram", () => {
  it("shows a tone at its frequency", () => {
    for (const frequency of [500, 3000, 7000]) {
      const { columns, rows, maxFrequency, values } = spectrogram(tone(frequency, 1), 50);
      const column = Array.from(values.slice(25 * rows, 26 * rows));
      const loudest = column.indexOf(Math.max(...column));
      expect(columns).toBe(50);
      expect(Math.abs((loudest / rows) * maxFrequency - frequency)).toBeLessThan(40);
      expect(column[loudest]).toBeCloseTo(1, 1);
    }
  });

  it("shows when a sound starts", () => {
    const samples = new Float32Array(SAMPLE_RATE * 2);
    samples.set(tone(1000, 1), SAMPLE_RATE);
    const { rows, values } = spectrogram(samples, 100);
    const loudestOf = (column: number) => Math.max(...values.slice(column * rows, (column + 1) * rows));
    expect(loudestOf(45)).toBe(0);
    expect(loudestOf(55)).toBeGreaterThan(0.9);
  });

  it("copes with silence and very short clips", () => {
    expect(spectrogram(new Float32Array(SAMPLE_RATE)).values.every(v => v >= 0 && v <= 1)).toBe(true);
    expect(spectrogram(new Float32Array(10)).columns).toBe(1);
  });
});

it("measures loudness relative to the loudest part", () => {
  const samples = Float32Array.from({ length: 300 }, (_, i) => (i < 100 ? 0 : i < 200 ? 0.5 : -1));
  expect(loudness(samples, 3)).toEqual([0, 0.5, 1]);
  expect(loudness(new Float32Array(4), 10)).toHaveLength(10);
});
