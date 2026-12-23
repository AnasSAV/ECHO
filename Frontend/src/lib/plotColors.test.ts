import { describe, expect, it } from "vitest";
import { coloringFor, colorOptions, defaultColor, PREDICTION } from "./plotColors";

const rows = Array.from({ length: 30 }, (_, i) => ({
  filename: `dir/${i}.wav`,
  emotion: ["fearful", "neutral", "calm"][i % 3],
  actor: String(i % 10),
  duration: (i / 7).toFixed(3),
  modality: "audio",
}));
const option = (id: string) => ({ id, label: id });

describe("plot colours", () => {
  it("offers columns that differ between files", () => {
    const ids = colorOptions(rows, "wav2vec2").map(o => o.id);
    expect(ids).toEqual(["none", PREDICTION, "emotion", "actor", "duration"]);
    expect(defaultColor(colorOptions(rows, "wav2vec2"))).toBe("emotion");
    expect(colorOptions(rows, "whisper-base").map(o => o.id)).not.toContain(PREDICTION);
    expect(defaultColor(colorOptions([], "whisper-base"))).toBe("none");
  });

  it("gives an emotion the same colour as a label and as a prediction", () => {
    const labels = coloringFor(option("emotion"), rows, {});
    const predicted = coloringFor(option(PREDICTION), rows, { "dir/0.wav": "fear" });
    if (labels?.kind !== "groups" || predicted?.kind !== "groups") throw new Error("expected groups");
    const fear = labels.groups[labels.groupOf["0.wav"]];
    expect(fear).toMatchObject({ name: "fear", count: 10 });
    expect(predicted.groups[predicted.groupOf["0.wav"]].color).toBe(fear.color);
    expect(new Set(labels.groups.map(g => g.color)).size).toBe(3);
  });

  it("puts the smallest groups under Other instead of repeating colours", () => {
    const coloring = coloringFor(option("actor"), rows, {});
    if (coloring?.kind !== "groups") throw new Error("expected groups");
    expect(coloring.groups).toHaveLength(8);
    expect(coloring.groups.at(-1)).toMatchObject({ name: "Other", count: 9 });
    expect(new Set(coloring.groups.map(g => g.color + g.symbol)).size).toBe(8);
  });

  it("uses a scale for measurements", () => {
    const coloring = coloringFor(option("duration"), rows, {});
    expect(coloring).toMatchObject({ kind: "scale", valueOf: { "7.wav": 1 } });
  });
});
