import { describe, expect, it } from "vitest";
import type { AttentionData, EmotionAttentionData } from "./attention";
import { attentionSpans, placeWords, spanAt, timeTicks } from "./timeline";

describe("timeline", () => {
  it("reads the attention of both kinds of model as stretches of time", () => {
    const whisper = { timestamp_attention: [{ time: 0, attention: 0.2 }, { time: 1, attention: 0.4 }], analysed_duration: 1.5 };
    expect(attentionSpans(whisper as unknown as AttentionData)).toEqual([{ start: 0, end: 1, value: 0.2 }, { start: 1, end: 1.5, value: 0.4 }]);
    const emotion = { received: [0.7, 0.3], times: [0, 2, 4] };
    expect(attentionSpans(emotion as unknown as EmotionAttentionData)).toEqual([{ start: 0, end: 2, value: 0.7 }, { start: 2, end: 4, value: 0.3 }]);
  });

  it("finds what happens at a moment", () => {
    const spans = [{ start: 0, end: 1 }, { start: 1, end: 2 }, { start: 3, end: 4 }];
    expect(spanAt(spans, 1)).toBe(spans[1]);
    expect(spanAt(spans, 2.5)).toBeUndefined();
  });

  it("spaces the ticks by the room there is", () => {
    expect(timeTicks(4, 300)).toEqual([0, 1, 2, 3, 4]);
    expect(timeTicks(4, 700)).toEqual([0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4]);
    expect(timeTicks(45, 400)).toEqual([0, 10, 20, 30, 40]);
    expect(timeTicks(0, 400)).toEqual([0]);
  });

  it("puts words at their time and shortens those without room", () => {
    const words = [
      { text: " hello", timestamp: [0, 1] as [number, number] },
      { text: " unbelievable", timestamp: [1, 1.5] as [number, number] },
      { text: " a", timestamp: [1.5, 1.55] as [number, number] },
      { text: " end", timestamp: [1.9, 2.4] as [number, number] },
    ];
    const placed = placeWords(words, 2, 200);
    expect(placed.map(({ x, width }) => [Math.round(x), Math.round(width)])).toEqual([[0, 100], [100, 50], [150, 5], [190, 10]]);
    expect(placed.map(({ text }) => text)).toEqual(["hello", "unbel…", "", ""]);
  });
});
