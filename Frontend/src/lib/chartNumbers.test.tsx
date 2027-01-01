import { expect, it } from "vitest";
import type { Wav2Vec2Prediction, WhisperPrediction } from "@/types/api";
import type { AttentionData, EmotionAttentionData } from "./attention";
import { momentAttentionNumbers, outputsNumbers, plotNumbers, textOf, timelineNumbers, wordAttentionNumbers } from "./chartNumbers";
import { coloringFor } from "./plotColors";

it("reads the words of an explanation", () => {
  expect(textOf(<><p>One <b>bold</b> word{" "}here.</p>{false}<p>{3} more.</p></>)).toBe("One bold word here. 3 more.");
});

it("says what falls on which word of a clip", () => {
  const { rows, about } = timelineNumbers({
    duration: 2, hasWords: true, samples: new Float32Array(32000).map((_, i) => (i > 16000 && i < 24000 ? 0.5 : 0)),
    words: [{ text: " Hello", timestamp: [0.5, 1] }, { text: " you", timestamp: [1, 1.5] }],
    // A height at each moment, against an amount for each span
    saliency: [{ start: 0.5, end: 1, value: 0.25 }, { start: 1, end: 1.5, value: 0.75 }],
    attention: [{ start: 0, end: 0.5, value: 0.6 }, { start: 0.5, end: 1.5, value: 0.2 }],
  });
  expect(rows.map(row => [row[2], row[4], row[5]])).toEqual([["(none)", 0, 75], ["Hello", 25, 12.5], ["you", 75, 12.5], ["(none)", 0, 0]]);
  expect(rows[2][3]).toBeGreaterThan(90);
  expect(about).toContain("Most saliency falls on 1.00–1.50 s (“you”) with 75% of all");
  expect(about).toContain("The words get 100% of the saliency and take up 50% of the time, so the saliency is mostly on speech.");
  expect(about).toContain("so the attention is more on pauses than on speech");
  expect(about).toContain("The loudest part is 1.00–1.50 s (“you”)");
});

it("cuts a clip without words into even pieces, and leaves out what isn't there yet", () => {
  const { rows, about } = timelineNumbers({ duration: 1, samples: null, words: null, hasWords: true, saliency: [{ start: 0, end: 0.2, value: 1 }], attention: null });
  expect(rows).toHaveLength(5);
  expect(rows[0]).toEqual([0, 0.2, 100]);
  expect(about).toBe("Most saliency falls on 0.00–0.20 s with 100% of all, then 0.20–0.40 s with 0%. Not worked out yet, so nothing can be said about it: the words, the attention. Add the chart again when it is complete. Whether the model's output for the clip is right is not in this chart; it has to be looked up.");
  const many = Array.from({ length: 80 }, (_, i) => ({ text: `w${i}`, timestamp: [i / 8, (i + 1) / 8] as [number, number] }));
  const long = timelineNumbers({ duration: 10, samples: null, words: many, hasWords: true, saliency: null, attention: null });
  expect(long.rows).toHaveLength(30);
  expect(long.rows.map(row => row[2]).join(" ").split(" ")).toHaveLength(80);
});

it("finds the strongest links between words", () => {
  const pair = (from_index: number, to_index: number, attention_weight: number) => ({ from_index, to_index, from_word: ["a", "b", "a"][from_index], to_word: ["a", "b", "a"][to_index], attention_weight });
  const { rows, about } = wordAttentionNumbers({
    word_chunks: ["a", "b", "a"].map(text => ({ text, timestamp: [0, 1] })), start_token_attention: [0.5, 0.4, 0.3], layer: 2, head: 1,
    attention_pairs: [pair(0, 0, 0.5), pair(1, 0, 0.2), pair(1, 1, 0.4), pair(2, 0, 0.6), pair(2, 1, 0.05), pair(2, 2, 0.05)],
  } as unknown as AttentionData);
  expect(rows).toEqual([[1, "a", 50, 50, null, null], [2, "b", 40, 40, "a", 20], [3, "a", 30, 5, "a", 60]]);
  expect(about).toContain("“a” looks at “a” with 60%, “b” looks at “a” with 20%");
});

it("finds the moment that a clip looks at most", () => {
  const { rows, about } = momentAttentionNumbers({ matrix: [[0.1, 0.9], [0.3, 0.7]], times: [0, 1, 2], received: [0.2, 0.8], layer: 1, head: 0 } as unknown as EmotionAttentionData);
  expect(rows).toEqual([["0.00–1.00 s", "1.00–2.00 s", 90, 20], ["1.00–2.00 s", "1.00–2.00 s", 70, 80]]);
  expect(about).toContain("looks at most is 1.00–2.00 s, with 80% on average; an even spread would give every moment 50%");
});

it("compares two outputs for a clip", () => {
  const heard = (predicted_transcript: string, word_error_rate: number) => ({ predicted_transcript, word_error_rate, ground_truth: "the cat sat" }) as WhisperPrediction;
  const words = outputsNumbers(["A", "B"], [heard("the cat sat", 0), heard("the hat sat down", 2 / 3)]);
  expect(words.rows).toEqual([["A", "the cat sat", 0], ["B", "the hat sat down", 66.7]]);
  expect(words.about).toBe("The outputs differ in 2 places, first A, then B: “cat” against “hat”, “down” is only in B. What was really said, by the dataset: “the cat sat”");
  const felt = (predicted_emotion: string, sad: number) => ({ predicted_emotion, probabilities: { sad, happy: 1 - sad }, ground_truth_emotion: "sad" }) as unknown as Wav2Vec2Prediction;
  const emotions = outputsNumbers(["A", "B"], [felt("sad", 0.8), felt("happy", 0.3)]);
  expect(emotions.rows).toEqual([["sad", 80, 30, -50], ["happy", 20, 70, 50]]);
  expect(emotions.about).toBe("A says sad, B says happy: the answer is different. The dataset's label is sad.");
});

it("tells whether the colours of the plot form groups", () => {
  const files = Array.from({ length: 40 }, (_, i) => ({ filename: `${i}.wav`, coordinates: [(i % 2) * 100 + (i % 7), i % 5] }));
  const rows = (emotionOf: (i: number) => string) => files.map(({ filename }, i) => ({ filename, emotion: emotionOf(i) }));
  const option = { id: "emotion", label: "Emotion" };
  const apart = plotNumbers(files, coloringFor(option, rows(i => (i % 2 ? "sad" : "happy")), {}));
  expect(apart.rows).toEqual([["happy", 20, 100, 48.7, "clearly apart from the others"], ["sad", 20, 100, 48.7, "clearly apart from the others"]]);
  expect(apart.about).toContain("Altogether the groups are clearly apart.");
  const mixed = plotNumbers(files, coloringFor(option, rows(i => (i % 4 < 2 ? "sad" : "happy")), {}));
  expect(mixed.about).toContain("Altogether the groups are mixed.");
});

it("names the files that lie apart, and tells whether neighbours have similar values", () => {
  const files = [...Array.from({ length: 30 }, (_, i) => ({ filename: `${i}.wav`, coordinates: [i, 0, 0] })), { filename: "far.wav", coordinates: [500, 0, 0] }];
  const plain = plotNumbers(files, null);
  expect(plain.rows[0][0]).toBe("far.wav");
  expect(plain.about).toMatch(/Files that lie apart from all others: far\.wav \(\d/);
  const scale = (valueOf: (i: number) => number) => plotNumbers(files.slice(0, 30), { kind: "scale", label: "Duration", valueOf: Object.fromEntries(files.slice(0, 30).map(({ filename }, i) => [filename, valueOf(i)])) }).about;
  expect(scale(i => i)).toContain("clearly similar values");
  expect(scale(i => (i * 7919) % 31)).toContain("unrelated values");
});

it("looks at a large plot quickly", () => {
  const files = Array.from({ length: 20_000 }, (_, i) => ({ filename: `${i}`, coordinates: [Math.sin(i * 12.9898) * 1000, Math.sin(i * 78.233) * 1000] }));
  const started = performance.now();
  expect(plotNumbers(files, null).rows).toHaveLength(10);
  expect(performance.now() - started).toBeLessThan(5000);
});
