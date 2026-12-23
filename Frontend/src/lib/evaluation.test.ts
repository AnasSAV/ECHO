import { describe, expect, it } from "vitest";
import { compareEvaluations, errorsByFile, type EmotionEvaluation, type TranscriptEvaluation } from "./evaluation";

const transcripts = (files: [string, number, number][]) => ({
  task: "transcription",
  files: files.map(([filename, wrong, words]) => ({
    filename, reference: "r", predicted: " p", word_error_rate: wrong / words, words, wrong_words: wrong, missing_words: 0, extra_words: 0,
  })),
}) as unknown as TranscriptEvaluation;
const emotions = (files: Record<string, boolean>) => ({
  task: "emotion",
  files: Object.entries(files).map(([filename, correct]) => ({ filename, reference: "sad", predicted: correct ? "sad" : "happy", correct })),
}) as unknown as EmotionEvaluation;

describe("compareEvaluations", () => {
  it("uses only the files that both models have predicted", () => {
    const result = compareEvaluations(
      transcripts([["a", 1, 10], ["b", 2, 2], ["only-first", 5, 5]]),
      transcripts([["a", 0, 10], ["b", 2, 2]]),
    );
    expect(result).toMatchObject({ files: 2, first: 3 / 12, second: 2 / 12, firstBetter: 0, secondBetter: 1 });
    expect(result?.differing.map(file => file.filename)).toEqual(["a"]);
  });

  it("compares emotions by accuracy", () => {
    expect(compareEvaluations(emotions({ a: true, b: true }), emotions({ a: true, b: false })))
      .toMatchObject({ files: 2, first: 1, second: 0.5, firstBetter: 1, secondBetter: 0 });
  });

  it("has nothing to say without common files", () => {
    expect(compareEvaluations(emotions({ a: true }), emotions({ b: true }))).toBeNull();
    expect(compareEvaluations(emotions({ a: true }), transcripts([["a", 0, 1]]))).toBeNull();
  });
});

it("errorsByFile is 0 for right predictions", () => {
  expect(errorsByFile(emotions({ a: true, b: false }))).toEqual({ a: 0, b: 1 });
  expect(errorsByFile(transcripts([["a", 1, 4]]))).toEqual({ a: 0.25 });
  expect(errorsByFile(null)).toEqual({});
});
