import { describe, expect, it } from "vitest";
import { columnLabel, compareEvaluations, defaultSplit, errorsByFile, groupHeadline, measured, runaways, type EmotionEvaluation, type GroupResult, type TranscriptEvaluation } from "./evaluation";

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

describe("results by group", () => {
  const group = (name: string, verdict: GroupResult["verdict"], error_rate = 0.2): GroupResult =>
    ({ name, files: 10, speakers: 3, error_rate, low: 0.1, high: 1.3, verdict });
  const split = (column: string, ...groups: GroupResult[]) => ({ column, groups, error_rate: 0.2, members: [] });

  it("shows accuracy for emotions and the error rate for transcripts", () => {
    const accuracy = measured("emotion", group("a", "unclear"));
    expect(accuracy.value).toBeCloseTo(0.8);
    expect([accuracy.low, accuracy.high]).toEqual([0, 0.9]);
    expect(measured("transcription", group("a", "unclear"))).toEqual({ value: 0.2, low: 0.1, high: 1.3 });
  });

  it("says in a sentence what the groups show", () => {
    expect(groupHeadline(split("accent", group("a", "worse"), group("b", "unclear"), group("c", "better")))).toBe("Clear difference: worse for a; better for c.");
    expect(groupHeadline(split("accent", ..."abcde".split("").map(name => group(name, "worse"))))).toBe("Clear difference: worse for a, b, c and 2 more.");
    expect(groupHeadline(split("accent", group("a", "unclear"), group("b", "too_few")))).toMatch(/^No clear difference/);
    expect(groupHeadline(split("accent", group("a", "too_few")))).toMatch(/too few speakers or files/);
  });

  it("starts with what people ask about first", () => {
    expect(defaultSplit([split("duration"), split("speaker"), split("gender")])?.column).toBe("gender");
    expect(defaultSplit([split("duration")])?.column).toBe("duration");
    expect(columnLabel("first_language")).toBe("First language");
  });
});

it("finds the files where the model repeats itself", () => {
  const file = (words: number, extra_words: number) => ({ words, extra_words, wrong_words: 1, missing_words: 0 });
  const evaluation = { files: [file(1, 355), file(3, 6), file(20, 12)], scores: { wrong_words: 3, missing_words: 0, extra_words: 373 } };
  expect(runaways(evaluation as unknown as TranscriptEvaluation)).toEqual({ count: 1, share: 356 / 376 });
});
