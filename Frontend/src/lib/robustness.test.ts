import { expect, it } from "vitest";
import { averageRobustness, type RobustnessResult } from "./robustness";

it("averages files level by level, counting words rather than files", () => {
  const file = (errors: number | null, words: number): RobustnessResult => ({
    model: "m", kind: "noise", reference: "", reference_is_label: true, points: [{ level: null, prediction: "", errors, words, word_error_rate: null, correct: null, probability: null }],
  });
  expect(averageRobustness([file(1, 1), file(0, 9), file(null, 0)])?.[0].error_rate).toBe(0.1);
  expect(averageRobustness([])).toBeNull();
});

it("gives accuracy and probability for emotions", () => {
  const file = (correct: boolean, probability: number): RobustnessResult => ({
    model: "m", kind: "noise", reference: "sad", reference_is_label: true, points: [{ level: 5, prediction: "sad", correct, probability, errors: null, words: null, word_error_rate: null }],
  });
  expect(averageRobustness([file(true, 0.75), file(false, 0.25)])).toEqual([{ level: 5, error_rate: null, accuracy: 0.5, probability: 0.5 }]);
});
