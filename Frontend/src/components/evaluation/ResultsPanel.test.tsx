import { fireEvent, render, screen } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import type { EmotionEvaluation } from "@/lib/evaluation";
import { ResultsPanel } from "./ResultsPanel";

const file = (filename: string, reference: string, predicted: string) =>
  ({ filename, reference, predicted, correct: reference === predicted, confidence: 0.5, label_probability: 0.2 });
const evaluation: EmotionEvaluation = {
  model: "wav2vec2", dataset: "crema-d", task: "emotion", dataset_in_training: false,
  total_files: 4, labelled_files: 4, predicted_files: 3,
  unknown_labels: 0,
  scores: {
    accuracy: 1 / 3, balanced_accuracy: 0.5, mean_confidence: 0.5, most_common_share: 2 / 3,
    labels: ["happy", "sad"], confusion: [[1, 1], [1, 0]],
    per_class: [{ label: "happy", files: 2, recall: 0.5, precision: 0.5 }, { label: "sad", files: 1, recall: 0, precision: 0 }],
  },
  files: [file("a.wav", "happy", "sad"), file("b.wav", "sad", "happy"), file("c.wav", "happy", "happy")],
};
const props = { model: "wav2vec2", dataset: "crema-d", evaluation, error: null, onFileSelect: vi.fn() };

it("lists the files of a cell of the confusion matrix", () => {
  const onFileSelect = vi.fn();
  render(<ResultsPanel {...props} onFileSelect={onFileSelect} />);
  expect(screen.getByText("Based on 3 of 4 files so far.")).toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "1 of 2 happy files predicted as sad (50%)" }));
  expect(screen.queryByText("b.wav")).not.toBeInTheDocument();
  fireEvent.click(screen.getByText("a.wav"));
  expect(onFileSelect).toHaveBeenCalledWith("a.wav");
  fireEvent.click(screen.getByText("Show all files"));
  expect(screen.getByText("b.wav")).toBeInTheDocument();
});

it("says so when there is nothing to compare with", () => {
  render(<ResultsPanel {...props} evaluation={{ ...evaluation, labelled_files: 0, files: [] }} />);
  expect(screen.getByText(/no emotion labels/)).toBeInTheDocument();
});
