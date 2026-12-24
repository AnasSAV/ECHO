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
  grouped: [
    { column: "speaker", error_rate: 2 / 3, members: [1, 0, 1], groups: [
      { name: "bo", files: 1, speakers: null, error_rate: 1, low: null, high: null, verdict: "too_few" },
      { name: "al", files: 2, speakers: null, error_rate: 0.5, low: 0, high: 1.2, verdict: "unclear" }] },
    { column: "first_language", error_rate: 2 / 3, members: [0, 1, 0], groups: [
      { name: "Tamil", files: 2, speakers: 4, error_rate: 0.5, low: 0.3, high: 0.7, verdict: "worse" },
      { name: "Sinhala", files: 1, speakers: 3, error_rate: 0.1, low: 0, high: 0.2, verdict: "better" }] },
  ],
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

it("lists the files of a group", () => {
  render(<ResultsPanel {...props} />);
  expect(screen.getByText("No clear difference: chance can explain what you see here.")).toBeInTheDocument();
  expect(screen.getByRole("img", { name: "al: probably between 0.0% and 100.0%" })).toBeInTheDocument();
  expect(screen.getByRole("img", { name: "bo: a single file, so no range" })).toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "bo" }));
  expect(screen.getByText("Speaker: bo")).toBeInTheDocument();
  expect(screen.getByText("b.wav")).toBeInTheDocument();
  expect(screen.queryByText("a.wav")).toBeNull();
  // The matrix and the groups choose files one at a time
  fireEvent.click(screen.getByRole("button", { name: "1 of 2 happy files predicted as sad (50%)" }));
  expect(screen.getByText("a.wav")).toBeInTheDocument();
  expect(screen.queryByText("b.wav")).toBeNull();
});

it("shows no groups when the dataset has none", () => {
  render(<ResultsPanel {...props} evaluation={{ ...evaluation, grouped: [] }} />);
  expect(screen.queryByText("Results by group")).toBeNull();
});

it("says so when there is nothing to compare with", () => {
  render(<ResultsPanel {...props} evaluation={{ ...evaluation, labelled_files: 0, files: [] }} />);
  expect(screen.getByText(/no emotion labels/)).toBeInTheDocument();
});
