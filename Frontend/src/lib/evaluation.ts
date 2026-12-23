import { downloadCsv } from "./exports";
import type { ModelTask } from "./models";

export interface TranscriptResult {
  filename: string;
  reference: string;
  predicted: string;
  word_error_rate: number;
  words: number;
  wrong_words: number;
  missing_words: number;
  extra_words: number;
}

export interface EmotionResult {
  filename: string;
  /** The dataset's label, under the model's name for it */
  reference: string;
  predicted: string;
  correct: boolean;
  confidence: number;
  label_probability: number;
}

interface EvaluationBase {
  model: string;
  dataset: string;
  dataset_in_training: boolean;
  total_files: number;
  /** Files that have a reference to compare with */
  labelled_files: number;
  /** Those of them that the model has already predicted */
  predicted_files: number;
}

export interface TranscriptEvaluation extends EvaluationBase {
  task: Extract<ModelTask, "transcription">;
  files: TranscriptResult[];
  word_error_rate: number;
  median_word_error_rate: number;
  exact_match_rate: number;
  words: number;
  wrong_words: number;
  missing_words: number;
  extra_words: number;
}

export interface EmotionEvaluation extends EvaluationBase {
  task: Extract<ModelTask, "emotion">;
  files: EmotionResult[];
  accuracy: number;
  balanced_accuracy: number;
  mean_confidence: number;
  most_common_share: number;
  unknown_labels: number;
  labels: string[];
  confusion: number[][];
  per_class: { label: string; files: number; recall: number | null; precision: number | null }[];
}

/** GET /evaluation. Without any scored file, only the counts are there. */
export type Evaluation = TranscriptEvaluation | EmotionEvaluation;

export const evaluationPath = (model: string, dataset: string) =>
  `/evaluation?${new URLSearchParams({ model, dataset })}`;

/** Per file name: how wrong the prediction is (0 = right). A word error rate, or 0/1 for emotions. */
export function errorsByFile(evaluation: Evaluation | null): Record<string, number> {
  if (!evaluation) return {};
  return Object.fromEntries(evaluation.task === "transcription"
    ? evaluation.files.map(f => [f.filename, f.word_error_rate])
    : evaluation.files.map(f => [f.filename, f.correct ? 0 : 1]));
}

export const percent = (value: number, digits = 1) => `${(value * 100).toFixed(digits)}%`;

export interface ComparedFile {
  filename: string;
  reference: string;
  first: string;
  second: string;
  /** How wrong each one is; 0 is right */
  firstError: number;
  secondError: number;
}

export interface Comparison {
  /** Files that both models have predicted; everything here is about those */
  files: number;
  /** Word error rate or accuracy */
  first: number;
  second: number;
  firstBetter: number;
  secondBetter: number;
  /** Files with a different result, the largest difference first */
  differing: ComparedFile[];
}

/** Two models of the same kind on the files that both have predicted, so neither has the easier ones. */
export function compareEvaluations(a: Evaluation, b: Evaluation): Comparison | null {
  if (a.task === "transcription" && b.task === "transcription") {
    const others = new Map(b.files.map(file => [file.filename, file]));
    const pairs = a.files.flatMap(file => (others.has(file.filename) ? [[file, others.get(file.filename)!] as const] : []));
    if (pairs.length === 0) return null;
    const errors = (file: TranscriptResult) => file.wrong_words + file.missing_words + file.extra_words;
    const rate = (side: 0 | 1) =>
      pairs.reduce((sum, pair) => sum + errors(pair[side]), 0) / Math.max(1, pairs.reduce((sum, pair) => sum + pair[side].words, 0));
    return summarise(rate(0), rate(1), pairs.map(([x, y]) => ({
      filename: x.filename, reference: x.reference, first: x.predicted.trim(), second: y.predicted.trim(),
      firstError: x.word_error_rate, secondError: y.word_error_rate,
    })));
  }
  if (a.task === "emotion" && b.task === "emotion") {
    const others = new Map(b.files.map(file => [file.filename, file]));
    const pairs = a.files.flatMap(file => (others.has(file.filename) ? [[file, others.get(file.filename)!] as const] : []));
    if (pairs.length === 0) return null;
    const accuracy = (side: 0 | 1) => pairs.filter(pair => pair[side].correct).length / pairs.length;
    return summarise(accuracy(0), accuracy(1), pairs.map(([x, y]) => ({
      filename: x.filename, reference: x.reference, first: x.predicted, second: y.predicted,
      firstError: x.correct ? 0 : 1, secondError: y.correct ? 0 : 1,
    })));
  }
  return null;
}

function summarise(first: number, second: number, files: ComparedFile[]): Comparison {
  const gap = (file: ComparedFile) => Math.abs(file.firstError - file.secondError);
  return {
    files: files.length, first, second,
    firstBetter: files.filter(file => file.firstError < file.secondError).length,
    secondBetter: files.filter(file => file.secondError < file.firstError).length,
    differing: files.filter(file => gap(file) > 0).sort((x, y) => gap(y) - gap(x)),
  };
}

export function exportEvaluation(evaluation: Evaluation) {
  const name = `results_${evaluation.model}_${evaluation.dataset}.csv`;
  if (evaluation.task === "transcription") {
    downloadCsv(name, ["filename", "reference", "predicted", "word_error_rate", "words", "wrong", "missing", "extra"],
      evaluation.files.map(f => [f.filename, f.reference, f.predicted.trim(), f.word_error_rate, f.words, f.wrong_words, f.missing_words, f.extra_words]));
  } else {
    downloadCsv(name, ["filename", "label", "predicted", "correct", "confidence", "label_probability"],
      evaluation.files.map(f => [f.filename, f.reference, f.predicted, f.correct, f.confidence, f.label_probability]));
  }
}
