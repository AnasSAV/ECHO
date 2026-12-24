import { downloadCsv } from "./exports";
import type { Schema } from "./api";

export type TranscriptResult = Schema["TranscriptResult"];
export type EmotionResult = Schema["EmotionResult"];
export type TranscriptEvaluation = Schema["TranscriptEvaluation"];
export type EmotionEvaluation = Schema["EmotionEvaluation"];
export type Evaluation = TranscriptEvaluation | EmotionEvaluation;

/** Per file name: how wrong the prediction is (0 = right). A word error rate, or 0/1 for emotions. */
export function errorsByFile(evaluation: Evaluation | null): Record<string, number> {
  if (!evaluation) return {};
  return Object.fromEntries(evaluation.task === "transcription"
    ? evaluation.files.map(f => [f.filename, f.word_error_rate])
    : evaluation.files.map(f => [f.filename, f.correct ? 0 : 1]));
}

export const percent = (value: number, digits = 1) => `${(value * 100).toFixed(digits)}%`;

/** Files with far more words than were said, as when a model repeats itself endlessly, and their share of all errors */
export function runaways({ files, scores }: TranscriptEvaluation) {
  const found = files.filter(f => f.extra_words >= 10 && f.extra_words > 2 * f.words);
  const errors = scores ? scores.wrong_words + scores.missing_words + scores.extra_words : 0;
  return { count: found.length, share: errors ? found.reduce((sum, f) => sum + f.wrong_words + f.missing_words + f.extra_words, 0) / errors : 0 };
}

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

// --- Results by group ---

export type GroupedResults = Schema["GroupedResults"];
export type GroupResult = Schema["GroupResult"];

const COLUMN_LABELS: Record<string, string> = { duration: "Clip length", client_id: "Speaker", speaker_id: "Speaker" };

/** "First language" for "first_language" */
export const columnLabel = (column: string): string =>
  COLUMN_LABELS[column] ?? column.charAt(0).toUpperCase() + column.slice(1).replace(/_/g, " ");

export const hasClearDifference = (split: GroupedResults): boolean =>
  split.groups.some(group => group.verdict === "worse" || group.verdict === "better");

/** What people ask about first */
export const defaultSplit = (splits: GroupedResults[]): GroupedResults | undefined =>
  ["accent", "gender", "age", "speaker", "actor"].map(column => splits.find(split => split.column === column)).find(Boolean) ?? splits[0];

/** A group's rate and range as shown: accuracy for emotions (higher is better), word error rate for transcripts */
export function measured(task: Evaluation["task"], { error_rate, low, high }: GroupResult) {
  if (task === "transcription") return { value: error_rate, low, high };
  return { value: 1 - error_rate, low: high === null ? null : Math.max(0, 1 - high), high: low === null ? null : 1 - low };
}

const listed = (names: string[]): string =>
  names.length > 3 ? `${names.slice(0, 3).join(", ")} and ${names.length - 3} more` : names.join(", ");

export function groupHeadline({ groups }: GroupedResults): string {
  const named = (verdict: GroupResult["verdict"]) => groups.filter(group => group.verdict === verdict).map(group => group.name);
  const worse = named("worse");
  const better = named("better");
  if (worse.length + better.length > 0) {
    return `Clear difference: ${[worse.length > 0 && `worse for ${listed(worse)}`, better.length > 0 && `better for ${listed(better)}`].filter(Boolean).join("; ")}.`;
  }
  if (groups.every(group => group.verdict === "too_few")) return "There are too few speakers or files to compare these groups.";
  return "No clear difference: chance can explain what you see here.";
}

export function exportGroups(evaluation: Evaluation) {
  const measure = evaluation.task === "emotion" ? "accuracy" : "word_error_rate";
  downloadCsv(`groups_${evaluation.model}_${evaluation.dataset}.csv`,
    ["split_by", "group", "files", "speakers", measure, "low", "high", "compared_with_others"],
    evaluation.grouped.flatMap(split => split.groups.map(group => {
      const { value, low, high } = measured(evaluation.task, group);
      return [split.column, group.name, group.files, group.speakers, value, low, high, group.verdict];
    })));
}
