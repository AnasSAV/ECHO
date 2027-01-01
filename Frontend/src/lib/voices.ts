import type { Schema } from "./api";
import { audioReference, type AudioReference, type AudioSelection } from "./audioFiles";
import { rowFilename, rowValue, type DatasetRow } from "./datasetRows";
import { columnLabel } from "./evaluation";
import { downloadCsv, type Table } from "./exports";

export type VoiceComparison = Schema["VoiceComparison"];
export type VoiceSearch = Schema["VoiceSearch"];
export type VoiceAccuracy = Schema["VoiceAccuracy"];
export type VoiceRates = Schema["VoiceRates"];

export interface Clip {
  name: string;
  reference: AudioReference;
}

export function clipOf(selection: AudioSelection, dataset: string): Clip | null {
  const reference = audioReference(selection, dataset);
  return reference && { name: typeof selection === "string" ? selection : selection!.filename, reference };
}

/** Same as the server's */
const SPEAKER_COLUMNS = ["speaker", "actor", "speaker_id", "client_id"];
const FEWEST_SPEAKERS = 3;

/** With less speech than this, one hears too little of a voice to be sure of it */
export const SHORT_SECONDS = 2;

/** Whether enough people speak in several clips to test how well they are told apart */
export function namesSpeakers(rows: DatasetRow[]): boolean {
  const clips = new Map<string, number>();
  for (const row of rows) {
    const speaker = rowValue(row, SPEAKER_COLUMNS);
    if (speaker) clips.set(speaker, (clips.get(speaker) ?? 0) + 1);
  }
  return [...clips.values()].filter(count => count > 1).length >= FEWEST_SPEAKERS;
}

export const VERDICTS = {
  same: "Probably the same person",
  different: "Probably different people",
  unclear: "Can't tell",
} as const;

/** Never certain, so never 0% or 100% */
export const likelihood = (probability: number): string =>
  probability > 0.99 ? "over 99%" : probability < 0.01 ? "under 1%" : `${Math.round(probability * 100)}%`;

const share = (value: number) => `${Math.round(value * 100)}%`;

export function describeSearch({ speaker, same_searched, matches }: VoiceSearch): string | null {
  if (speaker === null || same_searched === null) return null;
  if (same_searched === 0) return "None of the other clips that were searched is of the same person.";
  // As many as there are to be found, or as many as are listed
  const first = matches.slice(0, same_searched);
  const right = first.filter(match => match.is_same).length;
  return `${same_searched} of the other clips ${same_searched === 1 ? "is" : "are"} of the same person, and ${right} of the first ${first.length} found.`;
}

export const describeAccuracy = ({ overall, nearest, speakers }: VoiceAccuracy): string =>
  `Two clips of the same person are recognised as such in ${share(overall.same.value)} of cases, and two different people are told apart in ${share(overall.different.value)}. `
  + `The most alike clip is of the same person for ${share(nearest)} of the clips, among ${speakers} people.`;

export const searchTable = (search: VoiceSearch): Table => ({
  columns: ["filename", "alike", "speaker", "same_person"],
  rows: search.matches.map(({ filename, alike, speaker, is_same }) => [filename, alike, speaker, is_same === null ? null : String(is_same)]),
});

export function exportSearch(search: VoiceSearch, clip: string, dataset: string) {
  const { columns, rows } = searchTable(search);
  downloadCsv(`voices_like_${clip}_${dataset}.csv`, columns, rows);
}

export function accuracyTable(result: VoiceAccuracy): Table {
  const line = (column: string, group: string, { speakers, same, different, right }: VoiceRates) =>
    [column, group, speakers, ...[same, different, right].flatMap(({ value, low, high }) => [value, low, high])];
  return {
    columns: ["split", "group", "people", ...["same_recognised", "different_told_apart", "right"].flatMap(name => [name, `${name}_low`, `${name}_high`])],
    rows: [
      line("", "all", result.overall),
      ...result.grouped.flatMap(({ column, groups, across }) => [
        ...groups.map(group => line(column, group.name, group)),
        ...(across ? [line(column, acrossLabel(column), across)] : []),
      ]),
    ],
  };
}

export function exportAccuracy(result: VoiceAccuracy) {
  const { columns, rows } = accuracyTable(result);
  downloadCsv(`voices_${result.dataset}.csv`, columns, rows);
}

/** For pairs of clips from two groups */
export const acrossLabel = (column: string): string => `Not the same ${columnLabel(column).toLowerCase()}`;

export const filesOf = (rows: DatasetRow[]): string[] => rows.map(rowFilename);
