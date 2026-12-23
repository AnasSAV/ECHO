import { isTranscription } from "./models";

/** One row of a dataset's metadata; the columns differ per dataset. */
export type DatasetRow = Record<string, string | number | null | undefined>;

/** First non-empty value among the given columns, as text. */
export function rowValue(row: DatasetRow, columns: string[], fallback = ""): string {
  for (const column of columns) {
    const value = row[column];
    if (value !== undefined && value !== null && String(value) !== "") return String(value);
  }
  return fallback;
}

const PATH_COLUMNS = ["path", "filepath", "file", "filename"];

/** Stable id of a row, used for selection and for the prediction map. */
export function rowId(row: DatasetRow): string {
  return rowValue(row, ["id", ...PATH_COLUMNS]);
}

/** File name without directories: how the backend identifies a dataset file. */
export function rowFilename(row: DatasetRow): string {
  const path = rowValue(row, PATH_COLUMNS, rowId(row));
  return path.split(/[/\\]/).pop() || path;
}

/** Metadata columns that may hold the reference the model is compared with. */
export function referenceColumns(model: string): string[] {
  return isTranscription(model) ? ["sentence", "transcript", "text", "statement"] : ["emotion", "label", "category"];
}
