import { getJson, type Schema } from "./api";

export type DatasetInfo = Schema["DatasetSummary"];

const sample = (id: string, label: string, about: string, emotions: boolean): DatasetInfo =>
  ({ id, label, about, emotions, language: "en", license: "", url: "", files: 0, trained_on: [] });

// Until the server has told which datasets are there
let datasets: DatasetInfo[] = [
  sample("crema-d", "CREMA-D (sample)", "144 acted clips, 6 emotions", true),
  sample("ravdess", "RAVDESS (sample)", "144 acted clips, 8 emotions", true),
  sample("common-voice", "Common Voice", "100 short sentences read by volunteers", false),
];

/** Asks the server which datasets have been downloaded. Done once, before the first render. */
export async function loadDatasets(): Promise<void> {
  const listed = await getJson("/datasets");
  if (listed.length > 0) datasets = listed;
}

export const builtInDatasets = (): DatasetInfo[] => datasets;

export const datasetInfo = (id: string): DatasetInfo | undefined => datasets.find(dataset => dataset.id === id);

export const datasetLabel = (id: string): string => datasetInfo(id)?.label ?? id.replace(/^custom:/, "");

/** Datasets with more files than this are only worked through on request, or a sample of this size */
export const SAMPLE_SIZE = 300;

/** At most SAMPLE_SIZE items, evenly spread over the list and the same ones every time */
export const evenSample = <T>(items: T[]): T[] =>
  items.length <= SAMPLE_SIZE ? items
    : Array.from({ length: SAMPLE_SIZE }, (_, i) => items[Math.floor((i * items.length) / SAMPLE_SIZE)]);

/**
 * `size` items from all over the list, the same ones every time. Unlike with evenSample the steps
 * between them vary, so that a dataset in a repeating order (emotion, sentence, …) is sampled fairly.
 */
export function variedSample<T>(items: T[], size: number): T[] {
  if (items.length <= size) return items;
  let state = 1;
  const random = () => (state = (state * 48271) % 2147483647) / 2147483647;
  return Array.from({ length: size }, (_, i) => {
    const from = Math.floor((i * items.length) / size);
    const to = Math.floor(((i + 1) * items.length) / size);
    return items[from + Math.floor(random() * (to - from))];
  });
}

const languageNames = new Intl.DisplayNames(["en"], { type: "language" });

/** "Tamil" for "ta" */
export const languageName = (code: string): string => languageNames.of(code) ?? code;
