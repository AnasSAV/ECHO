import { rowFilename, rowId, rowValue, type DatasetRow } from "./datasetRows";

/** What the points of the embedding plot can be coloured by. */
export interface ColorOption {
  id: string;
  label: string;
}

type MarkerSymbol = "circle" | "square" | "diamond" | "cross" | "x" | "circle-open" | "square-open" | "diamond-open";

export interface ColorGroup {
  name: string;
  color: string;
  /** Marker shape: with this many colours, some pairs look alike to many people */
  symbol: MarkerSymbol;
  count: number;
}

export type Coloring =
  | { kind: "groups"; label: string; groups: ColorGroup[]; groupOf: Record<string, number> }
  | { kind: "scale"; label: string; valueOf: Record<string, number> };

// Validated order: neighbours stay apart for colour-blind readers. Shapes are the ones 3D plots have too.
const STYLES: Pick<ColorGroup, "color" | "symbol">[] = [
  { color: "#257de0", symbol: "circle" },
  { color: "#f47230", symbol: "square" },
  { color: "#00b894", symbol: "diamond" },
  { color: "#f2a600", symbol: "cross" },
  { color: "#ee7fac", symbol: "circle-open" },
  { color: "#008a17", symbol: "square-open" },
  { color: "#6a4ce2", symbol: "diamond-open" },
  { color: "#ec4647", symbol: "x" },
];
const OTHER: Pick<ColorGroup, "color" | "symbol"> = { color: "#8a8a8a", symbol: "circle" };
export const SEQUENTIAL: [number, string][] = [[0, "#b6d5f8"], [0.5, "#257de0"], [1, "#0e3d7e"]];

// Fixed places, so an emotion has the same colour whether it is a label or a prediction
const EMOTIONS = ["neutral", "happy", "sad", "angry", "fear", "disgust", "surprise", "calm"];
const EMOTION_NAMES: Record<string, string> = { fearful: "fear", surprised: "surprise" };

const NOT_FOR_COLOR = new Set(["id", "path", "file", "filepath", "filename", "text", "sentence", "transcript", "client_id"]);
const MAX_GROUPS = 24;

export const PREDICTION = "prediction";
export const NO_COLOR = "none";

const capitalised = (text: string) => text.charAt(0).toUpperCase() + text.slice(1).replace(/_/g, " ");

function distinctValues(rows: DatasetRow[], column: string): Set<string> {
  return new Set(rows.map(row => rowValue(row, [column])).filter(Boolean));
}

const isNumeric = (values: Set<string>) => [...values].every(value => Number.isFinite(Number(value)));

/** Metadata columns worth colouring by: they differ between files, without being unique to each. */
export function colorOptions(rows: DatasetRow[], model: string): ColorOption[] {
  const columns = [...new Set(rows.flatMap(row => Object.keys(row)))].filter(column => {
    if (NOT_FOR_COLOR.has(column)) return false;
    const values = distinctValues(rows, column);
    return values.size > 1 && (values.size <= MAX_GROUPS || isNumeric(values));
  });
  return [
    { id: NO_COLOR, label: "One colour" },
    ...(model === "wav2vec2" ? [{ id: PREDICTION, label: "Predicted emotion" }] : []),
    ...columns.map(column => ({ id: column, label: capitalised(column) })),
  ];
}

/** Emotion if the dataset has it, otherwise a single colour. */
export function defaultColor(options: ColorOption[]): string {
  return options.some(option => option.id === "emotion") ? "emotion" : NO_COLOR;
}

function groupsOf(label: string, valueOf: Record<string, string>): Coloring {
  const counts = new Map<string, number>();
  Object.values(valueOf).forEach(value => counts.set(value, (counts.get(value) ?? 0) + 1));
  const isEmotion = [...counts.keys()].every(value => EMOTIONS.includes(value));

  let named: string[];
  if (isEmotion) {
    named = EMOTIONS.filter(value => counts.has(value));
  } else {
    const byNumberOrName = (a: string, b: string) => a.localeCompare(b, undefined, { numeric: true });
    named = [...counts.keys()].sort(byNumberOrName);
    if (named.length > STYLES.length) {
      // The largest groups keep a colour of their own; the rest share one
      const largest = [...named].sort((a, b) => counts.get(b)! - counts.get(a)!).slice(0, STYLES.length - 1);
      named = largest.sort(byNumberOrName);
    }
  }

  const groups: ColorGroup[] = named.map((name, i) => ({
    name,
    ...STYLES[isEmotion ? EMOTIONS.indexOf(name) : i],
    count: counts.get(name)!,
  }));
  const rest = [...counts].filter(([name]) => !named.includes(name)).reduce((sum, [, count]) => sum + count, 0);
  if (rest > 0) groups.push({ name: "Other", ...OTHER, count: rest });

  const groupOf = Object.fromEntries(Object.entries(valueOf).map(([file, value]) => {
    const index = named.indexOf(value);
    return [file, index >= 0 ? index : groups.length - 1];
  }));
  return { kind: "groups", label, groups, groupOf };
}

/** Colours for the files of a dataset, or null for a single colour. */
export function coloringFor(option: ColorOption | undefined, rows: DatasetRow[], predictions: Record<string, string>): Coloring | null {
  if (!option || option.id === NO_COLOR) return null;
  const text: Record<string, string> = {};
  rows.forEach(row => {
    const value = option.id === PREDICTION ? predictions[rowId(row)] : rowValue(row, [option.id]);
    if (value) text[rowFilename(row)] = EMOTION_NAMES[value] ?? value;
  });
  const values = new Set(Object.values(text));
  if (values.size === 0) return null;
  if (option.id !== PREDICTION && values.size > STYLES.length && isNumeric(values) && ![...values].every(v => /^\d{1,2}$/.test(v))) {
    return {
      kind: "scale",
      label: option.label,
      valueOf: Object.fromEntries(Object.entries(text).map(([file, value]) => [file, Number(value)])),
    };
  }
  return groupsOf(option.label, text);
}
