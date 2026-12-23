/** What is on screen, as far as a link can describe it. */
export interface View {
  model: string;
  dataset: string;
  /** A file of the dataset; uploads belong to one browser and are never part of a link */
  file?: string;
  tab?: string;
  /** Position of the word being looked at in the transcript */
  word?: number;
}

export interface SavedView {
  name: string;
  query: string;
}

export const DEFAULT_VIEW: View = { model: "whisper-base", dataset: "common-voice" };
const STORAGE_KEY = "echo.savedViews";

export function viewQuery(view: View): string {
  const params = new URLSearchParams({ model: view.model, dataset: view.dataset });
  if (view.file) params.set("file", view.file);
  if (view.tab) params.set("tab", view.tab);
  if (view.file && view.word !== undefined) params.set("word", String(view.word));
  return `?${params}`;
}

/** Reads a link. Unknown models fall back to the default; everything else is checked by the server. */
export function parseView(query: string, knownModels: string[]): View {
  const params = new URLSearchParams(query);
  const model = params.get("model");
  const file = params.get("file") || undefined;
  const word = params.get("word");
  return {
    model: model && knownModels.includes(model) ? model : DEFAULT_VIEW.model,
    dataset: params.get("dataset") || DEFAULT_VIEW.dataset,
    file,
    tab: params.get("tab") || undefined,
    word: file && word && /^\d{1,4}$/.test(word) ? Number(word) : undefined,
  };
}

export function savedViews(): SavedView[] {
  try {
    const views = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? "[]");
    return Array.isArray(views) ? views.filter(v => typeof v?.name === "string" && typeof v?.query === "string") : [];
  } catch {
    return [];
  }
}

/** Adds a view, replacing one of the same name. */
export function saveView(view: SavedView): SavedView[] {
  const views = [...savedViews().filter(v => v.name !== view.name), view];
  localStorage.setItem(STORAGE_KEY, JSON.stringify(views));
  return views;
}

export function deleteView(name: string): SavedView[] {
  const views = savedViews().filter(v => v.name !== name);
  localStorage.setItem(STORAGE_KEY, JSON.stringify(views));
  return views;
}
