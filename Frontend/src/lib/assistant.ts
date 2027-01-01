import { API_BASE, ApiError, errorMessage, type Schema } from "./api";
import { audioReference, type AudioSelection } from "./audioFiles";
import { datasetLabel } from "./datasets";
import { toCsv, type Table } from "./exports";
import { isTranscription, modelLabel } from "./models";
import { viewQuery } from "./view";

export type AssistantStatus = Schema["AssistantStatus"];
export type AssistantView = Schema["AssistantView"];
/** What a question is about: a result that the server looks up again, or the numbers of a chart that only the page has */
export type Attachment = Schema["AssistantAttachment"];

/** A numbered source of an answer. With a tool, it can be opened in ECHO. */
export interface Source {
  number: number;
  title: string;
  tool?: string;
  arguments?: Record<string, unknown>;
}

export type AssistantEvent =
  | { type: "step"; title: string }
  | ({ type: "source" } & Source)
  | { type: "thinking" }
  | { type: "text"; text: string }
  /** The text so far is withdrawn */
  | { type: "clear" }
  | { type: "done"; unsupported: string[]; cut_off: boolean }
  | { type: "error"; message: string };

/** The events of an answer, one by one as they arrive. */
export async function* askAssistant(question: Schema["AssistantQuestion"], signal: AbortSignal): AsyncGenerator<AssistantEvent> {
  const response = await fetch(`${API_BASE}/assistant/ask`, {
    method: "POST", credentials: "include", headers: { "Content-Type": "application/json" }, body: JSON.stringify(question), signal,
  });
  if (!response.ok || !response.body) throw new ApiError(await errorMessage(response), response.status);
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let waiting = "";
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) return;
      // A piece can end in the middle of an event
      const events = (waiting + value).split("\n\n");
      waiting = events.pop()!;
      for (const event of events) if (event.startsWith("data:")) yield JSON.parse(event.slice(5));
    }
  } finally {
    void reader.cancel().catch(() => {});
  }
}

/** Something ECHO can look up again by itself, so its numbers are exact. */
export const resultAttachment = (name: string, tool: string, args: Record<string, unknown>, uploads: Record<string, string> = {}): Attachment =>
  ({ kind: "result", name: name.slice(0, 200), tool, arguments: args, uploads, note: "", about: "", content: "" });

const MOST_LETTERS = 2_000_000; // the server takes no more

/** The numbers of a chart or list, and in `about` how it is read and what it comes to. */
export function chartAttachment(name: string, { columns, rows }: Table, about = ""): Attachment {
  const content = toCsv(columns, rows);
  if (content.length > MOST_LETTERS) throw new Error("it is too large. Choose a part of it first.");
  return { kind: "chart", name: name.slice(0, 200), arguments: {}, uploads: {}, note: "", about: about.slice(0, 4000), content };
}

/** The selected clip as the arguments of a tool, or null without one. */
export function clipArguments(selection: AudioSelection, dataset: string): { args: { file: string; dataset?: string }; uploads: Record<string, string> } | null {
  const reference = audioReference(selection, dataset);
  if (!reference) return null;
  if ("dataset" in reference) return { args: { file: reference.dataset_file, dataset: reference.dataset }, uploads: {} };
  const name = typeof selection === "string" ? selection : selection!.filename;
  return { args: { file: name }, uploads: { [name]: reference.file_path } };
}

/** Where a chart was, and what it is about. */
export const originOf = ({ model, dataset, file, tab }: AssistantView): string =>
  `ECHO with the model ${modelLabel(model ?? "")}, ${dataset === "custom" ? "the person's own uploads" : `the dataset ${datasetLabel(dataset ?? "")}`}${file ? `, the selected clip ${file}` : ""}${tab ? ` and the tab ${tab}` : ""}`.slice(0, 500);

/** Results for what is chosen that other tabs than the open one show. They can be asked about without going there. */
export function resultsElsewhere({ model, dataset, file, file_path, tab }: AssistantView): Attachment[] {
  if (!model || !dataset) return [];
  const onDataset = `${modelLabel(model)} on ${datasetLabel(dataset)}`;
  const found: [string, Attachment][] = dataset === "custom" ? [] : [
    ["results", resultAttachment(`Results of ${onDataset}`, "dataset_results", { model, dataset })],
    ["results", resultAttachment(`${onDataset} by group of speakers`, "group_results", { model, dataset })],
    ["compare", resultAttachment(`All ${isTranscription(model) ? "transcription" : "emotion"} models compared`, "best_model", { kind: isTranscription(model) ? "transcription" : "emotion" })],
    ["layers", resultAttachment(`Layers of ${onDataset}`, "layer_results", { model, dataset })],
  ];
  if (file) {
    const clip = { file, ...(file_path ? {} : { dataset }) };
    const uploads = file_path ? { [file]: file_path } : {};
    found.push(
      ["saliency", resultAttachment(`Saliency of ${modelLabel(model)} for ${file}`, "clip_explanation", { model, ...clip }, uploads)],
      ["robustness", resultAttachment(`${modelLabel(model)} with noise: ${file}`, "clip_robustness", { model, change: "noise", ...clip }, uploads)],
    );
  }
  return found.filter(([shownIn]) => shownIn !== tab).map(([, attachment]) => attachment);
}

const TABS: Record<string, string> = {
  dataset_results: "results", group_results: "results", find_files: "results", compare_models: "compare", layer_results: "layers", clip_result: "timeline",
  clip_sound: "timeline", clip_explanation: "saliency", clip_robustness: "robustness", compare_voices: "voices",
};

/** Where in ECHO a source can be seen, as the query of a link; null if nowhere. */
export function sourceView({ tool, arguments: args = {} }: Source, view: AssistantView): string | null {
  const tab = tool && TABS[tool];
  const text = (name: string) => (typeof args[name] === "string" ? args[name] as string : undefined);
  const dataset = text("dataset") ?? text("first_dataset");
  const model = text("model") ?? text("first_model") ?? view.model;
  // Uploads aren't part of links
  if (!tab || !dataset || dataset === "custom" || !model) return null;
  return viewQuery({ model, dataset, tab, file: text("file") ?? text("first_file") });
}
