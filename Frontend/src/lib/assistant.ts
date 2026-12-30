import { API_BASE, ApiError, errorMessage, type Schema } from "./api";
import { audioReference, type AudioSelection } from "./audioFiles";
import { toCsv, type Table } from "./exports";
import { viewQuery } from "./view";

export type AssistantStatus = Schema["AssistantStatus"];
export type AssistantView = Schema["AssistantView"];
/** What a question is about: a result that ECHO looks up itself, a table or text, or a picture */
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
  | { type: "done"; unsupported: string[]; from_picture: boolean; cut_off: boolean }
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
  ({ kind: "result", name: name.slice(0, 200), tool, arguments: args, uploads, note: "", content: "" });

/** The numbers behind something that only this browser has. */
export const tableAttachment = (name: string, { columns, rows }: Table): Attachment =>
  ({ kind: "file", name: `${name.slice(0, 190)}.csv`, arguments: {}, uploads: {}, note: "", content: toCsv(columns, rows) });

export const pictureAttachment = (name: string, canvas: HTMLCanvasElement): Attachment =>
  ({ kind: "picture", name: name.slice(-200), arguments: {}, uploads: {}, note: "", content: canvas.toDataURL("image/png") });

/** The selected clip as the arguments of a tool, or null without one. */
export function clipArguments(selection: AudioSelection, dataset: string): { args: { file: string; dataset?: string }; uploads: Record<string, string> } | null {
  const reference = audioReference(selection, dataset);
  if (!reference) return null;
  if ("dataset" in reference) return { args: { file: reference.dataset_file, dataset: reference.dataset }, uploads: {} };
  const name = typeof selection === "string" ? selection : selection!.filename;
  return { args: { file: name }, uploads: { [name]: reference.file_path } };
}

/** What a chart or table of ECHO is about. Files of the person's own have no such note. */
export const originOf = ({ model, dataset, file, tab }: AssistantView): string =>
  `ECHO's ${tab} tab, with model ${model} and ${dataset === "custom" ? "the person's own uploads" : `dataset ${dataset}`}${file ? `, while the clip ${file} was selected` : ""}`.slice(0, 500);

const LARGEST_PICTURE = 1600; // pixels of the longer side; the server doesn't use more
const MOST_LETTERS = 2_000_000;
const PICTURES = ["image/png", "image/jpeg", "image/webp"];
const TEXTS = [".csv", ".tsv", ".txt", ".json", ".md"];
export const ACCEPTED_FILES = [...PICTURES, ...TEXTS].join(",");

/** A file from the person's computer. Pictures are made smaller here, so that less has to be sent. */
export async function fileAttachment(file: File): Promise<Attachment> {
  const name = (file.name || "Pasted picture.png").slice(-200);
  if (PICTURES.includes(file.type)) {
    let image: ImageBitmap;
    try {
      image = await createImageBitmap(file);
    } catch {
      throw new Error(`${name} can't be read as a picture.`);
    }
    const scale = Math.min(1, LARGEST_PICTURE / Math.max(image.width, image.height));
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.round(image.width * scale));
    canvas.height = Math.max(1, Math.round(image.height * scale));
    canvas.getContext("2d")!.drawImage(image, 0, 0, canvas.width, canvas.height);
    image.close();
    return pictureAttachment(name, canvas);
  }
  if (file.type.startsWith("audio/")) throw new Error("Add audio with Upload at the top. Then select it, and ask about the selected clip.");
  if (!TEXTS.some(ending => name.toLowerCase().endsWith(ending))) {
    throw new Error(`${name} can't be attached. Possible are pictures (PNG, JPEG, WebP), tables (CSV, TSV) and text.`);
  }
  if (file.size > MOST_LETTERS) throw new Error(`${name} is too large. Files can have up to 2 MB.`);
  return { kind: "file", name, arguments: {}, uploads: {}, note: "", content: await file.text() };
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
