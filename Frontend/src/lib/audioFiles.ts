import { API_BASE } from "./api";
import type { UploadedFile } from "@/types/api";

/** What the panels can have selected: a file object, or the name of a dataset file. */
export type AudioSelection = UploadedFile | string | null | undefined;

/** How the backend is told which audio to use. */
export type AudioReference =
  | { file_path: string }
  | { dataset: string; dataset_file: string };

export const AUDIO_EXTENSIONS = [".wav", ".mp3", ".m4a", ".flac"];

/** Browsers don't always report a MIME type for .flac, so the extension counts too. */
export function isAudioFile(file: File): boolean {
  const name = file.name.toLowerCase();
  return file.type.startsWith("audio/") || AUDIO_EXTENSIONS.some(ext => name.endsWith(ext));
}

/** True for uploads and perturbed copies; dataset rows are marked "Selected from …". */
export function isUploadedFile(file: UploadedFile): boolean {
  return !!file.file_path && !file.message.startsWith("Selected from");
}

/**
 * Request fields for a selection, or null if it can't be resolved.
 * `dataset` is the one chosen in the toolbar ("custom" means uploads only).
 */
export function audioReference(selection: AudioSelection, dataset?: string): AudioReference | null {
  if (!selection) return null;
  if (typeof selection !== "string" && isUploadedFile(selection)) {
    return { file_path: selection.file_path };
  }
  if (!dataset || dataset === "custom") return null;
  const filename = typeof selection === "string" ? selection : selection.filename;
  return { dataset, dataset_file: filename };
}

/** URL to play a selection, or undefined if it can't be resolved. */
export function audioUrl(selection: AudioSelection, dataset?: string): string | undefined {
  const reference = audioReference(selection, dataset);
  if (!reference) return undefined;
  if ("file_path" in reference) return uploadUrl((selection as UploadedFile).file_id);
  return `${API_BASE}/${encodeURIComponent(reference.dataset)}/file/${encodeURIComponent(reference.dataset_file)}`;
}

export function uploadUrl(fileId: string): string {
  return `${API_BASE}/upload/file/${encodeURIComponent(fileId)}`;
}

/** Text to show for a prediction, whichever model or endpoint produced it. */
export function predictionToText(prediction: unknown): string {
  if (prediction === null || prediction === undefined) return "";
  if (typeof prediction !== "object") return String(prediction);
  const fields = prediction as Record<string, unknown>;
  for (const key of ["predicted_transcript", "predicted_emotion", "prediction", "text", "emotion"]) {
    if (typeof fields[key] === "string") return fields[key];
  }
  return Object.keys(fields).length > 0 ? JSON.stringify(prediction) : "";
}
