import { postJson } from "./api";
import { runJob, type JobRequest } from "./jobs";
import { isEmotion } from "./models";
import type { AudioFrequencyAnalysis, EmotionBatchAnalysis, WhisperBatchAnalysis } from "@/types/api";

export type AnalysisType = 'predictions' | 'common-terms' | 'audio-features';

/** Result of analysing a selection of files, tagged with the kind of analysis. */
export type Analysis =
  | { type: 'predictions'; data: EmotionBatchAnalysis }
  | { type: 'common-terms'; data: WhisperBatchAnalysis }
  | { type: 'audio-features'; data: AudioFrequencyAnalysis };

const JOBS: Record<AnalysisType, JobRequest["kind"]> = {
  'predictions': 'predictions',
  'common-terms': 'predictions',
  'audio-features': 'audio-features',
};
/** Same limit as the server's */
export const MAX_FILES = 20_000;

/** Analyses a selection of any size: a job computes what isn't known yet, then one request sums it all up. */
export async function fetchAnalysis(
  type: AnalysisType, filenames: string[], model: string, dataset: string, signal: AbortSignal, onProgress: (done: number) => void,
): Promise<Analysis> {
  if (filenames.length > MAX_FILES) throw new Error(`Select at most ${MAX_FILES} files.`);
  await runJob({ kind: JOBS[type], model, dataset, files: filenames }, signal, status => onProgress(status.done));
  const request = { filenames, model, dataset };
  switch (type) {
    case 'predictions': return { type, data: await postJson('/inferences/wav2vec2-batch', request, signal) };
    case 'common-terms': return { type, data: await postJson('/inferences/whisper-batch', request, signal) };
    case 'audio-features': return { type, data: await postJson('/inferences/audio-frequency-batch', request, signal) };
  }
}

/** The analysis made of the model's own output: emotions or words. */
export function modelAnalysisType(model?: string): AnalysisType {
  return isEmotion(model) ? 'predictions' : 'common-terms';
}
