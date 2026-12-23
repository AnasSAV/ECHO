import { postJson } from "./api";
import { inChunks } from "./jobs";
import { isEmotion } from "./models";
import type { AudioFrequencyAnalysis, EmotionBatchAnalysis, WhisperBatchAnalysis } from "@/types/api";

export type AnalysisType = 'predictions' | 'common-terms' | 'audio-features';

/** Result of analysing a selection of files, tagged with the kind of analysis. */
export type Analysis =
  | { type: 'predictions'; data: EmotionBatchAnalysis }
  | { type: 'common-terms'; data: WhisperBatchAnalysis }
  | { type: 'audio-features'; data: AudioFrequencyAnalysis };

const PATHS: Record<AnalysisType, string> = {
  'predictions': '/inferences/wav2vec2-batch',
  'common-terms': '/inferences/whisper-batch',
  'audio-features': '/inferences/audio-frequency-batch',
};
const CHUNK = 10;
/** Same limit as the server's */
export const MAX_FILES = 5000;

/**
 * Analyses a selection of any size. The server keeps the result of every file, so the files are first
 * sent a few at a time, which shows progress; the last request sums up what is then known.
 */
export async function fetchAnalysis(
  type: AnalysisType, filenames: string[], model: string, dataset: string, signal: AbortSignal, onProgress: (done: number) => void,
): Promise<Analysis> {
  if (filenames.length > MAX_FILES) throw new Error(`Select at most ${MAX_FILES} files.`);
  const request = (files: string[]) => postJson(PATHS[type], { filenames: files, model, dataset }, signal);
  if (filenames.length > CHUNK) {
    try {
      await inChunks(filenames, CHUNK, signal, request, onProgress);
    } catch (error) {
      if (signal.aborted) throw error;
      // Perhaps only these few files are unreadable; the request for all of them tells
      console.warn("Part of the selection failed:", error);
    }
  }
  return { type, data: await request(filenames) } as Analysis;
}

/** The analysis made of the model's own output: emotions or words. */
export function modelAnalysisType(model?: string): AnalysisType {
  return isEmotion(model) ? 'predictions' : 'common-terms';
}
