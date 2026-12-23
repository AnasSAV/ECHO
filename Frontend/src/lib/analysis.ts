import { postJson } from "./api";
import { isEmotion } from "./models";
import type { AudioFrequencyAnalysis, EmotionBatchAnalysis, WhisperBatchAnalysis } from "@/types/api";

export type AnalysisType = 'predictions' | 'common-terms' | 'audio-features';

/** Result of analysing a selection of files, tagged with the kind of analysis. */
export type Analysis =
  | { type: 'predictions'; data: EmotionBatchAnalysis }
  | { type: 'common-terms'; data: WhisperBatchAnalysis }
  | { type: 'audio-features'; data: AudioFrequencyAnalysis };

export async function fetchAnalysis(type: AnalysisType, filenames: string[], model: string, dataset: string, signal: AbortSignal): Promise<Analysis> {
  const body = { filenames, model, dataset };
  switch (type) {
    case 'predictions':
      return { type, data: await postJson('/inferences/wav2vec2-batch', body, signal) };
    case 'common-terms':
      return { type, data: await postJson('/inferences/whisper-batch', body, signal) };
    case 'audio-features':
      return { type, data: await postJson('/inferences/audio-frequency-batch', body, signal) };
  }
}

/** The analysis made of the model's own output: emotions or words. */
export function modelAnalysisType(model?: string): AnalysisType {
  return isEmotion(model) ? 'predictions' : 'common-terms';
}
