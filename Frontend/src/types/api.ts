// Names for the API's shapes that are used in more than one component.
import type { Schema } from "@/lib/api";

/** An uploaded file, or a dataset row / embedding point presented the same way. */
export interface UploadedFile {
  file_id: string;
  filename: string;
  file_path: string;
  message: string;
  size?: number;
  duration?: number;
  sample_rate?: number;
  prediction?: string | null;
}

export type Wav2Vec2Prediction = Schema["EmotionPrediction"];
/** Metrics are null when there is no reference transcript to compare with. */
export type WhisperPrediction = Schema["TranscriptPrediction"];
export type DiffStep = Schema["DiffStep"];
export type PerturbationResult = Schema["PerturbResult"];
export type AudioFrequencyAnalysis = Schema["AudioFeaturesBatch"];
export type EmotionBatchAnalysis = Schema["EmotionBatch"];
export type WhisperBatchAnalysis = Schema["TranscriptBatch"];
export type SpokenWord = Schema["Word"];
