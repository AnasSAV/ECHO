// Shapes of the backend responses used in more than one component.
// Most endpoints return plain dicts, so these are kept by hand next to their users.

/** An uploaded file, or a dataset row / embedding point presented the same way. */
export interface UploadedFile {
  file_id: string;
  filename: string;
  file_path: string;
  message: string;
  size?: number;
  duration?: number;
  sample_rate?: number;
  /** Text for Whisper, an object for wav2vec2; use predictionToText() to display it. */
  prediction?: unknown;
}

export interface Wav2Vec2Prediction {
  predicted_emotion: string;
  probabilities: Record<string, number>;
  confidence: number;
  /** The dataset's own label */
  ground_truth_emotion?: string | null;
  /** False for labels the model has no class for, such as "calm" */
  ground_truth_known_to_model?: boolean | null;
  is_correct?: boolean | null;
  /** The model was trained on this dataset */
  dataset_in_training?: boolean;
  /** Probabilities were scaled to match how often the model is right on new speech */
  calibrated?: boolean;
}

export interface DiffStep {
  kind: "equal" | "wrong" | "missing" | "extra";
  reference: string | null;
  predicted: string | null;
}

/** Metrics are null when there is no reference transcript to compare with. */
export interface WhisperPrediction {
  predicted_transcript: string;
  ground_truth: string;
  accuracy_percentage: number | null;
  word_error_rate: number | null;
  character_error_rate: number | null;
  levenshtein_distance: number | null;
  exact_match: number | null;
  character_similarity: number | null;
  wrong_words?: number | null;
  missing_words?: number | null;
  extra_words?: number | null;
  /** Word by word comparison with the reference */
  diff?: DiffStep[] | null;
  word_count_predicted: number;
  word_count_truth: number;
}

export interface PerturbationResult {
  perturbed_file: string;
  filename: string;
  duration_ms: number;
  sample_rate: number;
  applied_perturbations: Array<{
    type: string;
    params: Record<string, number>;
    status: string;
    error?: string;
  }>;
  success: boolean;
  error?: string;
}

/** POST /inferences/audio-frequency-batch */
export interface AudioFrequencyAnalysis {
  model_context: string;
  individual_analyses: Array<{ filename: string; features: Record<string, number> }>;
  aggregate_statistics: Record<string, {
    mean: number;
    std: number;
    min: number;
    max: number;
    median: number;
  }>;
  feature_distributions: Record<string, { histogram: number[]; bins: number[] }>;
  most_common_features: Array<{
    feature: string;
    normalized_mean: number;
    stability_score: number;
    prevalence_score: number;
    mean: number;
    std: number;
  }>;
  feature_categories: Record<string, string[]>;
  summary: {
    total_files: number;
    total_features_extracted: number;
    avg_duration: number;
    avg_tempo: number;
  };
  cache_info: {
    cached_count: number;
    missing_count: number;
    cache_hit_rate: number;
  };
}

/** POST /inferences/wav2vec2-batch */
export interface EmotionBatchAnalysis {
  /** Percentage of files predicted as each emotion */
  emotion_distribution: Record<string, number>;
  emotion_counts: Record<string, number>;
  individual_predictions: Array<{
    filename: string;
    predicted_emotion: string;
    probabilities: Record<string, number>;
    confidence: number;
  }>;
  summary: {
    total_files: number;
    dominant_emotion: string;
    dominant_count: number;
    dominant_percentage: number;
  };
}

/** POST /inferences/whisper-batch */
export interface WhisperBatchAnalysis {
  common_terms: Array<{ term: string; count: number; percentage: number }>;
  individual_transcripts: Array<{ filename: string; transcript: string; word_count: number }>;
  summary: {
    total_files: number;
    total_words: number;
    unique_words: number;
    avg_words_per_file: number;
  };
}
