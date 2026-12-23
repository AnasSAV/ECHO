/** POST /inferences/attention-pairs */
export interface AttentionData {
  attention_pairs: AttentionPair[];
  timestamp_attention: { time: number; attention: number }[];
  /** Per word, the share of its attention on the decoder's start tokens */
  start_token_attention: number[];
  /** Share of the head's listening that falls inside the clip rather than on the padding after it */
  attention_in_clip: number;
  total_duration: number;
  /** Less than total_duration when the clip is longer than Whisper's 30 s window */
  analysed_duration: number;
  model?: string;
  word_chunks: { text: string; timestamp: [number, number] }[];
  sequence_length?: number;
  layer: number;
  /** Size of the model's decoder */
  layers: number;
  heads: number;
}

export interface AttentionPair {
  from_word: string;
  to_word: string;
  from_time: [number, number];
  to_time: [number, number];
  attention_weight: number;
  from_index: number;
  to_index: number;
}

/** POST /inferences/emotion-attention */
export interface EmotionAttentionData {
  layer: number;
  head: number;
  layers: number;
  heads: number;
  /** Edges of the moments, in seconds: one more than there are moments */
  times: number[];
  /** Rows: the moment that attends; columns: the moment attended to. Rows add up to 1. */
  matrix: number[][];
  /** Average share of the attention that each moment gets */
  received: number[];
  total_duration: number;
  analysed_duration: number;
}

export interface HeadChoice {
  /** null: the middle layer, which the backend picks. It usually shows the clearest patterns. */
  layer: number | null;
  head: number;
}
export const DEFAULT_HEAD: HeadChoice = { layer: null, head: 0 };
