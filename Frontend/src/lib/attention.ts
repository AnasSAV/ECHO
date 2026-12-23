import type { Schema } from "./api";

export type AttentionData = Schema["WhisperAttention"];
export type AttentionPair = Schema["AttentionPair"];
export type EmotionAttentionData = Schema["EmotionAttention"];

export interface HeadChoice {
  /** null: the middle layer, which the backend picks. It usually shows the clearest patterns. */
  layer: number | null;
  head: number;
}
export const DEFAULT_HEAD: HeadChoice = { layer: null, head: 0 };
