import { useEffect, useState } from "react";
import { postJson } from "@/lib/api";
import { audioReference, type AudioSelection } from "@/lib/audioFiles";
import type { AttentionData, EmotionAttentionData, HeadChoice } from "@/lib/attention";
import { isTranscription } from "@/lib/models";

export interface ModelSize {
  layers: number;
  heads: number;
  /** The layer that was shown */
  layer: number;
}

/** Attention of one head. `Data` follows from the model: transcription and emotion models answer differently. */
export function useAttention<Data extends AttentionData | EmotionAttentionData>(
  selection: AudioSelection, model: string | undefined, dataset: string | undefined, { layer, head }: HeadChoice,
): { data: Data | null; size: ModelSize | null; isLoading: boolean; error: string | null } {
  const [data, setData] = useState<Data | null>(null);
  const [size, setSize] = useState<ModelSize | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Layers and heads differ between models
  useEffect(() => setSize(null), [model]);

  useEffect(() => {
    setData(null);
    setError(null);
    const reference = audioReference(selection, dataset);
    if (!reference || !model) {
      setIsLoading(false);
      return;
    }
    const controller = new AbortController();
    const { signal } = controller;
    setIsLoading(true);
    const path = isTranscription(model) ? "/inferences/attention-pairs" : "/inferences/emotion-attention";
    postJson<Data>(path, { model, layer: layer ?? undefined, head, ...reference }, signal)
      .then(result => {
        if (signal.aborted) return;
        setData(result);
        setSize({ layers: result.layers, heads: result.heads, layer: result.layer });
      })
      .catch(err => {
        if (signal.aborted) return;
        console.error("Failed to load attention:", err);
        setError(err instanceof Error ? err.message : "Unknown error");
      })
      .finally(() => { if (!signal.aborted) setIsLoading(false); });
    return () => controller.abort();
  }, [selection, model, dataset, layer, head]);

  return { data, size, isLoading, error };
}
