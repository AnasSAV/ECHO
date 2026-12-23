import { useCallback, useEffect, useRef, useState } from "react";
import { postJson } from "@/lib/api";
import { audioReference, type AudioSelection } from "@/lib/audioFiles";
import type { SaliencyData } from "@/lib/saliency";

export interface SaliencyRequest {
  data: SaliencyData | null;
  isLoading: boolean;
  wasCancelled: boolean;
  error: string | null;
  cancel: () => void;
  /** Computes it anew instead of taking the stored result */
  recompute: () => void;
}

/** Which parts of the clip the output is based on. */
export function useSaliency(
  selection: AudioSelection, model: string | undefined, dataset: string | undefined, method: string, wordIndex: number | null,
): SaliencyRequest {
  const [data, setData] = useState<SaliencyData | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [wasCancelled, setWasCancelled] = useState(false);
  const [error, setError] = useState<string | null>(null);
  // Raising this repeats the request for the same file
  const [repeats, setRepeats] = useState(0);
  const skipCache = useRef(false);
  const request = useRef<AbortController | null>(null);

  useEffect(() => {
    setData(null);
    setError(null);
    setWasCancelled(false);
    const reference = audioReference(selection, dataset);
    if (!reference || !model) {
      setIsLoading(false);
      return;
    }
    const controller = (request.current = new AbortController());
    const { signal } = controller;
    setIsLoading(true);
    const no_cache = skipCache.current;
    skipCache.current = false;
    postJson<SaliencyData>("/saliency/generate", { model, method, word_index: wordIndex ?? undefined, no_cache, ...reference }, signal)
      .then(result => { if (!signal.aborted) setData(result); })
      .catch(err => {
        if (signal.aborted) return;
        console.error("Failed to load saliency:", err);
        setError(err instanceof Error ? err.message : "Unknown error");
      })
      .finally(() => { if (!signal.aborted) setIsLoading(false); });
    return () => controller.abort();
  }, [selection, model, dataset, method, wordIndex, repeats]);

  const cancel = useCallback(() => {
    request.current?.abort();
    setIsLoading(false);
    setWasCancelled(true);
  }, []);
  const recompute = useCallback(() => {
    skipCache.current = true;
    setRepeats(count => count + 1);
  }, []);
  return { data, isLoading, wasCancelled, error, cancel, recompute };
}
