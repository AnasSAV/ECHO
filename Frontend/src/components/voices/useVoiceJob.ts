import { useEffect, useRef, useState } from "react";
import { runJob } from "@/lib/jobs";

/**
 * Has the voices of files computed, then does something with them. Voices that are known take no
 * time, so this can be used for every question about them.
 */
export function useVoiceJob(model: string, dataset: string) {
  const [progress, setProgress] = useState<{ done: number; total: number; failed: number } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const controller = useRef<AbortController | null>(null);
  useEffect(() => () => controller.current?.abort(), []);

  const stop = () => {
    controller.current?.abort();
    setProgress(null);
  };
  const run = async (files: string[], then: (signal: AbortSignal, failed: number) => Promise<void>) => {
    controller.current?.abort();
    const { signal } = (controller.current = new AbortController());
    setError(null);
    setProgress({ done: 0, total: files.length, failed: 0 });
    try {
      const { failed } = await runJob({ kind: "voices", model, dataset, files }, signal, status => setProgress(status));
      await then(signal, failed);
    } catch (err) {
      if (signal.aborted) return;
      setError(err instanceof Error ? err.message : "Unknown error");
    }
    if (!signal.aborted) setProgress(null);
  };
  return { progress, error, run, stop };
}
