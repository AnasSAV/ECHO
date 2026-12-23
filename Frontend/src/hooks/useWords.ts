import { useEffect, useState } from "react";
import { postJson } from "@/lib/api";
import { audioReference, type AudioSelection } from "@/lib/audioFiles";
import { isTranscription } from "@/lib/models";
import type { SpokenWord } from "@/types/api";

/** The words of a transcript with their place in the clip; null until they are known. */
export function useWords(selection: AudioSelection, model: string, dataset: string): SpokenWord[] | null {
  const [words, setWords] = useState<SpokenWord[] | null>(null);
  useEffect(() => {
    setWords(null);
    const reference = audioReference(selection, dataset);
    if (!reference || !isTranscription(model)) return;
    const controller = new AbortController();
    postJson("/inferences/whisper-words", { model, ...reference }, controller.signal)
      .then(result => {
        if (!controller.signal.aborted) setWords(result.words);
      })
      .catch(err => {
        // The prediction panel shows why a file can't be transcribed
        if (!controller.signal.aborted) console.error("Failed to load the words:", err);
      });
    return () => controller.abort();
  }, [selection, model, dataset]);
  return words;
}
