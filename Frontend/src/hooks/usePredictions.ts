import { useEffect, useRef, useState } from "react";
import { postJson } from "@/lib/api";
import { isEmotion } from "@/lib/models";
import { audioReference, isUploadedFile, predictionToText, type AudioSelection } from "@/lib/audioFiles";
import type { PerturbationResult, Wav2Vec2Prediction, WhisperPrediction } from "@/types/api";

interface UsePredictionsOptions {
  selection: AudioSelection;
  model: string;
  dataset: string;
  perturbation: PerturbationResult | null;
  /** Called for files that batch inference doesn't cover, so the table can show them too. */
  /** With the id of an upload, or the name of a dataset's file */
  onPrediction: (file: string, text: string) => void;
}

/**
 * Predictions for the selected file and for its perturbed copy.
 * A new selection cancels the previous request, so a slow answer never replaces a newer one.
 */
export function usePredictions({ selection, model, dataset, perturbation, onPrediction }: UsePredictionsOptions) {
  const [wav2vecPrediction, setWav2vecPrediction] = useState<Wav2Vec2Prediction | null>(null);
  const [whisperPrediction, setWhisperPrediction] = useState<WhisperPrediction | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [perturbedPrediction, setPerturbedPrediction] = useState<Wav2Vec2Prediction | WhisperPrediction | null>(null);
  const [isLoadingPerturbed, setIsLoadingPerturbed] = useState(false);

  // A perturbation is cleared when another file is selected, so it always belongs to the current one
  const selectionRef = useRef(selection);
  selectionRef.current = selection;

  useEffect(() => {
    setWav2vecPrediction(null);
    setWhisperPrediction(null);
    setError(null);

    const reference = audioReference(selection, dataset);
    if (!reference) {
      setIsLoading(false);
      return;
    }

    const controller = new AbortController();
    const { signal } = controller;

    const run = async () => {
      setIsLoading(true);
      try {
        let text: string;
        if (isEmotion(model)) {
          const prediction = await postJson(
            "/inferences/wav2vec2-detailed", { model, ...reference, include_attention: false }, signal);
          if (signal.aborted) return;
          setWav2vecPrediction(prediction);
          text = predictionToText(prediction);
        } else {
          const prediction = await postJson("/inferences/whisper-accuracy", { model, ...reference }, signal);
          if (signal.aborted) return;
          setWhisperPrediction(prediction);
          text = prediction.predicted_transcript;
        }
        if (typeof selection === "string") onPrediction(selection, text);
        else if (selection) onPrediction(isUploadedFile(selection) ? selection.file_id : selection.filename, text);
      } catch (err) {
        if (signal.aborted) return;
        console.error("Prediction failed:", err);
        setError(err instanceof Error ? err.message : "Unknown error");
      } finally {
        if (!signal.aborted) setIsLoading(false);
      }
    };
    run();

    return () => controller.abort();
  }, [selection, model, dataset, onPrediction]);

  useEffect(() => {
    setPerturbedPrediction(null);
    if (!perturbation?.success) {
      setIsLoadingPerturbed(false);
      return;
    }

    const controller = new AbortController();
    const { signal } = controller;

    const run = async () => {
      setIsLoadingPerturbed(true);
      setError(null);
      // The copy is scored against the reference of the file it was made from
      const original = audioReference(selectionRef.current, dataset);
      const body = { ...(original && "dataset" in original ? original : {}), model, file_path: perturbation.perturbed_file };
      try {
        const prediction = isEmotion(model)
          ? await postJson("/inferences/wav2vec2-detailed", { ...body, include_attention: false }, signal)
          : await postJson("/inferences/whisper-accuracy", body, signal);
        if (!signal.aborted) setPerturbedPrediction(prediction);
      } catch (err) {
        if (signal.aborted) return;
        console.error("Prediction for the perturbed audio failed:", err);
        setError(err instanceof Error ? err.message : "Unknown error");
      } finally {
        if (!signal.aborted) setIsLoadingPerturbed(false);
      }
    };
    run();

    return () => controller.abort();
  }, [perturbation, model, dataset]);

  return { wav2vecPrediction, whisperPrediction, isLoading, error, perturbedPrediction, isLoadingPerturbed };
}
