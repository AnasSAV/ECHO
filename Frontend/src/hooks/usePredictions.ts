import { useEffect, useState } from "react";
import { postJson } from "@/lib/api";
import { audioReference, isUploadedFile, predictionToText, type AudioSelection } from "@/lib/audioFiles";
import type { PerturbationResult, Wav2Vec2Prediction, WhisperPrediction } from "@/types/api";

/** Transcript alone, for audio that has no reference transcript to score against. */
function unscoredTranscript(prediction: unknown): WhisperPrediction {
  return {
    predicted_transcript: predictionToText(prediction),
    ground_truth: "",
    accuracy_percentage: null,
    word_error_rate: null,
    character_error_rate: null,
    levenshtein_distance: null,
    exact_match: null,
    character_similarity: null,
    word_count_predicted: 0,
    word_count_truth: 0,
  };
}

interface UsePredictionsOptions {
  selection: AudioSelection;
  model: string;
  dataset: string;
  perturbation: PerturbationResult | null;
  /** Called for files that batch inference doesn't cover, so the table can show them too. */
  onPrediction: (fileId: string, text: string) => void;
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
        const isUpload = "file_path" in reference;
        const hasReferenceData = !isUpload && !dataset.startsWith("custom:");
        let text: string;
        if (model === "wav2vec2") {
          const prediction = await postJson<Wav2Vec2Prediction>(
            "/inferences/wav2vec2-detailed", { ...reference, include_attention: false }, signal);
          if (signal.aborted) return;
          setWav2vecPrediction(prediction);
          text = predictionToText(prediction);
        } else {
          const prediction = hasReferenceData
            ? await postJson<WhisperPrediction>("/inferences/whisper-accuracy", { model, ...reference }, signal)
            : unscoredTranscript(await postJson("/inferences/run", { model, ...reference }, signal));
          if (signal.aborted) return;
          setWhisperPrediction(prediction);
          text = prediction.predicted_transcript;
        }
        if (typeof selection === "object" && selection && (isUploadedFile(selection) || !hasReferenceData)) {
          onPrediction(selection.file_id, text);
        }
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
      const file_path = perturbation.perturbed_file;
      try {
        const prediction = model === "wav2vec2"
          ? await postJson<Wav2Vec2Prediction>("/inferences/wav2vec2-detailed", { file_path, include_attention: false }, signal)
          : await postJson<WhisperPrediction>("/inferences/whisper-accuracy", { model, file_path }, signal);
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
  }, [perturbation, model]);

  return { wav2vecPrediction, whisperPrediction, isLoading, error, perturbedPrediction, isLoadingPerturbed };
}
