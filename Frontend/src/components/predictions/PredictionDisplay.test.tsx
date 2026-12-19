import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { PredictionDisplay } from "./PredictionDisplay";

const file = {
  file_id: "a.wav",
  filename: "a.wav",
  file_path: "uploads/a.wav",
  message: "File uploaded successfully",
};

const whisper = {
  predicted_transcript: "hello world",
  ground_truth: "hello there world",
  accuracy_percentage: 66.7,
  word_error_rate: 0.333,
  character_error_rate: 0.25,
  levenshtein_distance: 1,
  exact_match: 0,
  character_similarity: 0.8,
  word_count_predicted: 2,
  word_count_truth: 3,
};

describe("PredictionDisplay", () => {
  it("asks for a file when none is selected", () => {
    render(<PredictionDisplay model="wav2vec2" />);
    expect(screen.getByText("No file selected")).toBeInTheDocument();
  });

  it("lists emotion probabilities highest first and marks the prediction", () => {
    render(
      <PredictionDisplay
        selectedFile={file}
        model="wav2vec2"
        wav2vecPrediction={{
          predicted_emotion: "angry",
          probabilities: { happy: 0.1, angry: 0.7, sad: 0.2 },
          confidence: 0.7,
        }}
      />,
    );
    const labels = screen.getAllByText(/^(happy|angry|sad)$/).map((el) => el.textContent);
    expect(labels).toEqual(["angry", "sad", "happy"]);
    expect(screen.getByText("70.0%")).toBeInTheDocument();
    expect(screen.getAllByText("Predicted")).toHaveLength(1);
  });

  it("shows transcript metrics when a ground truth exists", () => {
    render(<PredictionDisplay selectedFile={file} model="whisper-base" whisperPrediction={whisper} />);
    expect(screen.getByText("0.333")).toBeInTheDocument(); // WER
    expect(screen.getByText("0.250")).toBeInTheDocument(); // CER
    expect(screen.getByText("66.7%")).toBeInTheDocument();
  });

  it("does not show a CER when it is missing", () => {
    render(
      <PredictionDisplay
        selectedFile={file}
        model="whisper-base"
        whisperPrediction={{ ...whisper, character_error_rate: null }}
      />,
    );
    expect(screen.queryByText("CER")).not.toBeInTheDocument();
  });

  it("shows no invented probabilities for an unknown model", () => {
    render(<PredictionDisplay selectedFile={file} model="other-model" />);
    expect(screen.getByText("No predictions are available for this model.")).toBeInTheDocument();
    expect(screen.queryByText(/%$/)).not.toBeInTheDocument();
  });

  it("shows the error it is given", () => {
    render(<PredictionDisplay selectedFile={file} model="wav2vec2" error="Backend unavailable" />);
    expect(screen.getByText("Error: Backend unavailable")).toBeInTheDocument();
  });
});
