import { describe, expect, it } from "vitest";
import { audioReference, audioUrl, isAudioFile, predictionToText } from "./audioFiles";
import { rowFilename, rowId } from "./datasetRows";

const upload = { file_id: "u1.wav", filename: "mine.wav", file_path: "uploads/u1.wav", message: "File uploaded successfully" };
const perturbed = { ...upload, message: "Perturbed file" };
const datasetRow = { file_id: "7", filename: "a b.wav", file_path: "dir/a b.wav", message: "Selected from dataset" };

describe("audioReference", () => {
  it("uses the upload path for uploads, whatever dataset is chosen", () => {
    expect(audioReference(upload, "ravdess")).toEqual({ file_path: "uploads/u1.wav" });
    expect(audioReference(perturbed, "custom:mine")).toEqual({ file_path: "uploads/u1.wav" });
  });

  it("uses dataset and file name for dataset rows and embedding points", () => {
    expect(audioReference(datasetRow, "ravdess")).toEqual({ dataset: "ravdess", dataset_file: "a b.wav" });
    expect(audioReference("x.mp3", "common-voice")).toEqual({ dataset: "common-voice", dataset_file: "x.mp3" });
  });

  it("does not mistake a custom dataset stored under uploads/ for an upload", () => {
    const row = { ...datasetRow, file_path: "uploads/sessions/s/d/a.wav", message: "Selected from custom dataset" };
    expect(audioReference(row, "custom:d")).toEqual({ dataset: "custom:d", dataset_file: "a b.wav" });
  });

  it("is null when nothing usable is selected", () => {
    expect(audioReference(null, "ravdess")).toBeNull();
    expect(audioReference(datasetRow, "custom")).toBeNull();
  });
});

describe("audioUrl", () => {
  it("escapes dataset and file names", () => {
    expect(audioUrl(upload, "ravdess")).toBe("/api/upload/file/u1.wav");
    expect(audioUrl(datasetRow, "custom:d")).toBe("/api/custom%3Ad/file/a%20b.wav");
  });
});

describe("predictionToText", () => {
  it("reads every response shape the backend uses", () => {
    expect(predictionToText("hello")).toBe("hello");
    expect(predictionToText({ predicted_transcript: "hi", ground_truth: "" })).toBe("hi");
    expect(predictionToText({ predicted_emotion: "sad" })).toBe("sad");
    expect(predictionToText({ text: "" })).toBe("");
  });

  it("shows nothing for a missing or failed prediction", () => {
    expect(predictionToText(undefined)).toBe("");
    expect(predictionToText({})).toBe("");
  });
});

describe("dataset rows", () => {
  it("finds id and file name in either dataset's columns", () => {
    const commonVoice = { filename: "cv-valid-dev/sample-1.mp3", text: "hi" };
    expect(rowId(commonVoice)).toBe("cv-valid-dev/sample-1.mp3");
    expect(rowFilename(commonVoice)).toBe("sample-1.mp3");
    expect(rowId({ id: 0, path: "C:\\x\\b.wav" })).toBe("0");
    expect(rowFilename({ id: 0, path: "C:\\x\\b.wav" })).toBe("b.wav");
  });
});

describe("isAudioFile", () => {
  it("accepts known extensions without a MIME type", () => {
    expect(isAudioFile(new File([], "x.FLAC"))).toBe(true);
    expect(isAudioFile(new File([], "x.txt", { type: "text/plain" }))).toBe(false);
  });
});
